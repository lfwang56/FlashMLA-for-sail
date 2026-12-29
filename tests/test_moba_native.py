"""Direct block attention against an independent CPU implementation."""

import torch

from flash_mla.moba_native import MobaAttention, MobaPagePool, write_fp8_kv_cache


def test_moba_d256():
    torch.manual_seed(349)
    pages = 131
    raw = torch.zeros((pages, 11776), dtype=torch.uint8)
    cache = raw[:, :9216].view(pages, 64, 144)
    cache[:, :, :128].random_(0, 256)
    cache[:, :, 128:] = torch.randint(38, 53, (pages, 64, 16), dtype=torch.uint8)
    table = torch.randperm(pages, dtype=torch.int32)
    # Delay writing the last three tokens. Their NaN scales must not affect PV.
    cache[table[-1], -3:, 128:] = 127
    mapped = cache[table.long()].reshape(-1, 144)
    bits = torch.stack((mapped[:, :128] & 15, mapped[:, :128] >> 4), -1).flatten(1)
    magnitude = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])[(bits & 7).long()]
    scales = mapped[:, 128:].contiguous().view(torch.float8_e4m3fn).float()
    kv = magnitude * (1 - 2 * (bits >> 3).float()) * scales.repeat_interleave(16, 1)
    gpu_kv = raw.cuda()[:, :9216].view_as(cache)
    last = pages * 64 - 4
    cases = [
        [0],
        [last],
        [1, 2, 3],
        [62, 63, 64, 65, 66],
        [0, 1, 30, 31, 32, 33, 62, 63, 64, 65, 95, 96, 127, 128],
        list(range(2039, 2047)),
        list(range(2041, 2050)),
        list(range(2039, 2056)),
        list(range(last - 32, last + 1)),
    ]
    for positions in cases:
        rows = len(positions)
        blocks = torch.full((rows, 511), -1, dtype=torch.int32)
        q = torch.randn(rows, 32, 256).bfloat16()
        refs = []
        mixed_refs = []
        for i, p in enumerate(positions):
            ids = torch.randperm(p // 4)[:511]
            blocks[i, : len(ids)] = ids
            tokens = (ids[:, None] * 4 + torch.arange(4)).flatten()
            tokens = torch.cat((tokens, torch.arange(p // 4 * 4, p + 1)))
            k = kv[tokens]
            refs.append(torch.softmax(q[i].float() @ k.T / 16, dim=1) @ k)
            # FP4 MMA uses a fixed 1/8 factor before FP8 conversion.
            q8 = q[i].float().clamp(-448, 448).to(torch.float8_e4m3fn).float()
            k8 = (k / 8).to(torch.float8_e4m3fn).float()
            mixed_refs.append(torch.softmax(q8 @ k8.T / 2, dim=1) @ k)
        for mixed, reference in [(False, refs), (True, mixed_refs)]:
            expected = torch.stack(reference)
            op = MobaAttention(rows, "cuda", fp8_qk=mixed)
            args = (
                gpu_kv,
                table.cuda(),
                blocks.cuda(),
                torch.tensor(positions, dtype=torch.int32, device="cuda"),
            )
            got = op(q.cuda(), *args).clone()
            error = (got.cpu().float() - expected).flatten(1).norm(dim=1)
            assert (error < 0.006 * expected.flatten(1).norm(dim=1)).all(), error

            # Four-byte aligned Q exercises the wide-offset scalar load path.
            storage = torch.empty(q.numel() + 2, device="cuda", dtype=q.dtype)
            scalar_q = storage[2:].view_as(q).copy_(q)
            torch.testing.assert_close(op(scalar_q, *args), got, rtol=0, atol=0)


def test_all_magnitudes_and_scales():
    # With just one visible token softmax is exactly one. Every finite
    # positive E4M3 scale is crossed with all sixteen E2M1 codes.
    kv = torch.zeros((1, 64, 144), device="cuda", dtype=torch.uint8)
    packed = (
        torch.arange(0, 16, 2, dtype=torch.uint8) | (torch.arange(1, 16, 2, dtype=torch.uint8) << 4)
    ).repeat(16)
    kv[0, 0, :128] = packed.cuda()
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    vals = torch.cat([lut, -lut]).repeat(16)
    table = torch.zeros(1, dtype=torch.int32, device="cuda")
    for rows in [1, 9]:
        q = torch.zeros((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        ids = torch.full((rows, 511), -1, device="cuda", dtype=torch.int32)
        pos = torch.zeros(rows, device="cuda", dtype=torch.int32)
        for mixed in (False, True):
            op = MobaAttention(rows, "cuda", fp8_qk=mixed)
            for code in range(0, 127, 16):
                scales = torch.arange(code, code + 16, dtype=torch.uint8).clamp_max(126)
                kv[0, 0, 128:] = scales.cuda()
                y = op(q, kv, table, ids, pos)
                expected = vals * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16)
                torch.testing.assert_close(y.cpu().float(), expected.expand_as(q.cpu()), rtol=0, atol=0)


def test_nvfp4_range_and_mask():
    # 6 * 448 exceeds the FP8 range. The padded positions carry NaN scales.
    cache = torch.full((1, 64, 144), 127, dtype=torch.uint8)
    cache[0, :2, :128] = 0x77
    cache[0, 0, 128:] = 126  # 448
    cache[0, 1, 128:] = 118  # 224
    table = torch.zeros(1, device="cuda", dtype=torch.int32)
    for rows in (1, 8, 9):
        pos = torch.ones(rows, device="cuda", dtype=torch.int32)
        ids = torch.full((rows, 511), -1, device="cuda", dtype=torch.int32)
        q = torch.zeros(rows, 32, 256, dtype=torch.bfloat16)
        q[:, :, 0] = 1 / 64
        for mixed in (False, True):
            keys = torch.tensor([2688.0, 1344.0])
            if mixed:
                # 336 and 168 are in range, but both round in E4M3FN.
                keys = (keys / 8).to(torch.float8_e4m3fn).float() * 8
            prob = torch.softmax(keys / 1024, dim=0)
            expected = 2688 * prob[0] + 1344 * prob[1]
            op = MobaAttention(rows, "cuda", fp8_qk=mixed)
            got = op(q.cuda(), cache.cuda(), table, ids, pos)
            torch.testing.assert_close(got.float().cpu(), expected.expand_as(q), rtol=0.006, atol=0)


def test_decode_scratch_reuse():
    # Saturate all 32 splits first, then leave most of them empty. The
    # merge must ignore stale scratch even with a nonzero previous result.
    torch.manual_seed(508)
    table = torch.randperm(33, dtype=torch.int32, device="cuda")
    kv = torch.full((33, 64, 144), 56, device="cuda", dtype=torch.uint8)
    kv[..., :128].fill_(0x44)
    for rows in (1, 4, 8):
        q = torch.randn((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        ids = torch.arange(511, device="cuda", dtype=torch.int32).repeat(rows, 1)
        p = torch.full((rows,), 2047, device="cuda", dtype=torch.int32)
        for mixed in (False, True):
            op = MobaAttention(rows, "cuda", fp8_qk=mixed)
            op(q, kv, table, ids, p)
            op.partial.fill_(float("nan"))
            op.stats.fill_(float("nan"))
            short = torch.zeros_like(p)
            got = op(q, kv, table, torch.full_like(ids, -1), short)
            torch.testing.assert_close(got, torch.full_like(q, 2), atol=0, rtol=0)


def test_pipeline_alignment_and_tail():
    # Force the 4-byte Q fallback, 8-byte scratch alignment and both KV
    # buffer parities. The final block has unwritten tokens with NaN scales.
    torch.manual_seed(682)
    device = "cuda"
    kv = torch.randint(0, 256, (33, 64, 144), dtype=torch.uint8, device=device)
    kv[:, :, 128:].random_(25, 56)
    pages = torch.randperm(33, dtype=torch.int32, device=device)
    kv[pages[-1], -3:, 128:] = 127
    positions = [0, 1, 31, 32, 64, 65, 2047, 2108, 2046, 63, 95, 96, 127, 128, 129, 2048, 2049]
    for rows in (1, 8, 9, len(positions)):
        pos = torch.tensor(positions[:rows] if rows > 1 else [2108], dtype=torch.int32, device=device)
        ids = torch.full((rows, 511), -1, dtype=torch.int32, device=device)
        for j, p in enumerate(pos.tolist()):
            n = min(p // 4, 511)
            ids[j, :n] = torch.randperm(p // 4, device=device, dtype=torch.int32)[:n]
        q = torch.randn((rows, 32, 256), dtype=torch.bfloat16, device=device)
        narrow = q.new_empty(q.numel() + 2)[2:].view_as(q).copy_(q)
        assert narrow.data_ptr() % 16 == 4
        op = MobaAttention(rows, device)
        if rows <= 8:
            buf = op.partial
            op.partial = buf.new_empty(buf.numel() + 2)[2:].view_as(buf)
            assert op.partial.data_ptr() % 16 == 8
        expected = op(q, kv, pages, ids, pos, scale=0.09375).clone()
        assert torch.isfinite(expected).all()
        for query in (narrow, q, narrow):
            op.partial.fill_(float("nan"))
            op.stats.fill_(float("nan"))
            actual = op(query, kv, pages, ids, pos, scale=0.09375)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_head_and_column_mapping():
    # Give every head a different winner, straddling 16/32/64-token
    # boundaries. The second nonzero channel exercises all 16 PV tiles.
    sites = [
        0,
        1,
        14,
        15,
        16,
        30,
        31,
        32,
        33,
        47,
        48,
        62,
        63,
        64,
        65,
        127,
        128,
        255,
        256,
        511,
        512,
        1023,
        1024,
        1535,
        1536,
        1983,
        1984,
        2015,
        2016,
        2043,
        2044,
        2047,
    ]
    x = torch.zeros((2048, 256), dtype=torch.uint8)
    h = torch.arange(32)
    x[sites, h] = 2  # E2M1 +1
    marker = 32 + (h * 7 + 3) % 224
    x[sites, marker] = 10  # E2M1 -1
    raw = torch.full((32, 64, 144), 56, dtype=torch.uint8)
    raw[..., :128] = (x[:, ::2] | (x[:, 1::2] << 4)).view(32, 64, 128)
    table = (torch.arange(32, dtype=torch.int32) * 13 + 5) % 32
    cache = torch.empty_like(raw)
    cache[table.long()] = raw
    kv, pages = cache.cuda(), table.cuda()
    keys = torch.zeros((32, 256))
    keys[h, h], keys[h, marker] = 1, -1
    for rows in (1, 2, 3, 4, 5, 6, 7, 8, 9, 65):
        q = torch.zeros((rows, 32, 256), dtype=torch.bfloat16)
        choice = (h + torch.arange(rows)[:, None] * 11) % 32
        logit = 6 + choice % 7
        q.scatter_(2, choice[..., None], (logit * 16).bfloat16()[..., None])
        weight = logit.float().exp()[..., None]
        expected = (keys.sum(0) + (weight - 1) * keys[choice]) / (weight + 2047)
        pos = torch.full((rows,), 2047, dtype=torch.int32, device="cuda")
        ids = torch.arange(511, dtype=torch.int32, device="cuda").repeat(rows, 1)
        op = MobaAttention(rows, "cuda")
        op.partial.fill_(float("nan"))
        op.stats.fill_(float("nan"))
        actual = op(q.cuda(), kv, pages, ids, pos)
        torch.testing.assert_close(actual.float().cpu(), expected, rtol=0.009, atol=1e-7)


def test_decode_graph_replay():
    """A captured batch can switch between full and empty KV splits."""
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = 8
        q = torch.zeros((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        pages = torch.arange(32, dtype=torch.int32, device="cuda")
        ids = torch.arange(511, device="cuda", dtype=torch.int32).repeat(rows, 1)
        pos = torch.empty(rows, dtype=torch.int32, device="cuda")
        cache = torch.full((32, 64, 144), 56, dtype=torch.uint8, device="cuda")
        cache[..., :128] = 0x44
        for mixed, pv in ((False, False), (True, False), (True, True)):
            op = MobaAttention(rows, "cuda", fp8_qk=mixed, fp8_pv=pv)
            pos.fill_(2047)
            op(q, cache, pages, ids, pos)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                y = op(q, cache, pages, ids, pos)
            for positions in ([0, 1, 62, 63, 64, 65, 2046, 2047], [2047] * rows):
                pos.copy_(torch.tensor(positions, device="cuda", dtype=torch.int32))
                op.partial.fill_(float("nan"))
                op.stats.fill_(float("nan"))
                graph.replay()
                torch.testing.assert_close(y, torch.full_like(q, 2), atol=0, rtol=0)


def _dual_reference(q, raw, valid_ids, p, scale, tile, split, paired=False, device_qk=False):
    """CPU oracle with per-tile E4M3 rounding and an unrounded softmax denominator."""
    selected = (valid_ids[:, None] * 4 + torch.arange(4)).flatten()
    selected = torch.cat((selected, torch.arange(p // 4 * 4, p + 1)))
    data = raw[selected]
    code = torch.stack((data[:, :128] & 15, data[:, :128] >> 4), dim=-1).flatten(1)
    mag = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    v = torch.cat((mag, -mag))[code.long()]
    v *= data[:, 128:].contiguous().view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)

    def fp8(x):
        return x.clamp(-448, 448).to(torch.float8_e4m3fn).float()

    kv = fp8(v / 8) * 8
    if paired and len(kv) > tile:
        mid = ((len(kv) + tile - 1) // tile + 1) // 2 * tile
        a, sa, ma = _dual_attention(q, kv[:mid], scale, tile, False, guarded=True, state=True, device_qk=device_qk)
        b, sb, mb = _dual_attention(q, kv[mid:], scale, tile, False, guarded=True, state=True, device_qk=device_qk)
        m = torch.maximum(ma, mb)
        wa, wb = (ma - m).exp(), (mb - m).exp()
        return (wa * a + wb * b) / (wa * sa + wb * sb)
    return _dual_attention(q, kv, scale, tile, split, guarded=not split,
                           device_qk=device_qk and not paired)


def _dual_attention(q, kv, scale, tile, split, guarded=False, state=False, device_qk=False):
    def fp8(x):
        return x.clamp(-448, 448).to(torch.float8_e4m3fn).float()

    if device_qk:
        # Keep the CPU softmax, PV and merge independent of the native
        # pipeline. Reproduce the FP8 MMA rounding before E4M3 conversion
        # of probabilities close to a midpoint.
        a = fp8(q.float()).cuda().to(torch.float8_e4m3fn)
        padded = torch.nn.functional.pad(kv / 8, (0, 0, 0, -len(kv) % 16))
        b = padded.cuda().to(torch.float8_e4m3fn).T
        one = torch.ones((), device="cuda")
        dot = torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.float32, use_fast_accum=True)
        scores = dot[:, :len(kv)].cpu() * (scale * 8)
    else:
        scores = (fp8(q.float()) @ kv.T) * scale
    maximum, total = torch.tensor(-torch.inf), torch.zeros(32, 1)
    result = torch.zeros(32, 256)
    for offset in range(0, len(kv), tile):
        logits = scores[:, offset : offset + tile]
        local_max = logits.amax(1, keepdim=True)
        new_max = torch.maximum(maximum, local_max)
        exponent = local_max if split else new_max
        if guarded and offset:
            # Retry all panels if the rounded positive E4M3 would
            # reach 448. The tie between 416 and 448 rounds up.
            trial = (logits - maximum).exp() * 28.0
            if not (trial >= 432.0).any():
                exponent = new_max = maximum
        prob = (logits - exponent).exp() * (28.0 if guarded else 448.0)
        prev = (maximum - new_max).exp()
        gain = (exponent - new_max).exp()
        result = result * prev + (fp8(prob) @ kv[offset : offset + tile]) * gain
        total = total * prev + prob.sum(1, keepdim=True) * gain
        maximum = new_max
    if state:
        return result, total, maximum
    return result / total


def _tile(rows):
    if rows > 8 or rows in (2, 5, 6, 7):
        return 128
    return 64 if rows == 1 else 256


def _check_rounded_output(y, ref, rows, row, position):
    # The FP32 CPU GEMM and the eight hardware k32 QK steps differ
    # slightly. A probability near a rounding midpoint may change by
    # one E4M3 unit. Short rows are more sensitive to an individual term.
    e = y.float().cpu() - ref
    delta = e.norm() / ref.norm().clamp_min(1e-12)
    heads = e.norm(dim=1) / ref.norm(dim=1).clamp_min(1e-12)
    limit = 0.013 if position < 256 else 0.009
    assert delta < limit and heads.amax() < 0.065, (rows, row, position, delta, heads.amax())


def test_raw_fp8_read_contract():
    device = "cuda"
    cache = torch.zeros(1, 64, 256, dtype=torch.uint8, device=device)
    b = torch.zeros(1, dtype=torch.int32, device=device)
    ids = torch.full((1, 511), -1, dtype=torch.int32, device=device)
    q = torch.zeros(1, 32, 256, dtype=torch.bfloat16, device=device)
    op = MobaAttention(1, device)
    for kv, scale in (
        (cache, 0.0),
        (cache, float("nan")),
        (cache, 1e-48),
        (cache, float("inf")),
        (cache[:, :, :144].contiguous(), 2.0),
        (cache.view(torch.int8), 1.0),
        (cache.view(torch.float8_e5m2), 1.0),
        (cache[:, :, :255], 1.0),
        (cache.new_empty(16385)[1:].view_as(cache), 1.0),
    ):
        try:
            op(q, kv, b, ids, b, kv_scale=scale)
        except RuntimeError:
            continue
        raise AssertionError("invalid read arguments accepted")
    cache.fill_(127)
    write_fp8_kv_cache(q.view(-1, 256)[:0], cache, b[:0])
    assert (cache == 127).all()


def test_dual_fp8_signed_scales():
    # Only token zero is valid. Fill speculative lanes with NaN scale codes.
    cache = torch.full((1, 64, 144), 127, device="cuda", dtype=torch.uint8)
    codes = torch.arange(16, dtype=torch.uint8)
    cache[0, 0, :128] = (codes[::2] | (codes[1::2] << 4)).repeat(16).cuda()
    mag = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    vals = torch.cat((mag, -mag)).repeat(16)
    pages = torch.zeros(1, dtype=torch.int32, device="cuda")
    for r in (1, 9):
        op = MobaAttention(r, "cuda", fp8_qk=True, fp8_pv=True)
        q = torch.zeros(r, 32, 256, device="cuda", dtype=torch.bfloat16)
        ids = torch.full((r, 511), -1, device="cuda", dtype=torch.int32)
        pos = torch.zeros(r, device="cuda", dtype=torch.int32)
        for start in range(0, 256, 16):
            sf = torch.arange(start, start + 16, dtype=torch.uint8)
            sf[(sf & 127) == 127] -= 1
            cache[0, 0, 128:] = sf.cuda()
            v = vals * sf.view(torch.float8_e4m3fn).float().repeat_interleave(16)
            expected = (v / 8).to(torch.float8_e4m3fn).float() * 8
            got = op(q, cache, pages, ids, pos).float().cpu()
            torch.testing.assert_close(got, expected.expand_as(got), rtol=0, atol=0)


def test_dual_fp8_attention():
    gen = torch.Generator().manual_seed(5192)
    raw = torch.randint(0, 256, (64 * 65, 144), dtype=torch.uint8, generator=gen)
    raw[:, 128:] = (raw[:, 128:] & 143) + 31
    table = torch.randperm(65, dtype=torch.int32, generator=gen)
    # The 64x144 page is followed by padding containing NaN scales.
    cache = torch.full((65, 11776), 127, dtype=torch.uint8)[:, :9216].view(65, 64, 144)
    cache[table] = raw.view(65, 64, 144)
    padded = torch.full((65, 11776), 127, dtype=torch.uint8, device="cuda")
    kv = padded[:, :9216].view(65, 64, 144).copy_(cache)
    pages = table.cuda()
    for n in (1, 2, 4, 7, 8, 9, 2051):
        pos = torch.tensor([0, 31, 32, 63, 64, 127, 128, 2043, 2044, 2047, 2048, 4099], dtype=torch.int32)
        pos = pos.repeat((n + len(pos) - 1) // len(pos))[:n]
        pos[-1] = 4099
        ids = torch.full((n, 511), -1, dtype=torch.int32)
        for j, p in enumerate(pos.tolist()):
            keep = torch.randperm(p // 4, generator=gen)[:511]
            ids[j, : len(keep)] = keep
        op = MobaAttention(n, "cuda", fp8_qk=True, fp8_pv=True)
        query = torch.randn(n, 32, 256, generator=gen, dtype=torch.bfloat16)
        q = query.cuda()
        args = (kv, pages, ids.cuda(), pos.cuda())
        scale = 0.09375
        y = op(q, *args, scale=scale).clone()
        assert y.isfinite().all()
        for j in sorted(set(range(min(12, n))) | {n - 1}):
            p = int(pos[j])
            ref = _dual_reference(query[j], raw, ids[j, : min(511, p // 4)], p, scale, _tile(n), n <= 8)
            _check_rounded_output(y[j], ref, n, j, p)
        narrow = q.new_empty(q.numel() + 2)[2:].view_as(q).copy_(q)
        if n <= 8:
            op.partial = op.partial.new_empty(op.partial.numel() + 2)[2:].view_as(op.partial)
            op.partial.fill_(float("nan"))
            op.stats.fill_(float("nan"))
        restored = op(narrow, *args, scale=scale)
        torch.testing.assert_close(y, restored, rtol=0, atol=0)


def test_dual_fp8_flags():
    try:
        MobaAttention(1, "cuda", fp8_pv=True)
    except ValueError:
        return
    raise AssertionError("FP8 PV requires FP8 QK")


def _fp8_raw_reference(query, data, p, history, scale, kv_scale, rows):
    indices = (history[:, None] * 4 + torch.arange(4)).flatten()
    indices = torch.cat((indices, torch.arange(p // 4 * 4, p + 1)))
    k = data[indices].view(torch.float8_e4m3fn).float() * kv_scale
    # Only direct E4M3 uses the extended eight-way decode split.
    tile = 256 if 9 <= rows <= 16 else _tile(rows)
    return _dual_attention(query, k, scale, tile, rows <= 16, guarded=rows > 16)


def test_write_fp8_cache():
    gen = torch.Generator().manual_seed(436)
    n = 115
    key = torch.randn(n, 256, generator=gen, dtype=torch.bfloat16)
    key[0] = torch.arange(-128, 128).float() * 5
    slots = torch.randperm(128, generator=gen)[:n].clone()
    slots[3:6] = torch.tensor([-1, -18, 128])
    ok = (slots >= 0) & (slots < 128)
    for dtype, index, scale in ((torch.uint8, torch.int32, 1.0), (torch.float8_e4m3fn, torch.int64, 0.375)):
        raw = torch.full((2, 18944), 127, dtype=torch.uint8, device="cuda")
        kv = raw[:, :16384].view(2, 64, 256).view(dtype)
        x = key.cuda()
        if dtype == torch.uint8:
            x = x.new_empty(key.numel() + 2)[2:].view_as(x).copy_(x)
        else:
            x = x.unsqueeze(1)
        write_fp8_kv_cache(x, kv, slots.to("cuda", index), kv_scale=scale)
        expected = torch.full((128, 256), 127, dtype=torch.uint8)
        scaled = (key.float() * (1.0 / scale)).clamp(-448, 448)
        expected[slots[ok]] = scaled.to(torch.float8_e4m3fn).view(torch.uint8)[ok]
        assert torch.equal(kv.view(torch.uint8).cpu().reshape(128, 256), expected)
        assert (raw[:, 16384:] == 127).all()


def test_raw_fp8_attention():
    with torch.cuda.stream(torch.cuda.Stream()):
        gen = torch.Generator().manual_seed(299)
        length = 4101
        keys = torch.randn(length, 256, dtype=torch.bfloat16, generator=gen)
        pages = torch.randperm(65, dtype=torch.int32, generator=gen)
        slots = pages[torch.arange(length) // 64].long() * 64 + torch.arange(length) % 64
        cache = torch.full((65, 18944), 127, device="cuda", dtype=torch.uint8)
        kv = cache[:, :16384].view(65, 64, 256)
        key_gpu, pages_gpu, slots_gpu = keys.cuda(), pages.cuda(), slots.cuda()
        for r, factor in ((1, 1.0), (2, 0.5), (3, 0.25), (5, 1.0), (8, 2.0), (9, 0.5), (2051, 0.375)):
            data = (keys.float() * (1.0 / factor)).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
            q = torch.randn(r, 32, 256, dtype=torch.bfloat16, generator=gen)
            pos = torch.tensor([0, 1, 63, 64, 127, 128, 2043, 2044, 2047, 2048, 4099, 4100], dtype=torch.int32)
            pos = pos.repeat((r + len(pos) - 1) // len(pos))[:r]
            pos[-1] = length - 1
            ids = torch.full((r, 511), -1, dtype=torch.int32)
            for j, p in enumerate(pos.tolist()):
                keep = torch.randperm(p // 4, generator=gen)[:511]
                ids[j, : len(keep)] = keep
            op = MobaAttention(r, "cuda")
            fmt = torch.uint8 if r in (1, 9) else torch.float8_e4m3fn
            args = (kv.view(fmt), pages_gpu, ids.cuda(), pos.cuda())
            x = q.cuda()

            def call():
                write_fp8_kv_cache(key_gpu, args[0], slots_gpu, kv_scale=factor)
                return op(x, *args, kv_scale=factor)

            y = call().clone()
            assert y.isfinite().all()
            for j in sorted(set(range(min(12, r))) | {r - 1, r // 2}):
                p = int(pos[j])
                ref = _fp8_raw_reference(q[j], data, p, ids[j, : min(511, p // 4)], 0.0625, factor, r)
                _check_rounded_output(y[j], ref, r, j, p)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                z = call()
            cache.fill_(127)
            op.out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(y, z, rtol=0, atol=0)
            narrow = x.new_empty(x.numel() + 2)[2:].view_as(x).copy_(x)
            torch.testing.assert_close(y, op(narrow, *args, kv_scale=factor), rtol=0, atol=0)
            # Invalid speculative future tokens in the mapped current block
            # must contribute exactly zero, even if their payload contains NaN.
            cache.fill_(127)
            write_fp8_kv_cache(key_gpu[:1], args[0], slots_gpu[:1], kv_scale=factor)
            args[-1].zero_()
            result = op(x, *args, kv_scale=factor)
            expected = (data[0].view(torch.float8_e4m3fn).float() * factor).bfloat16()
            torch.testing.assert_close(result.cpu(), expected.expand_as(result), rtol=0, atol=0)


def test_raw_fp8_contract():
    key = torch.ones((2, 256), device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(2, device="cuda", dtype=torch.int32)
    cache = torch.empty(1, 64, 256, device="cuda", dtype=torch.uint8)
    for bad, s, scale in (
        (cache, slots, 0.0),
        (cache, slots, float("nan")),
        (cache, slots, float("inf")),
        (cache, slots, -1.0),
        (cache, slots[:1], 1.0),
        (cache, slots.float(), 1.0),
        (cache[..., :144], slots, 1.0),
        (cache.to(torch.int8), slots, 1.0),
        (cache.new_empty(16385)[1:].view_as(cache), slots, 1.0),
    ):
        try:
            write_fp8_kv_cache(key, bad, s, kv_scale=scale)
        except RuntimeError:
            continue
        raise AssertionError("invalid FP8 cache arguments accepted")


def test_late_fp8_peak():
    # Delayed saturation can affect a single head in the final panel.
    # Poison every row outside the logical sequence, including page gaps.
    length, rows = 385, 175
    key = torch.zeros(length, 256, dtype=torch.bfloat16)
    key[0, 0] = -128.0
    key[250, 0] = 192.0
    key[384, 0] = 448.0
    key[:, 1:] = torch.arange(length).float().remainder(7)[:, None]
    q = torch.zeros(rows, 32, 256, dtype=torch.bfloat16)
    q[:, 31, 0] = 1024.0
    q[:, 0, 0] = -512.0
    q[:, 9, 0] = 0.125
    kv = torch.full((7, 64, 256), 127, device="cuda", dtype=torch.uint8)
    slots = torch.arange(length, device="cuda")
    write_fp8_kv_cache(key.cuda(), kv, slots)
    pos = torch.full((rows,), length - 1, dtype=torch.int32)
    pages = torch.arange(7, device="cuda", dtype=torch.int32)
    ids = torch.full((rows, 511), -1, dtype=torch.int32)
    ids[:, :96] = torch.arange(96)
    op = MobaAttention(rows, "cuda")
    data = key.float().to(torch.float8_e4m3fn).view(torch.uint8)
    for scale in (0.0625, 0.0, -0.0625):
        y = op(q.cuda(), kv, pages, ids.cuda(), pos.cuda(), scale=scale).float().cpu()
        ref = _fp8_raw_reference(q[0], data, int(pos[0]), ids[0, :96], scale, 1.0, rows)
        assert y.isfinite().all()
        delta = (y - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-6)
        assert delta.amax() < 0.012, (scale, delta.amax())


def test_raw_fp8_batch_pages():
    # Adjacent requests use different physical pages for identical logical IDs.
    # Exercise both split decode and the persistent cross-query handoff.
    gen = torch.Generator().manual_seed(24746)
    length = 2112
    width = length // 64
    for batch, nq in ((2, 1), (4, 1), (2, 3), (2, 4), (9, 1), (3, 4), (81, 4)):
        rows = batch * nq
        page = torch.randperm(batch * width, dtype=torch.int32, generator=gen).view(batch, width)
        raw = torch.randn(batch, length, 256, dtype=torch.bfloat16, generator=gen)
        raw[:, :, 16] = torch.arange(batch)[:, None] / 8
        codes = raw.float().to(torch.float8_e4m3fn).view(torch.uint8)
        data = torch.full((batch * width, 64, 256), 127, dtype=torch.uint8)
        data[page.flatten().long()] = codes.view(-1, 64, 256)
        q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, generator=gen)
        loc = torch.tensor([5, 2111, 1, 129, 127, 2046, 2047, 2099, 0, 512, 2057, 63], dtype=torch.int32)
        p = loc.repeat((rows + len(loc) - 1) // len(loc))[:rows].clone()
        p[-1] = 2111
        ids = torch.full((rows, 511), -1, dtype=torch.int32)
        for j, v in enumerate(p.tolist()):
            selected = torch.randperm(v // 4, generator=gen)[:511]
            ids[j, : len(selected)] = selected
        op = MobaAttention(rows, "cuda")
        args = q.cuda(), data.cuda(), page.cuda(), ids.cuda(), p.cuda()
        result = op(*args).clone()
        assert result.isfinite().all()
        for j in sorted(set(range(min(12, rows))) | {rows - 1, rows // 2}):
            history = ids[j, : min(int(p[j]) // 4, 511)]
            ref = _fp8_raw_reference(q[j], codes[j // nq], int(p[j]), history, 0.0625, 1.0, rows)
            _check_rounded_output(result[j], ref, rows, j, int(p[j]))
        # No page-table state is cached across invocations.
        swapped = args[2].flip(0)
        other = op(args[0], args[1], swapped, *args[3:]).clone()
        assert not torch.equal(other, result)
        torch.testing.assert_close(result, op(*args), atol=0, rtol=0)
    for bad in (page[:-1], page.view(batch, 1, width), page[:, ::2], page[:0], page[:, :0]):
        try:
            op(args[0], args[1], bad.cuda() if bad.is_contiguous() else args[2][:, ::2], *args[3:])
        except RuntimeError:
            continue
        raise AssertionError("invalid page table accepted")


def test_pv_chain_and_split_range():
    # The same nonzero input repeated at every token should survive
    # a uniform softmax, including E4M3 extrema on every split.
    for rows in (1, 2, 4, 8, 9, 157):
        op = MobaAttention(rows, "cuda")
        p = torch.full((rows,), 2047, dtype=torch.int32, device="cuda")
        page = torch.arange(32, device="cuda", dtype=torch.int32)
        ids = torch.arange(511, device="cuda", dtype=torch.int32).expand(rows, -1).contiguous()
        q = torch.zeros(rows, 32, 256, dtype=torch.bfloat16, device="cuda")
        codes = torch.arange(256, dtype=torch.uint8)
        codes[(codes & 127) == 127] -= 1
        kv = codes.cuda().expand(32, 64, 256).contiguous()
        for factor in (1.0, 8.0):
            result = op(q, kv, page, ids, p, kv_scale=factor)
            expected = (codes.view(torch.float8_e4m3fn).float() * factor).bfloat16()
            torch.testing.assert_close(result.cpu(), expected.expand_as(result), atol=0, rtol=0)


def test_raw_fp8_batch_boundaries():
    # Rows 0, 78 and 156 use the same persistent CTA. Alternate one-tile
    # tails with full histories. IDs and pages stay relative to a request.
    gen = torch.Generator().manual_seed(5107)
    for batch, nq in [(59, 4), (79, 2)]:
        n = batch * nq
        span = 33
        count = batch * span
        pages = torch.randperm(count, dtype=torch.int32, generator=gen).view(batch, span)
        raw = torch.randn(count, 64, 256, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
        query = torch.randn(n, 32, 256, dtype=torch.bfloat16, generator=gen)
        lengths = [3, 130, 2048, 64, 1939, 71, 127, 128, 129, 2079, 2049]
        pos = torch.tensor([lengths[i % len(lengths)] - 1 for i in range(n)], dtype=torch.int32)
        ids = torch.full((n, 511), -1, dtype=torch.int32)
        for i, p in enumerate(pos.tolist()):
            ix = torch.randperm(p // 4, dtype=torch.int32, generator=gen)[:511]
            ids[i, : ix.numel()] = ix
        op = MobaAttention(n, "cuda")
        args = [x.cuda() for x in (query, raw, pages, ids, pos)]
        reference = op(*args, kv_scale=0.5).clone()
        # Reversing the order of physical page ranges leaves the result invariant.
        old = args[2]
        args[2] = count - 1 - old
        args[1] = args[1].flip(0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y = op(*args, kv_scale=0.5)
        for sign in [1, -1, 1]:
            # Simultaneously negate Q and KV so that logits are unchanged.
            args[0].copy_((query * sign).cuda())
            args[1].copy_((raw.flip(0) ^ (128 if sign < 0 else 0)).cuda())
            op.out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(y, reference * sign, atol=0, rtol=0)
        for i in sorted(set([0, n - 1, n // 2, min(n - 1, 78), min(n - 1, 156)])):
            p = int(pos[i])
            payload = raw[pages[i // nq].long()].view(-1, 256)
            exact = _fp8_raw_reference(query[i], payload, p, ids[i, : min(p // 4, 511)], 0.0625, 0.5, n)
            e = (reference[i].cpu().float() - exact).norm() / exact.norm()
            assert e < 0.013, (batch, nq, i, float(e))


def test_fp8_persistent_layouts():
    # Force CTA reuse across short and full rows, with both matrix layouts
    # gathering the same four-token blocks through different page maps.
    gen = torch.Generator().manual_seed(3091)
    n = 163
    positions = [0, 31, 32, 62, 63, 64, 126, 127, 128, 254, 255, 256, 2043, 2044, 2046, 2047, 2081]
    pos = torch.tensor([positions[i % len(positions)] for i in range(n)], dtype=torch.int32)
    ids = torch.full((n, 511), -1, dtype=torch.int32)
    for i, p in enumerate(pos.tolist()):
        history = torch.randperm(p // 4, generator=gen)[:511]
        ids[i, : history.numel()] = history
    pages = torch.randperm(33, dtype=torch.int32, generator=gen)
    kv = torch.randn(33, 64, 256, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
    q = torch.randn(n, 32, 256, dtype=torch.bfloat16, generator=gen)
    x, data, table, blocks, ends = [v.cuda() for v in (q, kv, pages, ids, pos)]
    op = MobaAttention(n, "cuda")
    y = op(x, data, table, blocks, ends).clone()
    op.out.fill_(float("nan"))
    z = op(x, data, table.repeat(n, 1), blocks, ends)
    torch.testing.assert_close(y, z, rtol=0, atol=0)
    logical = kv[pages.long()].view(-1, 256)
    for i in (0, 7, 8, 15, 16, 78, 156, n - 1):
        p = int(pos[i])
        ref = _fp8_raw_reference(q[i], logical, p, ids[i, : min(p // 4, 511)], 0.0625, 1.0, n)
        _check_rounded_output(y[i], ref, n, i, p)


def test_large_fp8_page_dispatch():
    # Both sides of the pool-size threshold. A 16-byte offset selects the
    # four-lane fallback even if the allocator aligned the underlying page.
    pages = 4097
    buf = torch.empty(16 + 16384 * pages, device="cuda", dtype=torch.uint8)
    payload = torch.randn(33, 64, 256, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)
    table = torch.arange(33, dtype=torch.int32, device="cuda")
    pos = torch.arange(2043, 2043 + 64, dtype=torch.int32, device="cuda")
    ids = torch.arange(511, device="cuda", dtype=torch.int32).repeat(len(pos), 1)
    ids[0, -1] = -1
    q = torch.randn(len(pos), 32, 256, dtype=torch.bfloat16, device="cuda")
    op = MobaAttention(len(pos), "cuda")
    ref = op(q, payload, table, ids, pos).clone()
    assert ref.isfinite().all()
    for off in (0, 16):
        cache = buf[off : off + 16384 * pages].view(pages, 64, 256)
        cache[:33].copy_(payload)
        for n in (4096, 4097):
            op.out.fill_(float("nan"))
            torch.testing.assert_close(op(q, cache[:n], table, ids, pos), ref, atol=0, rtol=0)


def test_fp8_split_workspace_layout():
    # Exercise eight splits and both stats alignment paths. Empty splits
    # must not reuse the partials from a previous, longer row.
    gen = torch.Generator().manual_seed(582)
    kv = torch.randn(32, 64, 256, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8).cuda()
    page = torch.arange(32, dtype=torch.int32, device="cuda")
    cases = [0, 255, 256, 258, 511, 512, 767, 768, 1023, 1024, 1535, 1791, 1792, 2044, 2046, 2047]
    for rows in (3, 4, 8, 9, 16):
        op = MobaAttention(rows, "cuda")
        q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, generator=gen).cuda()
        pos = torch.tensor(cases[-rows:], device="cuda", dtype=torch.int32)
        ids = torch.arange(511, device="cuda", dtype=torch.int32).repeat(rows, 1)
        ids.masked_fill_(ids >= pos[:, None] // 4, -1)
        args = (q, kv, page, ids, pos)
        ref = op(*args).clone()
        assert ref.isfinite().all()
        stats = op.stats.new_full((op.stats.numel() + 2,), float("nan"))
        op.stats = stats[1:-1].view_as(op.stats)
        assert op.stats.data_ptr() % 8 == 4
        op.partial.fill_(float("nan"))
        op.out.fill_(float("nan"))
        torch.testing.assert_close(op(*args), ref, atol=0, rtol=0)
        assert stats[0].isnan() and stats[-1].isnan()


def test_fp8_grouped_large_pool():
    # The hint selects the gather width, never the physical page indices.
    # Replay with different physical groups for the same logical rows.
    gen = torch.Generator().manual_seed(372)
    count, rows = 4224, 161
    buf = torch.empty(count, 18944, dtype=torch.uint8, device="cuda")
    cache = buf[:, :16384].view(count, 64, 256)
    payload = torch.randn(256, 64, 256, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8).cuda()
    table = torch.arange(256, dtype=torch.int32, device="cuda")
    q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, generator=gen).cuda()
    ids = torch.stack([torch.randperm(4064, generator=gen)[:511] for _ in range(rows)]).int().cuda()
    pos = torch.arange(rows, dtype=torch.int32, device="cuda") % 128 + 16256
    op = MobaAttention(rows, "cuda")
    args = (q, cache, table, ids, pos)
    cache[:256].copy_(payload)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = op(*args, group_pages=128)
    for order in ([4096, 0], [128, 3968]):
        payload.bitwise_xor_(128)
        cache.fill_(127)
        for i, start in enumerate(order):
            cache[start : start + 128].copy_(payload[128 * i : 128 * (i + 1)])
            table[128 * i : 128 * (i + 1)] = start + torch.arange(128, dtype=torch.int32, device="cuda")
        ref = op(*args, group_pages=127).clone()
        assert ref.isfinite().all()
        op.out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(y, ref, atol=0, rtol=0)


def test_page_pool_growth_and_reuse():
    pool = MobaPagePool(20, 4, group_order=[4, 1, 3, 2, 0])
    pool.reserve("long", 257)
    pool.reserve("short", 1)
    p = pool.page_table(["short", "long"])
    assert p.tolist() == [[12, 13, 14, 15, -1, -1, -1, -1], [16, 17, 18, 19, 4, 5, 6, 7]]
    pool.reserve("short", 256)
    assert pool.free_pages == 8
    try:
        pool.reserve("long", 1281)
    except MemoryError:
        assert pool.free_pages == 8
    else:
        raise AssertionError("overcommit should preserve existing pages")
    assert torch.equal(p, pool.page_table(["short", "long"]))
    pool.release("short")
    pool.reserve("long", 769)
    pool.reserve("new", 1)
    assert pool.free_pages == 0
    out = torch.zeros((2, 17), dtype=torch.int32)
    assert pool.page_table(["long", "new"], out=out) is out
    assert torch.equal(out[0, :8], p[1])
    assert out[0, -1] == -1 and (out[1, 4:] == -1).all()
    assert out[out >= 0].sort().values.tolist() == list(range(20))
    for args in [(10, 4, None), (16, 4, [0, 1, 3, 3]), (16, 4, [0, -1, 1, 2])]:
        try:
            MobaPagePool(args[0], args[1], group_order=args[2])
        except ValueError:
            pass
        else:
            raise AssertionError("accepted an invalid pool")


def test_fp8_logical_slots():
    pool = MobaPagePool(12, 2, group_order=[4, 0, 3, 1, 5, 2])
    pool.reserve(17, 192)
    pool.reserve(23, 1)
    pages = pool.page_table([17, 23], device="cuda")
    pos = torch.tensor([0, 63, 64, 128, 191, -1, 256, 3, 64, 92, 127, 128, -1, 512], device="cuda")
    slots = torch.tensor([512, 575, 576, 0, 63, -1, -1, 387, 448, 476, 511, -1, -1, -1], device="cuda")
    x = torch.randn(len(pos), 257, device="cuda", dtype=torch.bfloat16).flatten()[2 : 2 + 256 * len(pos)].view(-1, 256)
    buf = torch.full((12, 18944), 91, dtype=torch.uint8, device="cuda")
    ref = buf.clone()

    def view(a):
        return a[:, :16384].view(12, 64, 256)

    write_fp8_kv_cache(x, view(ref), slots, kv_scale=2)
    for dtype in (torch.int32, torch.int64):
        buf.fill_(91)
        write_fp8_kv_cache(x, view(buf), pos.to(dtype), pages=pages, kv_scale=2)
        assert torch.equal(buf, ref)
        buf.fill_(91)
        for i in range(2):
            s = slice(7 * i, 7 * i + 7)
            write_fp8_kv_cache(x[s], view(buf), pos[s].to(dtype), pages=pages[i], kv_scale=2)
        assert torch.equal(buf, ref)
    # Invalid mapped pages and positions cannot wrap to a valid output.
    slots = torch.tensor([2**40, -(2**63), 0, 65], device="cuda")
    pages = torch.tensor([-1, 12], dtype=torch.int32, device="cuda")
    write_fp8_kv_cache(x[:4], view(buf), slots, pages=pages)
    assert torch.equal(buf, ref)


def test_page_pool_graph_append():
    pool = MobaPagePool(8, 2, group_order=[1, 3, 2, 0])
    pool.reserve("a", 128)
    pool.reserve("b", 128)
    pages = torch.empty((2, 4), device="cuda", dtype=torch.int32)
    pool.page_table(["a", "b"], out=pages)
    x = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
    pos = torch.tensor([127, 127], device="cuda", dtype=torch.int32)
    kv = torch.zeros(8, 64, 256, dtype=torch.uint8, device="cuda")
    write_fp8_kv_cache(x, kv, pos, pages=pages)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            write_fp8_kv_cache(x, kv, pos, pages=pages)
        pool.reserve("b", 129)
        pool.reserve("a", 129)
        pool.page_table(["a", "b"], out=pages)
        pos.fill_(128)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.equal(kv[[0, 4], 0], kv[[3, 7], 63])
    assert torch.count_nonzero(kv[[0, 4], 0]) > 0


def test_compact_pv_replay_and_tail():
    # An odd row count exercises the final recovery CTA.
    rows = 521
    gen = torch.Generator().manual_seed(823)
    data = torch.randn(2048, 256, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
    data[-3:].fill_(127)
    kv = data.cuda().view(32, 64, 256)
    pages = torch.arange(32, device="cuda", dtype=torch.int32)
    ids = torch.arange(511, device="cuda", dtype=torch.int32).repeat(rows, 1)
    pos = torch.full((rows,), 2044, device="cuda", dtype=torch.int32)
    args = (kv, pages, ids, pos)
    q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, generator=gen).cuda()
    q[::65].zero_()
    op = MobaAttention(rows, "cuda", compact_pv=True)
    baseline = MobaAttention(rows, "cuda")
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op(q, *args)
        with torch.cuda.graph(graph, stream=stream):
            y = op(q, *args)
        for sign in (1, -1):
            q.mul_(sign)
            op.retry.fill_(0xff)
            op.out.fill_(float("nan"))
            graph.replay()
            assert y.isfinite().all()
            assert op.retry[::65].bool().all()
            assert not op.retry[1:50].bool().any()
            ref = baseline(q, *args)
            assert (y.float() - ref).norm() / ref.float().norm() < 0.006
            for i in (0, 1, 65, rows - 1):
                oracle = _fp8_raw_reference(q[i].cpu(), data, 2044, ids[i].cpu(), 0.0625, 1.0, rows)
                _check_rounded_output(y[i], oracle, rows, i, 2044)
        # A large, same-sign V component can overflow even with non-flat
        # logits. The first channel contributes nothing to QK.
        q[:, :, 0].zero_()
        kv[:, :, 0].fill_(126)
        graph.replay()
        assert op.retry.bool().any(dim=1).all()
        assert y.isfinite().all()
        ref = baseline(q, *args)
        assert (y.float() - ref).norm() / ref.float().norm() < 0.001
        # Constant inputs exercise long-chain drift, both signs and all
        # finite E4M3 codes. Every recovery CTA must produce a complete row.
        codes = torch.arange(256, dtype=torch.uint8)
        codes[(codes & 127) == 127] -= 1
        kv.copy_(codes)
        q.zero_()
        graph.replay()
        expected = codes.view(torch.float8_e4m3fn).bfloat16()
        torch.testing.assert_close(y.cpu(), expected.expand_as(y), atol=0, rtol=0)
    torch.cuda.current_stream().wait_stream(stream)


def test_legacy_empty_scratch():
    # The old low-level interface accepted empty partials beyond eight rows.
    rows = 13
    op = MobaAttention(rows, "cuda")
    empty = torch.empty(0, device="cuda")
    q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, device="cuda")
    kv = torch.full((1, 64, 256), 127, device="cuda", dtype=torch.uint8)
    kv[0, 0].fill_(56)
    table = torch.zeros(1, device="cuda", dtype=torch.int32)
    ids = torch.full((rows, 511), -1, device="cuda", dtype=torch.int32)
    pos = torch.zeros(rows, device="cuda", dtype=torch.int32)
    op.op(q, kv, table, ids, pos, op.out, empty, empty, 0.0625)
    torch.testing.assert_close(op.out, torch.ones_like(q), rtol=0, atol=0)


def test_compact_pv_fallbacks():
    rows = 512
    q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, device="cuda")
    narrow = q.new_empty(q.numel() + 2)[2:].view_as(q).copy_(q)
    data = torch.randn(32, 64, 256, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)
    buf = torch.empty((32, 16400), dtype=torch.uint8, device="cuda")
    padded = buf[:, :16384].view_as(data).copy_(data)
    table = torch.arange(32, device="cuda", dtype=torch.int32)
    ids = torch.arange(511, device="cuda", dtype=torch.int32).repeat(rows, 1)
    pos = torch.full((rows,), 2047, device="cuda", dtype=torch.int32)
    op = MobaAttention(rows, "cuda", compact_pv=True)
    base = MobaAttention(rows, "cuda")
    for query, kv in ((narrow, data), (q, padded)):
        args = (query, kv, table, ids, pos)
        torch.testing.assert_close(op(*args), base(*args), atol=0, rtol=0)


def test_single_fp8_tail_and_replay():
    gen = torch.Generator().manual_seed(337)
    q = torch.randn(1, 32, 256, dtype=torch.bfloat16, generator=gen).cuda()
    data = torch.randn(32, 64, 256, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
    buf = torch.empty((32, 16400), dtype=torch.uint8, device="cuda")
    kv = buf[:, :16384].view_as(data).copy_(data)
    pages = torch.randperm(32, dtype=torch.int32, generator=gen).cuda()
    ids = torch.arange(511, device="cuda", dtype=torch.int32)[None]
    pos = torch.full((1,), 2047, dtype=torch.int32, device="cuda")
    op = MobaAttention(1, "cuda")
    scratch = op.partial.new_full((op.partial.numel() + 4,), float("nan"))
    op.partial = scratch[2:-2].view_as(op.partial)
    assert op.partial.data_ptr() % 16 == 8
    logical = data[pages.cpu().long()].reshape(-1, 256)
    args = (q, kv, pages, ids, pos)
    op(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(*args)
    for p in (2047, 0, 1, 63, 64, 127, 128, 2044):
        pos.fill_(p)
        ids.copy_(torch.arange(511, device="cuda", dtype=torch.int32)[None])
        ids.masked_fill_(ids >= p // 4, -1)
        op.partial.fill_(float("nan"))
        out.fill_(float("nan"))
        graph.replay()
        ref = _fp8_raw_reference(q[0].cpu(), logical, p, ids[0, :p // 4].cpu(), 0.0625, 1.0, 1)
        _check_rounded_output(out[0], ref, 1, 0, p)
        assert scratch[:2].isnan().all() and scratch[-2:].isnan().all()


def test_fp8_scattered_batch_replay():
    # Alias logical pages onto a small pool to exercise both sides of
    # the dispatch boundary without a multi-gigabyte allocation.
    gen = torch.Generator().manual_seed(227)
    rows = 256
    q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, generator=gen).cuda()
    data = torch.randn(33, 64, 256, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
    buf = torch.empty((33, 18944), dtype=torch.uint8, device="cuda")
    kv = buf[:, :16384].view_as(data).copy_(data)
    op = MobaAttention(rows, "cuda")
    ref = MobaAttention(rows, "cuda")
    for queries in (1, 4):
        batch = rows // queries
        span = (1 << 19) // batch
        table = torch.randint(33, (batch, span), dtype=torch.int32, generator=gen).cuda()
        cases = [0, 1, 63, 64, 127, 128, 129, 2043, 2044, 2047, 2048, span * 64 - 1]
        pos = torch.tensor(cases, dtype=torch.int32, device="cuda").repeat(rows // len(cases) + 1)[:rows]
        ids = torch.arange(511, device="cuda", dtype=torch.int32).repeat(rows, 1)
        ids.masked_fill_(ids >= pos[:, None] // 4, -1)
        args = (q, kv, table, ids, pos)
        op(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = op(*args)
        for _ in range(2):
            out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(out, ref(*args, group_pages=128), atol=0, rtol=0)
            table.copy_(table.flip(0))
        pos.clamp_max_((span - 1) * 64 - 1)
        args = (q, kv, table[:, :-1].contiguous(), ids, pos)
        torch.testing.assert_close(op(*args), ref(*args, group_pages=128), atol=0, rtol=0)


def test_interleaved_batch_replay():
    # Nonuniform tails, including single-tile queries followed by long
    # queries on the same CTA. Remap physical pages between replays.
    gen = torch.Generator().manual_seed(713)
    rows = 316
    q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, generator=gen).cuda()
    narrow = q.new_empty(q.numel() + 2)[2:].view_as(q).copy_(q)
    data = torch.randn(33, 64, 256, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
    buf = torch.empty((33, 18944), dtype=torch.uint8, device="cuda")
    kv = buf[:, :16384].view_as(data).copy_(data)
    # One late maximum in each of two different tiles forces multiple
    # repairs while the other heads still have to preserve their mass.
    q[:, 31].zero_()
    q[:, 31, 0].fill_(128)
    narrow.copy_(q)
    kv[:, :, 0].zero_()
    kv[3, 58, 0] = 120  # E4M3 256
    kv[6, 0, 0] = 126   # E4M3 448
    op, ref = MobaAttention(rows, "cuda"), MobaAttention(rows, "cuda")
    order = torch.arange(511, device="cuda", dtype=torch.int32).repeat(rows, 1)
    layouts = (
        (1, 128, 1), (1, 129, 1), (4, 256, 1), (4, 257, 1), (4, 512, 128),
        (4, 513, 128), (1, 2048, 512), (1, 2049, 512), (1, 2048, 1), (4, 8192, 1),
    )
    for queries, width, group in layouts:
        table = torch.randint(33, (rows // queries, width), dtype=torch.int32, generator=gen).cuda()
        table[:, :7] = torch.arange(7, device="cuda", dtype=torch.int32)
        cases = [0, 1, 63, 127, 128, 129, 255, 256, 1023, 2047, width * 64 - 1]
        pos = torch.tensor(cases, dtype=torch.int32, device="cuda").repeat(rows // len(cases) + 1)[:rows]
        ids = order.masked_fill(order >= pos[:, None] // 4, -1)
        args = (kv, table, ids, pos)
        op(q, *args, group_pages=group)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = op(q, *args, group_pages=group)
        for _ in range(2):
            out.fill_(float("nan"))
            graph.replay()
            # The 4-byte-aligned Q selects the generic page walk.
            torch.testing.assert_close(out, ref(narrow, *args), rtol=0, atol=0)
            table.copy_(table.flip(0))
            pos.copy_(pos.roll(3))
            ids.copy_(order).masked_fill_(order >= pos[:, None] // 4, -1)


def test_register_pipeline_replay():
    # A request can end before the producer has published the next
    # block map. Exercise both widths, odd CTA tails and both handoffs.
    gen = torch.Generator().manual_seed(398)
    payload = torch.randn(67, 64, 256, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
    buf = torch.empty(67, 18944, dtype=torch.uint8, device="cuda")
    kv = buf[:, :16384].view_as(payload).copy_(payload)
    for rows, queries, width, group in ((321, 1, 64, 1), (324, 3, 1024, 512), (628, 4, 8192, 512)):
        q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, generator=gen).cuda()
        narrow = q.new_empty(q.numel() + 2)[2:].view_as(q).copy_(q)
        pages = torch.randint(67, (rows // queries, width), dtype=torch.int32, generator=gen).cuda()
        cases = [0, 127, 128, 129, 255, 256, 257, 383, 384, 511, 2043, 2044, 2045, width * 64 - 1]
        pos = torch.tensor(cases, dtype=torch.int32, device="cuda").repeat(rows // len(cases) + 1)[:rows]
        order = torch.arange(511, dtype=torch.int32, device="cuda").repeat(rows, 1)
        ids = order.masked_fill(order >= pos[:, None] // 4, -1)
        run, ref = MobaAttention(rows, "cuda"), MobaAttention(rows, "cuda")
        run(q, kv, pages, ids, pos, group_pages=group)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run(q, kv, pages, ids, pos, group_pages=group)
        for step in (1, 4, 7, 78):
            pos.copy_(pos.roll(step))
            pages.copy_(pages.roll(step, 0))
            ids.copy_(order).masked_fill_(order >= pos[:, None] // 4, -1)
            out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(out, ref(narrow, kv, pages, ids, pos), atol=0, rtol=0)


def test_physical_order_replay():
    # Independent stable sort, including a single bucket with 479
    # entries and aliases in a non-power-of-two physical pool.
    gen = torch.Generator().manual_seed(7337)
    size = 259
    kv = torch.randn(size, 64, 256, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8).cuda()
    for rows, queries, width in ((256, 1, 2048), (520, 4, 8192)):
        q = torch.randn(rows, 32, 256, dtype=torch.bfloat16, generator=gen).cuda()
        pages = torch.randint(size, (rows // queries, width), dtype=torch.int32, generator=gen).cuda()
        cases = [0, 63, 127, 128, 131, 132, 255, 1022, 2043, 2044, 2045, 2047, width * 64 - 1]
        pos = torch.tensor(cases, dtype=torch.int32, device="cuda").repeat(rows // len(cases) + 1)[:rows]
        order = torch.arange(511, dtype=torch.int32, device="cuda").repeat(rows, 1)
        ids = order.masked_fill(order >= pos[:, None] // 4, -1)
        run = MobaAttention(rows, "cuda", physical_order=True)
        ref = MobaAttention(rows, "cuda")
        run(q, kv, pages, ids, pos)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run(q, kv, pages, ids, pos)
        for step in (3, 78, 0):
            if step:
                pages.copy_(pages.roll(step, 0))
            else:
                pages[:, :32] = torch.arange(32, device="cuda", dtype=torch.int32) % 16
            pos.copy_(pos.roll(step))
            ids.copy_(order).masked_fill_(order >= pos[:, None] // 4, -1)
            row = torch.arange(rows, device="cuda")[:, None]
            page = pages[row // queries, order.long() // 16]
            phase = 2 * (row // 4) if rows >= 512 else 0
            key = ((page >> ((size - 1).bit_length() - 5)) - phase) & 31
            key = key.masked_fill(ids < 0, 32)
            perm = torch.argsort(key[:, 32:], dim=1, stable=True)
            expected = ids.clone()
            expected[:, 32:] = ids[:, 32:].gather(1, perm)
            target = ref(q, kv, pages, expected, pos)
            for _ in range(2):
                out.fill_(float("nan"))
                graph.replay()
                torch.testing.assert_close(out, target, rtol=0, atol=0)


def test_scatter_pool_lifetime():
    from flash_mla.moba_native import ScatterPagePool

    ids = torch.tensor([9, 7, 0, 5, 10, 2, 12, 11, 4], dtype=torch.int32, device="cpu")
    pool = ScatterPagePool(13, ids, window_pages=4)
    ids.fill_(-1)
    pool.reserve("a", 1)
    pool.reserve("b", 64)
    first = pool.page_table(["a", "b"])
    assert first.tolist() == [[0], [7]]
    pool.reserve("a", 127)
    pool.reserve("b", 66)
    assert pool.page_table(["a", "b"]).tolist() == [[0, 2], [7, 5]]
    pool.reserve("a", 129)
    # The first window ran out. Do not allocate a full window for one page.
    out = torch.empty((2, 6), dtype=torch.int32, device="cpu")
    assert pool.page_table(["a", "b"], out=out) is out
    assert out.tolist() == [[0, 2, 9, -1, -1, -1], [7, 5, -1, -1, -1, -1]]
    assert pool.free_pages == 4
    try:
        pool.reserve("b", 448)
        raise AssertionError("overcommitted")
    except MemoryError:
        pass
    assert pool.free_pages == 4
    assert pool.page_table(["a", "b"]).tolist() == [[0, 2, 9], [7, 5, -1]]
    pool.release("a")
    pool.reserve("b", 9 * 64)
    assert sorted(pool.page_table(["b"])[0].tolist()) == [0, 2, 4, 5, 7, 9, 10, 11, 12]
    assert pool.free_pages == 0
    pool.release("b")
    assert pool.free_pages == 9
    assert first.tolist() == [[0], [7]]
    for values in ([1, 1], [-1], [13], [1.5], [[1, 2]]):
        try:
            ScatterPagePool(13, values)
            raise AssertionError("accepted invalid free IDs")
        except ValueError:
            pass
    assert ScatterPagePool(3, []).free_pages == 0


def test_scatter_pool_graph():
    from flash_mla.moba_native import ScatterPagePool

    gen = torch.Generator().manual_seed(372)
    batch, width = 128, 67
    size = 2 * batch * width + 1
    pool = ScatterPagePool(size, torch.randperm(size, generator=gen)[:batch * width], window_pages=256)
    for tokens in (1, 63, 64, 191, 1023, width * 64):
        for i in range(batch):
            pool.reserve(i, tokens)
    assert pool.free_pages == 0
    pages = pool.page_table(range(batch), device="cuda")
    buf = torch.empty((size, 18944), dtype=torch.uint8, device="cuda")
    kv = buf[:, :16384].view(size, 64, 256)
    payload = torch.randn((batch * width * 64, 256), dtype=torch.bfloat16, generator=gen).cuda()
    slots = torch.arange(width * 64, dtype=torch.int32, device="cuda").repeat(batch)
    for queries in (1, 2, 3, 4):
        n = batch * queries
        q = torch.randn((n, 32, 256), dtype=torch.bfloat16, generator=gen).cuda()
        pos = torch.arange(width * 64 - queries, width * 64, device="cuda", dtype=torch.int32).repeat(batch)
        ids = torch.arange(511, device="cuda", dtype=torch.int32).repeat(n, 1)
        op, ref = MobaAttention(n, "cuda"), MobaAttention(n, "cuda")
        write_fp8_kv_cache(payload, kv, slots, pages=pages)
        op(q, kv, pages, ids, pos, window_pages=pool.window_pages)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            write_fp8_kv_cache(payload, kv, slots, pages=pages)
            y = op(q, kv, pages, ids, pos, window_pages=pool.window_pages)
        for step in range(3):
            for i in range(step, batch, 3):
                pool.release(i)
            for i in reversed(range(step, batch, 3)):
                pool.reserve(i, width * 64)
            pool.page_table(range(batch), out=pages)
            payload.neg_()
            y.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(y, ref(q, kv, pages, ids, pos), rtol=0, atol=0)
            assert torch.equal(kv[pages[:, 0].long(), 0], payload[::width * 64].to(torch.float8_e4m3fn).view(torch.uint8))


def test_windowed_variable_tiles():
    # The persistent grid advances by 78 rows, so each CTA encounters
    # different handoff lengths in the same launch.
    gen = torch.Generator().manual_seed(443)
    batch = 257
    size = 3079
    cache = torch.randn((size, 64, 256), generator=gen).to(torch.float8_e4m3fn).view(torch.uint8).cuda()
    for width in (95, 2053):
        pages = torch.randint(size, (batch, width), generator=gen, dtype=torch.int32).cuda()
        for queries in (1, 2, 3, 4):
            n = batch * queries
            q = torch.randn((n, 32, 256), generator=gen, dtype=torch.bfloat16).cuda()
            p = torch.tensor([3, 127, 128, 255, 256, 2046, width * 64 - 1], dtype=torch.int32)
            pos = (p[torch.arange(batch) % len(p)][:, None] - torch.arange(queries, dtype=torch.int32).flip(0)).flatten().cuda()
            ids = torch.arange(511, device="cuda", dtype=torch.int32).repeat(n, 1)
            ids.masked_fill_(ids >= pos[:, None] // 4, -1)
            # Offset Q by two BF16 elements to exercise the generic path.
            ref_q = torch.empty(q.numel() + 2, dtype=q.dtype, device=q.device)[2:].view_as(q)
            ref_q.copy_(q)
            op = MobaAttention(n, "cuda", physical_order=True)
            ref = MobaAttention(n, "cuda")(ref_q, cache, pages, ids, pos)
            for _ in range(4):
                out = op(q, cache, pages, ids, pos, window_pages=1024)
                torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_windowed_half_tile_handoff():
    # One CTA handles rows 78 apart. Alternate one-tile rows with long
    # rows and end the grid in the middle of a wave. Use distinct block
    # tables so a stale offset cannot silently pick the same data.
    gen = torch.Generator().manual_seed(509)
    storage = torch.empty(521, 74, 256, dtype=torch.uint8, device="cuda")
    cache = storage[:, :64]
    kv = torch.randn(cache.shape, generator=gen)
    cache.copy_(kv.to(torch.float8_e4m3fn).view(torch.uint8))
    for width, queries in [(1025, 1), (8193, 4)]:
        batch = 313
        n = batch * queries
        pages = torch.randint(len(cache), (batch, width), dtype=torch.int32, generator=gen).cuda()
        q = torch.randn(n, 32, 256, dtype=torch.bfloat16, generator=gen).cuda()
        # Misaligned Q takes the generic implementation.
        ref_q = q.new_empty(q.numel() + 2)[2:].view_as(q).copy_(q)
        ends = torch.tensor(
            [4, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 257, 384, 2045, 2048, width * 64],
            dtype=torch.int32,
        )
        lengths = ends[torch.arange(batch) % len(ends)]
        offsets = torch.arange(queries, 0, -1, dtype=torch.int32)
        op = MobaAttention(n, "cuda")
        generic = MobaAttention(n, "cuda")
        blocks = torch.arange(511, device="cuda", dtype=torch.int32).expand(n, -1)
        for shift in (0, 1, 7):
            pos = (lengths.roll(shift)[:, None] - offsets).flatten().cuda()
            ids = blocks.masked_fill(blocks >= pos[:, None] // 4, -1)
            ref = generic(ref_q, cache, pages, ids, pos)
            out = op(q, cache, pages, ids, pos, window_pages=1024)
            assert out.isfinite().all()
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


def test_scattered_tile_handoff():
    # Large logical tables on a small shared pool. Vary the last valid
    # token across every tile boundary, including single-tile rows.
    gen = torch.Generator().manual_seed(843)
    # A single extra token of padding switches the largest tables
    # from a three-tile to a four-tile gather.
    for stride in (64, 65, 74):
        storage = torch.empty(521, stride, 256, dtype=torch.uint8, device="cuda")
        cache = storage[:, :64]
        cache.copy_(torch.randn(cache.shape, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8))
        for batch, queries, width in [
            (512, 1, 128),
            (129, 2, 256),
            (256, 1, 1024),
            (257, 1, 2048),
            (129, 2, 4096),
            (256, 1, 16384),
            (256, 4, 16384),
        ]:
            n = batch * queries
            pages = torch.randint(len(cache), (batch, width), dtype=torch.int32, generator=gen).cuda()
            q = torch.randn(n, 32, 256, dtype=torch.bfloat16, generator=gen).cuda()
            # Misalignment selects the generic implementation.
            ref_q = q.new_empty(q.numel() + 2)[2:].view_as(q).copy_(q)
            boundaries = [128 * i + j for i in range(1, 17) for j in (-1, 0, 1, 4)]
            ends = torch.tensor([4, 7, 64, *boundaries, width * 64], dtype=torch.int32)
            pos = ends[torch.arange(batch) % len(ends)][:, None] - torch.arange(queries, 0, -1, dtype=torch.int32)
            pos = pos.flatten().cuda()
            ids = torch.randperm(511, dtype=torch.int32, generator=gen).cuda().expand(n, -1)
            # Prefixes shorter than 511 blocks require exactly their own history.
            seq = torch.arange(511, dtype=torch.int32, device="cuda")
            history = pos[:, None] // 4
            ids = torch.where(history < 511, seq.masked_fill(seq >= history, -1), ids).contiguous()
            op = MobaAttention(n, "cuda")
            generic = MobaAttention(n, "cuda")
            for amplitude in (1, 8):
                q.mul_(amplitude)
                ref_q.copy_(q)
                ref = generic(ref_q, cache, pages, ids, pos)
                out = op(q, cache, pages, ids, pos)
                assert out.isfinite().all()
                assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


def test_persistent_tile_rebase():
    # Only one head sees the late maxima in some rows, all heads in
    # others. Alternate them with short rows on the same persistent CTA.
    gen = torch.Generator().manual_seed(809)
    data = torch.randn(2048, 256, generator=gen)
    data[:, 0] = 0
    for tile in range(1, 16, 2):
        data[tile * 128 + (tile * 29) % 128, 0] = 2 * (tile + 1)
    cache = data.to(torch.float8_e4m3fn).view(torch.uint8).view(32, 64, 256).cuda()
    for width, queries in [(64, 4), (256, 1), (256, 4), (2048, 1), (8192, 1)]:
        n = 316
        pages = (torch.arange(width, dtype=torch.int32) % 32).repeat(n // queries, 1).cuda()
        q = torch.zeros(n, 32, 256, dtype=torch.bfloat16)
        q[::2, 31, 0] = 16
        q[1::4, :, 0] = 16
        q[3::4, 0, 0] = 16
        q = q.cuda()
        ref_q = q.new_empty(q.numel() + 2)[2:].view_as(q).copy_(q)
        pos = torch.tensor([2047, 2044, 0, 129, 2046, 127, 384, 1919], dtype=torch.int32).repeat(40)[:n].cuda()
        ids = torch.arange(511, dtype=torch.int32, device="cuda").repeat(n, 1)
        op = MobaAttention(n, "cuda")
        plain = MobaAttention(n, "cuda")
        for _ in range(3):
            blocks = ids.masked_fill(ids >= pos[:, None] // 4, -1)
            ref = plain(ref_q, cache, pages, blocks, pos)
            out = op(q, cache, pages, blocks, pos, window_pages=min(width, 1024))
            assert out.isfinite().all() and torch.equal(out.view(torch.int16), ref.view(torch.int16))
            pos = pos.roll(1)


def test_scatter_pool_growth():
    from flash_mla.moba_native import ScatterPagePool

    gen = torch.Generator().manual_seed(714)
    ids = torch.randperm(80307, generator=gen)[:65536]
    pool = ScatterPagePool(80307, ids, window_pages=256, growth_pages=16384)
    keys = list(range(4))
    out = torch.full((4, 16384), -1, dtype=torch.int32, device="cuda")
    start = 0
    for size in (1, 14, 15, 16256, 16383, 16384):
        for i in keys:
            pool.reserve(i, size * 64)
        assert pool.page_table(keys, out=out, start=start) is out
        torch.testing.assert_close(out[:, :size].cpu(), pool.page_table(keys))
        assert pool.window_hint(keys) == 256
        start = size
    assert torch.equal(out.flatten().cpu().long().sort().values, ids.sort().values)
    for i in keys:
        pool.release(i)
    # Each request now needs a second region. Distant regions fall back.
    for i in keys:
        pool.reserve(i, 16384 * 64)
    pool.release(3)
    pool.reserve(0, 16385 * 64)
    assert pool.window_hint([0]) == 0
    assert pool.window_hint([1, 2]) == 256
    # A long reservation shared by much shorter concurrent requests.
    pool2 = ScatterPagePool(8192, torch.arange(8192), window_pages=1024, growth_pages=8192)
    for size in range(64, 1025, 64):
        for i in range(8):
            pool2.reserve(i, size * 64)
    assert pool2.window_hint(range(8)) == 0
    assert pool2.window_hint(range(8), queries=4) > 2048
    small = pool.page_table([0, 2])
    assert small[1, -1] == -1
    small[:, 16381:] = -99
    pool.page_table([0, 2], out=small, start=16381)
    torch.testing.assert_close(small, pool.page_table([0, 2]))


def test_scatter_pool_stripes():
    from flash_mla.moba_native import ScatterPagePool

    ids = torch.arange(39, device="cpu")
    pool = ScatterPagePool(39, ids, window_pages=4, growth_pages=12, stripes=3)
    for i in range(3):
        pool.reserve(i, 12 * 64)
    pool.reserve(3, 3 * 64)
    table = pool.page_table(range(4))
    assert table[0].tolist() == [0, 1, 2, 3, 12, 13, 14, 15, 24, 25, 26, 27]
    assert table[3, :3].tolist() == [36, 37, 38]
    assert sorted(table[table >= 0].tolist()) == ids.tolist()
    for i in range(4):
        pool.release(i)
    pool.reserve(4, 39 * 64)
    assert pool.page_table([4]).flatten().sort().values.tolist() == ids.tolist()
    assert pool.stripes == 3
    sparse = ScatterPagePool(53, ids, window_pages=4, growth_pages=12, stripes=3)
    assert sparse.stripes == 1
    sparse.reserve(1, 12 * 64)
    assert sparse.page_table([1]).tolist() == [list(range(12))]
    dense = ScatterPagePool(32768, torch.arange(32768), growth_pages=16384, stripes=4)
    for index in (0, 1):
        dense.reserve(index, 16384 * 64)
    assert dense.window_hint([0, 1]) == 1024
    dense.release(0)
    dense.reserve(2, 16384 * 64)
    assert dense.window_hint([1, 2]) == 0
    assert dense.window_hint([1, 2], queries=4) == 1024
    for holes, expected in [(False, 1024), (True, 0)]:
        ids = torch.arange(32768) * (2 if holes else 1)
        rotated = ScatterPagePool(65536, ids, growth_pages=16384)
        rotated.reserve("first", 16384 * 64)
        rotated.release("first")
        rotated.reserve("next", 16384 * 64)
        assert rotated.window_hint(["next"]) == expected
        assert rotated.window_hint(["next"], queries=4) == 1024
    for stripes in (0, -1, 5, 1.5):
        try:
            ScatterPagePool(39, ids, growth_pages=12, stripes=stripes)
            raise AssertionError("invalid stripe count")
        except ValueError:
            pass


def test_shared_prefix_wipc():
    # Unordered causal positions, all tails around the first tile and the
    # history limit, 16-byte padded pages and a non-unit FP8 cache scale.
    rows, length = 1024, 8192
    torch.manual_seed(217)
    maps = torch.randperm(length // 64, device="cuda", dtype=torch.int32)
    pos = torch.arange(rows, device="cuda", dtype=torch.int32) * 7 % length
    pos[:9] = torch.tensor([0, 126, 127, 128, 2043, 2044, 2047, 2048, length - 1], device="cuda")
    count = (pos // 4).clamp_max(511)
    ids = torch.arange(511, device="cuda", dtype=torch.int32)
    blocks = torch.where(ids < count[:, None], (pos // 4)[:, None] - 1 - ids, -1)
    q = torch.randn((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
    for raw in (True, False):
        n = 256 if raw else 144
        pool = torch.empty((len(maps), 64 * n + 16), device="cuda", dtype=torch.uint8)
        kv = pool[:, :64 * n].view(-1, 64, n)
        if raw:
            kv.copy_(torch.randn(kv.shape, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8))
        else:
            kv[..., :128].random_(0, 256)
            kv[..., 128:].random_(29, 36)
        kwargs = dict(fp8_qk=not raw, fp8_pv=not raw)
        direct = MobaAttention(rows, q.device, **kwargs)
        shared = MobaAttention(rows, q.device, prefill_tokens=length, **kwargs)
        assert shared.prefix is not None
        # Reuse the allocation after changing all the logical page addresses.
        for table in (maps, maps.flip(0)):
            args = q, kv, table, blocks, pos
            scale = 0.5 if raw else 1.0
            ref = direct(*args, kv_scale=scale).float()
            y = shared(*args, kv_scale=scale).float()
            assert torch.isfinite(y).all()
            assert torch.equal(y[0], ref[0])
            assert (y - ref).norm() / ref.norm() < 0.04
    assert MobaAttention(512, q.device, prefill_tokens=1048576).prefix is None


def test_incremental_prefix():
    for rows in (64, 80, 128, 156, 157, 256, 511):
        _check_incremental_prefix(rows)


def _check_incremental_prefix(rows):
    from flash_mla.moba_native import MobaPrefillCache

    torch.manual_seed(445)
    cap = 4096
    table = torch.randperm(cap // 64, device="cuda", dtype=torch.int32)
    for raw in (False, True):
        size = 256 if raw else 144
        pool = torch.empty((len(table), 64 * size + 16), device="cuda", dtype=torch.uint8)
        kv = pool[:, :64 * size].view(-1, 64, size)
        if raw:
            kv.copy_(torch.randn(kv.shape, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8))
        else:
            kv[..., :128].random_(0, 256)
            kv[..., 128:].random_(29, 36)
        state = MobaPrefillCache(kv, cap)
        scale = 0.5 if raw else 1.0
        opts = dict(fp8_qk=not raw, fp8_pv=not raw)
        for n in (1024, 1156, 1292, cap, 1036, cap):
            q = torch.randn((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
            pos = torch.arange(n - rows, n, device="cuda", dtype=torch.int32)
            col = torch.arange(511, device="cuda", dtype=torch.int32)
            ids = torch.where(col < pos[:, None] // 4, col, -1)
            plan = MobaAttention(rows, q.device, prefill_tokens=n, prefill_cache=state, **opts)
            assert plan.prefix.data_ptr() == state._packed.data_ptr()

            def run():
                return plan(q, kv, table, ids, pos, kv_scale=scale)

            def verify():
                expected = MobaAttention(rows, q.device, **opts)(q, kv, table, ids, pos, kv_scale=scale)
                if raw or rows < 80:
                    assert torch.equal(plan.out, expected)
                else:
                    # Force a complete transcode with the same WIPC math.
                    # The automatic one-shot plan skips packing small batches.
                    fresh = MobaAttention(rows, q.device, prefill_tokens=n, **opts)
                    fresh.prefix = torch.empty_like(plan.prefix)
                    ref = fresh(q, kv, table, ids, pos, kv_scale=scale)
                    assert torch.equal(plan.prefix, fresh.prefix)
                    assert torch.equal(plan.out, ref)
                    # Direct attention uses a different probability scale.
                    delta = (plan.out.float() - expected.float()).norm()
                    assert delta / expected.float().norm() < 0.04
                assert not plan.prefix[n:].any()

            run()
            verify()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            # Change live page addresses without touching the workspace.
            table[:2].copy_(table[:2].flip(0))
            graph.replay()
            verify()
            # Recycle a page in place and explicitly invalidate its range.
            kv[table[2].long(), :, :128].zero_()
            state.invalidate(128, 192)
            graph.replay()
            verify()
            # All prior IDs may be reused by a different request.
            state.invalidate()
            graph.replay()
            verify()
            try:
                plan(q, kv.clone(), table, ids, pos, kv_scale=scale)
            except ValueError:
                pass
            else:
                raise AssertionError("accepted a different source allocation")


def test_striped_nvfp4_append():
    from flash_mla.moba_native import MobaPrefillCache

    # Cover both 16-byte channel halves in every four-token group.
    # Identical visible histories must survive a change in gather order.
    torch.manual_seed(426)
    rows, boundary = 512, 98304
    pages = torch.randperm(boundary // 64, device="cuda", dtype=torch.int32)
    pool = torch.empty((len(pages), 11776), device="cuda", dtype=torch.uint8)
    kv = pool[:, :9216].view(-1, 64, 144)
    kv[..., :128].random_(0, 256)
    kv[..., 128:].random_(29, 36)
    q = torch.randn((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
    opts = dict(fp8_qk=True, fp8_pv=True)
    cache = MobaPrefillCache(kv, boundary)
    plan = MobaAttention(rows, q.device, prefill_tokens=boundary, prefill_cache=cache, **opts)
    prev = MobaAttention(rows, q.device, prefill_tokens=boundary - 4, **opts)
    assert prev.prefix is not None
    pos = torch.arange(boundary - rows, boundary, device="cuda", dtype=torch.int32)
    history = torch.arange(511, device="cuda", dtype=torch.int32)
    ids = (pos[:, None] // 4 - 1 - history * 43) % (pos[:, None] // 4)
    for table in (pages, pages.flip(0)):
        actual = plan(q, kv, table, ids, pos).clone()
        # Keep the last four reference rows inside the shorter prefix.
        ref_ids = ids.clone()
        ref_ids[-4:] = ids[-5]
        ref = prev(q, kv, table, ref_ids, pos.clamp_max(boundary - 5))
        assert torch.equal(actual[:-4], ref[:-4])
        assert torch.equal(plan(q, kv, table, ids, pos), actual)
        assert torch.isfinite(actual).all()


def test_nvfp4_history_tag_groups():
    from flash_mla.moba_native import MobaPrefillCache

    torch.manual_seed(429)
    rows = 1024
    limit = 2048 * 64 + rows + 4
    table = torch.randperm((limit + 63) // 64, device="cuda", dtype=torch.int32)
    kv = torch.empty((len(table), 64, 144), device="cuda", dtype=torch.uint8)
    kv[..., :128].random_(0, 256)
    kv[..., 128:].random_(29, 36)
    state = MobaPrefillCache(kv, limit)
    q = torch.randn((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(511, device="cuda", dtype=torch.int32).expand(rows, -1).contiguous()
    # Cross the history grouping boundary with a partial final page.
    for length in (limit - 64, limit, limit - 64):
        opts = dict(fp8_qk=True, fp8_pv=True, prefill_tokens=length)
        cached = MobaAttention(rows, q.device, prefill_cache=state, **opts)
        fresh = MobaAttention(rows, q.device, **opts)
        pos = torch.arange(length - rows, length, device="cuda", dtype=torch.int32)
        for pages in (table, table.flip(0)):
            state.invalidate(64, 128)
            kv[pages[1].long(), :, :128].random_(0, 256)
            ref = fresh(q, kv, pages, ids, pos)
            y = cached(q, kv, pages, ids, pos)
            assert torch.equal(cached.prefix, fresh.prefix)
            assert torch.equal(y, ref)
            assert torch.equal(cached(q, kv, pages, ids, pos), ref)


def test_incremental_wipc_crossing():
    from flash_mla.moba_native import MobaPrefillCache

    torch.manual_seed(501)
    length, rows = 331776, 1024
    table = torch.randperm(length // 64, device="cuda", dtype=torch.int32)
    kv = torch.empty((len(table), 64, 256), dtype=torch.uint8, device="cuda").random_(1, 63)
    cache = MobaPrefillCache(kv, length)
    for n in [4096, 6144, 327680, length]:
        q = torch.randn((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        pos = torch.arange(n - rows, n, device="cuda", dtype=torch.int32)
        col = torch.arange(511, device="cuda", dtype=torch.int32)
        ids = (pos[:, None] // 4 - 1 - col * 97) % (pos[:, None] // 4)
        plan = MobaAttention(rows, q.device, prefill_tokens=n, prefill_cache=cache)
        for _ in range(2):
            kv[table[(n - rows) // 64].long()].random_(1, 50)
            y = plan(q, kv, table, ids, pos)
            packed = cache._packed[:n].view(-1, 16, 4, 16).transpose(1, 2).reshape(-1, 64, 256)
            assert torch.equal(packed, kv.index_select(0, table[:n // 64].long()))
            assert torch.isfinite(y).all()
            if n == length:
                assert torch.equal(y, MobaAttention(rows, q.device)(q, kv, table, ids, pos))


def test_nvfp4_batch_pages():
    # Every physical page of a request has the same E2M1 magnitude but
    # request-specific E4M3 scales. Reversing just the map must move the
    # output to the new owner for split, single-CTA and persistent kernels.
    for batch, nq in [(2, 1), (2, 3), (4, 2), (3, 3), (4, 3), (3, 5), (8, 2), (4, 8), (32, 5)]:
        rows = batch * nq
        table = torch.randperm(batch * 33, dtype=torch.int32).view(batch, 33)
        backing = torch.full((batch * 33, 11776), 0x22, dtype=torch.uint8)
        kv = backing[:, :9216].view(-1, 64, 144)
        values = (torch.arange(batch) + 1).float().to(torch.float8_e4m3fn)
        kv[table.long(), :, 128:] = values.view(torch.uint8)[:, None, None, None]
        cache = backing.cuda()[:, :9216].view_as(kv)
        pos = torch.arange(rows, device="cuda", dtype=torch.int32) % nq + 2048
        ids = torch.arange(511, device="cuda", dtype=torch.int32).expand(rows, -1).contiguous()
        q = torch.zeros((rows, 32, 256), device="cuda", dtype=torch.bfloat16)
        pages = table.cuda()
        for qk, pv in [(False, False), (True, False), (True, True)]:
            op = MobaAttention(rows, "cuda", fp8_qk=qk, fp8_pv=pv)
            for page_map, expected in [(pages, values.float()), (pages.flip(0), values.float().flip(0))]:
                out = op(q, cache, page_map, ids, pos)
                gold = expected.repeat_interleave(nq).cuda()[:, None, None]
                torch.testing.assert_close(out.float(), gold.expand_as(out), rtol=0.012, atol=0.)
                # Older callers may omit workspace for batched NVFP4 above eight rows.
                if pv and 8 < rows <= 16:
                    empty = torch.empty(0, device="cuda")
                    op.op(q, cache, page_map, ids, pos, op.out, empty, empty, .0625, True, True)
                    torch.testing.assert_close(op.out.float(), gold.expand_as(out), rtol=0.012, atol=0.)


def test_batched_nvfp4_partition_boundaries():
    gen = torch.Generator().manual_seed(743)
    # Exercise distinct and shared page maps. Odd tiles, an empty second half,
    # signed scales and the last causal block exercise the on-chip merge.
    # With a shared map, use independent hardware QK to reproduce
    # midpoint rounding of probabilities. Softmax and PV remain on CPU.
    for batch, qlen in ((17, 1), (6, 4), (4, 8), (39, 1), (5, 8), (128, 1),
                        (1, 9), (1, 16), (1, 17), (1, 39), (1, 40), (1, 80), (1, 128)):
        rows = batch * qlen
        paired = batch > 1 and rows <= 39
        pages = torch.randperm(batch * 64, generator=gen, dtype=torch.int32).view(batch, 64)
        raw = torch.randint(256, (batch * 64, 64, 144), generator=gen, dtype=torch.uint8)
        raw[..., 128:] = (raw[..., 128:] & 143) + 34
        pos = torch.tensor([0, 1, 63, 127, 128, 255, 256, 384, 511, 639, 767, 1024,
                            1535, 1792, 2044, 2047, 4095], dtype=torch.int32)
        pos = pos.repeat((rows + len(pos) - 1) // len(pos))[:rows]
        ids = torch.full((rows, 511), -1, dtype=torch.int32)
        for j, end in enumerate(pos.tolist()):
            keep = torch.randperm(end // 4, generator=gen)[:511]
            ids[j, :len(keep)] = keep
            if qlen == 1:
                # Speculative reads in a partial block can encounter NaN scales.
                raw[pages[j, end // 64], end % 64 + 1:, 128:] = 127
        q = torch.randn(rows, 32, 256, generator=gen, dtype=torch.bfloat16)
        op = MobaAttention(rows, "cuda", fp8_qk=True, fp8_pv=True)
        if rows > 16:
            assert not op.partial.numel() and not op.stats.numel()
        args = (q.cuda(), raw.cuda(), pages.cuda(), ids.cuda(), pos.cuda())
        y = op(*args).clone()
        if rows >= 80:
            # A four-byte aligned Q selects the same 64-bit offset path
            # as a pool larger than 64 GiB, without a large allocation.
            storage = torch.empty(q.numel() + 2, device="cuda", dtype=q.dtype)
            unaligned = storage[2:].view_as(q).copy_(args[0])
            wide_result = op(unaligned, *args[1:])
            torch.testing.assert_close(y, wide_result, atol=0, rtol=0)
        if rows == 128:
            # Force cross-row prefetch without changing the selected pages.
            # The same inputs must also work when the CTA drains after one row.
            wide = torch.zeros((batch, 8192), device="cuda", dtype=torch.int32)
            wide[:, :pages.size(1)] = args[2]
            other = op(args[0], args[1], wide, args[3], args[4])
            torch.testing.assert_close(y, other, atol=0, rtol=0)
        for j, end in enumerate(pos.tolist()):
            data = raw[pages[j // qlen]].flatten(0, 1)
            ref = _dual_reference(q[j], data, ids[j, :min(511, end // 4)], end, 1 / 16, 128, False,
                                  paired=paired, device_qk=batch == 1)
            if paired:
                # Bound the deviation from the all-CPU oracle as well.
                err = (y[j].float().cpu() - ref).norm() / ref.norm()
                assert err < 0.013
                ref = _dual_reference(q[j], data, ids[j, :min(511, end // 4)], end, 1 / 16, 128,
                                      False, paired=True, device_qk=True)
            _check_rounded_output(y[j], ref, rows, j, end)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            z = op(*args)
        for _ in range(20):
            graph.replay()
        torch.testing.assert_close(y, z, atol=0, rtol=0)


def test_nvfp4_two_half_merge():
    rows = 24
    pages = torch.arange(32, dtype=torch.int32, device="cuda").repeat(6, 1)
    ids = torch.arange(511, dtype=torch.int32, device="cuda").repeat(rows, 1)
    pos = torch.full((rows,), 2047, dtype=torch.int32, device="cuda")
    cache = torch.full((32, 64, 144), 56, dtype=torch.uint8, device="cuda")
    # Unit scales and opposite halves. Equal logits cancel exactly.
    cache[:16, :, :128] = 0x22
    cache[16:, :, :128] = 0xaa
    op = MobaAttention(rows, "cuda", fp8_qk=True, fp8_pv=True)
    q = torch.zeros(rows, 32, 256, dtype=torch.bfloat16, device="cuda")
    for x in (0.0, 0.0625, -0.0625, 4.0, -4.0):
        q.fill_(x)
        y = op(q, cache, pages, ids, pos)
        # Each half has constant logits +/-16*x and exact FP8 numerators.
        expected = (q.float() * 16).tanh().to(q.dtype)
        torch.testing.assert_close(y, expected, atol=torch.finfo(torch.float32).eps, rtol=0)


if __name__ == "__main__":
    test_moba_d256()
    test_all_magnitudes_and_scales()
    test_nvfp4_range_and_mask()
    test_decode_scratch_reuse()
    test_pipeline_alignment_and_tail()
    test_head_and_column_mapping()
    test_decode_graph_replay()
    test_dual_fp8_signed_scales()
    test_dual_fp8_attention()
    test_dual_fp8_flags()
    test_write_fp8_cache()
    test_raw_fp8_attention()
    test_raw_fp8_contract()
    test_late_fp8_peak()
    test_raw_fp8_read_contract()
    test_raw_fp8_batch_pages()
    test_pv_chain_and_split_range()
    test_raw_fp8_batch_boundaries()
    test_fp8_persistent_layouts()
    test_large_fp8_page_dispatch()
    test_fp8_split_workspace_layout()
    test_fp8_grouped_large_pool()
    test_page_pool_growth_and_reuse()
    test_fp8_logical_slots()
    test_page_pool_graph_append()
    test_compact_pv_replay_and_tail()
    test_legacy_empty_scratch()
    test_compact_pv_fallbacks()
    test_single_fp8_tail_and_replay()
    test_fp8_scattered_batch_replay()
    test_interleaved_batch_replay()
    test_register_pipeline_replay()
    test_physical_order_replay()
    test_scatter_pool_lifetime()
    test_scatter_pool_graph()
    test_scatter_pool_growth()
    test_windowed_variable_tiles()
    test_windowed_half_tile_handoff()
    test_scattered_tile_handoff()
    test_persistent_tile_rebase()
    test_scatter_pool_stripes()
    test_shared_prefix_wipc()
    test_incremental_prefix()
    test_striped_nvfp4_append()
    test_nvfp4_history_tag_groups()
    test_incremental_wipc_crossing()
    test_nvfp4_batch_pages()
    test_batched_nvfp4_partition_boundaries()
    test_nvfp4_two_half_merge()
