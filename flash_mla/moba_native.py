"""Build the optional SAIL kernels once before graph capture. No Triton dependency."""

from collections import OrderedDict, deque
from functools import lru_cache
from pathlib import Path
import fcntl
import hashlib
import os
import subprocess
import tempfile

import torch


@lru_cache(None)
def load_native():
    root = Path(__file__).resolve().parent
    sdk = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    torch_dir = Path(torch.__file__).parent
    compiler = str(sdk / "bin/clang++")
    cxx = os.environ.get("CXX", "g++")
    cu = root / "moba_native.cu"
    cpp = root / "moba_binding.cpp"
    arch = "--offload-arch=ppu0015"
    build_id = hashlib.sha256(cu.read_bytes() + cpp.read_bytes() + Path(__file__).read_bytes())
    build_id.update((root / "moba_fp8.cuh").read_bytes())
    build_id.update((root / "moba_verify.cuh").read_bytes())
    wipc = root / "moba_wipc.cu"
    build_id.update(wipc.read_bytes())
    build_id.update((root / "moba_fp8_common.cuh").read_bytes())
    build_id.update((root / "moba_nvfp4.cuh").read_bytes())
    build_id.update(subprocess.check_output([compiler, "--version"]))
    build_id.update(
        str((torch.__version__, torch_dir, cuda, cxx, sdk, torch._C._GLIBCXX_USE_CXX11_ABI)).encode()
    )
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "moba_ppu"
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = cache / ("moba_fa_ppu_" + build_id.hexdigest() + ".so")
    with (cache / (target.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                obj, lib = Path(tmp) / "device.o", Path(tmp) / "binding.so"
                subprocess.run(
                    [compiler, "-x", "hggc", "-std=c++17", "-O3", "-fPIC", arch, "-c", str(cu), "-o", str(obj)],
                    check=True,
                )
                # Use WIPC scheduling for prefix and batched NVFP4 kernels.
                # Keep the split kernels and direct FP8 on their original flags.
                packed = Path(tmp) / "wipc.o"
                flags = (
                    "max-vreg-count=256", "sink-matrix-addr=true", "max-alloca-byte-size=320",
                    "sink-async-addr=true", "sink-load-addr=true", "sink-store-addr=true",
                    "alloca-half-ldst-simplify=true", "force-warpage=true", "force-vregrr=true",
                )
                backend = [arg for flag in flags for arg in ("-mllvm", "-ppu-" + flag)]
                subprocess.run(
                    [compiler, "-x", "hggc", "-std=c++17", "-O3", "-fPIC", arch, *backend,
                     "-c", str(wipc), "-o", str(packed)],
                    check=True,
                )
                subprocess.run(
                    [
                        cxx,
                        "-shared",
                        "-std=c++17",
                        "-O2",
                        "-fPIC",
                        "-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
                        "-I" + str(torch_dir / "include"),
                        "-I" + str(cuda / "include"),
                        str(cpp),
                        str(obj),
                        str(packed),
                        "-L" + str(torch_dir / "lib"),
                        "-L" + str(sdk / "lib"),
                        "-L" + str(cuda / "lib64"),
                        "-Wl,-rpath," + str(sdk / "lib"),
                        "-lc10",
                        "-lc10_cuda",
                        "-ltorch_cpu",
                        "-lcudart",
                        "-l:libhggcrt.13.0.so",
                        "-o",
                        str(lib),
                    ],
                    check=True,
                )
                os.replace(lib, target)
    torch.ops.load_library(str(target))
    return torch.ops.moba_fa_ppu.run


class MobaPagePool:
    """Reserve physical KV pages in contiguous groups before the first write.

    This is host-side metadata for one exclusive pool of num_pages pages.
    A page holds 64 tokens. Each group is owned by one request until release.
    The last group may have unused space, at most group_pages - 1 pages per
    request. Choose a smaller group for short requests. group_order can specify
    a permutation of physical groups, for example after restoring a free list.

    Call reserve, page_table and release from one scheduler, outside capture.
    Finish all readers and writers before releasing their groups. Share a table
    across layers using identical pool geometry. GPU page tables are snapshots,
    not views into this allocator. No live KV is moved.
    """

    def __init__(self, num_pages, group_pages=128, *, group_order=None):
        if type(num_pages) is not int or type(group_pages) is not int:
            raise TypeError("num_pages and group_pages must be integers")
        if not 0 < group_pages <= num_pages <= 2**31 - 1 or num_pages % group_pages:
            raise ValueError("expected a positive int32 page count divisible by group_pages")
        count = num_pages // group_pages
        if group_order is None:
            group_order = range(count)
        else:
            group_order = list(group_order)
            if (len(group_order) != count or any(type(i) is not int or not 0 <= i < count for i in group_order)
                    or len(set(group_order)) != count):
                raise ValueError("group_order must be a permutation of all group IDs")
        self.group_pages = group_pages
        self._free = deque(group_order)
        self._owners = {}

    @property
    def free_pages(self):
        return len(self._free) * self.group_pages

    def reserve(self, request, tokens):
        """Grow to fit at least tokens, preserving previous assignments on failure."""
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("tokens must be a positive integer")
        size = 64 * self.group_pages
        groups = self._owners.get(request, [])
        extra = (tokens + size - 1) // size - len(groups)
        if extra > len(self._free):
            raise MemoryError("insufficient free KV page groups")
        if extra > 0:
            groups.extend(self._free.popleft() for _ in range(extra))
            self._owners[request] = groups

    def release(self, request):
        """Return every group belonging to a completed request."""
        self._free.extend(self._owners.pop(request))

    def page_table(self, requests, *, device="cpu", out=None):
        """Materialize the ordinary int32 [requests, pages] map in request order.

        Includes all reserved pages. Absent groups in shorter rows use -1.
        Attention IDs and positions must address valid, initialized tokens.
        Pass a sufficiently wide contiguous out to update a fixed graph input.
        """
        groups = [self._owners[key] for key in requests]
        if not groups:
            raise ValueError("empty page table")
        width = max(map(len, groups))
        count = len(groups)
        n = self.group_pages
        if out is not None:
            if (out.dtype != torch.int32 or out.ndim != 2 or not out.is_contiguous()
                    or out.shape[0] != count or out.shape[1] < width * n):
                raise ValueError("invalid page table output")
        bases = torch.tensor([row + [-1] * (width - len(row)) for row in groups], dtype=torch.int32, device="cpu")
        pages = bases[:, :, None] * n + torch.arange(n, dtype=torch.int32, device="cpu")
        pages.clamp_min_(-1)
        table = pages.view(count, width * n)
        if out is None:
            return table.to(device)
        out[:, : width * n].copy_(table)
        out[:, width * n :].fill_(-1)
        return out


class ScatterPagePool:
    """Allocate individual free pages with a preference for nearby addresses.

    The supplied IDs must belong exclusively to this pool, in any order.
    Holes and a short final window are allowed. A window is an allocation
    preference, never a reservation or a promise of contiguous pages.
    Optional growth_pages is the expected number of pages per request.
    It groups the window-ordered free list into equal-capacity regions,
    even when unrelated allocations leave holes. Each region is shared
    and may be partially used. No page is pinned for future growth.
    For long, uniformly sized requests, stripes can spread each complete
    growth region across several bands of the pool. Skip striping if the
    initial free set has holes. No KV bytes are moved.
    Pass window_hint(requests, queries=...) to attention as window_pages.
    Reuse page_table snapshots across layers that have the same physical layout.

    Like MobaPagePool this is single-scheduler host metadata. Update the
    table outside capture and release pages only after their last user.
    """

    group_pages = 1

    def __init__(self, num_pages, free_page_ids, *, window_pages=1024, growth_pages=0, stripes=1):
        if type(num_pages) is not int or not 0 < num_pages <= 2**31 - 1:
            raise ValueError("invalid page count")
        if type(window_pages) is not int or not 0 < window_pages <= 2**31 - 1:
            raise ValueError("invalid window size")
        if isinstance(free_page_ids, torch.Tensor) and free_page_ids.device.type != "cpu":
            raise ValueError("free page IDs must reside on the host")
        ids = torch.as_tensor(free_page_ids, device="cpu")
        if ids.ndim != 1 or (ids.numel() and ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError("expected a one-dimensional integer free list")
        if type(growth_pages) is not int or not 0 <= growth_pages <= 2**31 - 1:
            raise ValueError("invalid growth size")
        if type(stripes) is not int or stripes < 1 or (stripes > 1 and (not growth_pages or growth_pages % stripes)):
            raise ValueError("stripes must divide a positive growth size")
        self.window_pages = window_pages
        self._free = ids.numel()
        self.stripes = stripes if self._free == num_pages and growth_pages and self._free >= 2 * growth_pages else 1
        self._recycled = False
        self._bins = OrderedDict()
        self._owners = {}
        if not self._free:
            return
        low, high = int(ids.min()), int(ids.max())
        if low < 0 or high >= num_pages or self._free > num_pages:
            raise ValueError("free pages must be distinct and in range")
        # Use the supplied address range, not the capacity of an otherwise
        # empty pool. Prefer the general page walk after churn below 75%
        # density. This is a scheduling heuristic, never an address check.
        self._sparse = 4 * self._free < 3 * (high - low + 1)
        if num_pages <= 2 * self._free:
            duplicates = torch.bincount(ids).max() > 1
        else:
            ordered = ids.sort().values
            duplicates = (ordered[1:] == ordered[:-1]).any()
        if duplicates:
            raise ValueError("free pages must be distinct and in range")
        # Keep the free-list order inside a window. A compact int32 backing
        # store lets the scheduler grow and release requests by slicing.
        ids = ids.to(torch.int32)
        windows = ids // window_pages
        order = windows.argsort(stable=True)
        self._pages = ids[order]
        if growth_pages:
            regions = self._free // growth_pages
            if self.stripes > 1:
                # Stripe only whole regions. Keep the remainder available
                # for partial growth. Only the CPU free-list order changes.
                full = regions * growth_pages
                bands = self._pages[:full].view(stripes, regions, growth_pages // stripes)
                self._pages[:full].copy_(bands.transpose(0, 1).contiguous().view(-1))
            for start in range(0, self._free, growth_pages):
                self._bins[start] = [(start, min(self._free, start + growth_pages))]
            return
        keys, counts = torch.unique_consecutive(windows[order], return_counts=True)
        offset = 0
        for key, count in zip(keys.tolist(), counts.tolist()):
            self._bins[key] = [(offset, offset + count)]
            offset += count

    @property
    def free_pages(self):
        return self._free

    def reserve(self, request, tokens):
        """Grow by the exact number of pages needed, preserving existing slots."""
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("expected a positive token count")
        need = (tokens + 63) // 64
        used, chunks = self._owners.get(request, (0, []))
        extra = need - used
        if extra <= 0:
            return
        if extra > self._free:
            raise MemoryError("insufficient free KV pages")
        self._free -= extra
        while extra:
            key = chunks[-1][0] if chunks else None
            if key not in self._bins:
                key = next(iter(self._bins))
                # Rotate on first use so concurrently growing requests
                # can keep their own window while other windows are free.
                self._bins.move_to_end(key)
            stack = self._bins[key]
            start, end = stack.pop()
            take = min(extra, end - start)
            stop = start + take
            if stop < end:
                stack.append((stop, end))
            if not stack:
                del self._bins[key]
            # Coalesce token-by-token growth within the same free span.
            if chunks and chunks[-1][0] == key and chunks[-1][2] == start:
                start = chunks.pop()[1]
            chunks.append((key, start, stop))
            extra -= take
        self._owners[request] = (need, chunks)

    def release(self, request):
        size, chunks = self._owners.pop(request)
        self._recycled = True
        for key, start, end in reversed(chunks):
            stack = self._bins.setdefault(key, [])
            if stack and stack[-1][0] == end:
                end = stack.pop()[1]
            stack.append((start, end))
        self._free += size

    def window_hint(self, requests, *, queries=1):
        """Choose a gather hint outside capture when the page table changes.

        A long, scattered walk can exhaust the benefit of the narrow loads.
        A few adjacent queries can still share the wider gather. Measure the
        span in the allocation order so unrelated holes and planned stripes
        do not count.
        A zero hint delegates the choice to the general paged dispatcher.
        """
        hint = self.window_pages
        for key in requests:
            size, chunks = self._owners[key]
            # When ownership changes, neighboring requests may walk
            # unrelated bands even if each still fits its own region.
            if self._recycled and (self.stripes > 1 or self._sparse) and size > 8192 and queries == 1:
                return 0
            if size < 1024 or len(chunks) == 1:
                continue
            lo = min(a for _, a, _ in chunks)
            hi = max(b for _, _, b in chunks)
            if hi - lo > 2 * size:
                if queries == 1 or size > 8192:
                    return 0
                hint = max(hint, hi - lo)
        return hint

    def page_table(self, requests, *, device="cpu", out=None, start=0):
        """Materialize an int32 map, with -1 for unassigned pages.

        For append-only growth, pass a previous table in out and the
        number of unchanged columns in start. Only the suffix is copied.
        Keep request order and ownership unchanged for the reused prefix.
        """
        records = [self._owners[k] for k in requests]
        if not records:
            raise ValueError("empty page table")
        width = max(n for n, _ in records)
        if type(start) is not int or start < 0 or start >= width or (start and out is None):
            raise ValueError("invalid page table start")
        if out is not None:
            if (out.dtype != torch.int32 or out.ndim != 2 or not out.is_contiguous()
                    or out.size(0) != len(records) or out.size(1) < width):
                raise ValueError("invalid page table output")
            if not start:
                width = out.size(1)
        if start + 1 == width and all(n == width for n, _ in records):
            # Synchronized page boundary. Gather all final IDs in one op.
            last = torch.tensor([chunks[-1][2] - 1 for _, chunks in records], dtype=torch.long, device="cpu")
            table = self._pages.index_select(0, last).view(-1, 1)
        else:
            table = torch.full((len(records), width - start), -1, dtype=torch.int32, device="cpu")
            for row, (n, chunks) in enumerate(records):
                if n <= start:
                    continue
                if len(chunks) == 1:
                    a = chunks[0][1]
                    table[row, :n - start].copy_(self._pages[a + start:a + n])
                else:
                    offset = n
                    for _, a, b in reversed(chunks):
                        prev = offset - (b - a)
                        lo = max(prev, start)
                        table[row, lo - start:offset - start].copy_(self._pages[a + lo - prev:b])
                        if prev <= start:
                            break
                        offset = prev
        if out is None:
            return table.to(device)
        out[:, start:width].copy_(table.to(out.device))
        return out


def write_fp8_kv_cache(key, kv, slots, *, kv_scale=1.0, pages=None):
    """Write BF16 [tokens,256] or [tokens,1,256] into a paged E4M3FN cache.

    kv is [pages,64,256], float8_e4m3fn or uint8 with 16-byte aligned pages.
    By default slots contains physical token slots (int32/int64). With an
    int32 page table, slots are request-relative token positions. Use a 1D
    table for one request or [batch, pages] and equal numbers of input rows
    per request in request-major order. Translation and conversion share a
    kernel. Each valid destination must be unique. Negative or out-of-range
    slots and unavailable pages are skipped. Values are scaled by 1/kv_scale
    and saturated to finite E4M3FN. Use the same positive scalar for all
    writes and reads of this cache. Initialize load_native before capture.
    """
    load_native()
    torch.ops.moba_fa_ppu.write_fp8(key, kv, slots, kv_scale, pages)


class MobaPrefillCache:
    """Request-local E4M3 workspace for append-only H32 D256 prefill.

    Bind one fixed KV tensor and one layer. Share across successive attention
    objects on an ordered stream. Each invocation refreshes its final rows and
    validates earlier physical page IDs on the device, also during graph replay.
    Call invalidate() before reusing a request slot or after rewriting history
    in place. For a partial rewrite, invalidate(start, end) uses token offsets.
    Invalidate any changed history skipped by a bypassed attention call.
    Do not resize or rebind the underlying KV storage.
    """

    def __init__(self, kv, capacity):
        if type(capacity) is not int or not 0 < capacity <= 1048576 or capacity % 4:
            raise ValueError("capacity must be a positive multiple of four up to 1048576")
        if not kv.is_cuda or kv.ndim != 3 or kv.size(1) != 64 or kv.size(2) not in (144, 256):
            raise ValueError("expected paged NVFP4 or E4M3 KV")
        self.kv = kv
        self.capacity = capacity
        self._storage = (kv.data_ptr(), kv.shape, kv.stride())
        self._packed = torch.empty((capacity + 4, 256), dtype=torch.uint8, device=kv.device)
        # Word zero is the contiguous frontier. Remaining entries tag 64-token pages.
        self._tags = torch.full((1 + (capacity + 63) // 64,), -1, dtype=torch.int32, device=kv.device)

    def invalidate(self, start=0, end=None):
        """Invalidate [start, end) on the current stream, rounded out to pages."""
        end = self.capacity if end is None else end
        if type(start) is not int or type(end) is not int or not 0 <= start <= end <= self.capacity:
            raise ValueError("invalid prefill cache range")
        if start != end:
            self._tags[1 + start // 64:1 + (end + 63) // 64].fill_(-1)

    def _check(self, kv):
        if kv is not self.kv or (kv.data_ptr(), kv.shape, kv.stride()) != self._storage:
            raise ValueError("prefill cache is bound to a different KV tensor or layout")



class MobaAttention:
    """D256 attention with a paged, tied K/V cache. Reuse on the allocating stream.

    The caller supplies valid zero-based positions, a logical page map and
    [rows,511] history IDs with min(position//4,511) distinct valid blocks
    first. Current-block inclusion is handled by the kernel. KV page pitch
    may exceed the packed page size. The default output is reused by subsequent calls.

    For a [pages,64,256] E4M3FN or uint8 cache, both QK and PV always
    use native FP8. The cache holds K=V divided by kv_scale (default 1).
    For rows <= 16, each split scales probabilities by 448. Longer
    queries start at 28 and recenter before E4M3 saturation. The output
    is BF16. Q uses saturating E4M3 conversion without a query scale.
    A 1D page map describes one request. Both formats also accept a
    contiguous [batch, pages_per_request] int32 page table. The flattened
    rows are request-major, with rows // batch queries per request.
    Positions and history IDs are always relative to the request.
    Both cache types allow 16-byte aligned padding at the end of each page.

    The fp8_qk and fp8_pv flags apply to [pages,64,144] NVFP4 bytes only. The NVFP4 default
    preserves BF16 QK and PV. Experimental fp8_qk=True uses
    E4M3FN Q and K/8 for QK and BF16 V for PV. Q outside [-448,448] is
    clipped. Tiny values may underflow. With both fp8_qk and fp8_pv set,
    the native PPU kernel uses E4M3FN for both matrix multiplies. K and V
    share a rounded E4M3FN tile, with a fixed 1/8 factor. The same probability
    scaling as for direct FP8 applies to the dual FP8 mode.

    Both FP8 modes use FP32 statistics and accumulators by default.
    Up to eight rows (sixteen for direct FP8 or batched NVFP4) use scaled FP16 split
    partials with an FP32 merge. For batched dual-FP8 NVFP4, 17 to 39
    rows can use two partitions in one CTA and merge in shared memory.
    compact_pv=True allows an FP16 PV
    numerator for direct FP8 with at least 512 query rows. The GPU
    recomputes flagged rows with FP32 tile accumulators. Results may
    differ from the default. Compact PV requires 16-byte aligned Q,
    a 256-byte multiple for page pitch and at most 64 GiB of cache.
    Other shapes use the regular path. For grouped pools pass
    group_pages=pool.group_pages to the call. The default assumes
    scattered pages. Batch scheduling uses the page table width as
    an estimate of request length. All paths translate every block.
    physical_order=True allows stable page bucketing within long batched
    E4M3FN rows. The first tile and the causal tail stay in place. Because
    the remaining reduction order depends on the page map, equivalent
    physical remappings may produce slightly different floating-point
    results. Leave it off to preserve the supplied history order.
    Pass window_pages=pool.window_hint(requests, queries=...) for ScatterPagePool. A positive
    hint selects a gather policy, without assuming contiguity or changing
    any page address. Pass zero for a fully shuffled page map.

    Set prefill_tokens to the length of a fully initialized, finite
    single-request prefix, including this call's KV. It must be divisible
    by four and cover all positions. Supply valid compact block IDs, a
    shared page table and 16-byte aligned Q and output. Use direct FP8 or
    enable both FP8 flags for NVFP4. This mode is separate from compact_pv.
    With sufficient reuse, a 512-thread pipeline reads an E4M3 view built
    once per call by default, using 256 * (prefill_tokens + 4) extra bytes. Its online
    softmax leaves two bits of headroom for E4M3 probabilities. Rounding can
    therefore differ from direct attention. Zero keeps the original policy.
    Passing prefill_cache=MobaPrefillCache(kv, capacity) opts into reuse.
    It requires the last rows to be the appended tokens. Cached NVFP4
    appends use the pipelined consumer from 80 rows. Shorter appends and
    long raw E4M3 prefixes use a persistent consumer for the same view.
    For direct E4M3, skipping this optional cache is often faster at long
    lengths. Validate the approximation and scale on representative activations.
    """

    def __init__(self, rows, device, *, fp8_qk=False, fp8_pv=False, compact_pv=False, physical_order=False,
                 prefill_tokens=0, prefill_cache=None):
        if not 1 <= rows <= 1 << 20:
            raise ValueError("invalid query length")
        if fp8_pv and not fp8_qk:
            raise ValueError("fp8_pv requires fp8_qk=True")
        # An opt-in, shared-page prefill. The caller guarantees that all
        # tokens in this prefix are initialized, including the current KV.
        if prefill_tokens and (not 17 <= rows <= prefill_tokens <= 1048576 or prefill_tokens % 4 or compact_pv):
            raise ValueError("expected a dense prefix of 17..1048576 tokens, aligned to four, without compact_pv")
        # Repacking the prefix is worthwhile only when enough queries
        # reuse it. NVFP4 saves repeated unpacking as well as page lookups.
        limit = min(524288, 256 * rows) if fp8_pv else min(131072, 32 * rows)
        use_prefix = prefill_tokens and rows >= 512 and prefill_tokens <= limit
        self.prefix = (torch.empty((prefill_tokens + 4, 256), dtype=torch.uint8, device=device)
                       if use_prefix and prefill_cache is None else None)
        self.prefill_cache = prefill_cache
        if prefill_cache is not None:
            if not isinstance(prefill_cache, MobaPrefillCache) or not 0 < prefill_tokens <= prefill_cache.capacity:
                raise ValueError("expected a prefill cache covering prefill_tokens")
            if prefill_cache.kv.size(2) == 144 and not fp8_pv:
                raise ValueError("NVFP4 prefill cache requires dual FP8")
            self.prefix = prefill_cache._packed[:prefill_tokens + 4]
        self.physical_order = physical_order
        self.fp8_pv = fp8_pv
        self.fp8_qk = fp8_qk
        self.op = load_native()
        self.out = torch.empty((rows, 32, 256), dtype=torch.bfloat16, device=device)
        # 9..16 rows use 8 slices of 4096 FP16 pairs each on raw FP8 or batched NVFP4.
        # Keep the original larger workspace for the other split paths.
        parts = 32 if rows <= 8 else 8 if rows <= 16 else 0
        width = 256 if rows <= 8 else 128
        self.partial = torch.empty((rows * parts, 32, width), dtype=torch.float32, device=device)
        self.stats = torch.empty((rows * parts, 32, 2), dtype=torch.float32, device=device)
        self.retry = torch.empty((rows, 8), dtype=torch.uint8, device=device) if compact_pv and rows >= 512 else None

    def __call__(self, q, kv, pages, blocks, positions, *, out=None, scale=0.0625, kv_scale=1.0, group_pages=1, window_pages=0):
        y = self.out if out is None else out
        prefix = self.prefix
        tags = None
        if self.prefill_cache is not None:
            self.prefill_cache._check(kv)
            tags = self.prefill_cache._tags
        elif prefix is not None and kv.size(-1) == 256 and prefix.size(0) - 4 > min(131072, 32 * q.size(0)):
            prefix = None
        self.op(
            q, kv, pages, blocks, positions, y, self.partial, self.stats, scale, self.fp8_qk, self.fp8_pv,
            kv_scale, self.retry, group_pages >= 128, int(group_pages), self.physical_order, int(window_pages), prefix, tags,
        )
        return y
