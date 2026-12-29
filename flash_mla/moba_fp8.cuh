#pragma once

// Included inside moba_fa, after the common load, block-map and split helpers.
// Native E4M3 QK and PV for the H32/D256 MoBA cache. The producer/consumer
// schedule follows FlashMLA-for-sail 18165597, adapted to four-token block
// IDs, causal tails, and tied K/V. Each row stores
// either 144 bytes of NVFP4 or 256 bytes of raw E4M3FN.
namespace dual {

// Shared by the persistent and split kernels. One stage supplies both the
// row-major QK operand and the transposed PV operand without a second gather.
namespace verify {

extern "C" __device__ U4 __ppu_ldmatrix_swizzle_bulk_tensor_m8n8_x4(const int *, int, int, int);
extern "C" __device__ U4 __ppu_ldmatrix_swizzle_bulk_tensor_m8n8_x4_trans_b16(const int *, int, int, int);

DEVICE int base16(const void *ptr) {
    return __builtin_ppu_to_uniform_b32(int(uintptr_t(ptr) >> 4));
}
template <int L, int S> DEVICE U4 mat(int addr) {
    return __ppu_ldmatrix_swizzle_bulk_tensor_m8n8_x4(reinterpret_cast<const int *>(uintptr_t(addr)), L, S, 0);
}
DEVICE U4 trans(int addr) {
    return __ppu_ldmatrix_swizzle_bulk_tensor_m8n8_x4_trans_b16(reinterpret_cast<const int *>(uintptr_t(addr)), 128, 64,
                                                                0);
}

// Two 128-byte planes, with eight different 16-byte XOR rotations.
// On ppu0015 the swizzled matrix-load address is uniform and in 16B units.
template <int Rows> struct Matrix {
    alignas(1024) unsigned words[Rows * 64];

    template <typename Index> DEVICE unsigned *ptr(Index row, Index col) {
        return words + (col / 32) * Rows * 32 + row * 32 + ((col % 32) ^ ((row % 8) * 4));
    }
    DEVICE int panel(int row, int k) const { return base16(words) + (k / 4) * Rows * 8 + row * 8 + (k % 4) * 2; }
    DEVICE U4 read_v(int k, int w, int j) const { return read_v(k, w + 8 * j); }
    DEVICE U4 read_v(int k, int col) const { return trans(base16(words) + (col / 8) * Rows * 8 + k * 256 + col % 8); }
};

DEVICE U4 permute(U4 x) {
    // P and V use [2t,2t+1,2t+8,2t+9] within each group of sixteen.
    return U4{__byte_perm(x[0], x[1], 0x6420), __byte_perm(x[2], x[3], 0x6420), __byte_perm(x[0], x[1], 0x7531),
              __byte_perm(x[2], x[3], 0x7531)};
}

} // namespace verify

template <> struct KV<N, true, true> : verify::Matrix<N> {};

// G lanes cooperate on each 256-byte token. In the four-lane
// persistent CTA each warp issues four passes of 64 bytes per token.
// This limits the penalty when page starts have only 16-byte alignment.
template <int T, int Warps, bool Batch = false, bool Split = false, int Width = 0, int Policy = 1,
          bool Bulk, typename Map>
DEVICE void stage_raw(KV<T, true, Bulk>& tile, Map addr, int start, int length, int lane) {
    constexpr int G = Width ? Width : (Split ? T != N : Batch) ? 8 : 4;
    static_assert(G == 4 || G == 8 || G == 16);
    constexpr int Rows = Warps * 32 / G;
    static_assert(Rows <= T && T % Rows == 0);
#pragma unroll
    for (int j = 0; j < T / Rows; j++) {
        // Batched variants assign private ranges to warps.
        int token;
        if constexpr (Split || !Batch)
            token = lane / G + j * Rows;
        else
            token = (lane / 32) * (T / Warps) + j * (32 / G) + lane % 32 / G;
        auto src = addr(start + token);
        bool valid = start + token < length;
#pragma unroll
        for (int i = 0; i < 16 / G; i++) {
            int chunk = i * G + lane % G;
            __ppu_pipeline_memcpy_async_zfill(tile.ptr(token, chunk * 4), src + chunk * 16, 16, valid ? 0 : 16, Policy);
        }
    }
    __pipeline_commit();
}

template <bool Raw, bool Batch, bool Bulk, int Width, int Policy> struct Pending {
    Packed<N, PVWarps> packed;
    template <typename Map> DEVICE void issue(KV<N, Raw, Bulk>& dst, Map addr, int start, int length, int lane) {
        if constexpr (Raw)
            stage_raw<N, PVWarps, Batch, false, Width, Policy>(dst, addr, start, length, lane);
        else
            packed.fetch(addr, start, lane);
    }
    DEVICE void finish(KV<N, Raw, Bulk>& dst, int start, int length, int lane, const uint2* table) {
        if constexpr (Raw)
            __pipeline_wait_prior(0);
        else
            packed.publish(dst, start, length, lane, table);
    }
};

// Convert each BF16 query only once per CTA. Four QK panels consume
// the same 8 KiB via ldmatrix, with the same layout as K on the bulk path.
template <bool Bulk> struct QueryStorage {
    alignas(16) unsigned code[Heads][64];
    DEVICE unsigned* ptr(int h, int col) { return code[h] + (col ^ ((h & 3) << 4)); }
};
template <> struct QueryStorage<true> : verify::Matrix<Heads> {};

template <bool Bulk> struct QueryTile : QueryStorage<Bulk> {
    template <bool Fast, bool Striped> DEVICE void stage(const unsigned* src, int lane) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            // Stripe batched loads over all eight producer warps.
            int i = Striped ? j * Role + lane : (lane / 32) * 128 + j * 32 + lane % 32;
            auto v = load_q<Fast>(src + i * 4);
            *reinterpret_cast<uint2*>(this->ptr(i / 32, i % 32 * 2)) = make_uint2(qpart(v.x, v.y), qpart(v.z, v.w));
        }
    }
};

template <int T, bool Bulk = false> struct Scores {
    static_assert(!Bulk || T == N);
    alignas(Bulk ? 1024 : 16) unsigned p[Heads][T / 4 + (Bulk ? 0 : 4)];
    // In split decode the same field holds each head's natural-log maximum.
    float gain[Heads], sum[Panels][Heads];
    unsigned votes[2];
    int correct;
};

struct Producer {
    U4 q[8];
    float maximum[2], mass[2];

    template <bool GroupHeads, bool Bulk> DEVICE void init(QueryTile<Bulk>& tile, int w, int l) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int head = (GroupHeads ? w / Panels : w % 2) * 16;
            if constexpr (Bulk) {
                q[i] = verify::mat<1, 64>(tile.panel(head, i));
            } else {
                q[i] = load_a(tile.ptr(head + l % 16, i * 8 + (l / 16) * 4));
            }
        }
        maximum[0] = maximum[1] = -__int_as_float(0x7f800000);
        mass[0] = mass[1] = 0.f;
    }

    // For prefill, leave four bits of exponent headroom. A
    // probability can grow 16x before E4M3FN saturates. All warps retry a
    // tile with a new maximum when *any* packed byte reaches 0x7e/0x7f.
    // Subtraction before exp2 keeps large, closely spaced logits stable.
    template <bool Guarded, bool Split> DEVICE static float probability(float x, float anchor) {
        if constexpr (Split) return __expf(x - anchor) * 448.f;
        constexpr float log2_gain = Guarded ? 4.807354922f : 8.807354922f;
        return __exp2f((x - anchor) * 1.4426950408889634f + log2_gain);
    }

    template <bool Guarded, bool Split, int T, int B, bool Bulk>
    DEVICE static unsigned compress(const F8 (&dots)[B], Scores<T, Bulk>& sm, int head, int n, int r, int t, float anchor,
                                    float& den) {
        unsigned clipped = 0;
#pragma unroll
        for (int j = 0; j < B; j++) {
            int i = 2 * r;
            float a = probability<Guarded, Split>(dots[j][i], anchor);
            float b = probability<Guarded, Split>(dots[j][i + 1], anchor);
            float c = probability<Guarded, Split>(dots[j][i + 4], anchor);
            float d = probability<Guarded, Split>(dots[j][i + 5], anchor);
            unsigned z = pack4(a, b, c, d);
            int col = n / 4 + j * 4 + t;
            if constexpr (Bulk) col ^= (head & 7) * 4;
            sm.p[head][col] = z;
            // All probabilities are nonnegative, so adding two to each
            // byte cannot carry. Accumulate the denominator before rounding.
            clipped |= z + 0x02020202u;
            den += (a + b) + (c + d);
        }
        return clipped & 0x80808080u;
    }

    template <bool Split, bool GroupHeads = false, int Period = 2, bool WriteGain = false, int Lead = 0,
              bool Flagged = false, int T, bool Raw, bool Bulk>
    DEVICE void step(const KV<T, Raw, Bulk>& k, Scores<T, Bulk>& sm, float (*scratch)[Panels], int w, int l, int valid,
                     float scale, bool first, bool last, unsigned* overflow = nullptr) {
        constexpr bool Guarded = !Split;
        constexpr int B = T / (16 * Panels);
        int panel = GroupHeads ? w % Panels : w / 2, n = panel * B * 16;
        int h = (GroupHeads ? w / Panels : w % 2) * 16, g = l / 4, t = l % 4;
        F8 dots[B] = {};
        if constexpr (Lead) {
            // Stream alternating 16-token K fragments. An odd lead places
            // a load from the next pair between the two dependent chains.
            // Keep each chain in increasing K32 order.
            static_assert(Bulk && B == 2 && Lead % 2 == 1 && Flagged && !Split);
            int base = k.panel(n, 0);
            U4 keys[16];
#pragma unroll
            for (int i = -Lead; i < 16; ++i) {
                int next = i + Lead;
                if (next < 16) {
                    int at = (next & 1) * 128 + (next / 8) * (T * 8) + (next & 6);
                    keys[next] = verify::mat<64, 1>(base + at);
                }
                if (i & 1) __ppu_sched_bound();
                if (i >= 0) dots[i & 1] = mma(q[i / 2], keys[i], dots[i & 1]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++) {
#pragma unroll
                for (int j = 0; j < B; j++) {
                    U4 b;
                    if constexpr (Bulk)
                        b = verify::mat<64, 1>(k.panel(n + 16 * j, i));
                    else
                        b = load_a(k.ptr(n + 16 * j + l % 8 + (l / 16) * 8, i * 8 + (l / 8 % 2) * 4));
                    // Let the bulk path issue a longer sequence of independent loads.
                    if constexpr (GroupHeads) {
                        if (j == 0 && i % Period == 0) __ppu_sched_bound();
                    }
                    dots[j] = mma(q[i], b, dots[j]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < B; j++) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                int idx = n + 16 * j + 2 * t + (i & 1) + 8 * (i / 4);
                dots[j][i] *= scale;
                if (valid < T && idx >= valid) dots[j][i] = -__int_as_float(0x7f800000);
            }
        }

        float sum[2];
        bool repair = true;
        if constexpr (Guarded) {
            if (!first) {
                unsigned clipped = 0;
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    sum[r] = mass[r];
                    clipped |= compress<true, false>(dots, sm, h + g + 8 * r, n, r, t, maximum[r], sum[r]);
                }
                if constexpr (Flagged) {
                    // The first tile always rebases. Otherwise the flag
                    // stays clear until a packed byte saturates.
                    if (clipped) atomicOr(overflow, 1u);
                    __ppu_barrier_sync(2, Role, 1u);
                    repair = __builtin_ppu_to_uniform_b32(*overflow) != 0;
                } else {
                    unsigned mask = __ballot_sync(0xffffffffu, clipped != 0);
                    if (!l) reinterpret_cast<Byte*>(sm.votes)[w] = mask != 0;
                    __ppu_barrier_sync(2, Role, 1u);
                    repair = __builtin_ppu_to_uniform_b32(sm.votes[0] | sm.votes[1]) != 0;
                }
            }
            if constexpr (WriteGain) {
                // Supply all four PV fragments with the scale directly.
                // A repaired tile writes its real scale below.
                if (!repair && !w) sm.gain[l] = 1.f;
            } else if (!w && !l) {
                sm.correct = repair;
            }
        }
        if (repair) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                int head = h + g + 8 * r;
                float m = -__int_as_float(0x7f800000);
#pragma unroll
                for (int j = 0; j < B; j++) {
                    int i = 2 * r;
                    float x = fmaxf(dots[j][i], dots[j][i + 1]);
                    float y = fmaxf(dots[j][i + 4], dots[j][i + 5]);
                    m = fmaxf(m, fmaxf(x, y));
                }
                m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
                m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
                if (!t) scratch[head][panel] = m;
            }
            __ppu_barrier_sync(2, Role, 1u);
            // This producer barrier orders every flag read before
            // the reset. publish() then orders it before the next tile.
            if constexpr (Flagged) {
                if (!w && !l) *overflow = 0;
            }
#pragma unroll
            for (int r = 0; r < 2; r++) {
                int head = h + g + 8 * r;
                auto v = *reinterpret_cast<const float4*>(scratch[head]);
                float m = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
                if constexpr (!Split) m = fmaxf(m, maximum[r]);
                float alpha = Split ? 0.f : __exp2f((maximum[r] - m) * 1.4426950408889634f);
                if (!t && !panel) sm.gain[head] = Split ? m : alpha;
                maximum[r] = m;
                sum[r] = Split ? 0.f : mass[r] * alpha;
                compress<Guarded, Split>(dots, sm, head, n, r, t, m, sum[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float den = sum[r];
            mass[r] = den;
            if (last) {
                den += __shfl_xor_sync(0xffffffff, den, 1);
                den += __shfl_xor_sync(0xffffffff, den, 2);
                if (!t) sm.sum[panel][h + g + 8 * r] = den;
            }
        }
    }
};
// Groups of columns by split are contiguous. Adjacent lanes share
// a cache line in both the partial write and reduction kernels.
template <int Parts> DEVICE unsigned index(unsigned head, unsigned part, unsigned col) {
    // With eight partitions a 16-word stripe avoids concentrating
    // neighboring split CTAs on the same subset of cache lines.
    constexpr int Width = 2 * Parts;
    return ((head * (128 / Width) + col / Width) * Parts + part) * Width + col % Width;
}

struct NoRefill {
    DEVICE void operator()() const {}
};

struct Output {
    F8 acc[2][2];

    template <bool Split, bool ReadGain = false, bool Pipeline = false, bool StreamV = false, bool Half = false,
              int T, bool Bulk, typename Value, typename Refill = NoRefill>
    DEVICE void step(const Value& kv, const Scores<T, Bulk>& sm, int w, int l, bool first, bool last, unsigned* out,
                     float* partial, unsigned row, int part, float restore, Refill refill = {}) {

        int g = l / 4, t = l % 4;
        // Limit each FP8 PV chain to one tile. Long chains can lose
        // contributions of the same sign even with an F32 destination.
        // Fold tile results into the running sum using ordinary FP32.
        F8 pv[2][2] = {};
        U4 staged[2], next_p[2];
        float gain[4];
        if constexpr (Pipeline) {
            int at = verify::base16(sm.p);
            next_p[0] = verify::mat<1, 64>(at);
            next_p[1] = verify::mat<1, 64>(at + 128);
        }
#pragma unroll
        for (int k = 0; k < T / 32; k++) {
            // The half-tile consumer has two independent K32 steps per
            // stage. Leave their matrix loads and permutations interleaved.
            if constexpr (!Split) {
                if (!Half || !(k & 1)) __ppu_sched_bound();
            }
            if constexpr (Half) {
                static_assert(StreamV && T == 128);
                // Start the next early half after 12 PV MMAs. The remaining
                // 4 MMAs, FP32 fold and capture hide its first loads.
                if (k == 3) refill();
            }
            U4 p[2];
            if constexpr (Pipeline) {
                if (k == T / 32 - 1) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) gain[r] = sm.gain[g + 8 * r];
                }
                p[0] = next_p[0];
                p[1] = next_p[1];
            } else if constexpr (Bulk) {
                int at = verify::base16(sm.p) + k * 2;
                p[0] = verify::mat<1, 64>(at);
                p[1] = verify::mat<1, 64>(at + 128);
            } else {
                p[0] = load_a(sm.p[l % 16] + 8 * k + (l / 16) * 4);
                p[1] = load_a(sm.p[16 + l % 16] + 8 * k + (l / 16) * 4);
            }
            if constexpr (StreamV) {
                // Pull both transposed fragments for the next K32 into
                // registers while issuing the current four MMAs. Defer
                // the byte permutation until the first use.
                static_assert(Bulk && T == N && !Split);
                U4 raw[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    raw[j] = k == 0 ? kv.read_v(0, w, j) : staged[j];
                    if (k + 1 < T / 32) staged[j] = kv.read_v(k + 1, w, j);
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    U4 v = verify::permute(raw[j]);
                    pv[0][j] = mma(p[0], v, pv[0][j]);
                    pv[1][j] = mma(p[1], v, pv[1][j]);
                }
            } else if constexpr (Pipeline) {
                static_assert(Bulk && T == N && !Split && ReadGain);
                // Fold each completed fragment on its last K32 instead
                // of waiting for all four independent chains to finish.
                auto update = [&](int h, int j, U4 v) {
                    pv[h][j] = mma(p[h], v, pv[h][j]);
                    if (k == T / 32 - 1) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float x = pv[h][j][i];
                            if (!first) x += acc[h][j][i] * gain[h * 2 + i / 2 % 2];
                            acc[h][j][i] = x;
                        }
                    }
                };
                // Overlap the next P pair with independent PV chains.
                // Reuse each transposed V across both head groups.
                U4 v1 = verify::permute(kv.read_v(k, w, 1));
                if (k + 1 < T / 32) {
                    int at = verify::base16(sm.p) + (k + 1) * 2;
                    next_p[0] = verify::mat<1, 64>(at);
                    next_p[1] = verify::mat<1, 64>(at + 128);
                }
                update(0, 1, v1);
                update(1, 1, v1);
                U4 v0 = verify::permute(kv.read_v(k, w, 0));
                update(1, 0, v0);
                update(0, 0, v0);
            } else {
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    // Read transposed V from the same shared tile as K. The
                    // permuted fragment is reused by both groups of 16 heads.
                    U4 v;
                    if constexpr (Bulk)
                        v = verify::permute(kv.read_v(k, w, j));
                    else
                        v = load_v(kv.ptr(32 * k + l, (w + 8 * j) * 4));
                    pv[0][j] = mma(p[0], v, pv[0][j]);
                    pv[1][j] = mma(p[1], v, pv[1][j]);
                    if constexpr (Split && T == 256) {
                        if (k == 3) {
                            acc[0][j] = pv[0][j];
                            acc[1][j] = pv[1][j];
                            pv[0][j] = F8{};
                            pv[1][j] = F8{};
                        }
                    }
                }
            }
        }
        if constexpr (!Pipeline) {
            bool adjust = ReadGain || (!Split && !first && __builtin_ppu_to_uniform_b32(sm.correct));
#pragma unroll
            for (int h = 0; h < 2; h++) {
#pragma unroll
                for (int j = 0; j < 2; j++) {
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        int head = 16 * h + g + 8 * ((i / 2) % 2);
                        float x = pv[h][j][i];
                        if constexpr (Split && T == 256)
                            x += acc[h][j][i];
                        else if (!first)
                            x += acc[h][j][i] * (adjust ? sm.gain[head] : 1.f);
                        acc[h][j][i] = x;
                    }
                }
            }
        }
        if (!last) return;
#pragma unroll
        for (int r = 0; r < 4; r++) {
            int head = g + 8 * r;
            // P and the staged V are at most 448 in absolute value.
            // The factor below bounds the FP16 partial by 50176.
            // Apply the external KV scale only in the FP32 reduction.
            float inv = Split ? 1.f / (4 * T) : restore;
            if constexpr (!Split) {
                float den = sm.sum[0][head];
#pragma unroll
                for (int u = 1; u < Panels; u++)
                    den += sm.sum[u][head];
                inv *= __ppu_rcpf(den);
            }
#pragma unroll
            for (int j = 0; j < 2; j++) {
#pragma unroll
                for (int b = 0; b < 2; b++) {
                    // The transposed V fragments produce even and odd channels separately.
                    int col = (w + 8 * j) * 8 + t * 2 + b;
                    float x = acc[r / 2][j][2 * (r % 2) + b] * inv, y = acc[r / 2][j][2 * (r % 2) + b + 4] * inv;
                    if constexpr (Split)
                        reinterpret_cast<__half2*>(partial)[index<2048 / T>(row * 32 + head, part, col)] =
                            __floats2half2_rn(x, y);
                    else
                        out[(row * 32 + head) * 128 + col] = pair(x, y);
                }
            }
        }
    }
};

// Stable physical-page order for the interior of a sparse row. Preserve
// the first 128 tokens (the initial softmax anchor), the causal block and
// all padding. Each lane counts one of 32 buckets in its warp. A single
// 16-byte read then supplies the counts for that bucket across the CTA.
DEVICE unsigned sum_bytes(unsigned x) {
    unsigned h = (x & 0x00ff00ffu) + ((x >> 8) & 0x00ff00ffu);
    return (h & 65535) + (h >> 16);
}

DEVICE int physical_rank(int tid, int w, int l, int history, unsigned bucket, Byte* counts) {
    static_assert(Threads == 512 && N == 128);
    bool active = tid >= N / 4 && tid < history;
    unsigned members = __ballot_sync(0xffffffffu, active);
#pragma unroll
    for (int bit = 0; bit < 5; ++bit) {
        unsigned side = __ballot_sync(0xffffffffu, (bucket >> bit) & 1u);
        members &= ((l >> bit) & 1) ? side : ~side;
    }
    unsigned lower = __shfl_sync(0xffffffffu, members, bucket) & ((1u << l) - 1);
    counts[l * 16 + w] = __popc(members);
    __ppu_barrier_sync(0, Threads, 1u);
    U4 stripe = reinterpret_cast<const U4*>(counts)[l];
    // Four counts per byte sum to at most 128. No carry crosses a byte.
    unsigned total = sum_bytes(stripe[0] + stripe[1] + stripe[2] + stripe[3]);
    unsigned prev = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int n = min(4, max(0, w - 4 * i));
        prev += stripe[i] & (n == 4 ? ~0u : (1u << (8 * (n & 3))) - 1);
    }
    unsigned scan = total;
#pragma unroll
    for (int j = 1; j < 32; j *= 2) {
        unsigned x = __shfl_up_sync(0xffffffffu, scan, j);
        if (l >= j) scan += x;
    }
    unsigned base = scan - total + sum_bytes(prev);
    unsigned rank = __shfl_sync(0xffffffffu, base, bucket) + __popc(lower);
    return active ? N / 4 + rank : tid;
}

// Form one issue list for three or four adjacent 128-token tiles.
// Count smaller keys across the participating warps. Tie-breaking by
// logical block position makes the result a permutation, even when
// several blocks share one physical page.
template <unsigned Group, int Bits>
DEVICE unsigned gather_rank(unsigned tid, unsigned w, unsigned lane, unsigned key, unsigned (*masks)[8]) {
    static_assert(Threads == 512 && N == 128 && (Group == 3 || Group == 4));
    static_assert(Bits > 0 && Bits <= 8);
#pragma unroll
    for (int bit = 0; bit < Bits; ++bit) {
        unsigned side = __ballot_sync(0xffffffffu, (key >> bit) & 1);
        if (lane == bit) masks[w][bit] = side;
    }
    __ppu_barrier_sync(0, Threads, 1u);
    if (Group == 3 && w == 15) return tid;

    unsigned base = (w / Group) * Group;
    unsigned rank = base * 32;
#pragma unroll
    for (unsigned j = 0; j < Group; ++j) {
        unsigned part = base + j;
        unsigned less = 0, equal = ~0u;
#pragma unroll
        for (int bit = Bits - 1; bit >= 0; --bit) {
            unsigned side = masks[part][bit];
            unsigned high = 0u - ((key >> bit) & 1);
            less |= equal & ~side & high;
            equal &= ~(side ^ high);
        }
        unsigned before = part == w ? (1u << lane) - 1 : (part < w ? ~0u : 0u);
        rank += __popc(less | (equal & before));
    }
    return rank;
}

// Promote V before the next publish. On a long walk, only the first
// half of the old shared slot will be overwritten by the i+2 prefetch.
// Keep its four fragments in registers and read the rest in place.
template <bool Half> struct ValueRegisters {
    static constexpr int Steps = Half ? N / 64 : N / 32;
    U4 frag[Steps][2];
    const KV<N, true, true>* late;

    DEVICE void capture(const KV<N, true, true>& src, int w) {
#pragma unroll
        for (int k = 0; k < Steps; ++k) {
#pragma unroll
            for (int j = 0; j < 2; ++j) frag[k][j] = src.read_v(k, w + 8 * j);
        }
    }
    DEVICE U4 read_v(int k, int w, int j) const {
        if constexpr (Half) {
            if (k >= Steps) return late->read_v(k, w, j);
        }
        return frag[k][j];
    }
};

// Each warp copies two four-token blocks. The offsets already include
// the physical page stride and are measured in 256-byte tokens.
template <int Half, int Policy>
DEVICE void stage_half(KV<N, true, true>& dst, const Byte* cache, const unsigned* blocks,
                       unsigned start, unsigned limit, unsigned w, unsigned lane) {
    static_assert(N == 128 && (Half == 0 || Half == 1));
    constexpr unsigned First = Half * 64;
    const auto* pair = blocks + (start + First) / 4 + w * 2;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        unsigned token = First + w * 8 + (i / 2) * 4 + lane / 8;
        unsigned col = (i & 1) * 8 + lane % 8;
        unsigned base = pair[i / 2];
        const Byte* src = cache + (uint64_t(base + token % 4) << 8) + col * 16;
        __ppu_pipeline_memcpy_async_zfill(dst.ptr(token, 4 * col), src, 16,
                                          start + token < limit ? 0 : 16, Policy);
    }
    __pipeline_commit();
}

enum class Schedule {
    Default, Local, Streaming, Independent, Physical, Narrow, Wide, Reuse, Window, Scatter, Binned, BinnedWide, BinnedLarge
};

template <typename Offset, bool Raw, bool Batch = false, int Shift = 4, bool GroupHeads = false,
          Schedule Mode = Schedule::Default>
__global__ __launch_bounds__(Threads, (Mode == Schedule::Scatter || Mode == Schedule::Binned ||
                                       Mode == Schedule::BinnedWide || Mode == Schedule::BinnedLarge) ? 1 : 2)
void prefill(const unsigned* __restrict__ q, const Byte* __restrict__ cache, const int* __restrict__ pages,
             const int* __restrict__ ids, const int* __restrict__ pos, unsigned* out, int rows, int64_t pitch,
             float scale, float restore, RequestPages requests) {
    constexpr bool Physical = Mode == Schedule::Physical;
    constexpr bool Quad = Mode == Schedule::BinnedWide || Mode == Schedule::BinnedLarge;
    constexpr bool Binned = Quad || Mode == Schedule::Binned;
    constexpr int Group = Quad ? 4 : 3;
    constexpr bool Scatter = Binned || Mode == Schedule::Scatter;
    constexpr bool Independent = Physical || Scatter || Mode == Schedule::Independent;
    constexpr int Slots = Binned ? Group + 3 : Scatter ? 4 : 3;
    // Adjacent decode queries can touch the same physical cache lines.
    // Keep their requests close on the 4-lane path and on the wider
    // windowed gather, without communicating across independent CTAs.
    constexpr bool Reuse = Mode == Schedule::Reuse || Mode == Schedule::Window;
    constexpr bool Half = Mode == Schedule::Streaming && Shift == 8;
    constexpr bool Carry = Half || Reuse || Mode == Schedule::Narrow || Mode == Schedule::Wide;
    constexpr bool Local = Carry || Mode == Schedule::Local;
    constexpr bool Streaming = Mode == Schedule::Streaming;
    static_assert(Mode == Schedule::Default || (Raw && Batch && sizeof(Offset) == 4));
    static_assert(!GroupHeads || (Raw && Batch && sizeof(Offset) == 4 && (Shift == 4 || Local || Streaming)));
    static_assert(!Independent || Shift == 8);
    constexpr bool Striped = Raw && Batch && !Independent;
    constexpr bool SingleTable = Raw && !Batch && sizeof(Offset) == 4;
    constexpr bool StreamV = Half || SingleTable;
    constexpr bool Bulk = Raw && (!Batch || Independent || Local || StreamV) && sizeof(Offset) == 4;
    // One warp covers two tokens in the per-row schedule. With nearby
    // pages, use four lanes per token, or eight for the wider address range.
    static_assert(!Carry || (GroupHeads && Shift == 8));
    constexpr bool Narrow = Shift == 4 || Mode == Schedule::Narrow || Mode == Schedule::Reuse;
    constexpr int Width = Independent ? 16 : Local ? (Narrow ? 4 : 8) : 0;
    constexpr int Policy = Reuse ? 1 : Local ? (Width == 8 ? 7 : 3) : Streaming || Independent ? 7 : 1;
    constexpr bool Interleave = Mode == Schedule::Narrow || Mode == Schedule::Reuse || SingleTable;
    constexpr int Lead = Reuse ? 7 : Interleave ? 5 : 0;
    constexpr bool Flagged = Lead || StreamV || (Scatter && !Binned);
    __shared__ KV<N, Raw, Bulk> ring[Slots];
    __shared__ Scores<N, Bulk> prob[2];
    struct alignas(16) Reduction {
        float maxima[Heads][Panels];
    };
    struct FlaggedReduction : Reduction {
        unsigned overflow;
    };
    __shared__ std::conditional_t<Flagged, FlaggedReduction, Reduction> scratch;
    __shared__ uint2 lookup[Raw ? 1 : 256];
    alignas(16) __shared__ Offset blocks[2][512];
    __shared__ QueryTile<Bulk> qt;

    // Use the outer groups of four warps for interleaved gather and PV.
    // The low five lane bits remain unchanged.
    int tid = (Interleave || Scatter) ? threadIdx.x ^ ((threadIdx.x & 128) << 1) ^ 256 : threadIdx.x;
    int w = __builtin_ppu_to_uniform_b32(tid / 32), l = tid % 32;
    unsigned row = blockIdx.x;
    // Issue the history read alongside the position for long page walks.
    int id = Streaming && tid < 511 ? __ldg(ids + row * 511 + tid) : 0;
    int p = __builtin_ppu_to_uniform_b32(pos[row]), length = visible(p);
    using Map = BlockMap<Offset, 1, Raw ? 16 : 9, Shift>;
    Map init{cache, Batch ? requests.at(pages, row) : pages, ids + row * 511, blocks[0], pitch, min(p / 4, 511), p / 4};
    if constexpr (!Raw) {
        if (tid < 256) lookup[tid] = scales.data[tid];
    }
    if constexpr (Physical) {
        unsigned block = init.id(tid);
        unsigned page = __ldg(init.pages + (block >> 4));
        // Single-row CTAs have no next-row map. Use it as a histogram.
        // Stagger long batches by two buckets per group of four rows.
        // Short grids keep the same bucket order across all requests.
        unsigned phase = rows >= 512 ? 2 * (row / 4) : 0;
        unsigned bucket = ((page >> requests.page_shift) - phase) & 31;
        int rank = physical_rank(tid, w, l, init.hist, bucket, reinterpret_cast<Byte*>(blocks[1]));
        blocks[0][rank] = page * unsigned(pitch >> Shift) + (block & 15) * 4;
    } else if constexpr (Binned) {
        // Only the issue order changes. Keep a second map of the logical
        // destinations so QK, softmax and PV see exactly the original tiles.
        __shared__ unsigned masks[Threads / 32][8];
        unsigned block = init.id(tid);
        unsigned page = __ldg(init.pages + (block >> 4));
        constexpr int Bits = Mode == Schedule::BinnedWide ? 3 : 5;
        unsigned rank = gather_rank<Group, Bits>(tid, w, l, page >> requests.page_shift, masks);
        blocks[0][rank] = page * unsigned(pitch >> Shift) + (block & 15) * 4;
        blocks[1][rank] = tid % (Group * 32);
    } else if constexpr (Streaming)
        blocks[0][tid] = init.offset(tid < init.hist ? id : init.current);
    else
        blocks[0][tid] = init.offset(init.id(tid));
    __ppu_barrier_sync(0, Threads, 1u);
    int current = 0, slot = 0, buf = 0;
    // Both halves of the CTA can prime the request queue. Split a
    // three-tile group by 128 B plane and a four-tile group by block.
    // Each 16 B vector has exactly one owner. The destination map
    // restores the logical tile before either MMA reads the ring.
    auto prime = [&] {
        unsigned sector = Quad ? threadIdx.x / 32 : unsigned(w);
        unsigned r = unsigned(l) / 8, col = unsigned(l) % 8;
#pragma unroll
        for (unsigned part = 0; part < Group; ++part) {
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                unsigned local = Quad ? sector + 16 * (j / 2) : (sector % 8) * 4 + j;
                unsigned index = part * 32 + local;
                unsigned token = blocks[1][index] * 4 + r;
                unsigned plane = Quad ? j % 2 : sector / 8;
                auto* dst = ring[token / N].ptr(token % N, (col + 8 * plane) * 4);
                auto* src = cache + (uint64_t(blocks[0][index]) << 8) + r * 256 + col * 16 + plane * 128;
                __ppu_pipeline_memcpy_async_zfill(dst, src, 16, token < length ? 0 : 16, Policy);
            }
            __pipeline_commit();
        }
    };

    if (w < QWarps) {
        Producer prod;
        unsigned* overflow = nullptr;
        if constexpr (Flagged) overflow = &scratch.overflow;
        if constexpr (Binned) prime();
        qt.template stage<sizeof(Offset) == 4, Striped>(q + row * 4096, tid);
        if constexpr (Binned) __pipeline_wait_prior(0);
        publish();
        prod.init<GroupHeads || SingleTable>(qt, w, l);
        for (;;) {
            unsigned next = row + gridDim.x;
            bool more = !Independent && next < rows;
            int np = more ? __builtin_ppu_to_uniform_b32(pos[next]) : p;
            if (more && !Local) {
                Map map{cache,
                        Batch ? requests.at(pages, next) : pages,
                        ids + next * 511,
                        blocks[buf ^ 1],
                        pitch,
                        min(np / 4, 511),
                        np / 4};
#pragma unroll
                for (int i = tid; i < 512; i += Role)
                    blocks[buf ^ 1][i] = map.offset(map.id(i));
            }
            for (int start = 0; start < length; start += N) {
                prod.step<false, GroupHeads || SingleTable, Local ? 4 : 2, Independent || (Lead && !SingleTable),
                          Half ? 3 : Lead, Flagged>(
                    ring[current], prob[slot], scratch.maxima, w, l, length - start, scale, !start, start + N >= length,
                    overflow);
                if constexpr (Local) {
                    // Split the next page walk across the first two QK
                    // tiles. Only the first half is needed to prime KV0.
                    // The two-tile lookahead can reach the next map on
                    // the first iteration. A short row needs a handoff.
                    if (more && start < 2 * N) {
                        Map map{cache, requests.at(pages, next), ids + next * 511, blocks[buf ^ 1], pitch,
                                min(np / 4, 511), np / 4};
                        int i = tid + (start ? Role : 0);
                        if (length <= N) map.blocks[i + Role] = map.offset(map.id(i + Role));
                        map.blocks[i] = map.offset(map.id(i));
                    }
                }
                // The first step includes the producer barrier after all Q
                // fragments have been read. The next publish makes the new
                // query visible even if this row consists of a single tile.
                if (more && !start) qt.template stage<sizeof(Offset) == 4, Striped>(q + next * 4096, tid);
                if (Carry && more && !start && length <= 2 * N) __ppu_barrier_sync(4, Threads, 1u);
                publish();
                current = current == Slots - 1 ? 0 : current + 1;
                slot ^= 1;
            }
            if (!more) break;
            row = next;
            p = np;
            length = visible(p);
            buf ^= 1;
            prod.init<GroupHeads || SingleTable>(qt, w, l);
        }
    } else if constexpr (Scatter) {
        // Trade a second resident CTA for more outstanding KV reads.
        // Each warp covers four complete blocks. Both planes of a block
        // use the same translated offset and per-lane byte displacement.
        static_assert(N == 128 && Shift == 8 && PVWarps == 8);
        unsigned c = w - QWarps, r = unsigned(l) / 8, col = unsigned(l) % 8;
        unsigned relative = r * 256 + col * 16;
        auto issue = [&](int at, unsigned origin, unsigned part) {
            U4 offsets;
            if constexpr (!Binned) {
                __ppu_sched_bound();
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) offsets[j] = blocks[0][origin / 4 + c + j * PVWarps];
            }
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                if (!Binned && i == 4) __ppu_sched_bound();
                unsigned block, offset, plane;
                if constexpr (Binned) {
                    unsigned local = Quad ? c + PVWarps * (i / 2) : 4 * c + i % 4;
                    unsigned index = origin / 4 + part * 32 + local;
                    block = blocks[1][index];
                    offset = blocks[0][index];
                    plane = Quad ? i % 2 : i / 4;
                } else {
                    block = c + (i / 2) * PVWarps;
                    offset = offsets[i / 2];
                    plane = i % 2;
                }
                unsigned token = block * 4 + r;
                const Byte* src = cache + (uint64_t(offset) << 8) + relative + plane * 128;
                unsigned target = at + token / N;
                if (Quad && target >= Slots) target -= Slots;
                auto* dst = ring[target].ptr(token % N, (col + 8 * plane) * 4);
                bool valid = (!Binned && origin + N <= length) || origin + token < length;
                __ppu_pipeline_memcpy_async_zfill(dst, src, 16, valid ? 0 : 16, Policy);
            }
            __pipeline_commit();
        };

        if constexpr (Binned) {
            prime();
            __pipeline_wait_prior(0);
        } else {
#pragma unroll
            for (unsigned i = 0; i < Group; ++i) issue(i, i * N, 0);
            __pipeline_wait_prior(2);
        }
        publish();

        ValueRegisters<false> values;
        Output o;
        bool first = true;
        int phase = 0;
        for (int start = 0; start < length; start += N) {
            // Capture before publish lets PV consume the previous tile
            // from registers while its shared slot is being refilled.
            int ahead = start + 3 * N;
            if constexpr (Quad) {
                // Seven slots hold the four current tiles and three
                // free slots. After the first capture, four slots are
                // available for the next group, including across wrap.
                int origin = start + (4 - phase) * N;
                int dest = current + 4 - phase;
                if (dest >= Slots) dest -= Slots;
                // Front-load three of the four batches as soon as
                // all destination slots are available. The last batch
                // overlaps the next pair of QK and PV steps.
                if (origin < length) {
                    if (phase == 1) {
                        issue(dest, origin, 0);
                        issue(dest, origin, 1);
                        issue(dest, origin, 2);
                    } else if (phase == 2) {
                        issue(dest, origin, 3);
                    }
                }
            } else if constexpr (Binned) {
                int origin = ahead - phase * N;
                int dest = current < 3 ? 3 : 0;
                if (origin < length) {
                    if (!phase) issue(dest, origin, 0);
                    // Tile 15 has only one group. Other partial groups
                    // must still visit all bins and mask by logical token.
                    if (origin < 15 * N) {
                        if (!phase) issue(dest, origin, 1);
                        if (phase == 1) issue(dest, origin, 2);
                    }
                }
            } else if (ahead < length) {
                issue((current + 3) & 3, ahead, 0);
            }
            if (start)
                o.step<false, true>(values, prob[slot ^ 1], c, l, first, false, out, nullptr, row, 0, restore);
            values.capture(ring[current], c);
            if constexpr (Binned) {
                if (phase == Group - 1 || start + N >= length) __pipeline_wait_prior(0);
                phase = phase == Group - 1 ? 0 : phase + 1;
            } else {
                if (ahead < length)
                    __pipeline_wait_prior(2);
                else if (start + 2 * N < length)
                    __pipeline_wait_prior(1);
                else
                    __pipeline_wait_prior(0);
            }
            publish();
            first = !start;
            slot ^= 1;
            current = current == Slots - 1 ? 0 : current + 1;
        }
        o.step<false, true>(values, prob[slot ^ 1], c, l, first, true, out, nullptr, row, 0, restore);
    } else if constexpr (Carry || Physical) {
        unsigned c = w & 7, lane = tid & 255;
        Output o;
        ValueRegisters<Half> values;
        auto issue = [&](int index, int table, int start, int limit) {
            Map map{cache, pages, nullptr, blocks[table], pitch, 0, 0};
            if constexpr (Physical) {
                stage_raw<N, PVWarps, true, false, Width, Policy>(ring[index], map, start, limit, lane);
                return;
            }
            if constexpr (Mode == Schedule::Window) {
                // Four complete block offsets per warp, aligned by the
                // 128-token tile boundary. Keep the 64-bit base separate
                // from the per-lane byte offset for all eight transfers.
                const auto* group = blocks[table] + unsigned(start) / 4 + c * 4;
                U4 offsets = *reinterpret_cast<const U4*>(group);
                __ppu_sched_bound();
#pragma unroll
                for (unsigned j = 0; j < 8; ++j) {
                    unsigned token = c * 16 + (j / 2) * 4 + (lane & 31) / 8;
                    unsigned col = (j % 2) * 8 + lane % 8;
                    auto src = cache + (uint64_t(offsets[j / 2]) << 8) + ((token & 3) * 256 + col * 16);
                    // 16-byte units, two 128-byte planes. Fold the
                    // row rotation into the low three address bits.
                    unsigned lane16 = ((col & 8) << 7) ^ (token << 3) ^ (token & 7) ^ (col & 7);
                    auto dst = ring[index].words + 4 * lane16;
                    __ppu_pipeline_memcpy_async_zfill(dst, src, 16, start + token < limit ? 0 : 16, Policy);
                }
                __pipeline_commit();
                return;
            }
            // Each warp owns 16 tokens. Keep all the lane arithmetic
            // unsigned so shifts and masks suffice for both widths.
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                unsigned token = c * 16 + j / (16 / Width) * (32 / Width) + (lane & 31) / Width;
                unsigned col = 4 * (j % (16 / Width) * Width + lane % Width);
                auto src = map(start + token) + col * 4;
                auto dst = ring[index].ptr(token, col);
                __ppu_pipeline_memcpy_async_zfill(dst, src, 16, start + token < limit ? 0 : 16, Policy);
            }
            __pipeline_commit();
        };
        issue(0, 0, 0, length);
        if (length > N) {
            if constexpr (Half)
                stage_half<0, Policy>(ring[1], cache, blocks[0], N, length, c, l);
            else
                issue(1, 0, N, length);
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        publish();
        int previous = 2;
        bool first = true;
        for (;;) {
            unsigned next = row + gridDim.x;
            bool more = !Physical && next < rows;
            int next_length = more ? visible(__builtin_ppu_to_uniform_b32(pos[next])) : 0;
            for (int start = 0; start < length; start += N) {
                // All three indices are distinct and add up to three.
                int successor = Width == 8 ? 3 - current - previous : (current == 2 ? 0 : current + 1);
                int ahead = start + 2 * N;
                bool last = start + N >= length;
                bool cross = ahead >= length;
                bool issue_ahead = last ? next_length > N : more || !cross;
                if (more && !start && length <= 2 * N) __ppu_barrier_sync(4, Threads, 1u);
                // Normally the previous iteration issued the successor.
                // For a one-tile row, prime the next row here instead.
                if (more && length <= N) {
                    if constexpr (Half)
                        stage_half<0, Policy>(ring[successor], cache, blocks[buf ^ 1], 0, next_length, c, l);
                    else
                        issue(successor, buf ^ 1, 0, next_length);
                }
                if constexpr (Half) {
                    // Complete i+1 in its own copy group. This also handles
                    // transitions where i+1 belongs to the next query.
                    if (!last || more)
                        stage_half<1, Policy>(ring[successor], cache, blocks[buf ^ int(last)],
                                              last ? 0 : start + N, last ? next_length : length, c, l);
                    values.late = &ring[previous];
                } else if (issue_ahead) {
                    issue(previous, buf ^ int(cross), cross ? (last ? N : 0) : ahead, cross ? next_length : length);
                }
                // PV of i-1 consumes only the late half in shared memory.
                // Recycle the early half for i+2 while that PV is in flight.
                auto refill = [&] {
                    if constexpr (Half) {
                        if (issue_ahead)
                            stage_half<0, Policy>(ring[previous], cache, blocks[buf ^ int(cross)],
                                                  cross ? (last ? N : 0) : ahead, cross ? next_length : length, c, l);
                    }
                };
                if (start || row != blockIdx.x) {
                    o.step<false, Physical || Lead, Lead && Narrow, Half, Half>(
                        values, prob[slot ^ 1], c, l, first, !start, out, nullptr, start ? row : row - gridDim.x, 0,
                        restore, refill);
                } else {
                    refill();
                }
                // Capture before publishing. Wait for all of i+1, leaving
                // just the group for i+2 in flight when it exists.
                values.capture(ring[current], c);
                if (issue_ahead)
                    __pipeline_wait_prior(1);
                else
                    __pipeline_wait_prior(0);
                publish();
                first = !start;
                previous = current;
                current = successor;
                slot ^= 1;
            }
            if (!more) break;
            row = next;
            length = next_length;
            buf ^= 1;
        }
        if constexpr (Half) values.late = &ring[previous];
        o.step<false, Physical || Lead, Lead && Narrow, Half, Half>(
            values, prob[slot ^ 1], c, l, first, true, out, nullptr, row, 0, restore);
    } else {
        int c = w - QWarps, lane = c * 32 + l;
        Output o;
        Pending<Raw, Batch, Bulk, Width, Policy> kv;
        kv.issue(ring[0], init, 0, length, lane);
        if constexpr (Independent) {
            kv.issue(ring[1], init, N, length, lane);
            __pipeline_wait_prior(1);
        } else {
            kv.finish(ring[0], 0, length, lane, lookup);
        }
        publish();
        int previous = 2;
        bool first = true;
        for (;;) {
            unsigned next = row + gridDim.x;
            bool more = !Independent && next < rows;
            int np = more ? __builtin_ppu_to_uniform_b32(pos[next]) : p;
            for (int start = 0; start < length; start += N) {
                int dest = current == 2 ? 0 : current + 1;
                bool last = start + N >= length;
                int off = last ? 0 : start + N;
                // Zero-fill the unused slot when the batch drains. Keep
                // commit/wait paired without requesting tile zero again.
                int limit = last ? (Raw && Batch && !more ? 0 : visible(np)) : length;
                if (!Independent && !start && last) {
                    // A single-tile row has no intervening publish for the
                    // next map. Gather that first tile directly from its IDs.
                    BlockMap<Offset, 32, Raw ? 16 : 9, Shift> direct{cache,
                                                              Batch ? requests.at(pages, more ? next : row) : pages,
                                                              ids + (more ? next : row) * 511,
                                                              nullptr,
                                                              pitch,
                                                              min(np / 4, 511),
                                                              np / 4};
                    kv.issue(ring[dest], direct, 0, limit, lane);
                } else if constexpr (!Independent) {
                    Map addr{cache, pages, nullptr, blocks[buf ^ (last && more)], pitch, 0, 0};
                    kv.issue(ring[dest], addr, off, limit, lane);
                }
                // At start==0 this drains the preceding row while the
                // producers work on QK0. Only the first ever PV is skipped.
                if (start || row != blockIdx.x)
                    o.step<false, Independent, false, StreamV>(ring[previous], prob[slot ^ 1], c, l, first, !start, out, nullptr,
                                               start ? row : row - gridDim.x, 0, restore);
                if constexpr (Independent) {
                    // QK reads tile i while PV reads i-1. After the last
                    // PV reader releases i-1, recycle it for i+2. Leave
                    // one copy group outstanding until the final drain.
                    if (start) __ppu_barrier_sync(3, Role, 1u);
                    int ahead = start + 2 * N;
                    if (ahead < length) {
                        // Each warp copies four complete blocks. Load the
                        // four token offsets together, one per pair of copies.
                        static_assert(N == 128 && Width == 16);
                        U4 offsets = *reinterpret_cast<const U4*>(blocks[0] + ahead / 4 + 4 * c);
#pragma unroll
                        for (int j = 0; j < 8; j++) {
                            int token = 16 * c + 2 * j + l / 16;
                            int x = l % 16;
                            const Byte* src = cache + (uint64_t(offsets[j / 2] + token % 4) << Shift) + x * 16;
                            __ppu_pipeline_memcpy_async_zfill(ring[previous].ptr(token, x * 4), src, 16,
                                                              ahead + token < length ? 0 : 16, Policy);
                        }
                        __pipeline_commit();
                        __pipeline_wait_prior(1);
                    } else {
                        __pipeline_wait_prior(0);
                    }
                } else {
                    kv.finish(ring[dest], off, limit, lane, lookup);
                }
                publish();
                first = !start;
                previous = current;
                current = dest;
                slot ^= 1;
            }
            if (!more) break;
            row = next;
            p = np;
            length = visible(p);
            buf ^= 1;
        }
        o.step<false, Independent, false, StreamV>(ring[previous], prob[slot ^ 1], c, l, first, true, out, nullptr, row, 0, restore);
    }
}

// A decode split handles one tile. Overlap staging Q and KV, then
// reuse the eight QK warps for PV. Query length determines the tile size.
constexpr int DecodeLoad = 16;
template <bool Raw, int T> constexpr int DecodeThreads = Raw ? (T == 256 ? 1024 : 512) : Role + 32 * DecodeLoad;
template <typename Offset, bool Raw, int SplitN>
__global__ void decode(const unsigned* __restrict__ q, const Byte* __restrict__ cache, const int* __restrict__ pages,
                       const int* __restrict__ ids, const int* __restrict__ pos, float* partial, float* stats,
                       int64_t pitch, float scale, float restore, RequestPages requests) {
    constexpr int Splits = 2048 / SplitN;
    constexpr int Count = DecodeThreads<Raw, SplitN>;
    __shared__ KV<SplitN, Raw> kv;
    __shared__ Scores<SplitN> prob;
    alignas(16) __shared__ float scratch[Heads][Panels];
    __shared__ unsigned qbuf[Heads][72];

    unsigned row = blockIdx.x;
    int tid = threadIdx.x, w = __builtin_ppu_to_uniform_b32(tid / 32), l = tid % 32, part = blockIdx.y;
    int p = __builtin_ppu_to_uniform_b32(pos[row]), length = visible(p), start = part * SplitN;
    if (start >= length) {
        if (tid < 32) {
            int i = 2 * ((row * 32 + tid) * Splits + part);
            stats[i] = -__int_as_float(0x7f800000);
            stats[i + 1] = 0;
        }
#pragma unroll 1
        for (int i = tid; i < 32 * 128; i += Count)
            partial[index<Splits>(row * 32 + i / 128, part, i % 128)] = 0.f;
        return;
    }
    // For at most sixteen rows, ceil(256 / queries) gives exact
    // integer division after a multiply and a shift.
    if constexpr (SplitN != 64) pages += ((row * requests.queries) >> 8) * requests.stride;
    BlockMap<Offset, Splits, Raw ? 16 : 9> addr{cache, pages, ids + row * 511, nullptr, pitch, min(p / 4, 511), p / 4};
    if constexpr (Raw) stage_raw<SplitN, Count / 32, false, true>(kv, addr, start, length, tid);
    if (Raw || w < QWarps) {
#pragma unroll
        for (int i = tid; i < 1024; i += (Raw ? Count : Role)) {
            auto v = load_q<sizeof(Offset) == 4>(q + row * 4096 + i * 4);
            auto dst = reinterpret_cast<uint2*>(qbuf[i / 32]) + i % 32;
            *dst = make_uint2(qpart(v.x, v.y), qpart(v.z, v.w));
        }
    } else if constexpr (!Raw) {
        Packed<SplitN, DecodeLoad> packed;
        packed.template fetch<sizeof(Offset) == 4>(addr, start, tid - Role);
        packed.publish(kv, start, length, tid - Role, scales.data);
    }
    if constexpr (Raw) __pipeline_wait_prior(0);
    __ppu_barrier_sync(0, Count, 1u);
    if (w >= QWarps) return;
    Producer prod;
#pragma unroll
    for (int i = 0; i < 8; i++)
        prod.q[i] = load_a(qbuf[(w % 2) * 16 + l % 16] + i * 8 + (l / 16) * 4);
    prod.step<true>(kv, prob, scratch, w, l, length - start, scale, true, true);
    __ppu_barrier_sync(6, Role, 1u);
    if (!w) {
        float den = prob.sum[0][l];
#pragma unroll
        for (int i = 1; i < Panels; i++)
            den += prob.sum[i][l];
        int i = ((row * 32 + l) * Splits + part) * 2;
        stats[i] = prob.gain[l];
        stats[i + 1] = den;
    }
    Output o;
    o.step<true>(kv, prob, w, l, true, true, nullptr, partial, row, part, restore);
}

// The caller retains the original FP32 workspace capacity. Store
// one FP16 pair per 32-bit word. Keep stats in FP32. Each row owns
// a disjoint interval even when earlier empty splits cleared it.
template <int Parts> struct Reduction {
    static constexpr int Groups = Parts == 32 ? 4 : 1;
    static constexpr int Warps = Parts == 16 ? 2 : 4;
    static constexpr int Columns = 32 / Groups;
    static constexpr int Blocks = 128 / (Columns * Warps);
    static constexpr int Roll = Parts == 32 ? 4 : 1;
};
template <int Parts> __global__ void merge_fp8(const float* partial, const float* stats, unsigned* out, float restore) {
    using R = Reduction<Parts>;
    constexpr int Count = Parts / R::Groups;
    int head = blockIdx.x, l = threadIdx.x % 32, w = threadIdx.x / 32, rank = l / R::Columns;
    int col = (blockIdx.y * R::Warps + w) * R::Columns + l % R::Columns;
    int idx = 2 * (head * Parts + l % Parts);
    float m = stats[idx], d = stats[idx + 1], peak = m;
#pragma unroll
    for (int j = Parts / 2; j; j /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, j));
    float weight = __exp2f((m - peak) * 1.4426950408889634f);
    unsigned values[Count];
#pragma unroll
    for (int i = 0; i < Count; i++) {
        int part = rank * Count + i;
        values[i] = __ldg(reinterpret_cast<const unsigned*>(partial) + index<Parts>(head, part, col));
    }
    d *= weight;
#pragma unroll
    for (int j = Parts / 2; j; j /= 2)
        d += __shfl_xor_sync(0xffffffff, d, j);
    float2 acc[R::Roll] = {};
#pragma unroll
    for (int i = 0; i < Count; i++) {
        float wt = __shfl_sync(0xffffffff, weight, rank * Count + i);
        auto v = __half22float2(__builtin_bit_cast(__half2_raw, values[i]));
        acc[i % R::Roll].x += wt * v.x;
        acc[i % R::Roll].y += wt * v.y;
    }
    float2 z = acc[0];
#pragma unroll
    for (int j = 1; j < R::Roll; j++) {
        z.x += acc[j].x;
        z.y += acc[j].y;
    }
#pragma unroll
    for (int j = 16; j >= R::Columns; j /= 2) {
        z.x += __shfl_xor_sync(0xffffffff, z.x, j);
        z.y += __shfl_xor_sync(0xffffffff, z.y, j);
    }
    if (!rank) {
        float inv = (4.f * (2048 / Parts)) * restore * __ppu_rcpf(d);
        out[head * 128 + col] = pair(z.x * inv, z.y * inv);
    }
}

#include "moba_verify.cuh"

// Optional page translation accepts request-local slots. A warp
// writes a full token using 32 coalesced 8-byte stores. The FP8 reader
// consumes this cache in place. No conversion pass is needed at query time.
template <typename Slot, bool Fast>
__global__ void write_cache(const unsigned* __restrict__ key, Byte* __restrict__ cache, const Slot* __restrict__ slots,
                            int rows, int64_t capacity, int64_t pitch, float inv, const int* __restrict__ pages,
                            int64_t width, int queries) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    int64_t token = slots[row];
    if (pages) {
        // Position and page are uniform within the token's warp. Keep the
        // BF16 input and E4M3 stores coalesced for either table layout.
        if (token < 0 || token / 64 >= width) return;
        int page = pages[(row / queries) * width + token / 64];
        token = int64_t(page) * 64 + token % 64;
    }
    if (token < 0 || token >= capacity) return;
    uint4 a = load_q<Fast>(key + int64_t(row) * 128 + lane * 4);
    auto dst = cache + (token / 64) * pitch + (token % 64) * 256;
    auto x = pack_fp8(bf(a.x) * inv, bf(a.x >> 16) * inv, bf(a.y) * inv, bf(a.y >> 16) * inv);
    auto y = pack_fp8(bf(a.z) * inv, bf(a.z >> 16) * inv, bf(a.w) * inv, bf(a.w >> 16) * inv);
    reinterpret_cast<uint2*>(dst)[lane] = make_uint2(x, y);
}

} // namespace dual
