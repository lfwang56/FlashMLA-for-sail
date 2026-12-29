#pragma once

#include "moba_fp8_common.cuh"

// The NVFP4 gather and the striped prefix share a producer/consumer
// schedule. Direct E4M3 gathers keep their independent page policies.
namespace moba_fa::dual::packed {
enum class Operand { K, P, V };

template <Operand Op> DEVICE U4 load_stripe(const void* base, int offset) {
    unsigned address = __builtin_ppu_to_uniform_b32((unsigned(__cvta_generic_to_shared(base)) >> 4) + offset);
    constexpr int inner = Op == Operand::P ? 1 : 32;
    constexpr int outer = Op == Operand::V ? 64 : Op == Operand::P ? 32 : 1;
    unsigned a, b, c, d;
    if constexpr (Op == Operand::V) {
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16.trans {%0,%1,%2,%3}, [%4], %5, %6, 1;"
                     : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                     : "l"(address), "r"(inner), "r"(outer));
        // Transposed bulk fragments arrive in token groups 0, 2, 1, 3.
        // Restore P order while separating even and odd V channels.
        return U4{__byte_perm(a, c, 0x6420), __byte_perm(b, d, 0x6420),
                  __byte_perm(a, c, 0x7531), __byte_perm(b, d, 0x7531)};
    } else {
        asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, 1;"
                     : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                     : "l"(address), "r"(inner), "r"(outer));
        return U4{a, b, c, d};
    }
}

// G lanes cooperate on each 256-byte token. In the four-lane
// persistent CTA each warp issues four passes of 64 bytes per token.
// This limits the penalty when page starts have only 16-byte alignment.
template <int T, int Warps, bool Batch = false, bool Split = false, typename Map>
DEVICE void stage_raw(KV<T, true>& tile, Map addr, int start, int length, int lane) {
    if constexpr (Map::Striped) {
        // 32 lanes copy a contiguous 512-byte half of a four-token block.
        // Preserve the native shared layout for the QK and PV consumers.
        static_assert(T == 128 && Warps == 8 && !Split);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int token = lane / 32 * 16 + j * 4 + lane % 4;
            auto src = addr(start + token);
#pragma unroll
            for (int h = 0; h < 2; h++) {
                int chunk = h * 8 + lane % 32 / 4;
                __ppu_pipeline_memcpy_async_zfill(tile.ptr(token, chunk * 4), src + chunk * 64, 16,
                                                   start + token < length ? 0 : 16, 1);
            }
        }
        __pipeline_commit();
        return;
    }
    constexpr int G = (Split ? T != N : Batch) ? 8 : 4, Rows = Warps * 32 / G;
    static_assert(Rows <= T && T % Rows == 0);
#pragma unroll
    for (int j = 0; j < T / Rows; j++) {
        // The eight-lane prefill variant assigns private ranges to warps.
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
            __ppu_pipeline_memcpy_async_zfill(tile.ptr(token, chunk * 4), src + chunk * 16, 16, valid ? 0 : 16, 1);
        }
    }
    __pipeline_commit();
}

template <bool Raw, bool Batch, bool Cache, int Tokens> struct Pending {
    Packed<Tokens, PVWarps> packed;
    template <typename Map> DEVICE void issue(KV<N, Raw, Cache>& dst, Map addr, int start, int length, int lane) {
        if constexpr (Raw)
            stage_raw<N, PVWarps, Batch>(dst, addr, start, length, lane);
        else
            packed.template fetch<false, Cache>(addr, start, lane);
    }
    DEVICE void finish(KV<N, Raw, Cache>& dst, int start, int length, int lane, const uint2* table) {
        if constexpr (Raw)
            __pipeline_wait_prior(0);
        else
            packed.publish(dst, start, length, lane, table);
    }
};

// Convert each BF16 query only once per CTA. Four QK panels consume
// the same 8 KiB via ldmatrix. A 68-word stride for each 128-token
// KV stage leaves room for the query while retaining two CTAs per CU.
struct QueryTile {
    alignas(16) unsigned code[Heads][64];
    DEVICE unsigned* ptr(int h, int col) { return code[h] + (col ^ ((h & 3) << 4)); }

    template <bool Fast> DEVICE void stage(const unsigned* src, int lane) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int i = (lane / 32) * 128 + j * 32 + lane % 32;
            auto v = load_q<Fast>(src + i * 4);
            *reinterpret_cast<uint2*>(ptr(i / 32, i % 32 * 2)) = make_uint2(qpart(v.x, v.y), qpart(v.z, v.w));
        }
    }
};

template <int T, bool Bulk = false> struct Scores {
    static constexpr int Width = T / 4 + (Bulk ? 0 : 4);
    alignas(Bulk ? 128 : 16) unsigned p[Heads * Width];
    DEVICE int index(int h, int col) const {
        if constexpr (Bulk) return stripe<Heads>(h, col);
        return h * Width + col;
    }
    // In split decode the same field holds each head's natural-log maximum.
    float gain[Heads], sum[Panels][Heads];
    unsigned votes[2];
    int correct;
};

struct Producer {
    U4 q[8];
    float maximum[2], mass[2];

    DEVICE void init(QueryTile& tile, int w, int l) {
#pragma unroll
        for (int i = 0; i < 8; i++)
            q[i] = load_a(tile.ptr((w % 2) * 16 + l % 16, i * 8 + (l / 16) * 4));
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
            sm.p[sm.index(head, n / 4 + j * 4 + t)] = z;
            // All probabilities are nonnegative, so adding two to each
            // byte cannot carry. Accumulate the denominator before rounding.
            clipped |= z + 0x02020202u;
            den += (a + b) + (c + d);
        }
        return clipped & 0x80808080u;
    }

    template <bool Split, int T, bool Raw, bool Bulk>
    DEVICE void step(const KV<T, Raw, Bulk>& k, Scores<T, Bulk>& sm, float (*scratch)[Panels], int w, int l, int valid, float scale,
                     bool first, bool last, int reduction_barrier = 2) {
        constexpr bool Guarded = !Split;
        constexpr int B = T / (16 * Panels);
        int panel = w / 2, n = panel * B * 16, h = (w % 2) * 16, g = l / 4, t = l % 4;
        F8 dots[B] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
#pragma unroll
            for (int j = 0; j < B; j++) {
                U4 b;
                if constexpr (Bulk) {
                    if (!j && (i == 4 || i == 6)) __ppu_sched_bound();
                    b = load_stripe<Operand::K>(&k, (n + 16 * j) * 4 + (i / 2) * (4 * T) + (i % 2) * 2);
                } else {
                    b = load_a(k.ptr(n + 16 * j + l % 8 + (l / 16) * 8, i * 8 + (l / 8 % 2) * 4));
                }
                dots[j] = mma(q[i], b, dots[j]);
            }
        }
        if constexpr (Bulk) {
            // Only the last tile can have a causal tail. Keep its
            // predicates out of the steady-state probability pipeline.
#pragma unroll
            for (int j = 0; j < B; j++) {
#pragma unroll
                for (int i = 0; i < 8; i++) dots[j][i] *= scale;
            }
            if (__builtin_expect(valid < T, 0)) {
#pragma unroll
                for (int j = 0; j < B; j++) {
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        int idx = n + 16 * j + 2 * t + (i & 1) + 8 * (i / 4);
                        if (idx >= valid) dots[j][i] = -__int_as_float(0x7f800000);
                    }
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < B; j++) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    int idx = n + 16 * j + 2 * t + (i & 1) + 8 * (i / 4);
                    dots[j][i] *= scale;
                    if (valid < T && idx >= valid) dots[j][i] = -__int_as_float(0x7f800000);
                }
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
                unsigned mask = __ballot_sync(0xffffffffu, clipped != 0);
                if (!l) reinterpret_cast<Byte*>(sm.votes)[w] = mask != 0;
                __ppu_barrier_sync(reduction_barrier, Role, 1u);
                repair = __builtin_ppu_to_uniform_b32(sm.votes[0] | sm.votes[1]) != 0;
            }
            if (!w && !l) sm.correct = repair;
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
            __ppu_barrier_sync(reduction_barrier, Role, 1u);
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
    constexpr int Width = Parts == 32 ? 64 : 32;
    return ((head * (128 / Width) + col / Width) * Parts + part) * Width + col % Width;
}

struct Output {
    F8 acc[2][2];

    template <bool Split, bool Bulk = false, int T, bool Raw>
    DEVICE void step(const KV<T, Raw, Bulk>& kv, const Scores<T, Bulk>& sm, int w, int l, bool first, bool last, unsigned* out,
                     float* partial, unsigned row, int part, float restore) {

        int g = l / 4, t = l % 4;
        // Limit each FP8 PV chain to one tile. Long chains can lose
        // contributions of the same sign even with an F32 destination.
        // Fold tile results into the running sum using ordinary FP32.
        if constexpr (Bulk) {
            static_assert(!Split && !Raw && T == N);
            bool adjust = !first && __builtin_ppu_to_uniform_b32(sm.correct);
            F8 tile[2][2] = {};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                // Let the scheduler overlap the last three K32 steps.
                if (k == 1) __ppu_sched_bound();
                int offset = (k / 2) * (Heads * 4) + (k % 2) * 2;
                U4 p[2] = {load_stripe<Operand::P>(&sm, offset), load_stripe<Operand::P>(&sm, offset + 64)};
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    int col = w + 8 * j;
                    U4 v = load_stripe<Operand::V>(&kv, k * 128 + (col / 4) * (4 * T) + col % 4);
                    tile[0][j] = mma(p[0], v, tile[0][j]);
                    tile[1][j] = mma(p[1], v, tile[1][j]);
                    // Fold each column as soon as its fourth MMA retires.
                    // A new tile never inherits the MMA accumulator.
                    if (k == 3) {
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            if (adjust) {
#pragma unroll
                                for (int r = 0; r < 8; r++)
                                    acc[h][j][r] *= sm.gain[16 * h + g + 8 * (r / 2 % 2)];
                            }
                            acc[h][j] = first ? tile[h][j] : acc[h][j] + tile[h][j];
                        }
                    }
                }
            }
        } else {
            F8 pv[2][2] = {};
#pragma unroll
            for (int k = 0; k < T / 32; k++) {
                if constexpr (!Split) __ppu_sched_bound();
                U4 p[2] = {load_a(sm.p + sm.index(l % 16, 8 * k + l / 16 * 4)),
                           load_a(sm.p + sm.index(16 + l % 16, 8 * k + l / 16 * 4))};
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    U4 v = load_v(kv.ptr(32 * k + l, (w + 8 * j) * 4));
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
            bool adjust = !Split && !first && __builtin_ppu_to_uniform_b32(sm.correct);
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
                        else if (!first) {
                            x += acc[h][j][i] * (adjust ? sm.gain[head] : 1.f);
                        }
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

struct PrefixInfo {
    int* frontier;
    int length;
    DEVICE const int* at(const int*, unsigned) const { return nullptr; }
};

template <typename Offset, bool Raw, bool Batch = false, int Shift = 4, bool Prefix = false,
          bool Cache = false, bool SingleRow = false>
__global__ __launch_bounds__(Threads, 2) void prefill(const unsigned* __restrict__ q, const Byte* __restrict__ cache,
                                                      const int* __restrict__ pages, const int* __restrict__ ids,
                                                      const int* __restrict__ pos, unsigned* out, int rows,
                                                      int64_t pitch, float scale, float restore,
                                                      std::conditional_t<Prefix, PrefixInfo, RequestPages> requests) {
    if constexpr (Prefix) {
        if (!threadIdx.x && !blockIdx.x) *requests.frontier = requests.length;
    }
    __shared__ KV<N, Raw, Cache> ring[3];
    __shared__ Scores<N, Cache> prob[2];
    alignas(16) __shared__ float scratch[Heads][Panels];
    __shared__ uint2 lookup[Raw ? 1 : 256];
    __shared__ Offset blocks[2][512];
    __shared__ QueryTile qt;

    int tid = threadIdx.x, w = __builtin_ppu_to_uniform_b32(tid / 32), l = tid % 32;
    unsigned row = blockIdx.x;
    int p = __builtin_ppu_to_uniform_b32(pos[row]), length = visible(p);
    using Map = BlockMap<Offset, 1, Raw ? 16 : 9, Shift, Prefix>;
    Map init{cache, Batch ? requests.at(pages, row) : pages, ids + row * 511, blocks[0], pitch, min(p / 4, 511), p / 4};
    if constexpr (!Raw) {
        if (tid < 256) lookup[tid] = scales.data[tid];
    }
    blocks[0][tid] = init.offset(init.id(tid));
    __ppu_barrier_sync(0, Threads, 1u);
    int current = 0, slot = 0, buf = 0;
    // With cacheable NVFP4, the QK group takes one of four 32-token
    // strips. The PV group retains three strips and the FP32 tile fold.
    // Both publish into the same ring slot at the existing rendezvous.
    static_assert(!Cache || (Batch && !Raw && !Prefix));
    static_assert(!SingleRow || Cache);
    constexpr int Lead = Cache ? N / 4 : 0;
    // Swap lane bits 2 and 3. Each eight-lane group now writes two
    // neighboring tokens in the striped tile. The other half-warp
    // covers the remaining channels of the same four-token block.
    int gather_lane = tid % Role;
    if constexpr (Cache) gather_lane = (gather_lane & ~12) | ((l & 4) << 1) | ((l & 8) >> 1);
    auto issue_next = [&](auto& kv, KV<N, Raw, Cache>& dst, int lane, unsigned row, unsigned next, bool more,
                          int np, int start, int buf, bool last, int off, int limit) {
        if (!start && last) {
            // A single-tile row has no intervening publish for the
            // next map. Gather that first tile directly from its IDs.
            BlockMap<Offset, 32, Raw ? 16 : 9, Shift, Prefix> direct{cache,
                                                      Batch ? requests.at(pages, more ? next : row) : pages,
                                                      ids + (more ? next : row) * 511,
                                                      nullptr,
                                                      pitch,
                                                      min(np / 4, 511),
                                                      np / 4};
            kv.issue(dst, direct, 0, limit, lane);
        } else {
            Map addr{cache, pages, nullptr, blocks[buf ^ (last && more)], pitch, 0, 0};
            kv.issue(dst, addr, off, limit, lane);
        }
    };
    if (w < QWarps) {
        Producer prod;
        Pending<Raw, Batch, Cache, N / 4> kv;
        int lane = gather_lane;
        if constexpr (Cache) kv.issue(ring[0], init, 0, length, lane);
        qt.stage<sizeof(Offset) == 4>(q + row * 4096, tid);
        if constexpr (Cache) kv.finish(ring[0], 0, length, lane, lookup);
        publish();
        prod.init(qt, w, l);
        for (;;) {
            unsigned next = row + gridDim.x;
            bool more = !SingleRow && next < rows;
            int np = more ? __builtin_ppu_to_uniform_b32(pos[next]) : p;
            if (more) {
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
                int dest = current == 2 ? 0 : current + 1;
                bool last = start + N >= length;
                int off = last ? 0 : start + N;
                int limit = last ? visible(np) : length;
                // Only prefetch a tile that a later iteration will consume.
                const bool prefetch = more || !last;
                if constexpr (Cache) {
                    if (prefetch)
                        issue_next(kv, ring[dest], lane, row, next, more, np, start, buf, last, off, limit);
                }
                prod.step<false>(ring[current], prob[slot], scratch, w, l, length - start, scale, !start,
                                 start + N >= length);
                // The first step includes the producer barrier after all Q
                // fragments have been read. The next publish makes the new
                // query visible even if this row consists of a single tile.
                if (more && !start) qt.stage<sizeof(Offset) == 4>(q + next * 4096, tid);
                if constexpr (Cache) {
                    if (prefetch) kv.finish(ring[dest], off, limit, lane, lookup);
                }
                publish();
                current = dest;
                slot ^= 1;
            }
            if (!more) break;
            row = next;
            p = np;
            length = visible(p);
            buf ^= 1;
            prod.init(qt, w, l);
        }
    } else {
        int c = w - QWarps, lane = gather_lane + Lead * 8;
        Output o;
        Pending<Raw, Batch, Cache, N - Lead> kv;
        kv.issue(ring[0], init, 0, length, lane);
        kv.finish(ring[0], 0, length, lane, lookup);
        publish();
        int previous = 2;
        bool first = true;
        for (;;) {
            unsigned next = row + gridDim.x;
            bool more = !SingleRow && next < rows;
            int np = more ? __builtin_ppu_to_uniform_b32(pos[next]) : p;
            for (int start = 0; start < length; start += N) {
                int dest = current == 2 ? 0 : current + 1;
                bool last = start + N >= length;
                int off = last ? 0 : start + N;
                int limit = last ? visible(np) : length;
                const bool prefetch = !Cache || more || !last;
                if (prefetch)
                    issue_next(kv, ring[dest], lane, row, next, more, np, start, buf, last, off, limit);
                // At start==0 this drains the preceding row while the
                // producers work on QK0. Only the first ever PV is skipped.
                if (start || row != blockIdx.x)
                    o.step<false, Cache>(ring[previous], prob[slot ^ 1], c, l, first, !start, out, nullptr,
                                  start ? row : row - gridDim.x, 0, restore);
                if constexpr (Cache) __ppu_sched_bound();
                if (prefetch) kv.finish(ring[dest], off, limit, lane, lookup);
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
        o.step<false, Cache>(ring[previous], prob[slot ^ 1], c, l, first, true, out, nullptr, row, 0, restore);
    }
}

// Split one row between two independent QK/PV pipelines. At most one
// such CTA fits per CU. The host uses it between the small global split
// path and the two-resident-CTA persistent path. No global partials.
template <int = 0>
__global__ __launch_bounds__(1024, 1)
void decode_pair(const unsigned* q, const Byte* cache, const int* pages, const int* ids, const int* pos,
                 unsigned* out, int64_t pitch, float scale, RequestPages requests) {
    alignas(32) __shared__ KV<N> tiles[2][3];
    __shared__ Scores<N> probs[2][2];
    __shared__ float scratch[2][Heads][Panels];
    __shared__ float peak[2][Heads];
    __shared__ float2 factors[Heads];
    __shared__ unsigned blocks[512];
    __shared__ uint2 lut[256];
    __shared__ QueryTile query;

    int tid = threadIdx.x, row = blockIdx.x;
    int group = __builtin_ppu_to_uniform_b32(tid / Threads);
    int w = __builtin_ppu_to_uniform_b32(tid % Threads / 32), l = tid % 32;
    int p = __builtin_ppu_to_uniform_b32(pos[row]), length = visible(p);
    BlockMap<unsigned, 1> map{cache, requests.at(pages, row), ids + row * 511, blocks, pitch, min(p / 4, 511), p / 4};
    if (tid < 512)
        blocks[tid] = map.offset(map.id(tid));
    else if (tid < 768)
        query.stage<true>(q + row * 4096, tid - 512);
    else
        lut[tid - 768] = scales.data[tid - 768];
    __syncthreads();

    int count = (length + N - 1) / N, left = (count + 1) / 2, right = count - left;
    int n = group ? right : left, begin = group ? left * N : 0;
    auto& ring = tiles[group];
    auto& prob = probs[group];
    // 2/3 for producer reductions, 4/5 for publishing a tile to the
    // matching group, 6 for combining the two sets of softmax statistics.
    int barrier = 4 + group;
    int current = 0, slot = 0;
    if (w < QWarps) {
        Producer prod;
        prod.init(query, w, l);
        __ppu_barrier_sync(barrier, Threads, 1u);
#pragma unroll 1
        for (int k = 0; k < n; k++) {
            prod.step<false>(ring[current], prob[slot], scratch[group], w, l, length - begin - k * N, scale,
                             k == 0, k + 1 == n, 2 + group);
            __ppu_barrier_sync(barrier, Threads, 1u);
            current = current == 2 ? 0 : current + 1;
            slot ^= 1;
        }
        if (w < 2 && !(l & 3)) {
            peak[group][16 * w + l / 4] = prod.maximum[0];
            peak[group][16 * w + l / 4 + 8] = prod.maximum[1];
        }
        __ppu_barrier_sync(6, Threads, 1u);
        // One warp computes all 32 pairs of weights during the last PV.
        if (!group && !w) {
            float x = peak[0][l], y = peak[1][l], m = fmaxf(x, y);
            float a = __exp2f((x - m) * 1.4426950408889634f);
            float b = right ? __exp2f((y - m) * 1.4426950408889634f) : 0.f;
            float sx = 0.f, sy = 0.f;
#pragma unroll
            for (int j = 0; j < Panels; j++) {
                sx += probs[0][(left - 1) & 1].sum[j][l];
                if (right) sy += probs[1][(right - 1) & 1].sum[j][l];
            }
            float inv = Restore * __ppu_rcpf(a * sx + b * sy);
            factors[l] = make_float2(a * inv, b * inv);
        }
    } else {
        Output o;
        Packed<N, PVWarps> kv;
        int c = w - QWarps, lane = c * 32 + l;
        if (n) {
            kv.fetch(map, begin, lane);
            kv.publish(ring[0], begin, length, lane, lut);
        }
        __ppu_barrier_sync(barrier, Threads, 1u);
        int previous = 2;
#pragma unroll 1
        for (int k = 0; k < n; k++) {
            int dest = current == 2 ? 0 : current + 1;
            int off = begin + (k + 1) * N;
            if (k + 1 < n) kv.fetch(map, off, lane);
            if (k) o.step<false>(ring[previous], prob[slot ^ 1], c, l, k == 1, false, out, nullptr, row, 0, Restore);
            if (k + 1 < n) kv.publish(ring[dest], off, length, lane, lut);
            __ppu_barrier_sync(barrier, Threads, 1u);
            previous = current;
            current = dest;
            slot ^= 1;
        }
        if (n) o.step<false>(ring[previous], prob[slot ^ 1], c, l, n == 1, false, out, nullptr, row, 0, Restore);
        // Only the previous slot is still being read. Reuse the empty
        // next slot for the FP32 numerator, including short or empty halves.
        static_assert(sizeof(KV<N>) >= sizeof(F8) * 1024);
        auto tmp = reinterpret_cast<F8*>(&ring[current]);
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int j = 0; j < 2; j++) tmp[(2 * h + j) * Role + lane] = n ? o.acc[h][j] : F8{};
    }
    __syncthreads();

    F8 u = reinterpret_cast<F8*>(&tiles[0][left % 3])[tid];
    F8 v = reinterpret_cast<F8*>(&tiles[1][right % 3])[tid];
    int col = w * 8 + (l % 4) * 2;
#pragma unroll
    for (int r = 0; r < 2; r++) {
        int head = 16 * group + 8 * r + l / 4;
        float2 wt = factors[head];
#pragma unroll
        for (int b = 0; b < 2; b++) {
            int d = r * 2 + b;
            out[(row * 32 + head) * 128 + col + b] =
                pair(wt.x * u[d] + wt.y * v[d], wt.x * u[d + 4] + wt.y * v[d + 4]);
        }
    }
}
} // namespace moba_fa::dual::packed
