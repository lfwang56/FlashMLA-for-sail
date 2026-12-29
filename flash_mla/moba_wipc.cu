#include "moba_fp8_common.cuh"

// H32 D256 prefill. One 512-thread warp-interleaved CTA per query.
// Share a single logical E4M3 prefix across all query CTAs, while retaining
// compact four-token IDs and the original request's page layout.
namespace moba_fa::dual::wipc {
constexpr int kHeadDim = 256;
constexpr unsigned kWarpMask = 0xffffffffu;
constexpr float kLog2E = 1.4426950408889634f;
struct Fragment {
    float v[8];
};
struct MmaInput {
    unsigned word[4];
};
struct Params {
    const unsigned* q;
    const Byte* kv_ptr;
    const int* ids;
    const int* positions;
    unsigned* out;
    int total_slots;
    float sm_scale, kv_scale;
    int* frontier;
};

template <bool Raw>
DEVICE uint4 load_stripe(const Byte* page, int token, int chunk) {
    uint4 v;
    auto src = page + (token % 64) * (Raw ? 256 : 144);
    if constexpr (Raw) {
        v = __ldg(reinterpret_cast<const uint4*>(src) + chunk);
    } else {
        uint2 words = __ldg(reinterpret_cast<const uint2*>(src) + chunk);
        uint2 lut = scales.data[__ldg(src + 128 + chunk)];
        uint2 lo = expand8(words.x, lut), hi = expand8(words.y, lut);
        v = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
    return v;
}

// A warp copies a 16-token stripe. Each full 64-token page has one
// physical tag. The append starts at the previous whole page, so that
// a partial page and the current zero sentinel are never reused.
template <bool Raw>
DEVICE void copy_stripe(const Byte* cache, int page, int64_t pitch, int length, int base, uint4* packed) {
    int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int token = base + 2 * i + lane / 16;
        if (token >= length + 4) break;
        uint4 v = {};
        if (token < length && page >= 0)
            v = load_stripe<Raw>(cache + page * pitch, token, lane % 16);
        packed[(token & ~3) * 16 + (lane % 16) * 4 + (token & 3)] = v;
    }
}

template <bool Raw, int Group = 4>
__global__ void transcode_append(const Byte* cache, const int* pages, int64_t pitch, int64_t page_count,
                                 int length, int history, uint4* packed, int* tags) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31, checks = (history + Group - 1) / Group;
    if (warp < checks) {
        // One tag per active lane. Only misses traverse the KV data.
        int index = Group * warp + lane;
        int page = -1;
        bool miss = false;
        if (lane < Group && index < history) {
            page = __ldg(pages + index);
            if (page < 0 || page >= page_count) page = -1;
            miss = page < 0 || (index + 1) * 64 > tags[0] || page != tags[1 + index];
            if (miss) tags[1 + index] = page;
        }
        unsigned mask = __ballot_sync(kWarpMask, miss);
        while (mask) {
            int bit = __ffs(mask) - 1;
            int physical = __shfl_sync(kWarpMask, page, bit);
            int base = (Group * warp + bit) * 64;
            // Only full history pages reach this branch. Issue independent
            // loads across tokens without a bounds check on each stripe.
            if (!Raw && physical >= 0) {
#pragma unroll 4
                for (int i = 0; i < 32; i++) {
                    int t = base + 2 * i + lane / 16;
                    packed[(t & ~3) * 16 + (lane % 16) * 4 + (t & 3)] =
                        load_stripe<Raw>(cache + physical * pitch, t, lane % 16);
                }
            } else {
#pragma unroll 1
                for (int i = 0; i < 4; i++)
                    copy_stripe<Raw>(cache, physical, pitch, length, base + 16 * i, packed);
            }
            mask &= mask - 1;
        }
        return;
    }
    int base = history * 64 + (warp - checks) * 16;
    if (base >= length + 4) return;
    int page = base < length ? __ldg(pages + base / 64) : -1;
    if (page < 0 || page >= page_count) page = -1;
    if (!lane && !(base % 64) && base + 64 <= length) tags[1 + base / 64] = page;
    copy_stripe<Raw>(cache, page, pitch, length, base, packed);
}


// Every group of four tokens occupies 64 vectors. Each 32-channel slice
// contains two 16-byte stripes of all four tokens. Sparse consumers fetch
// a stripe with consecutive lanes. Reserve one zero group for masked keys.
template <bool Raw>
__global__ void transcode(const Byte* cache, const int* pages, int64_t pitch, int64_t page_count, int length,
                          uint4* packed) {
    int token = blockIdx.x * 16 + threadIdx.x / 16;
    int chunk = threadIdx.x % 16;
    if (token >= length + 4)
        return;
    int page = token < length ? __ldg(pages + token / 64) : -1;
    uint4 v = {};
    if (page >= 0 && page < page_count) v = load_stripe<Raw>(cache + page * pitch, token, chunk);
    packed[(token & ~3) * 16 + chunk * 4 + (token & 3)] = v;
}

DEVICE float quad_sum(float v) {
    v += __shfl_xor_sync(kWarpMask, v, 1);
    return v + __shfl_xor_sync(kWarpMask, v, 2);
}

static constexpr int kQkSteps = kHeadDim / 32; // 8
static constexpr int kBlockN128 = 128;
static constexpr unsigned kTsmBarFc = 1u;
static constexpr unsigned kConsBarFc = 0u;
static constexpr float kLog2PScale = 8.807354922027588f; // log2(448.0f)

struct alignas(2048) Storage {
    alignas(128) Byte deq[2][128 * 256];
    alignas(128) Byte prob[2][32 * 128];
    int offset[512];
    alignas(16) float partial_max[256];
    unsigned rescale_flags[2][16];
    float alpha[2][32];
    float sum[4][32];
};
static_assert(sizeof(Storage) <= 84 * 1024);

#define MOBA_FP8_U32(x) (int(__ppu_read_firstlane(unsigned(x))))

DEVICE int smem_u16_base(const void* ptr) {
    return MOBA_FP8_U32(__cvta_generic_to_shared(ptr) >> 4);
}

DEVICE uint32_t fast_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t out;
    asm("ppu.prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

template <int Rows> DEVICE int smem_offset_e4m3(int row, int col) {
    const int tile = (col >> 6) * (Rows >> 3) + (row >> 3);
    const int r = row & 7;
    const int c = col & 63;
    return (tile << 9) + ((r << 6) + (c ^ ((r >> 1) << 4)));
}

DEVICE MmaInput ldm_e4m3_val(int tsm_div16, int lbo, int sbo) {
    MmaInput r;
    asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;"
                 : "=r"(r.word[0]), "=r"(r.word[1]), "=r"(r.word[2]), "=r"(r.word[3])
                 : "l"(tsm_div16), "r"(lbo), "r"(sbo), "n"(1));
    return r;
}

DEVICE void mma_e4m3(Fragment& c, const MmaInput& a, const MmaInput& b) {
    c = __builtin_bit_cast(Fragment,
                           mma(__builtin_bit_cast(U4, a), __builtin_bit_cast(U4, b), __builtin_bit_cast(F8, c)));
}
template <int BlockN> struct PairedVLoadN {
    template <int Half> DEVICE static MmaInput unpack(const uint32_t (&lo)[4], const uint32_t (&hi)[4]) {
        MmaInput r;
        r.word[0] = fast_prmt(lo[2 * Half], lo[2 * Half + 1], 0x6420u);
        r.word[1] = fast_prmt(hi[2 * Half], hi[2 * Half + 1], 0x6420u);
        r.word[2] = fast_prmt(lo[2 * Half], lo[2 * Half + 1], 0x7531u);
        r.word[3] = fast_prmt(hi[2 * Half], hi[2 * Half + 1], 0x7531u);
        return r;
    }
    DEVICE static void restore_output(Fragment& f) {
        float a = f.v[1], b = f.v[3];
        f.v[1] = f.v[4];
        f.v[4] = a;
        f.v[3] = f.v[6];
        f.v[6] = b;
    }
};

DEVICE uint32_t pack_e4m3x4(float f0, float f1, float f2, float f3) {
    const int hi = __ppu_f322e4m3_rtte(f2, f3, 0, 0);
    return uint32_t(__ppu_f322e4m3_rtte(f0, f1, hi, 1));
}

DEVICE void store_fp8_pair2d_row(uint16_t* dst, int d_col, int quad_lane, const Fragment& f0, const Fragment& f1,
                                 int m, float norm) {
    const bool odd = (quad_lane & 1) != 0;
    const uint32_t x0 = (norm == 0.f) ? 0u : pair(f0.v[m * 2 + 0] * norm, f0.v[m * 2 + 1] * norm);
    const uint32_t x1 = (norm == 0.f) ? 0u : pair(f0.v[m * 2 + 4] * norm, f0.v[m * 2 + 5] * norm);
    const uint32_t y0 = (norm == 0.f) ? 0u : pair(f1.v[m * 2 + 0] * norm, f1.v[m * 2 + 1] * norm);
    const uint32_t y1 = (norm == 0.f) ? 0u : pair(f1.v[m * 2 + 4] * norm, f1.v[m * 2 + 5] * norm);
    const uint32_t s0 = __shfl_xor_sync(kWarpMask, odd ? x0 : y0, 1);
    const uint32_t s1 = __shfl_xor_sync(kWarpMask, odd ? x1 : y1, 1);
    const uint4 pkt = odd ? make_uint4(s0, s1, y0, y1) : make_uint4(x0, x1, s0, s1);

    *reinterpret_cast<uint4*>(dst + d_col + (quad_lane & 1) * 16 + (quad_lane >> 1) * 8) = pkt;
}
DEVICE void store_result(const Params& p, int row, int warp, int lane, Fragment (&acc)[2][2],
                         const float (&norm)[2][2]) {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        PairedVLoadN<128>::restore_output(acc[mt][0]);
        PairedVLoadN<128>::restore_output(acc[mt][1]);
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            int head = mt * 16 + lane / 4 + m * 8;
            auto dst = reinterpret_cast<uint16_t*>(p.out + (int64_t(row) * 32 + head) * 128);
            store_fp8_pair2d_row(dst, warp * 32, lane & 3, acc[mt][0], acc[mt][1], m, norm[mt][m]);
        }
    }
}
struct TransposedV {
    MmaInput lo, hi;
};

DEVICE int transposed_v_addr(int kv_u, int d_base, int k) {
    return MOBA_FP8_U32(kv_u + ((d_base * 16) >> 6) * (kBlockN128 * 4) + (((d_base * 16) & 63) >> 4) + (k << 7));
}

DEVICE MmaInput load_v_matrix(int addr) {
    MmaInput v;
    asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16.trans {%0,%1,%2,%3}, [%4], %5, %6, %7;"
                 : "=r"(v.word[0]), "=r"(v.word[1]), "=r"(v.word[2]), "=r"(v.word[3])
                 : "l"(addr), "r"(1), "r"(32), "n"(1));
    return v;
}

DEVICE TransposedV load_transposed_v(int kv_u, int d_base, int k) {
    const int addr = transposed_v_addr(kv_u, d_base, k);
    return {load_v_matrix(addr), load_v_matrix(addr + 64)};
}

template <int KStart, bool HasFirst = false>
DEVICE void pv_h32_bn128_half_2m(Fragment (&accum)[2][2], int kv_u, int pbase0, int d_base,
                                 TransposedV first = {}) {
    // The first PV half has both matrices ready. The second starts with only
    // one matrix in registers, leaving room for the outstanding KV loads.
    if constexpr (HasFirst && KStart == 2) {
        first.lo = load_v_matrix(transposed_v_addr(kv_u, d_base, 2));
    }
#pragma unroll
    for (int k = KStart; k < KStart + 2; ++k) {
        const int po = pbase0 + (k >> 1) * (32 * 4) + (k & 1) * 2;
        // Fetch the two P fragments together and schedule both V
        // permutations before issuing four independent accumulators.
        const TransposedV v = (HasFirst && k == KStart) ? first : load_transposed_v(kv_u, d_base, k);
        const MmaInput p0 = ldm_e4m3_val(po, 1, 32);
        const MmaInput p1 = ldm_e4m3_val(po + 64, 1, 32);
        const MmaInput v0 = PairedVLoadN<kBlockN128>::template unpack<0>(v.lo.word, v.hi.word);
        const MmaInput v1 = PairedVLoadN<kBlockN128>::template unpack<1>(v.lo.word, v.hi.word);
        mma_e4m3(accum[0][0], p0, v0);
        mma_e4m3(accum[1][0], p1, v0);
        mma_e4m3(accum[0][1], p0, v1);
        mma_e4m3(accum[1][1], p1, v1);
    }
}

struct PackedKv32 {
    uint4 lo, hi;
};

// In a group of four, lanes 0..3 address the same block.
DEVICE int expanded_offset(const int* offsets, int row, int chunk) {
    return offsets[row >> 2] + (chunk << 3) + (row & 3);
}

DEVICE PackedKv32 load_expanded_row(const Params& p, uint32_t offset) {
    const uint4* base = reinterpret_cast<const uint4*>(p.kv_ptr);
    return {__ldlu(base + offset), __ldlu(base + offset + 4)};
}

template <bool Stripe> DEVICE void fetch(const Params& p, const int* ids, int row, int chunk, PackedKv32& a, PackedKv32& b) {
    if constexpr (Stripe) {
        // An eight-lane group reads both 16-byte channel halves of
        // four tokens in one 128-byte stripe. Pair rows 16 tokens
        // apart so each PV warp keeps ownership of its 32 columns.
        int x = chunk * 8 + (row & 7);
        auto src = reinterpret_cast<const uint4*>(p.kv_ptr);
        auto read = [&](int i) { return __ldlu(src + ids[(row >> 3) + 4 * i] + x); };
        a = {read(0), read(1)};
        b = {read(2), read(3)};
    } else {
        a = load_expanded_row(p, expanded_offset(ids, row, chunk));
        b = load_expanded_row(p, expanded_offset(ids, row + 32, chunk));
    }
}
template <bool Stripe> DEVICE int tile_offset(int lane, int warp) {
    int row = Stripe ? (lane & 3) + (lane >> 3) * 4 : lane;
    int col = warp * 32 + (Stripe ? (lane & 4) * 4 : 0);
    return smem_offset_e4m3<kBlockN128>(row, col);
}
template <bool Stripe> DEVICE void publish(Byte* dst, int off, PackedKv32 v) {
    *reinterpret_cast<uint4*>(dst + off) = v.lo;
    *reinterpret_cast<uint4*>(dst + (Stripe ? off + 1024 : off ^ 16)) = v.hi;
}

template <bool Stripe, int Resident = 3, bool Full = false>
__global__ __launch_bounds__(512, Resident) void prefill_wipc(const Params p) {
    __shared__ Storage s;
    constexpr int Wg = 256, Threads = 512;
    const int is_wg0 = MOBA_FP8_U32(threadIdx.x < Wg);
    const int tid = threadIdx.x & 255;
    const int u_warp = MOBA_FP8_U32(tid >> 5);
    const int mw = MOBA_FP8_U32(u_warp >> 2);
    const int nd = MOBA_FP8_U32(u_warp & 3);
    const int lane = tid & 31;
    const int r8 = lane >> 2;
    const int c4 = lane & 3;
    const int row0 = mw * 16 + r8;

    // The transcode launch has retired. Publish the new length only
    // now, so a shrink followed by a jump cannot reuse its old suffix.
    if (p.frontier && !threadIdx.x && !blockIdx.x) *p.frontier = p.total_slots;
    const int q_idx = MOBA_FP8_U32(int(blockIdx.x));

    const int pos = MOBA_FP8_U32(__ldg(p.positions + q_idx));
    const int history = Full ? 511 : min(511, pos / 4);
    const int len = history * 4 + (pos & 3) + 1;
    const int tiles = Full ? 16 : (len + 127) >> 7;
    const int* indices = p.ids + int64_t(q_idx) * 511;
    const int deq0_u = smem_u16_base(s.deq[0]);
    const int prob0_u = smem_u16_base(s.prob[0]);
    constexpr int kDeqBankU16 = (kBlockN128 * kHeadDim) >> 4;
    constexpr int kProbBankU16 = (32 * kBlockN128) >> 4;

    if (is_wg0) {
        if (tiles > 0) {

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int i = tid + j * 256;
                auto v = load_q<true>(p.q + int64_t(q_idx) * 4096 + i * 4);
                int off = smem_offset_e4m3<32>(i / 32, (i % 32) * 8);
                *reinterpret_cast<uint2*>(s.deq[1] + off) = make_uint2(qpart(v.x, v.y), qpart(v.z, v.w));
            }
            __ppu_barrier_sync(6, Wg, kTsmBarFc);
            MmaInput q_reg[kQkSteps];
            const int qbase = MOBA_FP8_U32(deq0_u + kDeqBankU16 + mw * 64);
#pragma unroll
            for (int k = 0; k < kQkSteps; ++k) {
                q_reg[k] = ldm_e4m3_val(qbase + (k >> 1) * (32 * 4) + (k & 1) * 2, 1, 32);
            }
            const float base_scale = p.sm_scale * p.kv_scale * kLog2E;

            const float q_scale_log2[2] = {base_scale, base_scale};
            __ppu_barrier_arrive(4, Threads, kTsmBarFc);
            __ppu_barrier_sync(2, Threads, kConsBarFc);

            const int p_off0 = smem_offset_e4m3<32>(row0, (nd * 2) * 16 + c4 * 4);
            float row_sum[2] = {0.f, 0.f};
            float row_ref[2] = {-INFINITY, -INFINITY};
            float neg_ref[2] = {kLog2PScale, kLog2PScale};

#pragma unroll 1
#pragma clang loop licm(disable)
            for (int t = 0; t < tiles; ++t) {
                const int ping = t & 1;

                const int remaining = len - (t * 128 + nd * 32);
                Fragment scores[2]{};
                {
                    const int kbase = MOBA_FP8_U32(deq0_u + ping * kDeqBankU16 + nd * 128);
                    MmaInput kf0 = ldm_e4m3_val(kbase, 32, 1);
#pragma unroll
                    for (int k = 0; k < kQkSteps; ++k) {
                        const int koff = kbase + (k >> 1) * (kBlockN128 * 4) + (k & 1) * 2;
                        const MmaInput kf1 = ldm_e4m3_val(koff + 64, 32, 1);
                        mma_e4m3(scores[0], q_reg[k], kf0);
                        if (k + 1 < kQkSteps) {
                            const int nxt = k + 1;
                            kf0 = ldm_e4m3_val(kbase + (nxt >> 1) * (kBlockN128 * 4) + (nxt & 1) * 2, 32, 1);
                        }
                        mma_e4m3(scores[1], q_reg[k], kf1);
                    }
                }

                if (__builtin_expect(remaining < 32, 0)) {
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
#pragma unroll
                        for (int col = 0; col < 4; ++col) {
                            int k = (col & 1) + (col >> 1) * 4;
                            bool valid = 16 * n + (col >> 1) * 8 + c4 * 2 + (col & 1) < remaining;
                            scores[n].v[k] = valid ? scores[n].v[k] : -INFINITY;
                            scores[n].v[k + 2] = valid ? scores[n].v[k + 2] : -INFINITY;
                        }
                    }
                }
                // Pair each even lane with its odd neighbour. The even lanes
                // reduce the first row, the odd lanes the second. XOR 2 then
                // completes the two maxima and duplicates each pair in lanes 2,3.
                float local[2];
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    float mx0 = fmaxf(fmaxf(scores[0].v[m * 2 + 0], scores[0].v[m * 2 + 1]),
                                      fmaxf(scores[0].v[m * 2 + 4], scores[0].v[m * 2 + 5]));
                    float mx1 = fmaxf(fmaxf(scores[1].v[m * 2 + 0], scores[1].v[m * 2 + 1]),
                                      fmaxf(scores[1].v[m * 2 + 4], scores[1].v[m * 2 + 5]));
                    local[m] = fmaxf(mx0, mx1);
                }
                {
                    const bool odd = (c4 & 1) != 0;
                    const float sent = odd ? local[0] : local[1];
                    const float keep = odd ? local[1] : local[0];
                    const float pair_max = fmaxf(keep, __shfl_xor_sync(kWarpMask, sent, 1));
                    const float mx = fmaxf(pair_max, __shfl_xor_sync(kWarpMask, pair_max, 2));
                    const float alpha = odd ? q_scale_log2[1] : q_scale_log2[0];
                    const float scaled = (mx == -INFINITY) ? -INFINITY : (mx * alpha);
                    s.partial_max[mw * 128 + c4 * 32 + r8 * 4 + nd] = scaled;
                }
                __ppu_barrier_sync(8 + mw, 128, kTsmBarFc);

                float cm0, cm1;
                {
                    // Each lane reads two adjacent warp maxima for one row.
                    // XOR 2 completes the four-warp reduction. XOR 1 retrieves
                    // the other row from the adjacent lane.
                    const int plane = mw * 128 + c4 * 32 + r8 * 4;
                    const float2 v = *reinterpret_cast<const float2*>(s.partial_max + plane + (c4 & 2));
                    const float m = fmaxf(v.x, v.y);
                    const float mine = fmaxf(m, __shfl_xor_sync(kWarpMask, m, 2));
                    const float other = __shfl_xor_sync(kWarpMask, mine, 1);
                    cm0 = (c4 & 1) ? other : mine;
                    cm1 = (c4 & 1) ? mine : other;
                }
                const bool need0 = (cm0 > row_ref[0]);
                const bool need1 = (cm1 > row_ref[1]);
                const bool warp_need = (__ballot_sync(kWarpMask, need0 || need1) != 0u);
                float alpha0 = 1.f, alpha1 = 1.f;
                if (__builtin_expect(warp_need, 0)) {
                    if (need0) {
                        const float nxt0 = cm0 + 2.0f;
                        alpha0 = (row_ref[0] == -INFINITY) ? 0.f : __exp2f(row_ref[0] - nxt0);
                        row_ref[0] = nxt0;
                        neg_ref[0] = kLog2PScale - nxt0;
                    }
                    if (need1) {
                        const float nxt1 = cm1 + 2.0f;
                        alpha1 = (row_ref[1] == -INFINITY) ? 0.f : __exp2f(row_ref[1] - nxt1);
                        row_ref[1] = nxt1;
                        neg_ref[1] = kLog2PScale - nxt1;
                    }
                    if (nd == 0 && c4 == 0) {
                        s.alpha[ping][row0] = alpha0;
                        s.alpha[ping][row0 + 8] = alpha1;
                    }
                }
                {
                    // Each of the two producer warps writes its flag into
                    // alternating bytes. Both PV loops skip rescaling tile zero.
                    if (nd == 0) {
                        reinterpret_cast<uint8_t*>(s.rescale_flags[ping])[lane * 2 + mw] = uint8_t(warp_need);
                    }
                }
                const float nr0 = neg_ref[0], nr1 = neg_ref[1];
                const float sc0 = q_scale_log2[0], sc1 = q_scale_log2[1];
                uint8_t* p_dst = s.prob[ping];
                float s0, s1;
                {
                    auto publish_row = [&]() __attribute__((always_inline)) {
                        const float p00 = __exp2f(fmaf(scores[0].v[0], sc0, nr0));
                        const float p01 = __exp2f(fmaf(scores[0].v[1], sc0, nr0));
                        const float p04 = __exp2f(fmaf(scores[0].v[4], sc0, nr0));
                        const float p05 = __exp2f(fmaf(scores[0].v[5], sc0, nr0));
                        s0 = (p00 + p01) + (p04 + p05);
                        *reinterpret_cast<uint32_t*>(p_dst + p_off0) = pack_e4m3x4(p00, p01, p04, p05);
                    };
                    const float p10 = __exp2f(fmaf(scores[0].v[2], sc1, nr1));
                    const float p11 = __exp2f(fmaf(scores[0].v[3], sc1, nr1));
                    const float p14 = __exp2f(fmaf(scores[0].v[6], sc1, nr1));
                    const float p15 = __exp2f(fmaf(scores[0].v[7], sc1, nr1));
                    s1 = (p10 + p11) + (p14 + p15);
                    *reinterpret_cast<uint32_t*>(p_dst + p_off0 + 512) = pack_e4m3x4(p10, p11, p14, p15);
                    publish_row();
                }
                {
                    const int p_off1 = p_off0 ^ 16;
                    auto publish_row = [&]() __attribute__((always_inline)) {
                        const float p00 = __exp2f(fmaf(scores[1].v[0], sc0, nr0));
                        const float p01 = __exp2f(fmaf(scores[1].v[1], sc0, nr0));
                        const float p04 = __exp2f(fmaf(scores[1].v[4], sc0, nr0));
                        const float p05 = __exp2f(fmaf(scores[1].v[5], sc0, nr0));
                        s0 += (p00 + p01) + (p04 + p05);
                        *reinterpret_cast<uint32_t*>(p_dst + p_off1) = pack_e4m3x4(p00, p01, p04, p05);
                    };
                    const float p10 = __exp2f(fmaf(scores[1].v[2], sc1, nr1));
                    const float p11 = __exp2f(fmaf(scores[1].v[3], sc1, nr1));
                    const float p14 = __exp2f(fmaf(scores[1].v[6], sc1, nr1));
                    const float p15 = __exp2f(fmaf(scores[1].v[7], sc1, nr1));
                    s1 += (p10 + p11) + (p14 + p15);
                    *reinterpret_cast<uint32_t*>(p_dst + p_off1 + 512) = pack_e4m3x4(p10, p11, p14, p15);
                    publish_row();
                }
                row_sum[0] = fmaf(row_sum[0], alpha0, s0);
                row_sum[1] = fmaf(row_sum[1], alpha1, s1);

                __ppu_barrier_arrive(ping, Threads, kTsmBarFc);
                if (t + 1 < tiles)
                    __ppu_barrier_sync(2 + ((t + 1) & 1), Threads, kConsBarFc);
            }

            row_sum[0] = quad_sum(row_sum[0]);
            row_sum[1] = quad_sum(row_sum[1]);
            if (c4 == 0) {
                s.sum[nd][row0] = row_sum[0];
                s.sum[nd][row0 + 8] = row_sum[1];
            }
            __ppu_barrier_sync(6, Wg, kTsmBarFc);
            if (tid < 32) {
                const float total = (s.sum[0][tid] + s.sum[1][tid]) + (s.sum[2][tid] + s.sum[3][tid]);
                s.sum[0][tid] = total > 0.f ? p.kv_scale * __ppu_rcpf(total) : 0.f;
            }
            __ppu_barrier_arrive(12, Threads, kTsmBarFc);
        }
    } else {
        Fragment accum[2][2]{};
        float row_norm[2][2] = {};

        if (tiles > 0) {
            const int d_base = u_warp * 2;
            // One address calculation per four-token block. Eight PV warps
            // share the physical offsets. QK derives the mask from length.
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int i = tid + 256 * j;
                unsigned id = i < history ? __ldg(indices + i) : i == history ? pos >> 2 : -1;
                s.offset[i] = min(id, unsigned(p.total_slots >> 2)) << 6;
            }
            __ppu_barrier_sync(7, Wg, kTsmBarFc);

            {
                const int deq_chunk = u_warp;
                const int deq_warp_row = lane;
                const int deq_off0 = tile_offset<Stripe>(lane, u_warp);

                PackedKv32 w0, w1, w2, w3;
                const int32_t* initial_idx = s.offset;
                fetch<Stripe>(p, initial_idx, deq_warp_row, deq_chunk, w0, w1);
                fetch<Stripe>(p, initial_idx + 16, deq_warp_row, deq_chunk, w2, w3);
                publish<Stripe>(s.deq[0] + 0, deq_off0, w0);
                publish<Stripe>(s.deq[0] + 2048, deq_off0, w1);
                publish<Stripe>(s.deq[0] + 4096, deq_off0, w2);
                publish<Stripe>(s.deq[0] + 6144, deq_off0, w3);
                __ppu_barrier_arrive(2, Threads, kTsmBarFc);

                if (tiles > 1) {
                    fetch<Stripe>(p, initial_idx + 32, deq_warp_row, deq_chunk, w0, w1);
                    fetch<Stripe>(p, initial_idx + 48, deq_warp_row, deq_chunk, w2, w3);
                    __ppu_barrier_sync(4, Threads, kConsBarFc);
                    publish<Stripe>(s.deq[1] + 0, deq_off0, w0);
                    publish<Stripe>(s.deq[1] + 2048, deq_off0, w1);
                    publish<Stripe>(s.deq[1] + 4096, deq_off0, w2);
                    publish<Stripe>(s.deq[1] + 6144, deq_off0, w3);
                    __ppu_barrier_arrive(3, Threads, kTsmBarFc);
                } else {
                    __ppu_barrier_sync(4, Threads, kConsBarFc);
                }
            }

            auto rescale_2m = [&](int ping) __attribute__((always_inline)) {

                const uint32_t nm = MOBA_FP8_U32(s.rescale_flags[ping][0]);
                if (__builtin_expect(nm != 0u, 0)) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {

                        if (nm & (1u << (mt * 8))) {
                            const float a0 = s.alpha[ping][mt * 16 + r8];
                            const float a1 = s.alpha[ping][mt * 16 + r8 + 8];
#pragma unroll
                            for (int d = 0; d < 2; ++d) {
                                accum[mt][d].v[0] *= a0;
                                accum[mt][d].v[1] *= a0;
                                accum[mt][d].v[2] *= a1;
                                accum[mt][d].v[3] *= a1;
                                accum[mt][d].v[4] *= a0;
                                accum[mt][d].v[5] *= a0;
                                accum[mt][d].v[6] *= a1;
                                accum[mt][d].v[7] *= a1;
                            }
                        }
                    }
                }
            };

            const int main_tiles = MOBA_FP8_U32(max(0, tiles - 2));
#pragma unroll 1
#pragma clang loop licm(disable)
            for (int t = 0; t < main_tiles; ++t) {
                const int ping = t & 1;

                const int pref_t = t + 2;

                const int* pref_idx = s.offset + pref_t * 32;
                PackedKv32 w0, w1, w2, w3;
                fetch<Stripe>(p, pref_idx, lane, u_warp, w0, w1);

                // This warp owns all rows for its 32 columns. P still waits for WG0.
                TransposedV first{};
                {
                    __syncwarp();
                    const int bank = MOBA_FP8_U32(deq0_u + ping * kDeqBankU16);
                    first = load_transposed_v(bank, d_base, 0);
                }
                // Both halves use the same published index tile. Keep the
                // second half's offsets in registers across the first PV.
                uint32_t off2 = 0, off3 = 0;
                if constexpr (!Stripe) {
                    off2 = expanded_offset(pref_idx, 64 + lane, u_warp);
                    off3 = expanded_offset(pref_idx, 96 + lane, u_warp);
                    asm volatile("" : "+r"(off2), "+r"(off3));
                }
                __ppu_barrier_sync(ping, Threads, kConsBarFc);
                if (t != 0)
                    rescale_2m(ping);

                const int kv_u = MOBA_FP8_U32(deq0_u + ping * kDeqBankU16);
                const int pbase0 = MOBA_FP8_U32(prob0_u + ping * kProbBankU16);

                TransposedV second{};
                // Each PV warp replaces only its own 32 columns after consuming each half.
                pv_h32_bn128_half_2m<0, true>(accum, kv_u, pbase0, d_base, first);
                if constexpr (Stripe) fetch<true>(p, pref_idx + 16, lane, u_warp, w2, w3);
                __syncwarp();
                {
                    int t_dq = threadIdx.x;
                    asm volatile("" : "+r"(t_dq));
                    const int dln = t_dq & 31;

                    const int doff0 = tile_offset<Stripe>(dln, u_warp);
                    publish<Stripe>(s.deq[ping] + 0, doff0, w0);
                    {
                        // Reuse the first row's registers as soon as its store issues.
                        if constexpr (!Stripe) w2 = load_expanded_row(p, off2);
                        // Only the first 64 rows are being replaced, and this
                        // warp owns the columns of both halves in expanded mode.
                        second.hi = load_v_matrix(transposed_v_addr(kv_u, d_base, 2) + 64);
                    }
                    publish<Stripe>(s.deq[ping] + 2048, doff0, w1);
                }

                if constexpr (!Stripe) w3 = load_expanded_row(p, off3);
                pv_h32_bn128_half_2m<2, true>(accum, kv_u, pbase0, d_base, second);
                { __syncwarp(); }
                {
                    int t_dq = threadIdx.x;
                    asm volatile("" : "+r"(t_dq));
                    const int dln = t_dq & 31;

                    const int doff0 = tile_offset<Stripe>(dln, u_warp);
                    publish<Stripe>(s.deq[ping] + 4096, doff0, w2);
                    publish<Stripe>(s.deq[ping] + 6144, doff0, w3);
                }
                __ppu_barrier_arrive(2 + ping, Threads, kTsmBarFc);
            }

#pragma unroll 1
            for (int t = main_tiles; t < tiles; ++t) {
                const int ping = t & 1;
                // This warp owns all rows for its 32 columns. P still waits for WG0.
                TransposedV first{};
                {
                    __syncwarp();
                    const int bank = MOBA_FP8_U32(deq0_u + ping * kDeqBankU16);
                    first = load_transposed_v(bank, d_base, 0);
                }
                __ppu_barrier_sync(ping, Threads, kConsBarFc);
                if (t != 0)
                    rescale_2m(ping);
                const int kv_u = MOBA_FP8_U32(deq0_u + ping * kDeqBankU16);
                const int pbase0 = MOBA_FP8_U32(prob0_u + ping * kProbBankU16);
                pv_h32_bn128_half_2m<0, true>(accum, kv_u, pbase0, d_base, first);
                pv_h32_bn128_half_2m<2>(accum, kv_u, pbase0, d_base);
            }

            __ppu_barrier_sync(12, Threads, kConsBarFc);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r = mt * 16 + r8;
                row_norm[mt][0] = s.sum[0][r];
                row_norm[mt][1] = s.sum[0][r + 8];
            }
        }

        store_result(p, q_idx, u_warp, lane, accum, row_norm);
    }
}
#undef MOBA_FP8_U32
} // namespace moba_fa::dual::wipc

extern "C" void fa_moba_prefix(const void*, const unsigned char*, const int*, const int*, void*, int,
                                float, float, int*, int, hggcStream_t);

extern "C" void fa_moba_wipc(const void* q, const void* kv, const int* pages, const int* ids, const int* pos, void* out,
                             int rows, int64_t pitch, int64_t page_count, float scale, bool raw, float kv_scale,
                             unsigned char* prefix, int length, int* tags, hggcStream_t stream) {
    using namespace moba_fa::dual;
    if (tags) {
        int history = (length - rows) / 64;
        // Parallelize misses on short prefixes. On long walks, batch four
        // tag checks per warp to avoid launching mostly empty work.
        bool single = !raw && history < 2048;
        auto pack = raw ? wipc::transcode_append<true>
                        : single ? wipc::transcode_append<false, 1> : wipc::transcode_append<false>;
        int warps = (single ? history : (history + 3) / 4) + (length - 64 * history + 19) / 16;
        pack<<<(warps + 7) / 8, 256, 0, stream>>>(static_cast<const unsigned char*>(kv), pages, pitch,
            page_count, length, history, reinterpret_cast<uint4*>(prefix), tags);
    } else {
        auto pack = raw ? wipc::transcode<true> : wipc::transcode<false>;
        pack<<<(length + 19) / 16, 256, 0, stream>>>(static_cast<const unsigned char*>(kv), pages, pitch,
                                                    page_count, length, reinterpret_cast<uint4*>(prefix));
    }
    // Small grids amortize the extra PV work poorly. Keep the original
    // raw E4M3 dispatch and use the striped consumer on long NVFP4 prefixes.
    if (tags && (raw ? (length > 327680 || rows < 1024) : rows < 80)) {
        fa_moba_prefix(q, prefix, ids, pos, out, rows, scale, raw ? kv_scale : Restore, tags, length, stream);
        return;
    }
    wipc::Params p{static_cast<const unsigned*>(q), prefix, ids, pos, static_cast<unsigned*>(out),
                   length, scale, raw ? kv_scale : Restore, tags};
    // A nearly empty final wave is expensive for short appends.
    // Two resident CTAs leave room for the second half of the KV fetch.
    if (!raw && tags && rows >= 80 && rows <= 156) {
        if (length >= 98304)
            wipc::prefill_wipc<true, 2><<<rows, 512, 0, stream>>>(p);
        else
            wipc::prefill_wipc<false, 2><<<rows, 512, 0, stream>>>(p);
    } else if (!raw && tags && length - rows >= 511 * 4) {
        // Cached appends cover the final rows. Every row has a complete
        // history and needs only the causal mask in the last PV tile.
        if (length >= 98304)
            wipc::prefill_wipc<true, 3, true><<<rows, 512, 0, stream>>>(p);
        else
            wipc::prefill_wipc<false, 3, true><<<rows, 512, 0, stream>>>(p);
    } else if (!raw && length >= 98304)
        wipc::prefill_wipc<true><<<rows, 512, 0, stream>>>(p);
    else
        wipc::prefill_wipc<false><<<rows, 512, 0, stream>>>(p);
}

// Keep Warp Interleave scheduling local to this translation unit. The
// NVFP4 path consumes logical block IDs directly and caches repeated page
// reads across queries of a request. Raw FP8 and small splits retain
// the original compilation options.
#include "moba_nvfp4.cuh"

extern "C" void fa_nvfp4_persistent(const unsigned* q, const moba_fa::Byte* cache, const int* pages, const int* ids,
                                    const int* pos, unsigned* out, int rows, int64_t pitch, float scale,
                                    int64_t page_stride, int queries, hggcStream_t stream) {
    using namespace moba_fa::dual;
    // A persistent wave can hide page walks for scattered reads and
    // amortize startup on short rows. For larger grids let hardware
    // schedule independent rows, without carrying the next query's map.
    constexpr int Wave = 78;
    constexpr int64_t ScatterPages = 1 << 19;
    const int64_t batch_pages = page_stride * (rows / queries);
    const bool overlap_rows = rows >= 2 * Wave && (page_stride <= 8 || batch_pages >= ScatterPages);
    const bool reuse_cta = page_stride && rows > Wave && rows < 512 && (page_stride >= 8192 || overlap_rows);
    auto kernel = reuse_cta ? packed::prefill<unsigned, false, true, 4, false, true>
                            : packed::prefill<unsigned, false, true, 4, false, true, true>;
    kernel<<<reuse_cta ? Wave : rows, Threads, 0, stream>>>(
        q, cache, pages, ids, pos, out, rows, pitch, scale, Restore, RequestPages{page_stride, queries});
}
