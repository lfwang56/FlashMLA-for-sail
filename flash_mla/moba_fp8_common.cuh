#pragma once

#include <hggc_runtime.h>
#include <hggc_pipeline_primitives.h>
#include <hggc_bf16.h>
#include <hggc_fp8.h>
#include <hggc_fp16.h>
#include <stdint.h>
#include <type_traits>

using U4 = unsigned __attribute__((ext_vector_type(4)));
using F8 = float __attribute__((ext_vector_type(8)));
#define DEVICE __device__ __forceinline__

extern "C" __device__ U4 __ppu_ldmatrix_sync_m8n8_x4_trans_shared_b16(const int*);
extern "C" __device__ U4 __ppu_ldmatrix_sync_m8n8_x4_shared_b16(const int*);

namespace moba_fa {
using Byte = unsigned char;

// Addresses are measured in 16-byte units. A page holds 16 four-token
// blocks. Pad speculative loads with the mapped current block.
template <typename Offset, int S, int Units = 9, int Shift = 4, bool Prefix = false> struct BlockMap {
    static constexpr bool Striped = Prefix;
    const Byte* cache;
    const int* pages;
    const int* ids;
    Offset* blocks;
    int64_t pitch;
    int hist, current;

    // Raw E4M3 uses one 256-byte unit per token when pitch permits.
    static_assert(Shift == 4 || (Shift == 8 && Units == 16));
    static constexpr int Step = (Units * 16) >> Shift;

    DEVICE int id(int j) const { return j < hist ? __ldg(ids + j) : current; }

    DEVICE Offset offset(int block) const {
        if constexpr (Prefix) return Offset(block) * 64;
        return Offset(__ldg(pages + (block >> 4))) * Offset(pitch >> Shift) + Offset((block & 15) * (4 * Step));
    }

    DEVICE const Byte* operator()(unsigned token) const {
        int j = token / 4;
        Offset base;
        if constexpr (S == 1)
            base = blocks[j];
        else
            base = offset(id(j));
        if constexpr (Prefix) return cache + (base + token % 4) * 16;
        return cache + (uint64_t(base + (token % 4) * Step) << Shift);
    }
};

DEVICE unsigned pair(float a, float b) {
    __ppu_bfloat162_raw v = __floats2bfloat162_rn(a, b);
    return unsigned(v.x) | (unsigned(v.y) << 16);
}

// CVT output ordering matches the B operands of the next TC02 dot.
DEVICE unsigned pack_fp8(float x, float y, float z, float w) {
    unsigned v;
    asm("{ .reg .b16 lo,hi; ppu.cvt.rtte.satfinite.e4m3x2.f32 lo,%2,%1; "
        "ppu.cvt.rtte.satfinite.e4m3x2.f32 hi,%4,%3; ppu.mov.b32 %0,{lo,hi}; }"
        : "=r"(v)
        : "f"(x), "f"(y), "f"(z), "f"(w));
    return v;
}

extern "C" __device__ F8 __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(U4, U4, F8, int);

DEVICE float bf(unsigned a) {
    return __uint_as_float(a << 16);
}

DEVICE unsigned qpart(unsigned ab, unsigned cd) {
    return pack_fp8(bf(ab), bf(ab >> 16), bf(cd), bf(cd >> 16));
}

// The caller guarantees 4-byte Q alignment. A non-vectorized fallback
// preserves that ABI and handles large page strides with 64-bit offsets.
template <bool Fast> DEVICE uint4 load_q(const unsigned* ptr) {
    if constexpr (Fast) return __ldg(reinterpret_cast<const uint4*>(ptr));
    return make_uint4(__ldg(ptr), __ldg(ptr + 1), __ldg(ptr + 2), __ldg(ptr + 3));
}

namespace dual {
constexpr int N = 128;
constexpr float Restore = 8.f;

// Compile the 16-channel scale into a pair of byte-permutation operands.
// E4M3FN codes are monotone on [0,126]. Generate including subnormals and
// ties-to-even, reserving code 127 for NaN. With /8 even 448*6 fits.
constexpr float e4(int code) {
    return code < 8 ? code / 512.f : (8 + (code & 7)) * (1u << ((code >> 3) - 1)) / 512.f;
}
constexpr unsigned nearest(float x) {
    unsigned lo = 0, hi = 126;
    while (lo + 1 < hi) {
        unsigned mid = (lo + hi) / 2;
        if (e4(mid) <= x)
            lo = mid;
        else
            hi = mid;
    }
    float a = x - e4(lo), b = e4(hi) - x;
    return a > b || (a == b && (lo & 1)) ? hi : lo;
}
struct ScaleTable {
    uint2 data[256];
    constexpr ScaleTable() : data{} {
        constexpr float fp4[] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        for (unsigned s = 0; s < 256; s++) {
            unsigned a = 0, b = 0;
            for (int j = 0; j < 8; j++) {
                unsigned u = (s & 127) == 127 ? 127 : nearest(e4(s & 127) * fp4[j] / Restore);
                (j < 4 ? a : b) |= (u | (s & 128)) << ((j & 3) * 8);
            }
            data[s].x = a;
            data[s].y = b;
        }
    }
};
__device__ static const ScaleTable scales{};

DEVICE uint2 expand8(unsigned word, uint2 table) {
    // Low nibble first. Apply the E2M1 sign on top of the signed scale.
    unsigned lo = __byte_perm(word << 4, word, 0x5140);
    unsigned hi = __byte_perm(word << 4, word, 0x7362);
    unsigned mag = word & 0x77777777u;
    return make_uint2(__prmt(table.x, table.y, mag) ^ (lo & 0x80808080u),
                      __prmt(table.x, table.y, mag >> 16) ^ (hi & 0x80808080u));
}

DEVICE F8 mma(U4 a, U4 b, F8 c) {
    return __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(a, b, c, 0);
}

constexpr int Heads = 32, Panels = 4;
constexpr int QWarps = 8, PVWarps = 8;
constexpr int Role = 32 * QWarps, Threads = 2 * Role;

template <int T, bool Raw = false, bool Bulk = false> struct KV {
    static constexpr int Stride = T == N ? 68 : 72;
    alignas(16) unsigned data[T][Stride];
    DEVICE static int offset(int n, int col) {
        if constexpr (T == 64) return Raw ? (col ^ ((n & 3) << 4)) : (col ^ ((n & 15) << 2));
        return col;
    }
    DEVICE unsigned* ptr(int n, int col) { return data[n] + offset(n, col); }
    DEVICE const unsigned* ptr(int n, int col) const { return data[n] + offset(n, col); }
};

// A 64-byte stripe is addressed in words on store, and in 16-byte
// units by TC02. The XOR is local to an eight-row group. This layout
// lives only in the CTA, independent of the physical paged cache.
template <int Rows> DEVICE int stripe(int row, int col) {
    return (col / 16) * (Rows * 16) + row * 16 + ((col & 15) ^ ((row & 6) << 1));
}

template <int T> struct KV<T, false, true> {
    alignas(128) unsigned data[T * 64];
    DEVICE unsigned* ptr(int n, int col) { return data + stripe<T>(n, col); }
};

// Eight lanes cooperate on the 128 packed bytes of a token. Each
// vector covers two 16-channel scale groups. Bring in one aligned
// scale pair, not the entire scale row, for every 16-byte vector.
template <int T, int Warps> struct Packed {
    static constexpr int Rows = Warps * 4, Steps = T / Rows;
    static_assert(T >= Rows && T % Rows == 0);
    uint4 words[Steps];
    unsigned short codes[Steps];
    template <bool Uniform = false, bool Cache = false, typename Map> DEVICE void fetch(Map addr, int start, int lane) {
#pragma unroll
        for (int j = 0; j < Steps; j++) {
            const Byte* src;
            if constexpr (Uniform) {
                // One warp reads all four tokens of one selected block. Keep
                // the logical ID and the page translation uniform until the
                // final token offset. The caller checks the 32-bit span.
                int block = start / 4 + lane / 32 + j * Warps;
                int id = __builtin_ppu_to_uniform_b32(addr.id(block));
                unsigned offset = __builtin_ppu_to_uniform_b32(addr.offset(id));
                src = addr.cache + (uint64_t(offset) << 4) + ((lane / 8) % 4) * 144;
            } else {
                src = addr(start + lane / 8 + j * Rows);
            }
            auto code = reinterpret_cast<const unsigned short*>(src + 128) + lane % 8;
            auto word = reinterpret_cast<const uint4*>(src) + lane % 8;
            // The batched WIPC variant keeps payload and scales cacheable.
            if constexpr (Cache) {
                words[j] = __ldg(word);
                codes[j] = __ldg(code);
            } else {
                codes[j] = Warps == PVWarps ? __ldcs(code) : __ldg(code);
                words[j] = Warps == PVWarps ? __ldcs(word) : __ldg(word);
            }
        }
    }
    template <int Size, bool Bulk>
    DEVICE void publish(KV<Size, false, Bulk>& kv, int start, int length, int lane, const uint2* table) {
        static_assert(Size >= T);
        int group = lane % 8;
#pragma unroll
        for (int j = 0; j < Steps; j++) {
            int token = lane / 8 + j * Rows;
            // Beyond the causal tail the speculative scale bytes may be NaNs.
            unsigned sf = codes[j];
            if constexpr (Bulk) {
                // A full tile has no per-lane scale mask.
                if (__builtin_expect(start + Size > length, 0) && start + token >= length) sf = 0;
            } else if (start + token >= length) {
                sf = 0;
            }
            auto a = table[sf & 255], b = table[sf >> 8];
            uint4 v = words[j];
            auto x0 = expand8(v.x, a), x1 = expand8(v.y, a), x2 = expand8(v.z, b), x3 = expand8(v.w, b);
            *reinterpret_cast<U4*>(kv.ptr(token, 8 * group)) = U4{x0.x, x0.y, x1.x, x1.y};
            *reinterpret_cast<U4*>(kv.ptr(token, 8 * group + 4)) = U4{x2.x, x2.y, x3.x, x3.y};
        }
    }
};

DEVICE U4 load_a(const unsigned* p) {
    return __ppu_ldmatrix_sync_m8n8_x4_shared_b16(reinterpret_cast<const int*>(p));
}
DEVICE U4 load_v(const unsigned* p) {
    // Transpose pairs of channels. V and P both use token order
    // [2t,2t+1,2t+8,2t+9] in each 16-token half of an MMA.
    U4 x = __ppu_ldmatrix_sync_m8n8_x4_trans_shared_b16(reinterpret_cast<const int*>(p));
    return U4{__byte_perm(x[0], x[1], 0x6420), __byte_perm(x[2], x[3], 0x6420), __byte_perm(x[0], x[1], 0x7531),
              __byte_perm(x[2], x[3], 0x7531)};
}
DEVICE unsigned pack4(float a, float b, float c, float d) {
    return __ppu_f322e4m3_rtte(a, b, __ppu_f322e4m3_rtte(c, d, 0, 0), 0);
}

DEVICE int visible(int p) {
    return 4 * min(p / 4, 511) + (p % 4) + 1;
}

// The rendezvous publishes P[i] and K[i+1] together. Only shared memory
// crosses warps. Buffer indices advance even at a query boundary.
DEVICE void publish() {
    __ppu_barrier_sync(1, Threads, 1u);
}

// A 1D map uses stride zero, also in the eight-lane specialization.
// A 2D map serves requests with equal query counts. History
// IDs and causal positions remain local to each request.
struct RequestPages {
    int64_t stride;
    // In decode, holds ceil(256 / queries). Split CTAs only use the
    // fixed-point quotient in decode(), never the general at() method.
    int queries;
    int page_shift = 0;
    DEVICE const int* at(const int* pages, unsigned row) const {
        unsigned request = queries == 1 ? row : row / unsigned(queries);
        return pages + request * stride;
    }
};

} // namespace dual
} // namespace moba_fa
