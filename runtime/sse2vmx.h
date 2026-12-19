#ifndef PS3_PORT_RUNTIME_SSE2VMX_H
#define PS3_PORT_RUNTIME_SSE2VMX_H

// =============================================================================
// SSE/SSE2/SSSE3/SSE4.1 -> Cell PPU AltiVec/VMX Compatibility Layer
// for Native PlayStation 3 God Hand Port (powerpc64-ps3-elf, Big-Endian)
// =============================================================================
//
// Canonical 128-bit Register Layout on Big-Endian Cell PPU:
//
//   __m128  = __vector float        : [f0, f1, f2, f3]  (XYZW == physical words 0..3)
//   __m128i = __vector unsigned int : [w0, w1, w2, w3]  (logical words 0..3 == physical words 0..3)
//   __m128d = struct { double d[2]; } (Cell VMX has no VSX vector double; uses PPU hardware FPU)
//
// Why canonical 32-bit word order?
//   - _mm_castsi128_ps / _mm_castps_si128 (>15,500 calls in generated code) are zero-cost.
//   - All 32-bit float and integer operations (add/sub/mul/cmp/shuffle_ps/blendv_ps/etc.)
//     map 1:1 to native AltiVec VMX instructions with zero lane permutations.
//   - All lane-independent 8-bit and 16-bit elementwise operations (add/sub/adds/subs/
//     slli/srli/srai/min/max/cmpeq/cmpgt/abs/mullo/and/or/xor/andnot) ALSO map 1:1 to
//     native AltiVec VMX instructions with zero lane permutations!
//
// Exact Big-Endian Sub-Word & 64-Bit Lane Mapping inside [w0, w1, w2, w3]:
//   Each physical 32-bit word w_k (k = 0..3) is stored in native Big-Endian byte order:
//     w_k = (b_{4k+3} << 24) | (b_{4k+2} << 16) | (b_{4k+1} << 8) | b_{4k+0}
//
//   1) 8-bit logical byte b (0..15)  <->  physical AltiVec byte p = b ^ 3:
//      phys p: 0  1  2  3 | 4  5  6  7 |  8  9 10 11 | 12 13 14 15
//      log  b: 3  2  1  0 | 7  6  5  4 | 11 10  9  8 | 15 14 13 12
//
//   2) 16-bit logical halfword h (0..7)  <->  physical AltiVec halfword p = h ^ 1:
//      phys p: 0  1 | 2  3 | 4  5 | 6  7
//      log  h: 1  0 | 3  2 | 5  4 | 7  6
//      Each physical halfword holds a native Big-Endian 16-bit integer value.
//
//   3) 32-bit logical word w (0..3)  <->  physical AltiVec word p = w (identity).
//
//   4) 64-bit logical dword d (0..1):
//      d0 = (uint64_t(w1) << 32) | uint64_t(w0)
//      d1 = (uint64_t(w3) << 32) | uint64_t(w2)
//      (Consistent with _mm_castsi128_pd / _mm_castpd_ps / _mm_set_epi64x /
//       _mm_cvtsi128_si64 / _mm_extract_epi64 / _mm_unpacklo_epi64 / _mm_unpackhi_epi64.)
//
// Note on Memory Load/Store Endianness:
//   _mm_load*_ps / _mm_store*_ps / _mm_load*_si128 / _mm_store*_si128 operate on
//   HOST-ENDIAN [f0,f1,f2,f3] / [w0,w1,w2,w3] memory (matching native float[4]/int32_t[4]
//   arrays in VU1/VIF/MMI code). For PS2 Little-Endian guest RDRAM/VRAM accesses,
//   use ps3_endian.h (ps3::le_load_v4u32 / ps3::le_load_v4f32 / ps3::le_store_*).
// =============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <altivec.h>
// Immediately undefine AltiVec context-sensitive macros so C++20/STL
// (std::vector, bool, etc.) compiles cleanly.
#ifdef vector
#  undef vector
#endif
#ifdef bool
#  undef bool
#endif
#ifdef pixel
#  undef pixel
#endif

#if defined(__GNUC__) || defined(__clang__)
#  define SSE2VMX_FORCEINLINE static inline __attribute__((always_inline))
#else
#  define SSE2VMX_FORCEINLINE static inline
#endif

// =============================================================================
// Core SIMD Types
// =============================================================================

typedef __vector float        __m128;
typedef __vector unsigned int __m128i;

struct alignas(16) __m128d
{
    double d[2];
};

// =============================================================================
// Shuffle & MXCSR Constants
// =============================================================================

#ifndef _MM_SHUFFLE
#  define _MM_SHUFFLE(fp3, fp2, fp1, fp0) \
      ((((fp3) & 3) << 6) | (((fp2) & 3) << 4) | (((fp1) & 3) << 2) | ((fp0) & 3))
#endif

#ifndef _MM_SHUFFLE2
#  define _MM_SHUFFLE2(fp1, fp0) ((((fp1) & 1) << 1) | ((fp0) & 1))
#endif

#ifndef _MM_ROUND_MASK
#  define _MM_ROUND_MASK          0x6000u
#  define _MM_ROUND_NEAREST       0x0000u
#  define _MM_ROUND_DOWN          0x2000u
#  define _MM_ROUND_UP            0x4000u
#  define _MM_ROUND_TOWARD_ZERO   0x6000u
#endif

#ifndef _MM_FLUSH_ZERO_MASK
#  define _MM_FLUSH_ZERO_MASK     0x8000u
#  define _MM_FLUSH_ZERO_ON       0x8000u
#  define _MM_FLUSH_ZERO_OFF      0x0000u
#endif

#ifndef _MM_DENORMALS_ZERO_MASK
#  define _MM_DENORMALS_ZERO_MASK 0x0040u
#  define _MM_DENORMALS_ZERO_ON   0x0040u
#  define _MM_DENORMALS_ZERO_OFF  0x0000u
#endif

// =============================================================================
// Internal Helpers
// =============================================================================

namespace sse2vmx_detail
{

SSE2VMX_FORCEINLINE uint64_t f64_to_u64(double v) noexcept
{
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

SSE2VMX_FORCEINLINE double u64_to_f64(uint64_t u) noexcept
{
    double v = 0.0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

SSE2VMX_FORCEINLINE uint32_t f32_to_u32(float v) noexcept
{
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

SSE2VMX_FORCEINLINE float u32_to_f32(uint32_t u) noexcept
{
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

// Permutation swapping the two 16-bit halfwords within each 32-bit word:
// converts physical [h0,h1, h2,h3, h4,h5, h6,h7] <-> canonical [h1,h0, h3,h2, h5,h4, h7,h6].
// Also converts packed 8-bit [b1,b0,b3,b2, ...] -> canonical [b3,b2,b1,b0, ...].
SSE2VMX_FORCEINLINE __vector unsigned char perm_swap_halves_in_word() noexcept
{
    return (__vector unsigned char){
        2, 3, 0, 1,  6, 7, 4, 5,  10, 11, 8, 9,  14, 15, 12, 13
    };
}

} // namespace sse2vmx_detail

// =============================================================================
// Bitwise Type Casts (Zero-Cost for __m128 <-> __m128i; Exact LE Word Order for __m128d)
// =============================================================================

SSE2VMX_FORCEINLINE __m128 _mm_castsi128_ps(__m128i a) noexcept
{
    return (__m128)(a);
}

SSE2VMX_FORCEINLINE __m128i _mm_castps_si128(__m128 a) noexcept
{
    return (__m128i)(a);
}

SSE2VMX_FORCEINLINE __m128d _mm_castsi128_pd(__m128i a) noexcept
{
    alignas(16) uint32_t w[4];
    vec_st(a, 0, w);
    const uint64_t u0 = static_cast<uint64_t>(w[0]) | (static_cast<uint64_t>(w[1]) << 32u);
    const uint64_t u1 = static_cast<uint64_t>(w[2]) | (static_cast<uint64_t>(w[3]) << 32u);
    return __m128d{{sse2vmx_detail::u64_to_f64(u0), sse2vmx_detail::u64_to_f64(u1)}};
}

SSE2VMX_FORCEINLINE __m128i _mm_castpd_si128(__m128d a) noexcept
{
    const uint64_t u0 = sse2vmx_detail::f64_to_u64(a.d[0]);
    const uint64_t u1 = sse2vmx_detail::f64_to_u64(a.d[1]);
    return (__m128i){
        static_cast<unsigned int>(u0 & 0xFFFFFFFFull),
        static_cast<unsigned int>(u0 >> 32u),
        static_cast<unsigned int>(u1 & 0xFFFFFFFFull),
        static_cast<unsigned int>(u1 >> 32u)
    };
}

SSE2VMX_FORCEINLINE __m128 _mm_castpd_ps(__m128d a) noexcept
{
    return _mm_castsi128_ps(_mm_castpd_si128(a));
}

SSE2VMX_FORCEINLINE __m128d _mm_castps_pd(__m128 a) noexcept
{
    return _mm_castsi128_pd(_mm_castps_si128(a));
}

// =============================================================================
// Initialization / Set Intrinsics
// =============================================================================

SSE2VMX_FORCEINLINE __m128 _mm_setzero_ps(void) noexcept
{
    return (__m128)vec_splat_u32(0);
}

SSE2VMX_FORCEINLINE __m128i _mm_setzero_si128(void) noexcept
{
    return vec_splat_u32(0);
}

SSE2VMX_FORCEINLINE __m128d _mm_setzero_pd(void) noexcept
{
    return __m128d{{0.0, 0.0}};
}

SSE2VMX_FORCEINLINE __m128 _mm_set_ps(float e3, float e2, float e1, float e0) noexcept
{
    return (__m128){e0, e1, e2, e3};
}

SSE2VMX_FORCEINLINE __m128 _mm_setr_ps(float e0, float e1, float e2, float e3) noexcept
{
    return (__m128){e0, e1, e2, e3};
}

SSE2VMX_FORCEINLINE __m128 _mm_set1_ps(float a) noexcept
{
    return (__m128){a, a, a, a};
}

SSE2VMX_FORCEINLINE __m128 _mm_set_ps1(float a) noexcept
{
    return _mm_set1_ps(a);
}

SSE2VMX_FORCEINLINE __m128 _mm_set_ss(float a) noexcept
{
    return (__m128){a, 0.0f, 0.0f, 0.0f};
}

SSE2VMX_FORCEINLINE __m128d _mm_set_pd(double e1, double e0) noexcept
{
    return __m128d{{e0, e1}};
}

SSE2VMX_FORCEINLINE __m128d _mm_setr_pd(double e0, double e1) noexcept
{
    return __m128d{{e0, e1}};
}

SSE2VMX_FORCEINLINE __m128d _mm_set1_pd(double a) noexcept
{
    return __m128d{{a, a}};
}

SSE2VMX_FORCEINLINE __m128d _mm_set_sd(double a) noexcept
{
    return __m128d{{a, 0.0}};
}

SSE2VMX_FORCEINLINE __m128i _mm_set_epi32(int e3, int e2, int e1, int e0) noexcept
{
    return (__m128i){
        static_cast<unsigned int>(e0),
        static_cast<unsigned int>(e1),
        static_cast<unsigned int>(e2),
        static_cast<unsigned int>(e3)
    };
}

SSE2VMX_FORCEINLINE __m128i _mm_setr_epi32(int e0, int e1, int e2, int e3) noexcept
{
    return _mm_set_epi32(e3, e2, e1, e0);
}

SSE2VMX_FORCEINLINE __m128i _mm_set1_epi32(int a) noexcept
{
    const unsigned int u = static_cast<unsigned int>(a);
    return (__m128i){u, u, u, u};
}

// Logical halfword h maps to physical halfword (h ^ 1).
SSE2VMX_FORCEINLINE __m128i _mm_set_epi16(short e7, short e6, short e5, short e4,
                                          short e3, short e2, short e1, short e0) noexcept
{
    return (__m128i)(__vector unsigned short){
        static_cast<unsigned short>(e1), static_cast<unsigned short>(e0),
        static_cast<unsigned short>(e3), static_cast<unsigned short>(e2),
        static_cast<unsigned short>(e5), static_cast<unsigned short>(e4),
        static_cast<unsigned short>(e7), static_cast<unsigned short>(e6)
    };
}

SSE2VMX_FORCEINLINE __m128i _mm_setr_epi16(short e0, short e1, short e2, short e3,
                                           short e4, short e5, short e6, short e7) noexcept
{
    return _mm_set_epi16(e7, e6, e5, e4, e3, e2, e1, e0);
}

SSE2VMX_FORCEINLINE __m128i _mm_set1_epi16(short a) noexcept
{
    const unsigned short u = static_cast<unsigned short>(a);
    return (__m128i)(__vector unsigned short){u, u, u, u, u, u, u, u};
}

// Logical byte b maps to physical byte (b ^ 3).
SSE2VMX_FORCEINLINE __m128i _mm_set_epi8(char e15, char e14, char e13, char e12,
                                         char e11, char e10, char e9,  char e8,
                                         char e7,  char e6,  char e5,  char e4,
                                         char e3,  char e2,  char e1,  char e0) noexcept
{
    return (__m128i)(__vector unsigned char){
        static_cast<unsigned char>(e3),  static_cast<unsigned char>(e2),
        static_cast<unsigned char>(e1),  static_cast<unsigned char>(e0),
        static_cast<unsigned char>(e7),  static_cast<unsigned char>(e6),
        static_cast<unsigned char>(e5),  static_cast<unsigned char>(e4),
        static_cast<unsigned char>(e11), static_cast<unsigned char>(e10),
        static_cast<unsigned char>(e9),  static_cast<unsigned char>(e8),
        static_cast<unsigned char>(e15), static_cast<unsigned char>(e14),
        static_cast<unsigned char>(e13), static_cast<unsigned char>(e12)
    };
}

SSE2VMX_FORCEINLINE __m128i _mm_setr_epi8(char e0,  char e1,  char e2,  char e3,
                                          char e4,  char e5,  char e6,  char e7,
                                          char e8,  char e9,  char e10, char e11,
                                          char e12, char e13, char e14, char e15) noexcept
{
    return _mm_set_epi8(e15, e14, e13, e12, e11, e10, e9, e8,
                        e7,  e6,  e5,  e4,  e3,  e2,  e1, e0);
}

SSE2VMX_FORCEINLINE __m128i _mm_set1_epi8(char a) noexcept
{
    const unsigned char u = static_cast<unsigned char>(a);
    return (__m128i)(__vector unsigned char){
        u, u, u, u, u, u, u, u, u, u, u, u, u, u, u, u
    };
}

SSE2VMX_FORCEINLINE __m128i _mm_set_epi64x(long long e1, long long e0) noexcept
{
    const uint64_t u0 = static_cast<uint64_t>(e0);
    const uint64_t u1 = static_cast<uint64_t>(e1);
    return (__m128i){
        static_cast<unsigned int>(u0 & 0xFFFFFFFFull),
        static_cast<unsigned int>(u0 >> 32u),
        static_cast<unsigned int>(u1 & 0xFFFFFFFFull),
        static_cast<unsigned int>(u1 >> 32u)
    };
}

SSE2VMX_FORCEINLINE __m128i _mm_set1_epi64x(long long a) noexcept
{
    return _mm_set_epi64x(a, a);
}

// =============================================================================
// Memory Loads & Stores (Host-Endian [w0, w1, w2, w3] / [f0, f1, f2, f3])
// =============================================================================

SSE2VMX_FORCEINLINE __m128 _mm_loadu_ps(const float *mem_addr) noexcept
{
    if (__builtin_expect((reinterpret_cast<uintptr_t>(mem_addr) & 15u) == 0u, 1))
    {
        return vec_ld(0, mem_addr);
    }
    const unsigned char *p = reinterpret_cast<const unsigned char *>(mem_addr);
    const __vector unsigned char v0 = vec_ld(0, p);
    const __vector unsigned char v1 = vec_ld(15, p);
    const __vector unsigned char mask = vec_lvsl(0, p);
    return (__m128)vec_perm(v0, v1, mask);
}

SSE2VMX_FORCEINLINE __m128 _mm_load_ps(const float *mem_addr) noexcept
{
    return _mm_loadu_ps(mem_addr);
}

SSE2VMX_FORCEINLINE __m128 _mm_load_ss(const float *mem_addr) noexcept
{
    float v = 0.0f;
    std::memcpy(&v, mem_addr, sizeof(v));
    return _mm_set_ss(v);
}

SSE2VMX_FORCEINLINE void _mm_storeu_ps(float *mem_addr, __m128 a) noexcept
{
    if (__builtin_expect((reinterpret_cast<uintptr_t>(mem_addr) & 15u) == 0u, 1))
    {
        vec_st(a, 0, mem_addr);
        return;
    }
    std::memcpy(mem_addr, &a, 16u);
}

SSE2VMX_FORCEINLINE void _mm_store_ps(float *mem_addr, __m128 a) noexcept
{
    _mm_storeu_ps(mem_addr, a);
}

SSE2VMX_FORCEINLINE void _mm_store_ss(float *mem_addr, __m128 a) noexcept
{
    const float v = vec_extract(a, 0);
    std::memcpy(mem_addr, &v, sizeof(v));
}

SSE2VMX_FORCEINLINE __m128i _mm_loadu_si128(const __m128i *mem_addr) noexcept
{
    if (__builtin_expect((reinterpret_cast<uintptr_t>(mem_addr) & 15u) == 0u, 1))
    {
        return vec_ld(0, reinterpret_cast<const unsigned int *>(mem_addr));
    }
    const unsigned char *p = reinterpret_cast<const unsigned char *>(mem_addr);
    const __vector unsigned char v0 = vec_ld(0, p);
    const __vector unsigned char v1 = vec_ld(15, p);
    const __vector unsigned char mask = vec_lvsl(0, p);
    return (__m128i)vec_perm(v0, v1, mask);
}

SSE2VMX_FORCEINLINE __m128i _mm_load_si128(const __m128i *mem_addr) noexcept
{
    return _mm_loadu_si128(mem_addr);
}

SSE2VMX_FORCEINLINE void _mm_storeu_si128(__m128i *mem_addr, __m128i a) noexcept
{
    if (__builtin_expect((reinterpret_cast<uintptr_t>(mem_addr) & 15u) == 0u, 1))
    {
        vec_st(a, 0, reinterpret_cast<unsigned int *>(mem_addr));
        return;
    }
    std::memcpy(mem_addr, &a, 16u);
}

SSE2VMX_FORCEINLINE void _mm_store_si128(__m128i *mem_addr, __m128i a) noexcept
{
    _mm_storeu_si128(mem_addr, a);
}

SSE2VMX_FORCEINLINE __m128i _mm_loadl_epi64(const __m128i *mem_addr) noexcept
{
    uint64_t lo = 0;
    std::memcpy(&lo, mem_addr, sizeof(lo));
    return _mm_set_epi64x(0ll, static_cast<long long>(lo));
}

SSE2VMX_FORCEINLINE __m128i _mm_loadu_si64(const void *mem_addr) noexcept
{
    uint64_t lo = 0;
    std::memcpy(&lo, mem_addr, sizeof(lo));
    return _mm_set_epi64x(0ll, static_cast<long long>(lo));
}

SSE2VMX_FORCEINLINE void _mm_storel_epi64(__m128i *mem_addr, __m128i a) noexcept
{
    alignas(16) uint32_t w[4];
    vec_st(a, 0, w);
    const uint64_t lo = static_cast<uint64_t>(w[0]) | (static_cast<uint64_t>(w[1]) << 32u);
    std::memcpy(mem_addr, &lo, sizeof(lo));
}

SSE2VMX_FORCEINLINE void _mm_storeu_si64(void *mem_addr, __m128i a) noexcept
{
    _mm_storel_epi64(reinterpret_cast<__m128i *>(mem_addr), a);
}

SSE2VMX_FORCEINLINE __m128d _mm_loadu_pd(const double *mem_addr) noexcept
{
    __m128d out;
    std::memcpy(out.d, mem_addr, 16u);
    return out;
}

SSE2VMX_FORCEINLINE __m128d _mm_load_pd(const double *mem_addr) noexcept
{
    return _mm_loadu_pd(mem_addr);
}

SSE2VMX_FORCEINLINE __m128d _mm_load_sd(const double *mem_addr) noexcept
{
    double v = 0.0;
    std::memcpy(&v, mem_addr, sizeof(v));
    return _mm_set_sd(v);
}

SSE2VMX_FORCEINLINE void _mm_storeu_pd(double *mem_addr, __m128d a) noexcept
{
    std::memcpy(mem_addr, a.d, 16u);
}

SSE2VMX_FORCEINLINE void _mm_store_pd(double *mem_addr, __m128d a) noexcept
{
    _mm_storeu_pd(mem_addr, a);
}

SSE2VMX_FORCEINLINE void _mm_store_sd(double *mem_addr, __m128d a) noexcept
{
    std::memcpy(mem_addr, &a.d[0], sizeof(double));
}

// =============================================================================
// Scalar Extract / Insert / Move
// =============================================================================

SSE2VMX_FORCEINLINE float _mm_cvtss_f32(__m128 a) noexcept
{
    return vec_extract(a, 0);
}

SSE2VMX_FORCEINLINE double _mm_cvtsd_f64(__m128d a) noexcept
{
    return a.d[0];
}

// SSE4.1 _mm_extract_ps returns the 32-bit float bit-pattern as an int.
SSE2VMX_FORCEINLINE int _mm_extract_ps(__m128 a, int imm8) noexcept
{
    return static_cast<int>(vec_extract((__vector unsigned int)a, imm8 & 3));
}

SSE2VMX_FORCEINLINE int _mm_cvtsi128_si32(__m128i a) noexcept
{
    return static_cast<int>(vec_extract(a, 0));
}

SSE2VMX_FORCEINLINE __m128i _mm_cvtsi32_si128(int a) noexcept
{
    return _mm_set_epi32(0, 0, 0, a);
}

SSE2VMX_FORCEINLINE long long _mm_cvtsi128_si64(__m128i a) noexcept
{
    alignas(16) uint32_t w[4];
    vec_st(a, 0, w);
    return static_cast<long long>(
        static_cast<uint64_t>(w[0]) | (static_cast<uint64_t>(w[1]) << 32u));
}

SSE2VMX_FORCEINLINE __m128i _mm_cvtsi64_si128(long long a) noexcept
{
    return _mm_set_epi64x(0ll, a);
}

SSE2VMX_FORCEINLINE int _mm_extract_epi8(__m128i a, int imm8) noexcept
{
    return static_cast<int>(vec_extract((__vector unsigned char)a, (imm8 & 15) ^ 3));
}

SSE2VMX_FORCEINLINE __m128i _mm_insert_epi8(__m128i a, int i, int imm8) noexcept
{
    return (__m128i)vec_insert(
        static_cast<unsigned char>(i), (__vector unsigned char)a, (imm8 & 15) ^ 3);
}

SSE2VMX_FORCEINLINE int _mm_extract_epi16(__m128i a, int imm8) noexcept
{
    return static_cast<int>(vec_extract((__vector unsigned short)a, (imm8 & 7) ^ 1));
}

SSE2VMX_FORCEINLINE __m128i _mm_insert_epi16(__m128i a, int i, int imm8) noexcept
{
    return (__m128i)vec_insert(
        static_cast<unsigned short>(i), (__vector unsigned short)a, (imm8 & 7) ^ 1);
}

SSE2VMX_FORCEINLINE int _mm_extract_epi32(__m128i a, int imm8) noexcept
{
    return static_cast<int>(vec_extract(a, imm8 & 3));
}

SSE2VMX_FORCEINLINE __m128i _mm_insert_epi32(__m128i a, int i, int imm8) noexcept
{
    return vec_insert(static_cast<unsigned int>(i), a, imm8 & 3);
}

SSE2VMX_FORCEINLINE long long _mm_extract_epi64(__m128i a, int imm8) noexcept
{
    alignas(16) uint32_t w[4];
    vec_st(a, 0, w);
    if ((imm8 & 1) == 0)
    {
        return static_cast<long long>(
            static_cast<uint64_t>(w[0]) | (static_cast<uint64_t>(w[1]) << 32u));
    }
    return static_cast<long long>(
        static_cast<uint64_t>(w[2]) | (static_cast<uint64_t>(w[3]) << 32u));
}

SSE2VMX_FORCEINLINE __m128i _mm_insert_epi64(__m128i a, long long i, int imm8) noexcept
{
    const uint64_t u = static_cast<uint64_t>(i);
    const unsigned int lo = static_cast<unsigned int>(u & 0xFFFFFFFFull);
    const unsigned int hi = static_cast<unsigned int>(u >> 32u);
    if ((imm8 & 1) == 0)
    {
        a = vec_insert(lo, a, 0);
        return vec_insert(hi, a, 1);
    }
    a = vec_insert(lo, a, 2);
    return vec_insert(hi, a, 3);
}

// =============================================================================
// Floating-Point Single-Precision (PS / SS) Arithmetic, Bitwise, Compare, Convert
// =============================================================================

SSE2VMX_FORCEINLINE __m128 _mm_add_ps(__m128 a, __m128 b) noexcept
{
    return vec_add(a, b);
}

SSE2VMX_FORCEINLINE __m128 _mm_sub_ps(__m128 a, __m128 b) noexcept
{
    return vec_sub(a, b);
}

SSE2VMX_FORCEINLINE __m128 _mm_mul_ps(__m128 a, __m128 b) noexcept
{
    const __m128 neg_zero = {-0.0f, -0.0f, -0.0f, -0.0f};
    return vec_madd(a, b, neg_zero);
}

SSE2VMX_FORCEINLINE __m128 _mm_div_ps(__m128 a, __m128 b) noexcept
{
    alignas(16) float fa[4], fb[4];
    vec_st(a, 0, fa);
    vec_st(b, 0, fb);
    return (__m128){fa[0] / fb[0], fa[1] / fb[1], fa[2] / fb[2], fa[3] / fb[3]};
}

SSE2VMX_FORCEINLINE __m128 _mm_sqrt_ps(__m128 a) noexcept
{
    alignas(16) float fa[4];
    vec_st(a, 0, fa);
    return (__m128){std::sqrt(fa[0]), std::sqrt(fa[1]), std::sqrt(fa[2]), std::sqrt(fa[3])};
}

SSE2VMX_FORCEINLINE __m128 _mm_rcp_ps(__m128 a) noexcept
{
    return vec_re(a);
}

SSE2VMX_FORCEINLINE __m128 _mm_rsqrt_ps(__m128 a) noexcept
{
    return vec_rsqrte(a);
}

// SSE exact semantics: (a < b) ? a : b (handles NaN and +0/-0 identically to SSE).
SSE2VMX_FORCEINLINE __m128 _mm_min_ps(__m128 a, __m128 b) noexcept
{
    return vec_sel(b, a, vec_cmplt(a, b));
}

// SSE exact semantics: (a > b) ? a : b (handles NaN and +0/-0 identically to SSE).
SSE2VMX_FORCEINLINE __m128 _mm_max_ps(__m128 a, __m128 b) noexcept
{
    return vec_sel(b, a, vec_cmpgt(a, b));
}

SSE2VMX_FORCEINLINE __m128 _mm_add_ss(__m128 a, __m128 b) noexcept
{
    return vec_insert(vec_extract(a, 0) + vec_extract(b, 0), a, 0);
}

SSE2VMX_FORCEINLINE __m128 _mm_sub_ss(__m128 a, __m128 b) noexcept
{
    return vec_insert(vec_extract(a, 0) - vec_extract(b, 0), a, 0);
}

SSE2VMX_FORCEINLINE __m128 _mm_mul_ss(__m128 a, __m128 b) noexcept
{
    return vec_insert(vec_extract(a, 0) * vec_extract(b, 0), a, 0);
}

SSE2VMX_FORCEINLINE __m128 _mm_div_ss(__m128 a, __m128 b) noexcept
{
    return vec_insert(vec_extract(a, 0) / vec_extract(b, 0), a, 0);
}

SSE2VMX_FORCEINLINE __m128 _mm_sqrt_ss(__m128 a) noexcept
{
    return vec_insert(std::sqrt(vec_extract(a, 0)), a, 0);
}

SSE2VMX_FORCEINLINE __m128 _mm_rsqrt_ss(__m128 a) noexcept
{
    return vec_insert(1.0f / std::sqrt(vec_extract(a, 0)), a, 0);
}

SSE2VMX_FORCEINLINE __m128 _mm_min_ss(__m128 a, __m128 b) noexcept
{
    const float fa = vec_extract(a, 0);
    const float fb = vec_extract(b, 0);
    return vec_insert((fa < fb) ? fa : fb, a, 0);
}

SSE2VMX_FORCEINLINE __m128 _mm_max_ss(__m128 a, __m128 b) noexcept
{
    const float fa = vec_extract(a, 0);
    const float fb = vec_extract(b, 0);
    return vec_insert((fa > fb) ? fa : fb, a, 0);
}

SSE2VMX_FORCEINLINE __m128 _mm_and_ps(__m128 a, __m128 b) noexcept
{
    return vec_and(a, b);
}

SSE2VMX_FORCEINLINE __m128 _mm_or_ps(__m128 a, __m128 b) noexcept
{
    return vec_or(a, b);
}

SSE2VMX_FORCEINLINE __m128 _mm_xor_ps(__m128 a, __m128 b) noexcept
{
    return vec_xor(a, b);
}

// SSE _mm_andnot_ps(a, b) = (~a) & b == AltiVec vec_andc(b, a).
SSE2VMX_FORCEINLINE __m128 _mm_andnot_ps(__m128 a, __m128 b) noexcept
{
    return vec_andc(b, a);
}

SSE2VMX_FORCEINLINE __m128 _mm_cmpeq_ps(__m128 a, __m128 b) noexcept
{
    return (__m128)vec_cmpeq(a, b);
}

SSE2VMX_FORCEINLINE __m128 _mm_cmplt_ps(__m128 a, __m128 b) noexcept
{
    return (__m128)vec_cmplt(a, b);
}

SSE2VMX_FORCEINLINE __m128 _mm_cmple_ps(__m128 a, __m128 b) noexcept
{
    return (__m128)vec_cmple(a, b);
}

SSE2VMX_FORCEINLINE __m128 _mm_cmpgt_ps(__m128 a, __m128 b) noexcept
{
    return (__m128)vec_cmpgt(a, b);
}

SSE2VMX_FORCEINLINE __m128 _mm_cmpge_ps(__m128 a, __m128 b) noexcept
{
    return (__m128)vec_cmpge(a, b);
}

SSE2VMX_FORCEINLINE __m128 _mm_cmpneq_ps(__m128 a, __m128 b) noexcept
{
    const __vector __bool int eq = vec_cmpeq(a, b);
    return (__m128)vec_nor(eq, eq);
}

SSE2VMX_FORCEINLINE __m128 _mm_cmpnlt_ps(__m128 a, __m128 b) noexcept
{
    const __vector __bool int lt = vec_cmplt(a, b);
    return (__m128)vec_nor(lt, lt);
}

SSE2VMX_FORCEINLINE __m128 _mm_cmpnle_ps(__m128 a, __m128 b) noexcept
{
    const __vector __bool int le = vec_cmple(a, b);
    return (__m128)vec_nor(le, le);
}

SSE2VMX_FORCEINLINE __m128 _mm_cmpngt_ps(__m128 a, __m128 b) noexcept
{
    const __vector __bool int gt = vec_cmpgt(a, b);
    return (__m128)vec_nor(gt, gt);
}

SSE2VMX_FORCEINLINE __m128 _mm_cmpnge_ps(__m128 a, __m128 b) noexcept
{
    const __vector __bool int ge = vec_cmpge(a, b);
    return (__m128)vec_nor(ge, ge);
}

SSE2VMX_FORCEINLINE __m128 _mm_cmpord_ps(__m128 a, __m128 b) noexcept
{
    return (__m128)vec_and(vec_cmpeq(a, a), vec_cmpeq(b, b));
}

SSE2VMX_FORCEINLINE __m128 _mm_cmpunord_ps(__m128 a, __m128 b) noexcept
{
    const __vector __bool int ord = vec_and(vec_cmpeq(a, a), vec_cmpeq(b, b));
    return (__m128)vec_nor(ord, ord);
}

SSE2VMX_FORCEINLINE __m128 _mm_cmpeq_ss(__m128 a, __m128 b) noexcept
{
    const uint32_t m = (vec_extract(a, 0) == vec_extract(b, 0)) ? 0xFFFFFFFFu : 0u;
    return (__m128)vec_insert(m, (__vector unsigned int)a, 0);
}

SSE2VMX_FORCEINLINE __m128 _mm_cmplt_ss(__m128 a, __m128 b) noexcept
{
    const uint32_t m = (vec_extract(a, 0) < vec_extract(b, 0)) ? 0xFFFFFFFFu : 0u;
    return (__m128)vec_insert(m, (__vector unsigned int)a, 0);
}

SSE2VMX_FORCEINLINE __m128 _mm_cmple_ss(__m128 a, __m128 b) noexcept
{
    const uint32_t m = (vec_extract(a, 0) <= vec_extract(b, 0)) ? 0xFFFFFFFFu : 0u;
    return (__m128)vec_insert(m, (__vector unsigned int)a, 0);
}

SSE2VMX_FORCEINLINE __m128 _mm_cmpgt_ss(__m128 a, __m128 b) noexcept
{
    const uint32_t m = (vec_extract(a, 0) > vec_extract(b, 0)) ? 0xFFFFFFFFu : 0u;
    return (__m128)vec_insert(m, (__vector unsigned int)a, 0);
}

SSE2VMX_FORCEINLINE __m128 _mm_cmpge_ss(__m128 a, __m128 b) noexcept
{
    const uint32_t m = (vec_extract(a, 0) >= vec_extract(b, 0)) ? 0xFFFFFFFFu : 0u;
    return (__m128)vec_insert(m, (__vector unsigned int)a, 0);
}

// SSE2 CVTTPS2DQ: truncate float -> int32; out-of-range / NaN yields 0x80000000 (INT32_MIN).
SSE2VMX_FORCEINLINE __m128i _mm_cvttps_epi32(__m128 a) noexcept
{
    const __vector signed int truncated = vec_cts(a, 0);
    const __m128 lo_bound = {-2147483648.0f, -2147483648.0f, -2147483648.0f, -2147483648.0f};
    const __m128 hi_bound = { 2147483648.0f,  2147483648.0f,  2147483648.0f,  2147483648.0f};
    const __vector __bool int in_range = vec_and(vec_cmpge(a, lo_bound), vec_cmplt(a, hi_bound));
    const __vector signed int indef = {
        static_cast<int>(0x80000000u), static_cast<int>(0x80000000u),
        static_cast<int>(0x80000000u), static_cast<int>(0x80000000u)
    };
    return (__m128i)vec_sel(indef, truncated, in_range);
}

SSE2VMX_FORCEINLINE __m128i _mm_cvtps_epi32(__m128 a) noexcept
{
    return _mm_cvttps_epi32(vec_round(a));
}

SSE2VMX_FORCEINLINE __m128 _mm_cvtepi32_ps(__m128i a) noexcept
{
    return vec_ctf((__vector signed int)a, 0);
}

SSE2VMX_FORCEINLINE __m128 _mm_shuffle_ps(__m128 a, __m128 b, int imm8) noexcept
{
    const unsigned char b0 = static_cast<unsigned char>((imm8 & 3) * 4);
    const unsigned char b1 = static_cast<unsigned char>(((imm8 >> 2) & 3) * 4);
    const unsigned char b2 = static_cast<unsigned char>(16 + (((imm8 >> 4) & 3) * 4));
    const unsigned char b3 = static_cast<unsigned char>(16 + (((imm8 >> 6) & 3) * 4));
    const __vector unsigned char perm = {
        b0, static_cast<unsigned char>(b0 + 1), static_cast<unsigned char>(b0 + 2), static_cast<unsigned char>(b0 + 3),
        b1, static_cast<unsigned char>(b1 + 1), static_cast<unsigned char>(b1 + 2), static_cast<unsigned char>(b1 + 3),
        b2, static_cast<unsigned char>(b2 + 1), static_cast<unsigned char>(b2 + 2), static_cast<unsigned char>(b2 + 3),
        b3, static_cast<unsigned char>(b3 + 1), static_cast<unsigned char>(b3 + 2), static_cast<unsigned char>(b3 + 3)
    };
    return vec_perm(a, b, perm);
}

// SSE4.1 _mm_blendv_ps: selects lane from b if sign bit (bit 31) of mask lane is 1, else a.
SSE2VMX_FORCEINLINE __m128 _mm_blendv_ps(__m128 a, __m128 b, __m128 mask) noexcept
{
    const __vector __bool int sel = vec_cmplt((__vector signed int)mask, vec_splat_s32(0));
    return vec_sel(a, b, sel);
}

SSE2VMX_FORCEINLINE __m128 _mm_movehl_ps(__m128 a, __m128 b) noexcept
{
    const __vector unsigned char perm = {
        24, 25, 26, 27,  28, 29, 30, 31,  8, 9, 10, 11,  12, 13, 14, 15
    };
    return vec_perm(a, b, perm);
}

SSE2VMX_FORCEINLINE __m128 _mm_movelh_ps(__m128 a, __m128 b) noexcept
{
    const __vector unsigned char perm = {
        0, 1, 2, 3,  4, 5, 6, 7,  16, 17, 18, 19,  20, 21, 22, 23
    };
    return vec_perm(a, b, perm);
}

SSE2VMX_FORCEINLINE __m128 _mm_move_ss(__m128 a, __m128 b) noexcept
{
    return vec_insert(vec_extract(b, 0), a, 0);
}

SSE2VMX_FORCEINLINE __m128 _mm_unpacklo_ps(__m128 a, __m128 b) noexcept
{
    return vec_mergeh(a, b);
}

SSE2VMX_FORCEINLINE __m128 _mm_unpackhi_ps(__m128 a, __m128 b) noexcept
{
    return vec_mergel(a, b);
}

SSE2VMX_FORCEINLINE int _mm_movemask_ps(__m128 a) noexcept
{
    const __vector unsigned int s31 = {31u, 31u, 31u, 31u};
    const __vector unsigned int shifts = {0u, 1u, 2u, 3u};
    __vector unsigned int bits = vec_sr((__vector unsigned int)a, s31);
    bits = vec_sl(bits, shifts);
    bits = vec_or(bits, vec_sld(bits, bits, 8));
    bits = vec_or(bits, vec_sld(bits, bits, 4));
    return static_cast<int>(vec_extract(bits, 0));
}

// =============================================================================
// Floating-Point Double-Precision (PD / SD) Operations (Hardware PPU FPU)
// =============================================================================

SSE2VMX_FORCEINLINE __m128d _mm_cvtps_pd(__m128 a) noexcept
{
    alignas(16) float f[4];
    vec_st(a, 0, f);
    return __m128d{{static_cast<double>(f[0]), static_cast<double>(f[1])}};
}

SSE2VMX_FORCEINLINE __m128 _mm_cvtpd_ps(__m128d a) noexcept
{
    return (__m128){static_cast<float>(a.d[0]), static_cast<float>(a.d[1]), 0.0f, 0.0f};
}

SSE2VMX_FORCEINLINE __m128d _mm_add_pd(__m128d a, __m128d b) noexcept
{
    return __m128d{{a.d[0] + b.d[0], a.d[1] + b.d[1]}};
}

SSE2VMX_FORCEINLINE __m128d _mm_sub_pd(__m128d a, __m128d b) noexcept
{
    return __m128d{{a.d[0] - b.d[0], a.d[1] - b.d[1]}};
}

SSE2VMX_FORCEINLINE __m128d _mm_mul_pd(__m128d a, __m128d b) noexcept
{
    return __m128d{{a.d[0] * b.d[0], a.d[1] * b.d[1]}};
}

SSE2VMX_FORCEINLINE __m128d _mm_div_pd(__m128d a, __m128d b) noexcept
{
    return __m128d{{a.d[0] / b.d[0], a.d[1] / b.d[1]}};
}

SSE2VMX_FORCEINLINE __m128d _mm_min_pd(__m128d a, __m128d b) noexcept
{
    return __m128d{{(a.d[0] < b.d[0]) ? a.d[0] : b.d[0], (a.d[1] < b.d[1]) ? a.d[1] : b.d[1]}};
}

SSE2VMX_FORCEINLINE __m128d _mm_max_pd(__m128d a, __m128d b) noexcept
{
    return __m128d{{(a.d[0] > b.d[0]) ? a.d[0] : b.d[0], (a.d[1] > b.d[1]) ? a.d[1] : b.d[1]}};
}

SSE2VMX_FORCEINLINE __m128d _mm_and_pd(__m128d a, __m128d b) noexcept
{
    const uint64_t r0 = sse2vmx_detail::f64_to_u64(a.d[0]) & sse2vmx_detail::f64_to_u64(b.d[0]);
    const uint64_t r1 = sse2vmx_detail::f64_to_u64(a.d[1]) & sse2vmx_detail::f64_to_u64(b.d[1]);
    return __m128d{{sse2vmx_detail::u64_to_f64(r0), sse2vmx_detail::u64_to_f64(r1)}};
}

SSE2VMX_FORCEINLINE __m128d _mm_or_pd(__m128d a, __m128d b) noexcept
{
    const uint64_t r0 = sse2vmx_detail::f64_to_u64(a.d[0]) | sse2vmx_detail::f64_to_u64(b.d[0]);
    const uint64_t r1 = sse2vmx_detail::f64_to_u64(a.d[1]) | sse2vmx_detail::f64_to_u64(b.d[1]);
    return __m128d{{sse2vmx_detail::u64_to_f64(r0), sse2vmx_detail::u64_to_f64(r1)}};
}

SSE2VMX_FORCEINLINE __m128d _mm_xor_pd(__m128d a, __m128d b) noexcept
{
    const uint64_t r0 = sse2vmx_detail::f64_to_u64(a.d[0]) ^ sse2vmx_detail::f64_to_u64(b.d[0]);
    const uint64_t r1 = sse2vmx_detail::f64_to_u64(a.d[1]) ^ sse2vmx_detail::f64_to_u64(b.d[1]);
    return __m128d{{sse2vmx_detail::u64_to_f64(r0), sse2vmx_detail::u64_to_f64(r1)}};
}

SSE2VMX_FORCEINLINE __m128d _mm_andnot_pd(__m128d a, __m128d b) noexcept
{
    const uint64_t r0 = (~sse2vmx_detail::f64_to_u64(a.d[0])) & sse2vmx_detail::f64_to_u64(b.d[0]);
    const uint64_t r1 = (~sse2vmx_detail::f64_to_u64(a.d[1])) & sse2vmx_detail::f64_to_u64(b.d[1]);
    return __m128d{{sse2vmx_detail::u64_to_f64(r0), sse2vmx_detail::u64_to_f64(r1)}};
}

SSE2VMX_FORCEINLINE __m128d _mm_cmpeq_pd(__m128d a, __m128d b) noexcept
{
    return __m128d{{
        sse2vmx_detail::u64_to_f64((a.d[0] == b.d[0]) ? 0xFFFFFFFFFFFFFFFFull : 0ull),
        sse2vmx_detail::u64_to_f64((a.d[1] == b.d[1]) ? 0xFFFFFFFFFFFFFFFFull : 0ull)
    }};
}

SSE2VMX_FORCEINLINE __m128d _mm_cmplt_pd(__m128d a, __m128d b) noexcept
{
    return __m128d{{
        sse2vmx_detail::u64_to_f64((a.d[0] < b.d[0]) ? 0xFFFFFFFFFFFFFFFFull : 0ull),
        sse2vmx_detail::u64_to_f64((a.d[1] < b.d[1]) ? 0xFFFFFFFFFFFFFFFFull : 0ull)
    }};
}

SSE2VMX_FORCEINLINE __m128d _mm_cmple_pd(__m128d a, __m128d b) noexcept
{
    return __m128d{{
        sse2vmx_detail::u64_to_f64((a.d[0] <= b.d[0]) ? 0xFFFFFFFFFFFFFFFFull : 0ull),
        sse2vmx_detail::u64_to_f64((a.d[1] <= b.d[1]) ? 0xFFFFFFFFFFFFFFFFull : 0ull)
    }};
}

SSE2VMX_FORCEINLINE __m128d _mm_cmpgt_pd(__m128d a, __m128d b) noexcept
{
    return __m128d{{
        sse2vmx_detail::u64_to_f64((a.d[0] > b.d[0]) ? 0xFFFFFFFFFFFFFFFFull : 0ull),
        sse2vmx_detail::u64_to_f64((a.d[1] > b.d[1]) ? 0xFFFFFFFFFFFFFFFFull : 0ull)
    }};
}

SSE2VMX_FORCEINLINE __m128d _mm_cmpge_pd(__m128d a, __m128d b) noexcept
{
    return __m128d{{
        sse2vmx_detail::u64_to_f64((a.d[0] >= b.d[0]) ? 0xFFFFFFFFFFFFFFFFull : 0ull),
        sse2vmx_detail::u64_to_f64((a.d[1] >= b.d[1]) ? 0xFFFFFFFFFFFFFFFFull : 0ull)
    }};
}

SSE2VMX_FORCEINLINE __m128d _mm_cmpneq_pd(__m128d a, __m128d b) noexcept
{
    return __m128d{{
        sse2vmx_detail::u64_to_f64(!(a.d[0] == b.d[0]) ? 0xFFFFFFFFFFFFFFFFull : 0ull),
        sse2vmx_detail::u64_to_f64(!(a.d[1] == b.d[1]) ? 0xFFFFFFFFFFFFFFFFull : 0ull)
    }};
}

SSE2VMX_FORCEINLINE __m128d _mm_unpacklo_pd(__m128d a, __m128d b) noexcept
{
    __m128d out;
    std::memcpy(&out.d[0], &a.d[0], sizeof(double));
    std::memcpy(&out.d[1], &b.d[0], sizeof(double));
    return out;
}

SSE2VMX_FORCEINLINE __m128d _mm_unpackhi_pd(__m128d a, __m128d b) noexcept
{
    __m128d out;
    std::memcpy(&out.d[0], &a.d[1], sizeof(double));
    std::memcpy(&out.d[1], &b.d[1], sizeof(double));
    return out;
}

// SSE2 _mm_move_sd(a, b): low 64 bits from b, high 64 bits from a (bit-exact).
SSE2VMX_FORCEINLINE __m128d _mm_move_sd(__m128d a, __m128d b) noexcept
{
    __m128d out;
    std::memcpy(&out.d[0], &b.d[0], sizeof(double));
    std::memcpy(&out.d[1], &a.d[1], sizeof(double));
    return out;
}

SSE2VMX_FORCEINLINE int _mm_movemask_pd(__m128d a) noexcept
{
    const uint64_t b0 = sse2vmx_detail::f64_to_u64(a.d[0]) >> 63u;
    const uint64_t b1 = sse2vmx_detail::f64_to_u64(a.d[1]) >> 63u;
    return static_cast<int>(b0 | (b1 << 1u));
}

// =============================================================================
// Integer Bitwise Operations
// =============================================================================

SSE2VMX_FORCEINLINE __m128i _mm_and_si128(__m128i a, __m128i b) noexcept
{
    return vec_and(a, b);
}

SSE2VMX_FORCEINLINE __m128i _mm_or_si128(__m128i a, __m128i b) noexcept
{
    return vec_or(a, b);
}

SSE2VMX_FORCEINLINE __m128i _mm_xor_si128(__m128i a, __m128i b) noexcept
{
    return vec_xor(a, b);
}

// SSE _mm_andnot_si128(a, b) = (~a) & b == AltiVec vec_andc(b, a).
SSE2VMX_FORCEINLINE __m128i _mm_andnot_si128(__m128i a, __m128i b) noexcept
{
    return vec_andc(b, a);
}

SSE2VMX_FORCEINLINE int _mm_testz_si128(__m128i a, __m128i b) noexcept
{
    return vec_all_eq(vec_and(a, b), vec_splat_u32(0));
}

// =============================================================================
// Integer Arithmetic (8 / 16 / 32 / 64-bit, Wrapping & Saturating)
// =============================================================================

SSE2VMX_FORCEINLINE __m128i _mm_add_epi8(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_add((__vector unsigned char)a, (__vector unsigned char)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_sub_epi8(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_sub((__vector unsigned char)a, (__vector unsigned char)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_adds_epi8(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_adds((__vector signed char)a, (__vector signed char)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_subs_epi8(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_subs((__vector signed char)a, (__vector signed char)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_adds_epu8(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_adds((__vector unsigned char)a, (__vector unsigned char)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_subs_epu8(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_subs((__vector unsigned char)a, (__vector unsigned char)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_add_epi16(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_add((__vector unsigned short)a, (__vector unsigned short)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_sub_epi16(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_sub((__vector unsigned short)a, (__vector unsigned short)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_adds_epi16(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_adds((__vector signed short)a, (__vector signed short)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_subs_epi16(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_subs((__vector signed short)a, (__vector signed short)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_adds_epu16(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_adds((__vector unsigned short)a, (__vector unsigned short)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_subs_epu16(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_subs((__vector unsigned short)a, (__vector unsigned short)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_add_epi32(__m128i a, __m128i b) noexcept
{
    return vec_add(a, b);
}

SSE2VMX_FORCEINLINE __m128i _mm_sub_epi32(__m128i a, __m128i b) noexcept
{
    return vec_sub(a, b);
}

SSE2VMX_FORCEINLINE __m128i _mm_add_epi64(__m128i a, __m128i b) noexcept
{
    const uint64_t a0 = static_cast<uint64_t>(_mm_extract_epi64(a, 0));
    const uint64_t a1 = static_cast<uint64_t>(_mm_extract_epi64(a, 1));
    const uint64_t b0 = static_cast<uint64_t>(_mm_extract_epi64(b, 0));
    const uint64_t b1 = static_cast<uint64_t>(_mm_extract_epi64(b, 1));
    return _mm_set_epi64x(static_cast<long long>(a1 + b1), static_cast<long long>(a0 + b0));
}

SSE2VMX_FORCEINLINE __m128i _mm_sub_epi64(__m128i a, __m128i b) noexcept
{
    const uint64_t a0 = static_cast<uint64_t>(_mm_extract_epi64(a, 0));
    const uint64_t a1 = static_cast<uint64_t>(_mm_extract_epi64(a, 1));
    const uint64_t b0 = static_cast<uint64_t>(_mm_extract_epi64(b, 0));
    const uint64_t b1 = static_cast<uint64_t>(_mm_extract_epi64(b, 1));
    return _mm_set_epi64x(static_cast<long long>(a1 - b1), static_cast<long long>(a0 - b0));
}

// =============================================================================
// Integer Multiply, Min/Max, Abs, Compare
// =============================================================================

SSE2VMX_FORCEINLINE __m128i _mm_mullo_epi16(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_mladd((__vector signed short)a, (__vector signed short)b, vec_splat_s16(0));
}

SSE2VMX_FORCEINLINE __m128i _mm_mulhi_epi16(__m128i a, __m128i b) noexcept
{
    const __vector signed int ev = vec_mule((__vector signed short)a, (__vector signed short)b);
    const __vector signed int od = vec_mulo((__vector signed short)a, (__vector signed short)b);
    const __vector unsigned char perm = {
        0, 1, 16, 17,  4, 5, 20, 21,  8, 9, 24, 25,  12, 13, 28, 29
    };
    return (__m128i)vec_perm((__vector unsigned char)ev, (__vector unsigned char)od, perm);
}

SSE2VMX_FORCEINLINE __m128i _mm_mulhi_epu16(__m128i a, __m128i b) noexcept
{
    const __vector unsigned int ev = vec_mule((__vector unsigned short)a, (__vector unsigned short)b);
    const __vector unsigned int od = vec_mulo((__vector unsigned short)a, (__vector unsigned short)b);
    const __vector unsigned char perm = {
        0, 1, 16, 17,  4, 5, 20, 21,  8, 9, 24, 25,  12, 13, 28, 29
    };
    return (__m128i)vec_perm((__vector unsigned char)ev, (__vector unsigned char)od, perm);
}

// 4x32-bit low multiply in pure VMX (no POWER8 vmuluwm required).
SSE2VMX_FORCEINLINE __m128i _mm_mullo_epi32(__m128i a, __m128i b) noexcept
{
    const __vector unsigned short av = (__vector unsigned short)a;
    const __vector unsigned short bv = (__vector unsigned short)b;
    const __vector unsigned short bv_swap =
        (__vector unsigned short)vec_perm((__vector unsigned char)bv,
                                          (__vector unsigned char)bv,
                                          sse2vmx_detail::perm_swap_halves_in_word());
    const __vector unsigned int lo_prod = vec_mulo(av, bv);
    const __vector unsigned int cross = vec_msum(av, bv_swap, vec_splat_u32(0));
    const __vector unsigned int s16 = {16u, 16u, 16u, 16u};
    return vec_add(lo_prod, vec_sl(cross, s16));
}

// SSE2 PMULUDQ: (uint64)a.w0 * b.w0 -> dword 0, (uint64)a.w2 * b.w2 -> dword 1.
SSE2VMX_FORCEINLINE __m128i _mm_mul_epu32(__m128i a, __m128i b) noexcept
{
    alignas(16) uint32_t wa[4], wb[4];
    vec_st(a, 0, wa);
    vec_st(b, 0, wb);
    const uint64_t p0 = static_cast<uint64_t>(wa[0]) * static_cast<uint64_t>(wb[0]);
    const uint64_t p1 = static_cast<uint64_t>(wa[2]) * static_cast<uint64_t>(wb[2]);
    return _mm_set_epi64x(static_cast<long long>(p1), static_cast<long long>(p0));
}

// SSE2 PMADDWD: sum of pairs (a.h[2i]*b.h[2i] + a.h[2i+1]*b.h[2i+1]) is commutative.
SSE2VMX_FORCEINLINE __m128i _mm_madd_epi16(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_msum((__vector signed short)a, (__vector signed short)b, vec_splat_s32(0));
}

SSE2VMX_FORCEINLINE __m128i _mm_min_epi8(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_min((__vector signed char)a, (__vector signed char)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_max_epi8(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_max((__vector signed char)a, (__vector signed char)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_min_epu8(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_min((__vector unsigned char)a, (__vector unsigned char)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_max_epu8(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_max((__vector unsigned char)a, (__vector unsigned char)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_min_epi16(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_min((__vector signed short)a, (__vector signed short)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_max_epi16(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_max((__vector signed short)a, (__vector signed short)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_min_epu16(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_min((__vector unsigned short)a, (__vector unsigned short)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_max_epu16(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_max((__vector unsigned short)a, (__vector unsigned short)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_min_epi32(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_min((__vector signed int)a, (__vector signed int)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_max_epi32(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_max((__vector signed int)a, (__vector signed int)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_min_epu32(__m128i a, __m128i b) noexcept
{
    return vec_min(a, b);
}

SSE2VMX_FORCEINLINE __m128i _mm_max_epu32(__m128i a, __m128i b) noexcept
{
    return vec_max(a, b);
}

// SSSE3 PABSB/W/D: wrapping two's-complement abs (INT_MIN -> INT_MIN, not saturated).
SSE2VMX_FORCEINLINE __m128i _mm_abs_epi8(__m128i a) noexcept
{
    const __vector signed char s = (__vector signed char)a;
    return (__m128i)vec_max(s, vec_sub(vec_splat_s8(0), s));
}

SSE2VMX_FORCEINLINE __m128i _mm_abs_epi16(__m128i a) noexcept
{
    const __vector signed short s = (__vector signed short)a;
    return (__m128i)vec_max(s, vec_sub(vec_splat_s16(0), s));
}

SSE2VMX_FORCEINLINE __m128i _mm_abs_epi32(__m128i a) noexcept
{
    const __vector signed int s = (__vector signed int)a;
    return (__m128i)vec_max(s, vec_sub(vec_splat_s32(0), s));
}

SSE2VMX_FORCEINLINE __m128i _mm_cmpeq_epi8(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_cmpeq((__vector signed char)a, (__vector signed char)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_cmpeq_epi16(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_cmpeq((__vector signed short)a, (__vector signed short)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_cmpeq_epi32(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_cmpeq((__vector signed int)a, (__vector signed int)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_cmpeq_epi64(__m128i a, __m128i b) noexcept
{
    const __vector unsigned int eq32 = (__vector unsigned int)vec_cmpeq(a, b);
    const __vector unsigned char swap_pair = {
        4, 5, 6, 7,  0, 1, 2, 3,  12, 13, 14, 15,  8, 9, 10, 11
    };
    return vec_and(eq32, vec_perm(eq32, eq32, swap_pair));
}

SSE2VMX_FORCEINLINE __m128i _mm_cmpgt_epi8(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_cmpgt((__vector signed char)a, (__vector signed char)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_cmpgt_epi16(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_cmpgt((__vector signed short)a, (__vector signed short)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_cmpgt_epi32(__m128i a, __m128i b) noexcept
{
    return (__m128i)vec_cmpgt((__vector signed int)a, (__vector signed int)b);
}

SSE2VMX_FORCEINLINE __m128i _mm_cmplt_epi8(__m128i a, __m128i b) noexcept
{
    return _mm_cmpgt_epi8(b, a);
}

SSE2VMX_FORCEINLINE __m128i _mm_cmplt_epi16(__m128i a, __m128i b) noexcept
{
    return _mm_cmpgt_epi16(b, a);
}

SSE2VMX_FORCEINLINE __m128i _mm_cmplt_epi32(__m128i a, __m128i b) noexcept
{
    return _mm_cmpgt_epi32(b, a);
}

// =============================================================================
// Integer Shifts (Exact SSE2 Out-Of-Range Shift Semantics)
// =============================================================================

SSE2VMX_FORCEINLINE __m128i _mm_slli_epi16(__m128i a, int imm8) noexcept
{
    if (static_cast<unsigned int>(imm8) >= 16u)
        return _mm_setzero_si128();
    const unsigned short s = static_cast<unsigned short>(imm8);
    const __vector unsigned short sv = {s, s, s, s, s, s, s, s};
    return (__m128i)vec_sl((__vector unsigned short)a, sv);
}

SSE2VMX_FORCEINLINE __m128i _mm_srli_epi16(__m128i a, int imm8) noexcept
{
    if (static_cast<unsigned int>(imm8) >= 16u)
        return _mm_setzero_si128();
    const unsigned short s = static_cast<unsigned short>(imm8);
    const __vector unsigned short sv = {s, s, s, s, s, s, s, s};
    return (__m128i)vec_sr((__vector unsigned short)a, sv);
}

SSE2VMX_FORCEINLINE __m128i _mm_srai_epi16(__m128i a, int imm8) noexcept
{
    const unsigned short s = (static_cast<unsigned int>(imm8) >= 16u)
                                 ? 15u
                                 : static_cast<unsigned short>(imm8);
    const __vector unsigned short sv = {s, s, s, s, s, s, s, s};
    return (__m128i)vec_sra((__vector signed short)a, sv);
}

SSE2VMX_FORCEINLINE __m128i _mm_slli_epi32(__m128i a, int imm8) noexcept
{
    if (static_cast<unsigned int>(imm8) >= 32u)
        return _mm_setzero_si128();
    const unsigned int s = static_cast<unsigned int>(imm8);
    const __vector unsigned int sv = {s, s, s, s};
    return vec_sl(a, sv);
}

SSE2VMX_FORCEINLINE __m128i _mm_srli_epi32(__m128i a, int imm8) noexcept
{
    if (static_cast<unsigned int>(imm8) >= 32u)
        return _mm_setzero_si128();
    const unsigned int s = static_cast<unsigned int>(imm8);
    const __vector unsigned int sv = {s, s, s, s};
    return vec_sr(a, sv);
}

SSE2VMX_FORCEINLINE __m128i _mm_srai_epi32(__m128i a, int imm8) noexcept
{
    const unsigned int s = (static_cast<unsigned int>(imm8) >= 32u)
                               ? 31u
                               : static_cast<unsigned int>(imm8);
    const __vector unsigned int sv = {s, s, s, s};
    return (__m128i)vec_sra((__vector signed int)a, sv);
}

SSE2VMX_FORCEINLINE __m128i _mm_slli_epi64(__m128i a, int imm8) noexcept
{
    if (static_cast<unsigned int>(imm8) >= 64u)
        return _mm_setzero_si128();
    const unsigned int s = static_cast<unsigned int>(imm8);
    const uint64_t d0 = static_cast<uint64_t>(_mm_extract_epi64(a, 0)) << s;
    const uint64_t d1 = static_cast<uint64_t>(_mm_extract_epi64(a, 1)) << s;
    return _mm_set_epi64x(static_cast<long long>(d1), static_cast<long long>(d0));
}

SSE2VMX_FORCEINLINE __m128i _mm_srli_epi64(__m128i a, int imm8) noexcept
{
    if (static_cast<unsigned int>(imm8) >= 64u)
        return _mm_setzero_si128();
    const unsigned int s = static_cast<unsigned int>(imm8);
    const uint64_t d0 = static_cast<uint64_t>(_mm_extract_epi64(a, 0)) >> s;
    const uint64_t d1 = static_cast<uint64_t>(_mm_extract_epi64(a, 1)) >> s;
    return _mm_set_epi64x(static_cast<long long>(d1), static_cast<long long>(d0));
}

SSE2VMX_FORCEINLINE __m128i _mm_sll_epi16(__m128i a, __m128i count) noexcept
{
    const uint64_t c = static_cast<uint64_t>(_mm_cvtsi128_si64(count));
    return (c >= 16ull) ? _mm_setzero_si128() : _mm_slli_epi16(a, static_cast<int>(c));
}

SSE2VMX_FORCEINLINE __m128i _mm_srl_epi16(__m128i a, __m128i count) noexcept
{
    const uint64_t c = static_cast<uint64_t>(_mm_cvtsi128_si64(count));
    return (c >= 16ull) ? _mm_setzero_si128() : _mm_srli_epi16(a, static_cast<int>(c));
}

SSE2VMX_FORCEINLINE __m128i _mm_sra_epi16(__m128i a, __m128i count) noexcept
{
    const uint64_t c = static_cast<uint64_t>(_mm_cvtsi128_si64(count));
    return _mm_srai_epi16(a, (c >= 16ull) ? 15 : static_cast<int>(c));
}

SSE2VMX_FORCEINLINE __m128i _mm_sll_epi32(__m128i a, __m128i count) noexcept
{
    const uint64_t c = static_cast<uint64_t>(_mm_cvtsi128_si64(count));
    return (c >= 32ull) ? _mm_setzero_si128() : _mm_slli_epi32(a, static_cast<int>(c));
}

SSE2VMX_FORCEINLINE __m128i _mm_srl_epi32(__m128i a, __m128i count) noexcept
{
    const uint64_t c = static_cast<uint64_t>(_mm_cvtsi128_si64(count));
    return (c >= 32ull) ? _mm_setzero_si128() : _mm_srli_epi32(a, static_cast<int>(c));
}

SSE2VMX_FORCEINLINE __m128i _mm_sra_epi32(__m128i a, __m128i count) noexcept
{
    const uint64_t c = static_cast<uint64_t>(_mm_cvtsi128_si64(count));
    return _mm_srai_epi32(a, (c >= 32ull) ? 31 : static_cast<int>(c));
}

SSE2VMX_FORCEINLINE __m128i _mm_sll_epi64(__m128i a, __m128i count) noexcept
{
    const uint64_t c = static_cast<uint64_t>(_mm_cvtsi128_si64(count));
    return (c >= 64ull) ? _mm_setzero_si128() : _mm_slli_epi64(a, static_cast<int>(c));
}

SSE2VMX_FORCEINLINE __m128i _mm_srl_epi64(__m128i a, __m128i count) noexcept
{
    const uint64_t c = static_cast<uint64_t>(_mm_cvtsi128_si64(count));
    return (c >= 64ull) ? _mm_setzero_si128() : _mm_srli_epi64(a, static_cast<int>(c));
}

// 128-bit logical byte shift right: logical byte i takes a.byte[i + imm8] (or 0 if >= 16).
SSE2VMX_FORCEINLINE __m128i _mm_bsrli_si128(__m128i a, int imm8) noexcept
{
    if (imm8 <= 0)
        return a;
    if (imm8 >= 16)
        return _mm_setzero_si128();
    const unsigned int n = static_cast<unsigned int>(imm8);
    auto idx = [n](unsigned int p) -> unsigned char {
        const unsigned int log_i = p ^ 3u;
        const unsigned int src_i = log_i + n;
        return (src_i < 16u) ? static_cast<unsigned char>(src_i ^ 3u) : static_cast<unsigned char>(16u);
    };
    const __vector unsigned char perm = {
        idx(0),  idx(1),  idx(2),  idx(3),  idx(4),  idx(5),  idx(6),  idx(7),
        idx(8),  idx(9),  idx(10), idx(11), idx(12), idx(13), idx(14), idx(15)
    };
    return (__m128i)vec_perm((__vector unsigned char)a, vec_splat_u8(0), perm);
}

SSE2VMX_FORCEINLINE __m128i _mm_srli_si128(__m128i a, int imm8) noexcept
{
    return _mm_bsrli_si128(a, imm8);
}

// 128-bit logical byte shift left: logical byte i takes a.byte[i - imm8] (or 0 if i < imm8).
SSE2VMX_FORCEINLINE __m128i _mm_bslli_si128(__m128i a, int imm8) noexcept
{
    if (imm8 <= 0)
        return a;
    if (imm8 >= 16)
        return _mm_setzero_si128();
    const unsigned int n = static_cast<unsigned int>(imm8);
    auto idx = [n](unsigned int p) -> unsigned char {
        const unsigned int log_i = p ^ 3u;
        return (log_i >= n) ? static_cast<unsigned char>((log_i - n) ^ 3u) : static_cast<unsigned char>(16u);
    };
    const __vector unsigned char perm = {
        idx(0),  idx(1),  idx(2),  idx(3),  idx(4),  idx(5),  idx(6),  idx(7),
        idx(8),  idx(9),  idx(10), idx(11), idx(12), idx(13), idx(14), idx(15)
    };
    return (__m128i)vec_perm((__vector unsigned char)a, vec_splat_u8(0), perm);
}

SSE2VMX_FORCEINLINE __m128i _mm_slli_si128(__m128i a, int imm8) noexcept
{
    return _mm_bslli_si128(a, imm8);
}

// =============================================================================
// Integer Shuffles, Blends, Unpacks, Packs, Sign/Zero Extensions, Movemask
// =============================================================================

SSE2VMX_FORCEINLINE __m128i _mm_shuffle_epi32(__m128i a, int imm8) noexcept
{
    const unsigned char b0 = static_cast<unsigned char>((imm8 & 3) * 4);
    const unsigned char b1 = static_cast<unsigned char>(((imm8 >> 2) & 3) * 4);
    const unsigned char b2 = static_cast<unsigned char>(((imm8 >> 4) & 3) * 4);
    const unsigned char b3 = static_cast<unsigned char>(((imm8 >> 6) & 3) * 4);
    const __vector unsigned char perm = {
        b0, static_cast<unsigned char>(b0 + 1), static_cast<unsigned char>(b0 + 2), static_cast<unsigned char>(b0 + 3),
        b1, static_cast<unsigned char>(b1 + 1), static_cast<unsigned char>(b1 + 2), static_cast<unsigned char>(b1 + 3),
        b2, static_cast<unsigned char>(b2 + 1), static_cast<unsigned char>(b2 + 2), static_cast<unsigned char>(b2 + 3),
        b3, static_cast<unsigned char>(b3 + 1), static_cast<unsigned char>(b3 + 2), static_cast<unsigned char>(b3 + 3)
    };
    return vec_perm(a, a, perm);
}

// Logical halfwords [0..3] shuffled per imm8; [4..7] unchanged.
// Physical halfword p = h ^ 1 -> byte pair [2*p, 2*p+1].
SSE2VMX_FORCEINLINE __m128i _mm_shufflelo_epi16(__m128i a, int imm8) noexcept
{
    const unsigned char h0 = static_cast<unsigned char>(((imm8 & 3) ^ 1) * 2);
    const unsigned char h1 = static_cast<unsigned char>((((imm8 >> 2) & 3) ^ 1) * 2);
    const unsigned char h2 = static_cast<unsigned char>((((imm8 >> 4) & 3) ^ 1) * 2);
    const unsigned char h3 = static_cast<unsigned char>((((imm8 >> 6) & 3) ^ 1) * 2);
    const __vector unsigned char perm = {
        h1, static_cast<unsigned char>(h1 + 1),
        h0, static_cast<unsigned char>(h0 + 1),
        h3, static_cast<unsigned char>(h3 + 1),
        h2, static_cast<unsigned char>(h2 + 1),
        8, 9, 10, 11, 12, 13, 14, 15
    };
    return (__m128i)vec_perm((__vector unsigned char)a, (__vector unsigned char)a, perm);
}

// Logical halfwords [4..7] shuffled per imm8; [0..3] unchanged.
SSE2VMX_FORCEINLINE __m128i _mm_shufflehi_epi16(__m128i a, int imm8) noexcept
{
    const unsigned char h0 = static_cast<unsigned char>(8 + (((imm8 & 3) ^ 1) * 2));
    const unsigned char h1 = static_cast<unsigned char>(8 + ((((imm8 >> 2) & 3) ^ 1) * 2));
    const unsigned char h2 = static_cast<unsigned char>(8 + ((((imm8 >> 4) & 3) ^ 1) * 2));
    const unsigned char h3 = static_cast<unsigned char>(8 + ((((imm8 >> 6) & 3) ^ 1) * 2));
    const __vector unsigned char perm = {
        0, 1, 2, 3, 4, 5, 6, 7,
        h1, static_cast<unsigned char>(h1 + 1),
        h0, static_cast<unsigned char>(h0 + 1),
        h3, static_cast<unsigned char>(h3 + 1),
        h2, static_cast<unsigned char>(h2 + 1)
    };
    return (__m128i)vec_perm((__vector unsigned char)a, (__vector unsigned char)a, perm);
}

// SSSE3 PSHUFB: logical byte index (b & 0x0F) translates to physical byte ((b & 0x0F) ^ 3).
SSE2VMX_FORCEINLINE __m128i _mm_shuffle_epi8(__m128i a, __m128i b) noexcept
{
    const __vector unsigned char bv = (__vector unsigned char)b;
    const __vector unsigned char idx = vec_xor(vec_and(bv, vec_splat_u8(0x0F)), vec_splat_u8(3));
    const __vector unsigned char shuf = vec_perm((__vector unsigned char)a, (__vector unsigned char)a, idx);
    const __vector __bool char zero_mask = vec_cmplt((__vector signed char)bv, vec_splat_s8(0));
    return (__m128i)vec_sel(shuf, vec_splat_u8(0), zero_mask);
}

// SSE4.1 PBLENDVB: per-byte select on bit 7 of mask.
SSE2VMX_FORCEINLINE __m128i _mm_blendv_epi8(__m128i a, __m128i b, __m128i mask) noexcept
{
    const __vector __bool char sel = vec_cmplt((__vector signed char)mask, vec_splat_s8(0));
    return (__m128i)vec_sel((__vector unsigned char)a, (__vector unsigned char)b, sel);
}

// Unpacks (exact BE canonical sub-word interleaves):
SSE2VMX_FORCEINLINE __m128i _mm_unpacklo_epi8(__m128i a, __m128i b) noexcept
{
    const __vector unsigned char perm = {
        18, 2, 19, 3,  16, 0, 17, 1,  22, 6, 23, 7,  20, 4, 21, 5
    };
    return (__m128i)vec_perm((__vector unsigned char)a, (__vector unsigned char)b, perm);
}

SSE2VMX_FORCEINLINE __m128i _mm_unpackhi_epi8(__m128i a, __m128i b) noexcept
{
    const __vector unsigned char perm = {
        26, 10, 27, 11,  24, 8, 25, 9,  30, 14, 31, 15,  28, 12, 29, 13
    };
    return (__m128i)vec_perm((__vector unsigned char)a, (__vector unsigned char)b, perm);
}

SSE2VMX_FORCEINLINE __m128i _mm_unpacklo_epi16(__m128i a, __m128i b) noexcept
{
    const __vector unsigned char perm = {
        18, 19,  2, 3,   16, 17,  0, 1,   22, 23,  6, 7,   20, 21,  4, 5
    };
    return (__m128i)vec_perm((__vector unsigned char)a, (__vector unsigned char)b, perm);
}

SSE2VMX_FORCEINLINE __m128i _mm_unpackhi_epi16(__m128i a, __m128i b) noexcept
{
    const __vector unsigned char perm = {
        26, 27, 10, 11,  24, 25,  8, 9,   30, 31, 14, 15,  28, 29, 12, 13
    };
    return (__m128i)vec_perm((__vector unsigned char)a, (__vector unsigned char)b, perm);
}

SSE2VMX_FORCEINLINE __m128i _mm_unpacklo_epi32(__m128i a, __m128i b) noexcept
{
    return vec_mergeh(a, b);
}

SSE2VMX_FORCEINLINE __m128i _mm_unpackhi_epi32(__m128i a, __m128i b) noexcept
{
    return vec_mergel(a, b);
}

SSE2VMX_FORCEINLINE __m128i _mm_unpacklo_epi64(__m128i a, __m128i b) noexcept
{
    const __vector unsigned char perm = {
        0, 1, 2, 3,  4, 5, 6, 7,  16, 17, 18, 19,  20, 21, 22, 23
    };
    return vec_perm(a, b, perm);
}

SSE2VMX_FORCEINLINE __m128i _mm_unpackhi_epi64(__m128i a, __m128i b) noexcept
{
    const __vector unsigned char perm = {
        8, 9, 10, 11,  12, 13, 14, 15,  24, 25, 26, 27,  28, 29, 30, 31
    };
    return vec_perm(a, b, perm);
}

// Packs (saturating narrow + restore canonical BE sub-word order within each 32-bit word):
SSE2VMX_FORCEINLINE __m128i _mm_packs_epi32(__m128i a, __m128i b) noexcept
{
    const __vector unsigned char raw =
        (__vector unsigned char)vec_packs((__vector signed int)a, (__vector signed int)b);
    return (__m128i)vec_perm(raw, raw, sse2vmx_detail::perm_swap_halves_in_word());
}

SSE2VMX_FORCEINLINE __m128i _mm_packus_epi32(__m128i a, __m128i b) noexcept
{
    const __vector signed int z = vec_splat_s32(0);
    const __vector unsigned int ca = (__vector unsigned int)vec_max((__vector signed int)a, z);
    const __vector unsigned int cb = (__vector unsigned int)vec_max((__vector signed int)b, z);
    const __vector unsigned char raw = (__vector unsigned char)vec_packsu(ca, cb);
    return (__m128i)vec_perm(raw, raw, sse2vmx_detail::perm_swap_halves_in_word());
}

SSE2VMX_FORCEINLINE __m128i _mm_packs_epi16(__m128i a, __m128i b) noexcept
{
    const __vector unsigned char raw =
        (__vector unsigned char)vec_packs((__vector signed short)a, (__vector signed short)b);
    return (__m128i)vec_perm(raw, raw, sse2vmx_detail::perm_swap_halves_in_word());
}

SSE2VMX_FORCEINLINE __m128i _mm_packus_epi16(__m128i a, __m128i b) noexcept
{
    const __vector unsigned char raw =
        (__vector unsigned char)vec_packsu((__vector signed short)a, (__vector signed short)b);
    return (__m128i)vec_perm(raw, raw, sse2vmx_detail::perm_swap_halves_in_word());
}

// SSE4.1 Sign / Zero Extensions to 32-bit Words:
SSE2VMX_FORCEINLINE __m128i _mm_cvtepu8_epi32(__m128i a) noexcept
{
    const __vector unsigned char perm = {
        16, 16, 16, 3,  16, 16, 16, 2,  16, 16, 16, 1,  16, 16, 16, 0
    };
    return (__m128i)vec_perm((__vector unsigned char)a, vec_splat_u8(0), perm);
}

SSE2VMX_FORCEINLINE __m128i _mm_cvtepi8_epi32(__m128i a) noexcept
{
    const __vector unsigned char perm = {
        3, 16, 16, 16,  2, 16, 16, 16,  1, 16, 16, 16,  0, 16, 16, 16
    };
    const __vector signed int hi =
        (__vector signed int)vec_perm((__vector unsigned char)a, vec_splat_u8(0), perm);
    const __vector unsigned int s24 = {24u, 24u, 24u, 24u};
    return (__m128i)vec_sra(hi, s24);
}

SSE2VMX_FORCEINLINE __m128i _mm_cvtepu16_epi32(__m128i a) noexcept
{
    const __vector unsigned char perm = {
        16, 16, 2, 3,  16, 16, 0, 1,  16, 16, 6, 7,  16, 16, 4, 5
    };
    return (__m128i)vec_perm((__vector unsigned char)a, vec_splat_u8(0), perm);
}

SSE2VMX_FORCEINLINE __m128i _mm_cvtepi16_epi32(__m128i a) noexcept
{
    const __vector unsigned char perm = {
        2, 3, 16, 16,  0, 1, 16, 16,  6, 7, 16, 16,  4, 5, 16, 16
    };
    const __vector signed int hi =
        (__vector signed int)vec_perm((__vector unsigned char)a, vec_splat_u8(0), perm);
    const __vector unsigned int s16 = {16u, 16u, 16u, 16u};
    return (__m128i)vec_sra(hi, s16);
}

// SSE2 PMOVMSKB: bit b (0..15) = MSB of logical byte b (physical byte b ^ 3).
SSE2VMX_FORCEINLINE int _mm_movemask_epi8(__m128i a) noexcept
{
    const __vector unsigned char sign = vec_sr((__vector unsigned char)a, vec_splat_u8(7));
    const __vector unsigned char bit_pos = {
        3, 2, 1, 0,  7, 6, 5, 4,  3, 2, 1, 0,  7, 6, 5, 4
    };
    const __vector unsigned char weighted = vec_sl(sign, bit_pos);
    const __vector unsigned int sums = vec_sum4s(weighted, vec_splat_u32(0));
    alignas(16) uint32_t w[4];
    vec_st(sums, 0, w);
    return static_cast<int>((w[0] | w[1]) | ((w[2] | w[3]) << 8u));
}

// =============================================================================
// MXCSR Control (Mapped to PowerPC FPSCR Rounding Mode + AltiVec VSCR NJ Bit)
// =============================================================================

SSE2VMX_FORCEINLINE unsigned int _mm_getcsr(void) noexcept
{
    double fpscr_d = 0.0;
    __asm__ __volatile__("mffs %0" : "=f"(fpscr_d) :: "memory");
    const uint64_t fpscr = sse2vmx_detail::f64_to_u64(fpscr_d);

    unsigned int mxcsr = 0x1F80u; // Default masked SSE exception bits
    switch (fpscr & 3ull)
    {
    case 0ull: mxcsr |= _MM_ROUND_NEAREST;     break;
    case 1ull: mxcsr |= _MM_ROUND_TOWARD_ZERO; break;
    case 2ull: mxcsr |= _MM_ROUND_UP;          break;
    case 3ull: mxcsr |= _MM_ROUND_DOWN;        break;
    }

    const __vector unsigned int vscr = (__vector unsigned int)vec_mfvscr();
    if ((vec_extract(vscr, 3) & 0x00010000u) != 0u)
    {
        mxcsr |= _MM_FLUSH_ZERO_ON | _MM_DENORMALS_ZERO_ON;
    }
    return mxcsr;
}

SSE2VMX_FORCEINLINE void _mm_setcsr(unsigned int csr) noexcept
{
    uint64_t rn = 0ull;
    switch (csr & _MM_ROUND_MASK)
    {
    case _MM_ROUND_NEAREST:     rn = 0ull; break;
    case _MM_ROUND_TOWARD_ZERO: rn = 1ull; break;
    case _MM_ROUND_UP:          rn = 2ull; break;
    case _MM_ROUND_DOWN:        rn = 3ull; break;
    }

    double fpscr_d = 0.0;
    __asm__ __volatile__("mffs %0" : "=f"(fpscr_d) :: "memory");
    uint64_t fpscr = (sse2vmx_detail::f64_to_u64(fpscr_d) & ~3ull) | rn;
    fpscr_d = sse2vmx_detail::u64_to_f64(fpscr);
    // Field mask 0x01 updates only FPSCR field 7 (bits 60..63, containing RN).
    __asm__ __volatile__("mtfsf 1, %0" :: "f"(fpscr_d) : "memory");

    __vector unsigned int vscr = (__vector unsigned int)vec_mfvscr();
    uint32_t vscr_word = vec_extract(vscr, 3);
    if ((csr & (_MM_FLUSH_ZERO_MASK | _MM_DENORMALS_ZERO_MASK)) != 0u)
        vscr_word |= 0x00010000u;  // NJ = 1 (Non-Java / flush denormals to zero)
    else
        vscr_word &= ~0x00010000u; // NJ = 0 (IEEE denormals)
    vscr = vec_insert(vscr_word, vscr, 3);
    vec_mtvscr((__vector unsigned short)vscr);
}

#ifndef _MM_GET_ROUNDING_MODE
#  define _MM_GET_ROUNDING_MODE() (_mm_getcsr() & _MM_ROUND_MASK)
#endif
#ifndef _MM_SET_ROUNDING_MODE
#  define _MM_SET_ROUNDING_MODE(mode) \
      _mm_setcsr((_mm_getcsr() & ~_MM_ROUND_MASK) | ((mode) & _MM_ROUND_MASK))
#endif
#ifndef _MM_GET_FLUSH_ZERO_MODE
#  define _MM_GET_FLUSH_ZERO_MODE() (_mm_getcsr() & _MM_FLUSH_ZERO_MASK)
#endif
#ifndef _MM_SET_FLUSH_ZERO_MODE
#  define _MM_SET_FLUSH_ZERO_MODE(mode) \
      _mm_setcsr((_mm_getcsr() & ~_MM_FLUSH_ZERO_MASK) | ((mode) & _MM_FLUSH_ZERO_MASK))
#endif
#ifndef _MM_GET_DENORMALS_ZERO_MODE
#  define _MM_GET_DENORMALS_ZERO_MODE() (_mm_getcsr() & _MM_DENORMALS_ZERO_MASK)
#endif
#ifndef _MM_SET_DENORMALS_ZERO_MODE
#  define _MM_SET_DENORMALS_ZERO_MODE(mode) \
      _mm_setcsr((_mm_getcsr() & ~_MM_DENORMALS_ZERO_MASK) | ((mode) & _MM_DENORMALS_ZERO_MASK))
#endif

// =============================================================================
// Spin-Wait Pause & Memory Barriers (Cell PPU SMT-2 Yield / Sync)
// =============================================================================

SSE2VMX_FORCEINLINE void _mm_pause(void) noexcept
{
    // PowerPC ISA SMT yield hint ("yield" / medium-low priority hint on Cell PPE).
    __asm__ __volatile__("or 27, 27, 27" ::: "memory");
}

SSE2VMX_FORCEINLINE void _mm_mfence(void) noexcept
{
    __asm__ __volatile__("sync" ::: "memory");
}

SSE2VMX_FORCEINLINE void _mm_sfence(void) noexcept
{
    __asm__ __volatile__("lwsync" ::: "memory");
}

SSE2VMX_FORCEINLINE void _mm_lfence(void) noexcept
{
    __asm__ __volatile__("lwsync" ::: "memory");
}

#endif // PS3_PORT_RUNTIME_SSE2VMX_H
