#ifndef PS3_PORT_RUNTIME_PS3_ENDIAN_H
#define PS3_PORT_RUNTIME_PS3_ENDIAN_H

// Zero-overhead C++17 little-endian guest <-> big-endian Cell PPU memory,
// AltiVec/VMX quadword/vector, MIPS R5900/R3000 unaligned load/store, and
// PS2 DMA/VIF/GIF hardware tag helpers for native PlayStation 3 God Hand port.
//
// Design invariant:
//   PS2 guest memories (EE RDRAM, Scratchpad, VU0/VU1 data RAM, IOP RAM, GS VRAM)
//   remain in native PS2 Little-Endian byte order. Every multi-byte load/store
//   crossing between guest memory and host CPU registers translates via this
//   header.
//
// Build modes:
//   1. Real PS3 Cell PPU (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__):
//      Uses PowerPC64 byte-reversed indexed instructions (lhbrx/lwbrx/ldbrx,
//      sthbrx/stwbrx/stdbrx) on aligned addresses and AltiVec vec_perm on
//      128-bit quadwords/float4 vectors. Unaligned accesses never trap with a
//      Cell PPE alignment interrupt.
//   2. Host Little-Endian testing (default on x86_64 / ARM64):
//      Compiles to zero-overhead direct loads/stores via std::memcpy.
//   3. Simulated Big-Endian host testing (-DPS3_FORCE_SIMULATE_BIG_ENDIAN):
//      Forces PS3_HOST_IS_BIG_ENDIAN=1 on a little-endian host by simulating
//      big-endian raw scalar memory loads/stores and big-endian AltiVec byte
//      register layout + vec_perm execution, exercising every big-endian swap
//      and permutation path under host unit tests.

#include <cstddef>
#include <cstdint>
#include <cstring>

// -----------------------------------------------------------------------------
// Platform & Endianness Detection
// -----------------------------------------------------------------------------

#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && defined(__ORDER_LITTLE_ENDIAN__)
#  if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#    define PS3_NATIVE_BIG_ENDIAN 1
#  else
#    define PS3_NATIVE_BIG_ENDIAN 0
#  endif
#elif defined(__BIG_ENDIAN__) || defined(__ARMEB__) || defined(__THUMBEB__) || \
      defined(__AARCH64EB__) || defined(_MIPSEB) || defined(__MIPSEB) || \
      defined(__MIPSEB__) || defined(__PPU__) || defined(_ARCH_PPC)
#  define PS3_NATIVE_BIG_ENDIAN 1
#else
#  define PS3_NATIVE_BIG_ENDIAN 0
#endif

#if defined(PS3_FORCE_SIMULATE_BIG_ENDIAN) && !PS3_NATIVE_BIG_ENDIAN
#  define PS3_SIMULATE_BIG_ENDIAN 1
#  define PS3_HOST_IS_BIG_ENDIAN  1
#else
#  define PS3_SIMULATE_BIG_ENDIAN 0
#  define PS3_HOST_IS_BIG_ENDIAN  PS3_NATIVE_BIG_ENDIAN
#endif

#if (defined(__powerpc64__) || defined(__PPU__)) && !PS3_SIMULATE_BIG_ENDIAN
#  define PS3_HAS_PPC64_ASM 1
#else
#  define PS3_HAS_PPC64_ASM 0
#endif

// Cell PPU (PROCESSOR_CELL in GCC rs6000) implements ISA 2.06 ldbrx/stdbrx
// alongside ISA 2.02 lhbrx/lwbrx/sthbrx/stwbrx. Generic pre-POWER7 PPC64 CPUs
// (e.g., PPC970) do not support ldbrx/stdbrx and fall back to two lwbrx/stwbrx.
// Override with -DPS3_USE_LDBRX=0 if targeting an assembler without ldbrx.
#if defined(PS3_USE_LDBRX)
#  define PS3_HAS_PPC64_LDBRX (PS3_HAS_PPC64_ASM && (PS3_USE_LDBRX))
#elif PS3_HAS_PPC64_ASM && \
    (defined(__PPU__) || defined(_ARCH_CELL) || defined(_ARCH_PWR7) || defined(_ARCH_PWR8) || defined(_ARCH_PWR9))
#  define PS3_HAS_PPC64_LDBRX 1
#else
#  define PS3_HAS_PPC64_LDBRX 0
#endif

#if PS3_HAS_PPC64_ASM && defined(__ALTIVEC__)
#  define PS3_HAS_ALTIVEC 1
#  include <altivec.h>
#  ifdef vector
#    undef vector
#  endif
#  ifdef pixel
#    undef pixel
#  endif
#  ifdef bool
#    undef bool
#  endif
#else
#  define PS3_HAS_ALTIVEC 0
#endif

#if defined(_MSC_VER)
#  define PS3_FORCEINLINE __forceinline
#  define PS3_LIKELY(x)   (x)
#  define PS3_UNLIKELY(x) (x)
#elif defined(__GNUC__) || defined(__clang__)
#  define PS3_FORCEINLINE inline __attribute__((always_inline))
#  define PS3_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define PS3_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#  define PS3_FORCEINLINE inline
#  define PS3_LIKELY(x)   (x)
#  define PS3_UNLIKELY(x) (x)
#endif

namespace ps3
{

// -----------------------------------------------------------------------------
// Fundamental Byte-Swap Primitives
// -----------------------------------------------------------------------------

PS3_FORCEINLINE constexpr uint16_t bswap16_const(uint16_t v) noexcept
{
    return static_cast<uint16_t>((v >> 8u) | (v << 8u));
}

PS3_FORCEINLINE constexpr uint32_t bswap32_const(uint32_t v) noexcept
{
    return ((v & 0x000000FFu) << 24u) |
           ((v & 0x0000FF00u) << 8u)  |
           ((v & 0x00FF0000u) >> 8u)  |
           ((v & 0xFF000000u) >> 24u);
}

PS3_FORCEINLINE constexpr uint64_t bswap64_const(uint64_t v) noexcept
{
    return ((v & 0x00000000000000FFull) << 56u) |
           ((v & 0x000000000000FF00ull) << 40u) |
           ((v & 0x0000000000FF0000ull) << 24u) |
           ((v & 0x00000000FF000000ull) << 8u)  |
           ((v & 0x000000FF00000000ull) >> 8u)  |
           ((v & 0x0000FF0000000000ull) >> 24u) |
           ((v & 0x00FF000000000000ull) >> 40u) |
           ((v & 0xFF00000000000000ull) >> 56u);
}

PS3_FORCEINLINE uint16_t bswap16(uint16_t v) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap16(v);
#else
    return bswap16_const(v);
#endif
}

PS3_FORCEINLINE uint32_t bswap32(uint32_t v) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap32(v);
#else
    return bswap32_const(v);
#endif
}

PS3_FORCEINLINE uint64_t bswap64(uint64_t v) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap64(v);
#else
    return bswap64_const(v);
#endif
}

PS3_FORCEINLINE uint32_t f32_to_bits(float v) noexcept
{
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

PS3_FORCEINLINE float bits_to_f32(uint32_t bits) noexcept
{
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

PS3_FORCEINLINE uint64_t f64_to_bits(double v) noexcept
{
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

PS3_FORCEINLINE double bits_to_f64(uint64_t bits) noexcept
{
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

PS3_FORCEINLINE float bswap_f32(float v) noexcept
{
    return bits_to_f32(bswap32(f32_to_bits(v)));
}

PS3_FORCEINLINE double bswap_f64(double v) noexcept
{
    return bits_to_f64(bswap64(f64_to_bits(v)));
}

PS3_FORCEINLINE uint16_t le16_to_host(uint16_t v) noexcept
{
#if PS3_HOST_IS_BIG_ENDIAN
    return bswap16(v);
#else
    return v;
#endif
}

PS3_FORCEINLINE uint16_t host_to_le16(uint16_t v) noexcept { return le16_to_host(v); }

PS3_FORCEINLINE uint32_t le32_to_host(uint32_t v) noexcept
{
#if PS3_HOST_IS_BIG_ENDIAN
    return bswap32(v);
#else
    return v;
#endif
}

PS3_FORCEINLINE uint32_t host_to_le32(uint32_t v) noexcept { return le32_to_host(v); }

PS3_FORCEINLINE uint64_t le64_to_host(uint64_t v) noexcept
{
#if PS3_HOST_IS_BIG_ENDIAN
    return bswap64(v);
#else
    return v;
#endif
}

PS3_FORCEINLINE uint64_t host_to_le64(uint64_t v) noexcept { return le64_to_host(v); }

// -----------------------------------------------------------------------------
// AltiVec / VMX Byte-Permutation Tables (Big-Endian Register Index Convention)
// -----------------------------------------------------------------------------
// On Cell PPU AltiVec (Big-Endian), byte 0 is the leftmost (most significant)
// byte of a 128-bit vector register. Loading 16 raw bytes from PS2 LE guest
// memory places:
//   raw = [x0, x1, x2, x3,  y0, y1, y2, y3,  z0, z1, z2, z3,  w0, w1, w2, w3]
// Permuting by kPermSwap32 converts each 32-bit lane to native BE order while
// preserving lane indices (lane 0 = x, lane 1 = y, lane 2 = z, lane 3 = w).
// Permuting by kPermSwap64 converts the two 64-bit halves (lo, hi) to native BE.
// Permuting by kPermReverse128 reverses the entire 128-bit register (matching
// XenonRecomp's VectorMaskL strategy when treating the quadword as one uint128).

inline constexpr uint8_t kPermSwap16[16] = {
    1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14
};

inline constexpr uint8_t kPermSwap32[16] = {
    3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12
};

inline constexpr uint8_t kPermSwap64[16] = {
    7, 6, 5, 4, 3, 2, 1, 0,  15, 14, 13, 12, 11, 10, 9, 8
};

inline constexpr uint8_t kPermReverse128[16] = {
    15, 14, 13, 12, 11, 10, 9, 8,  7, 6, 5, 4, 3, 2, 1, 0
};

// -----------------------------------------------------------------------------
// 128-bit Quadword & Float4 Vector Types (Endian-Invariant Logical Layout)
// -----------------------------------------------------------------------------

// Logical 128-bit PS2 EE quadword (GPR / MMI / DMA / GIF).
// `lo` always holds guest bits [63:0] as a native host uint64_t.
// `hi` always holds guest bits [127:64] as a native host uint64_t.
struct alignas(16) Qword128
{
    uint64_t lo;
    uint64_t hi;

    PS3_FORCEINLINE static constexpr Qword128 zero() noexcept { return Qword128{0ull, 0ull}; }

    PS3_FORCEINLINE static constexpr Qword128 from_u64_pair(uint64_t low64, uint64_t high64) noexcept
    {
        return Qword128{low64, high64};
    }

    PS3_FORCEINLINE static constexpr Qword128 from_u32x4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) noexcept
    {
        return Qword128{
            static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32u),
            static_cast<uint64_t>(w2) | (static_cast<uint64_t>(w3) << 32u)
        };
    }

    PS3_FORCEINLINE constexpr uint8_t u8(unsigned idx) const noexcept
    {
        const unsigned i = idx & 15u;
        const uint64_t lane = (i < 8u) ? lo : hi;
        return static_cast<uint8_t>((lane >> ((i & 7u) * 8u)) & 0xFFu);
    }

    PS3_FORCEINLINE constexpr uint16_t u16(unsigned idx) const noexcept
    {
        const unsigned i = idx & 7u;
        const uint64_t lane = (i < 4u) ? lo : hi;
        return static_cast<uint16_t>((lane >> ((i & 3u) * 16u)) & 0xFFFFu);
    }

    PS3_FORCEINLINE constexpr uint32_t u32(unsigned idx) const noexcept
    {
        const unsigned i = idx & 3u;
        const uint64_t lane = (i < 2u) ? lo : hi;
        return static_cast<uint32_t>((lane >> ((i & 1u) * 32u)) & 0xFFFFFFFFu);
    }

    PS3_FORCEINLINE constexpr int32_t s32(unsigned idx) const noexcept
    {
        return static_cast<int32_t>(u32(idx));
    }

    PS3_FORCEINLINE constexpr uint64_t u64(unsigned idx) const noexcept
    {
        return ((idx & 1u) == 0u) ? lo : hi;
    }

    PS3_FORCEINLINE float f32(unsigned idx) const noexcept
    {
        return bits_to_f32(u32(idx));
    }

    PS3_FORCEINLINE constexpr bool operator==(const Qword128 &rhs) const noexcept
    {
        return lo == rhs.lo && hi == rhs.hi;
    }

    PS3_FORCEINLINE constexpr bool operator!=(const Qword128 &rhs) const noexcept
    {
        return !(*this == rhs);
    }
};

// Logical 4x32-bit float vector (PS2 VU0 / VU1 VF register).
// Lane indices match PS2 XYZW: v[0]=x, v[1]=y, v[2]=z, v[3]=w in native host float.
struct alignas(16) V4F32
{
    float v[4];

    PS3_FORCEINLINE float &x() noexcept { return v[0]; }
    PS3_FORCEINLINE float &y() noexcept { return v[1]; }
    PS3_FORCEINLINE float &z() noexcept { return v[2]; }
    PS3_FORCEINLINE float &w() noexcept { return v[3]; }
    PS3_FORCEINLINE float x() const noexcept { return v[0]; }
    PS3_FORCEINLINE float y() const noexcept { return v[1]; }
    PS3_FORCEINLINE float z() const noexcept { return v[2]; }
    PS3_FORCEINLINE float w() const noexcept { return v[3]; }

    PS3_FORCEINLINE static V4F32 from_qwc128(const Qword128 &q) noexcept
    {
        return V4F32{{q.f32(0), q.f32(1), q.f32(2), q.f32(3)}};
    }

    PS3_FORCEINLINE Qword128 to_qwc128() const noexcept
    {
        return Qword128::from_u32x4(
            f32_to_bits(v[0]), f32_to_bits(v[1]), f32_to_bits(v[2]), f32_to_bits(v[3]));
    }
};

// Logical 4x32-bit uint32 vector (PS2 VIF unpack / MMI word vector).
struct alignas(16) V4U32
{
    uint32_t v[4];

    PS3_FORCEINLINE static constexpr V4U32 from_qwc128(const Qword128 &q) noexcept
    {
        return V4U32{{q.u32(0), q.u32(1), q.u32(2), q.u32(3)}};
    }

    PS3_FORCEINLINE constexpr Qword128 to_qwc128() const noexcept
    {
        return Qword128::from_u32x4(v[0], v[1], v[2], v[3]);
    }
};

// -----------------------------------------------------------------------------
// Internal Raw Big-Endian / Cell PPU / Simulation Primitives
// -----------------------------------------------------------------------------

namespace detail
{

// Raw host-endian scalar loads/stores.
// In PS3_SIMULATE_BIG_ENDIAN mode on an LE host, these intentionally interpret
// memory bytes in Big-Endian order so that the upper-level BE swap logic must
// perform the exact byte reversal required on a real PS3 Cell PPU.
PS3_FORCEINLINE uint16_t raw_host_load_u16(const void *ptr) noexcept
{
#if PS3_SIMULATE_BIG_ENDIAN
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8u) |
                                 static_cast<uint16_t>(p[1]));
#else
    uint16_t v = 0;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
#endif
}

PS3_FORCEINLINE uint32_t raw_host_load_u32(const void *ptr) noexcept
{
#if PS3_SIMULATE_BIG_ENDIAN
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    return (static_cast<uint32_t>(p[0]) << 24u) |
           (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u)  |
           static_cast<uint32_t>(p[3]);
#else
    uint32_t v = 0;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
#endif
}

PS3_FORCEINLINE uint64_t raw_host_load_u64(const void *ptr) noexcept
{
#if PS3_SIMULATE_BIG_ENDIAN
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    return (static_cast<uint64_t>(p[0]) << 56u) |
           (static_cast<uint64_t>(p[1]) << 48u) |
           (static_cast<uint64_t>(p[2]) << 40u) |
           (static_cast<uint64_t>(p[3]) << 32u) |
           (static_cast<uint64_t>(p[4]) << 24u) |
           (static_cast<uint64_t>(p[5]) << 16u) |
           (static_cast<uint64_t>(p[6]) << 8u)  |
           static_cast<uint64_t>(p[7]);
#else
    uint64_t v = 0;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
#endif
}

PS3_FORCEINLINE void raw_host_store_u16(void *ptr, uint16_t v) noexcept
{
#if PS3_SIMULATE_BIG_ENDIAN
    uint8_t *p = static_cast<uint8_t *>(ptr);
    p[0] = static_cast<uint8_t>(v >> 8u);
    p[1] = static_cast<uint8_t>(v & 0xFFu);
#else
    std::memcpy(ptr, &v, sizeof(v));
#endif
}

PS3_FORCEINLINE void raw_host_store_u32(void *ptr, uint32_t v) noexcept
{
#if PS3_SIMULATE_BIG_ENDIAN
    uint8_t *p = static_cast<uint8_t *>(ptr);
    p[0] = static_cast<uint8_t>(v >> 24u);
    p[1] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[3] = static_cast<uint8_t>(v & 0xFFu);
#else
    std::memcpy(ptr, &v, sizeof(v));
#endif
}

PS3_FORCEINLINE void raw_host_store_u64(void *ptr, uint64_t v) noexcept
{
#if PS3_SIMULATE_BIG_ENDIAN
    uint8_t *p = static_cast<uint8_t *>(ptr);
    p[0] = static_cast<uint8_t>(v >> 56u);
    p[1] = static_cast<uint8_t>((v >> 48u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 40u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 32u) & 0xFFu);
    p[4] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    p[5] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[6] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[7] = static_cast<uint8_t>(v & 0xFFu);
#else
    std::memcpy(ptr, &v, sizeof(v));
#endif
}

// Byte-level unaligned-safe LE loaders/storers (never cause alignment faults).
PS3_FORCEINLINE uint16_t byte_load_le16(const uint8_t *p) noexcept
{
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8u));
}

PS3_FORCEINLINE uint32_t byte_load_le32(const uint8_t *p) noexcept
{
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

PS3_FORCEINLINE uint64_t byte_load_le64(const uint8_t *p) noexcept
{
    return static_cast<uint64_t>(byte_load_le32(p)) |
           (static_cast<uint64_t>(byte_load_le32(p + 4)) << 32u);
}

PS3_FORCEINLINE void byte_store_le16(uint8_t *p, uint16_t v) noexcept
{
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

PS3_FORCEINLINE void byte_store_le32(uint8_t *p, uint32_t v) noexcept
{
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

PS3_FORCEINLINE void byte_store_le64(uint8_t *p, uint64_t v) noexcept
{
    byte_store_le32(p, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    byte_store_le32(p + 4, static_cast<uint32_t>(v >> 32u));
}

// Simulated AltiVec vec_perm on 16-byte Big-Endian registers (used in
// PS3_SIMULATE_BIG_ENDIAN mode to verify the exact kPermSwap* tables).
struct alignas(16) SimVec128
{
    uint8_t b[16];
};

PS3_FORCEINLINE SimVec128 sim_vec_perm(const SimVec128 &va, const SimVec128 &vb, const uint8_t mask[16]) noexcept
{
    SimVec128 out{};
    for (unsigned i = 0; i < 16u; ++i)
    {
        const unsigned idx = mask[i] & 0x1Fu;
        out.b[i] = (idx < 16u) ? va.b[idx] : vb.b[idx - 16u];
    }
    return out;
}

PS3_FORCEINLINE void sim_vec_lvsl(unsigned offset, uint8_t out_mask[16]) noexcept
{
    const unsigned base = offset & 0xFu;
    for (unsigned i = 0; i < 16u; ++i)
    {
        out_mask[i] = static_cast<uint8_t>(base + i);
    }
}

#if PS3_HAS_PPC64_ASM
using Mem2  = char[2];
using Mem4  = char[4];
using Mem8  = char[8];

PS3_FORCEINLINE uint16_t ppc_lhbrx(const void *ptr) noexcept
{
    uint32_t out = 0;
    __asm__("lhbrx %0, 0, %1"
            : "=r"(out)
            : "r"(ptr), "m"(*static_cast<const Mem2 *>(ptr)));
    return static_cast<uint16_t>(out);
}

PS3_FORCEINLINE uint32_t ppc_lwbrx(const void *ptr) noexcept
{
    uint32_t out = 0;
    __asm__("lwbrx %0, 0, %1"
            : "=r"(out)
            : "r"(ptr), "m"(*static_cast<const Mem4 *>(ptr)));
    return out;
}

PS3_FORCEINLINE uint64_t ppc_ldbrx(const void *ptr) noexcept
{
#if PS3_HAS_PPC64_LDBRX
    uint64_t out = 0;
    __asm__("ldbrx %0, 0, %1"
            : "=r"(out)
            : "r"(ptr), "m"(*static_cast<const Mem8 *>(ptr)));
    return out;
#else
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    const uint64_t lo = static_cast<uint64_t>(ppc_lwbrx(p));
    const uint64_t hi = static_cast<uint64_t>(ppc_lwbrx(p + 4));
    return lo | (hi << 32u);
#endif
}

PS3_FORCEINLINE void ppc_sthbrx(void *ptr, uint16_t v) noexcept
{
    __asm__("sthbrx %1, 0, %2"
            : "=m"(*static_cast<Mem2 *>(ptr))
            : "r"(static_cast<uint32_t>(v)), "r"(ptr));
}

PS3_FORCEINLINE void ppc_stwbrx(void *ptr, uint32_t v) noexcept
{
    __asm__("stwbrx %1, 0, %2"
            : "=m"(*static_cast<Mem4 *>(ptr))
            : "r"(v), "r"(ptr));
}

PS3_FORCEINLINE void ppc_stdbrx(void *ptr, uint64_t v) noexcept
{
#if PS3_HAS_PPC64_LDBRX
    __asm__("stdbrx %1, 0, %2"
            : "=m"(*static_cast<Mem8 *>(ptr))
            : "r"(v), "r"(ptr));
#else
    uint8_t *p = static_cast<uint8_t *>(ptr);
    ppc_stwbrx(p, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    ppc_stwbrx(p + 4, static_cast<uint32_t>(v >> 32u));
#endif
}
#endif // PS3_HAS_PPC64_ASM

} // namespace detail

// -----------------------------------------------------------------------------
// Aligned Fast-Path Scalar Little-Endian Loads & Stores
// -----------------------------------------------------------------------------
// Caller guarantees natural alignment (2B for u16, 4B for u32/f32, 8B for u64/f64).
// On Cell PPU, these compile directly to single lhbrx/lwbrx/ldbrx/sthbrx/stwbrx/stdbrx
// instructions with zero alignment-check branches.

PS3_FORCEINLINE uint8_t le_load_u8(const void *ptr) noexcept
{
    return *static_cast<const uint8_t *>(ptr);
}

PS3_FORCEINLINE int8_t le_load_s8(const void *ptr) noexcept
{
    return static_cast<int8_t>(le_load_u8(ptr));
}

PS3_FORCEINLINE void le_store_u8(void *ptr, uint8_t v) noexcept
{
    *static_cast<uint8_t *>(ptr) = v;
}

PS3_FORCEINLINE void le_store_s8(void *ptr, int8_t v) noexcept
{
    le_store_u8(ptr, static_cast<uint8_t>(v));
}

PS3_FORCEINLINE uint16_t le_load_u16_aligned(const void *ptr) noexcept
{
#if PS3_HAS_PPC64_ASM
    return detail::ppc_lhbrx(ptr);
#elif PS3_HOST_IS_BIG_ENDIAN
    return bswap16(detail::raw_host_load_u16(ptr));
#else
    return detail::raw_host_load_u16(ptr);
#endif
}

PS3_FORCEINLINE int16_t le_load_s16_aligned(const void *ptr) noexcept
{
    return static_cast<int16_t>(le_load_u16_aligned(ptr));
}

PS3_FORCEINLINE uint32_t le_load_u32_aligned(const void *ptr) noexcept
{
#if PS3_HAS_PPC64_ASM
    return detail::ppc_lwbrx(ptr);
#elif PS3_HOST_IS_BIG_ENDIAN
    return bswap32(detail::raw_host_load_u32(ptr));
#else
    return detail::raw_host_load_u32(ptr);
#endif
}

PS3_FORCEINLINE int32_t le_load_s32_aligned(const void *ptr) noexcept
{
    return static_cast<int32_t>(le_load_u32_aligned(ptr));
}

PS3_FORCEINLINE uint64_t le_load_u64_aligned(const void *ptr) noexcept
{
#if PS3_HAS_PPC64_ASM
    return detail::ppc_ldbrx(ptr);
#elif PS3_HOST_IS_BIG_ENDIAN
    return bswap64(detail::raw_host_load_u64(ptr));
#else
    return detail::raw_host_load_u64(ptr);
#endif
}

PS3_FORCEINLINE int64_t le_load_s64_aligned(const void *ptr) noexcept
{
    return static_cast<int64_t>(le_load_u64_aligned(ptr));
}

PS3_FORCEINLINE float le_load_f32_aligned(const void *ptr) noexcept
{
    return bits_to_f32(le_load_u32_aligned(ptr));
}

PS3_FORCEINLINE double le_load_f64_aligned(const void *ptr) noexcept
{
    return bits_to_f64(le_load_u64_aligned(ptr));
}

PS3_FORCEINLINE void le_store_u16_aligned(void *ptr, uint16_t v) noexcept
{
#if PS3_HAS_PPC64_ASM
    detail::ppc_sthbrx(ptr, v);
#elif PS3_HOST_IS_BIG_ENDIAN
    detail::raw_host_store_u16(ptr, bswap16(v));
#else
    detail::raw_host_store_u16(ptr, v);
#endif
}

PS3_FORCEINLINE void le_store_s16_aligned(void *ptr, int16_t v) noexcept
{
    le_store_u16_aligned(ptr, static_cast<uint16_t>(v));
}

PS3_FORCEINLINE void le_store_u32_aligned(void *ptr, uint32_t v) noexcept
{
#if PS3_HAS_PPC64_ASM
    detail::ppc_stwbrx(ptr, v);
#elif PS3_HOST_IS_BIG_ENDIAN
    detail::raw_host_store_u32(ptr, bswap32(v));
#else
    detail::raw_host_store_u32(ptr, v);
#endif
}

PS3_FORCEINLINE void le_store_s32_aligned(void *ptr, int32_t v) noexcept
{
    le_store_u32_aligned(ptr, static_cast<uint32_t>(v));
}

PS3_FORCEINLINE void le_store_u64_aligned(void *ptr, uint64_t v) noexcept
{
#if PS3_HAS_PPC64_ASM
    detail::ppc_stdbrx(ptr, v);
#elif PS3_HOST_IS_BIG_ENDIAN
    detail::raw_host_store_u64(ptr, bswap64(v));
#else
    detail::raw_host_store_u64(ptr, v);
#endif
}

PS3_FORCEINLINE void le_store_s64_aligned(void *ptr, int64_t v) noexcept
{
    le_store_u64_aligned(ptr, static_cast<uint64_t>(v));
}

PS3_FORCEINLINE void le_store_f32_aligned(void *ptr, float v) noexcept
{
    le_store_u32_aligned(ptr, f32_to_bits(v));
}

PS3_FORCEINLINE void le_store_f64_aligned(void *ptr, double v) noexcept
{
    le_store_u64_aligned(ptr, f64_to_bits(v));
}

// -----------------------------------------------------------------------------
// Unaligned-Safe Scalar Little-Endian Loads & Stores
// -----------------------------------------------------------------------------
// Safe at any byte offset on all architectures. On Cell PPU, naturally aligned
// addresses take the single-instruction byte-reversed fast path and unaligned
// addresses fall back to byte-wise LE assembly without raising an alignment trap.

PS3_FORCEINLINE uint16_t le_load_u16(const void *ptr) noexcept
{
#if PS3_HAS_PPC64_ASM
    if (PS3_LIKELY((reinterpret_cast<uintptr_t>(ptr) & 1u) == 0u))
        return detail::ppc_lhbrx(ptr);
    return detail::byte_load_le16(static_cast<const uint8_t *>(ptr));
#elif PS3_HOST_IS_BIG_ENDIAN
    return bswap16(detail::raw_host_load_u16(ptr));
#else
    return detail::raw_host_load_u16(ptr);
#endif
}

PS3_FORCEINLINE int16_t le_load_s16(const void *ptr) noexcept
{
    return static_cast<int16_t>(le_load_u16(ptr));
}

PS3_FORCEINLINE uint32_t le_load_u32(const void *ptr) noexcept
{
#if PS3_HAS_PPC64_ASM
    if (PS3_LIKELY((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u))
        return detail::ppc_lwbrx(ptr);
    return detail::byte_load_le32(static_cast<const uint8_t *>(ptr));
#elif PS3_HOST_IS_BIG_ENDIAN
    return bswap32(detail::raw_host_load_u32(ptr));
#else
    return detail::raw_host_load_u32(ptr);
#endif
}

PS3_FORCEINLINE int32_t le_load_s32(const void *ptr) noexcept
{
    return static_cast<int32_t>(le_load_u32(ptr));
}

PS3_FORCEINLINE uint64_t le_load_u64(const void *ptr) noexcept
{
#if PS3_HAS_PPC64_ASM
    if (PS3_LIKELY((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u))
        return detail::ppc_ldbrx(ptr);
    return detail::byte_load_le64(static_cast<const uint8_t *>(ptr));
#elif PS3_HOST_IS_BIG_ENDIAN
    return bswap64(detail::raw_host_load_u64(ptr));
#else
    return detail::raw_host_load_u64(ptr);
#endif
}

PS3_FORCEINLINE int64_t le_load_s64(const void *ptr) noexcept
{
    return static_cast<int64_t>(le_load_u64(ptr));
}

PS3_FORCEINLINE float le_load_f32(const void *ptr) noexcept
{
    return bits_to_f32(le_load_u32(ptr));
}

PS3_FORCEINLINE double le_load_f64(const void *ptr) noexcept
{
    return bits_to_f64(le_load_u64(ptr));
}

PS3_FORCEINLINE void le_store_u16(void *ptr, uint16_t v) noexcept
{
#if PS3_HAS_PPC64_ASM
    if (PS3_LIKELY((reinterpret_cast<uintptr_t>(ptr) & 1u) == 0u))
    {
        detail::ppc_sthbrx(ptr, v);
        return;
    }
    detail::byte_store_le16(static_cast<uint8_t *>(ptr), v);
#elif PS3_HOST_IS_BIG_ENDIAN
    detail::raw_host_store_u16(ptr, bswap16(v));
#else
    detail::raw_host_store_u16(ptr, v);
#endif
}

PS3_FORCEINLINE void le_store_s16(void *ptr, int16_t v) noexcept
{
    le_store_u16(ptr, static_cast<uint16_t>(v));
}

PS3_FORCEINLINE void le_store_u32(void *ptr, uint32_t v) noexcept
{
#if PS3_HAS_PPC64_ASM
    if (PS3_LIKELY((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u))
    {
        detail::ppc_stwbrx(ptr, v);
        return;
    }
    detail::byte_store_le32(static_cast<uint8_t *>(ptr), v);
#elif PS3_HOST_IS_BIG_ENDIAN
    detail::raw_host_store_u32(ptr, bswap32(v));
#else
    detail::raw_host_store_u32(ptr, v);
#endif
}

PS3_FORCEINLINE void le_store_s32(void *ptr, int32_t v) noexcept
{
    le_store_u32(ptr, static_cast<uint32_t>(v));
}

PS3_FORCEINLINE void le_store_u64(void *ptr, uint64_t v) noexcept
{
#if PS3_HAS_PPC64_ASM
    if (PS3_LIKELY((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u))
    {
        detail::ppc_stdbrx(ptr, v);
        return;
    }
    detail::byte_store_le64(static_cast<uint8_t *>(ptr), v);
#elif PS3_HOST_IS_BIG_ENDIAN
    detail::raw_host_store_u64(ptr, bswap64(v));
#else
    detail::raw_host_store_u64(ptr, v);
#endif
}

PS3_FORCEINLINE void le_store_s64(void *ptr, int64_t v) noexcept
{
    le_store_u64(ptr, static_cast<uint64_t>(v));
}

PS3_FORCEINLINE void le_store_f32(void *ptr, float v) noexcept
{
    le_store_u32(ptr, f32_to_bits(v));
}

PS3_FORCEINLINE void le_store_f64(void *ptr, double v) noexcept
{
    le_store_u64(ptr, f64_to_bits(v));
}

// -----------------------------------------------------------------------------
// Volatile MMIO Helpers (XenonRecomp-style volatile discipline + PPC eieio)
// -----------------------------------------------------------------------------

PS3_FORCEINLINE void io_barrier() noexcept
{
#if PS3_HAS_PPC64_ASM
    __asm__ __volatile__("eieio" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

PS3_FORCEINLINE uint8_t le_mmio_load_u8(const volatile void *ptr) noexcept
{
    return *static_cast<const volatile uint8_t *>(ptr);
}

PS3_FORCEINLINE uint16_t le_mmio_load_u16(const volatile void *ptr) noexcept
{
    const uint16_t raw = *static_cast<const volatile uint16_t *>(ptr);
#if PS3_SIMULATE_BIG_ENDIAN
    const uint16_t be_raw = bswap16(raw);
    return bswap16(be_raw);
#elif PS3_HOST_IS_BIG_ENDIAN
    return bswap16(raw);
#else
    return raw;
#endif
}

PS3_FORCEINLINE uint32_t le_mmio_load_u32(const volatile void *ptr) noexcept
{
    const uint32_t raw = *static_cast<const volatile uint32_t *>(ptr);
#if PS3_SIMULATE_BIG_ENDIAN
    const uint32_t be_raw = bswap32(raw);
    return bswap32(be_raw);
#elif PS3_HOST_IS_BIG_ENDIAN
    return bswap32(raw);
#else
    return raw;
#endif
}

PS3_FORCEINLINE uint64_t le_mmio_load_u64(const volatile void *ptr) noexcept
{
    const uint64_t raw = *static_cast<const volatile uint64_t *>(ptr);
#if PS3_SIMULATE_BIG_ENDIAN
    const uint64_t be_raw = bswap64(raw);
    return bswap64(be_raw);
#elif PS3_HOST_IS_BIG_ENDIAN
    return bswap64(raw);
#else
    return raw;
#endif
}

PS3_FORCEINLINE void le_mmio_store_u8(volatile void *ptr, uint8_t v) noexcept
{
    *static_cast<volatile uint8_t *>(ptr) = v;
}

PS3_FORCEINLINE void le_mmio_store_u16(volatile void *ptr, uint16_t v) noexcept
{
#if PS3_SIMULATE_BIG_ENDIAN
    const uint16_t swapped = bswap16(v);
    *static_cast<volatile uint16_t *>(ptr) = bswap16(swapped);
#elif PS3_HOST_IS_BIG_ENDIAN
    *static_cast<volatile uint16_t *>(ptr) = bswap16(v);
#else
    *static_cast<volatile uint16_t *>(ptr) = v;
#endif
}

PS3_FORCEINLINE void le_mmio_store_u32(volatile void *ptr, uint32_t v) noexcept
{
#if PS3_SIMULATE_BIG_ENDIAN
    const uint32_t swapped = bswap32(v);
    *static_cast<volatile uint32_t *>(ptr) = bswap32(swapped);
#elif PS3_HOST_IS_BIG_ENDIAN
    *static_cast<volatile uint32_t *>(ptr) = bswap32(v);
#else
    *static_cast<volatile uint32_t *>(ptr) = v;
#endif
}

PS3_FORCEINLINE void le_mmio_store_u64(volatile void *ptr, uint64_t v) noexcept
{
#if PS3_SIMULATE_BIG_ENDIAN
    const uint64_t swapped = bswap64(v);
    *static_cast<volatile uint64_t *>(ptr) = bswap64(swapped);
#elif PS3_HOST_IS_BIG_ENDIAN
    *static_cast<volatile uint64_t *>(ptr) = bswap64(v);
#else
    *static_cast<volatile uint64_t *>(ptr) = v;
#endif
}

// -----------------------------------------------------------------------------
// 128-bit Quadword (Qword128) & Optional __uint128_t Loads / Stores
// -----------------------------------------------------------------------------

PS3_FORCEINLINE Qword128 le_load_qwc128_aligned(const void *ptr) noexcept
{
#if PS3_HAS_ALTIVEC
    const __vector unsigned char raw = vec_ld(0, static_cast<const unsigned char *>(ptr));
    const __vector unsigned char perm = {
        7, 6, 5, 4, 3, 2, 1, 0,  15, 14, 13, 12, 11, 10, 9, 8
    };
    const __vector unsigned char swapped = vec_perm(raw, raw, perm);
    Qword128 out{};
    vec_st(swapped, 0, reinterpret_cast<unsigned char *>(&out));
    return out;
#elif PS3_SIMULATE_BIG_ENDIAN
    detail::SimVec128 raw{};
    std::memcpy(raw.b, ptr, 16u);
    const detail::SimVec128 swapped = detail::sim_vec_perm(raw, raw, kPermSwap64);
    Qword128 out{};
    out.lo = detail::raw_host_load_u64(swapped.b);
    out.hi = detail::raw_host_load_u64(swapped.b + 8);
    return out;
#else
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    return Qword128{le_load_u64_aligned(p), le_load_u64_aligned(p + 8)};
#endif
}

PS3_FORCEINLINE Qword128 le_load_qwc128(const void *ptr) noexcept
{
#if PS3_HAS_ALTIVEC
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const unsigned char *p = static_cast<const unsigned char *>(ptr);
    const __vector unsigned char perm64 = {
        7, 6, 5, 4, 3, 2, 1, 0,  15, 14, 13, 12, 11, 10, 9, 8
    };
    if (PS3_LIKELY((addr & 15u) == 0u))
    {
        const __vector unsigned char raw = vec_ld(0, p);
        const __vector unsigned char swapped = vec_perm(raw, raw, perm64);
        Qword128 out{};
        vec_st(swapped, 0, reinterpret_cast<unsigned char *>(&out));
        return out;
    }
    // Fused unaligned load + 64-bit lane byte-swap via lvsl + double vec_perm.
    const __vector unsigned char v0 = vec_ld(0, p);
    const __vector unsigned char v1 = vec_ld(15, p);
    const __vector unsigned char align_mask = vec_lvsl(0, p);
    const __vector unsigned char fused_mask = vec_perm(align_mask, align_mask, perm64);
    const __vector unsigned char swapped = vec_perm(v0, v1, fused_mask);
    Qword128 out{};
    vec_st(swapped, 0, reinterpret_cast<unsigned char *>(&out));
    return out;
#elif PS3_SIMULATE_BIG_ENDIAN
    // Simulate the exact fused lvsl + vec_perm path for unaligned accesses too.
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    const unsigned off = static_cast<unsigned>(reinterpret_cast<uintptr_t>(p) & 15u);
    if (off == 0u)
    {
        return le_load_qwc128_aligned(ptr);
    }
    // Construct a 32-byte window matching [aligned_base, aligned_base + 32)
    // without touching bytes outside [p, p + 16).
    detail::SimVec128 v0{};
    detail::SimVec128 v1{};
    for (unsigned i = 0; i < 16u; ++i)
    {
        const unsigned pos = off + i;
        if (pos < 16u)
            v0.b[pos] = p[i];
        else
            v1.b[pos - 16u] = p[i];
    }
    uint8_t align_mask[16];
    detail::sim_vec_lvsl(off, align_mask);
    detail::SimVec128 align_vec{};
    std::memcpy(align_vec.b, align_mask, 16u);
    const detail::SimVec128 fused = detail::sim_vec_perm(align_vec, align_vec, kPermSwap64);
    const detail::SimVec128 swapped = detail::sim_vec_perm(v0, v1, fused.b);
    Qword128 out{};
    out.lo = detail::raw_host_load_u64(swapped.b);
    out.hi = detail::raw_host_load_u64(swapped.b + 8);
    return out;
#else
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    return Qword128{le_load_u64(p), le_load_u64(p + 8)};
#endif
}

PS3_FORCEINLINE void le_store_qwc128_aligned(void *ptr, const Qword128 &q) noexcept
{
#if PS3_HAS_ALTIVEC
    const __vector unsigned char src = vec_ld(0, reinterpret_cast<const unsigned char *>(&q));
    const __vector unsigned char perm = {
        7, 6, 5, 4, 3, 2, 1, 0,  15, 14, 13, 12, 11, 10, 9, 8
    };
    const __vector unsigned char swapped = vec_perm(src, src, perm);
    vec_st(swapped, 0, static_cast<unsigned char *>(ptr));
#elif PS3_SIMULATE_BIG_ENDIAN
    detail::SimVec128 host_be{};
    detail::raw_host_store_u64(host_be.b, q.lo);
    detail::raw_host_store_u64(host_be.b + 8, q.hi);
    const detail::SimVec128 guest_le = detail::sim_vec_perm(host_be, host_be, kPermSwap64);
    std::memcpy(ptr, guest_le.b, 16u);
#else
    uint8_t *p = static_cast<uint8_t *>(ptr);
    le_store_u64_aligned(p, q.lo);
    le_store_u64_aligned(p + 8, q.hi);
#endif
}

PS3_FORCEINLINE void le_store_qwc128(void *ptr, const Qword128 &q) noexcept
{
#if PS3_HAS_ALTIVEC
    if (PS3_LIKELY((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u))
    {
        le_store_qwc128_aligned(ptr, q);
        return;
    }
    // Never read-modify-write surrounding bytes on unaligned 128-bit stores.
    uint8_t *p = static_cast<uint8_t *>(ptr);
    le_store_u64(p, q.lo);
    le_store_u64(p + 8, q.hi);
#elif PS3_SIMULATE_BIG_ENDIAN
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u)
    {
        le_store_qwc128_aligned(ptr, q);
        return;
    }
    uint8_t *p = static_cast<uint8_t *>(ptr);
    le_store_u64(p, q.lo);
    le_store_u64(p + 8, q.hi);
#else
    uint8_t *p = static_cast<uint8_t *>(ptr);
    le_store_u64(p, q.lo);
    le_store_u64(p + 8, q.hi);
#endif
}

#if defined(__SIZEOF_INT128__)
__extension__ using uint128_t = unsigned __int128;

PS3_FORCEINLINE uint128_t le_load_u128(const void *ptr) noexcept
{
    const Qword128 q = le_load_qwc128(ptr);
    return (static_cast<uint128_t>(q.hi) << 64u) | static_cast<uint128_t>(q.lo);
}

PS3_FORCEINLINE void le_store_u128(void *ptr, uint128_t v) noexcept
{
    const Qword128 q{
        static_cast<uint64_t>(v),
        static_cast<uint64_t>(v >> 64u)
    };
    le_store_qwc128(ptr, q);
}
#endif

// -----------------------------------------------------------------------------
// 128-bit Float4 / Uint32x4 Vector Loads & Stores (VU0 / VU1 / VIF / MMI)
// -----------------------------------------------------------------------------
// Preserves PS2 lane ordering (lane 0=X, 1=Y, 2=Z, 3=W) while converting each
// 32-bit lane between PS2 LE memory and host-endian register representation.

PS3_FORCEINLINE V4F32 le_load_v4f32_aligned(const void *ptr) noexcept
{
#if PS3_HAS_ALTIVEC
    const __vector unsigned char raw = vec_ld(0, static_cast<const unsigned char *>(ptr));
    const __vector unsigned char perm = {
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12
    };
    const __vector unsigned char swapped = vec_perm(raw, raw, perm);
    V4F32 out{};
    vec_st(swapped, 0, reinterpret_cast<unsigned char *>(out.v));
    return out;
#elif PS3_SIMULATE_BIG_ENDIAN
    detail::SimVec128 raw{};
    std::memcpy(raw.b, ptr, 16u);
    const detail::SimVec128 swapped = detail::sim_vec_perm(raw, raw, kPermSwap32);
    V4F32 out{};
    out.v[0] = bits_to_f32(detail::raw_host_load_u32(swapped.b + 0));
    out.v[1] = bits_to_f32(detail::raw_host_load_u32(swapped.b + 4));
    out.v[2] = bits_to_f32(detail::raw_host_load_u32(swapped.b + 8));
    out.v[3] = bits_to_f32(detail::raw_host_load_u32(swapped.b + 12));
    return out;
#else
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    V4F32 out{};
    out.v[0] = le_load_f32_aligned(p + 0);
    out.v[1] = le_load_f32_aligned(p + 4);
    out.v[2] = le_load_f32_aligned(p + 8);
    out.v[3] = le_load_f32_aligned(p + 12);
    return out;
#endif
}

PS3_FORCEINLINE V4F32 le_load_v4f32(const void *ptr) noexcept
{
#if PS3_HAS_ALTIVEC
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const unsigned char *p = static_cast<const unsigned char *>(ptr);
    const __vector unsigned char perm32 = {
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12
    };
    if (PS3_LIKELY((addr & 15u) == 0u))
    {
        const __vector unsigned char raw = vec_ld(0, p);
        const __vector unsigned char swapped = vec_perm(raw, raw, perm32);
        V4F32 out{};
        vec_st(swapped, 0, reinterpret_cast<unsigned char *>(out.v));
        return out;
    }
    const __vector unsigned char v0 = vec_ld(0, p);
    const __vector unsigned char v1 = vec_ld(15, p);
    const __vector unsigned char align_mask = vec_lvsl(0, p);
    const __vector unsigned char fused_mask = vec_perm(align_mask, align_mask, perm32);
    const __vector unsigned char swapped = vec_perm(v0, v1, fused_mask);
    V4F32 out{};
    vec_st(swapped, 0, reinterpret_cast<unsigned char *>(out.v));
    return out;
#elif PS3_SIMULATE_BIG_ENDIAN
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    const unsigned off = static_cast<unsigned>(reinterpret_cast<uintptr_t>(p) & 15u);
    if (off == 0u)
    {
        return le_load_v4f32_aligned(ptr);
    }
    detail::SimVec128 v0{};
    detail::SimVec128 v1{};
    for (unsigned i = 0; i < 16u; ++i)
    {
        const unsigned pos = off + i;
        if (pos < 16u)
            v0.b[pos] = p[i];
        else
            v1.b[pos - 16u] = p[i];
    }
    uint8_t align_mask[16];
    detail::sim_vec_lvsl(off, align_mask);
    detail::SimVec128 align_vec{};
    std::memcpy(align_vec.b, align_mask, 16u);
    const detail::SimVec128 fused = detail::sim_vec_perm(align_vec, align_vec, kPermSwap32);
    const detail::SimVec128 swapped = detail::sim_vec_perm(v0, v1, fused.b);
    V4F32 out{};
    out.v[0] = bits_to_f32(detail::raw_host_load_u32(swapped.b + 0));
    out.v[1] = bits_to_f32(detail::raw_host_load_u32(swapped.b + 4));
    out.v[2] = bits_to_f32(detail::raw_host_load_u32(swapped.b + 8));
    out.v[3] = bits_to_f32(detail::raw_host_load_u32(swapped.b + 12));
    return out;
#else
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    V4F32 out{};
    out.v[0] = le_load_f32(p + 0);
    out.v[1] = le_load_f32(p + 4);
    out.v[2] = le_load_f32(p + 8);
    out.v[3] = le_load_f32(p + 12);
    return out;
#endif
}

PS3_FORCEINLINE void le_store_v4f32_aligned(void *ptr, const V4F32 &vec) noexcept
{
#if PS3_HAS_ALTIVEC
    const __vector unsigned char src = vec_ld(0, reinterpret_cast<const unsigned char *>(vec.v));
    const __vector unsigned char perm = {
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12
    };
    const __vector unsigned char swapped = vec_perm(src, src, perm);
    vec_st(swapped, 0, static_cast<unsigned char *>(ptr));
#elif PS3_SIMULATE_BIG_ENDIAN
    detail::SimVec128 host_be{};
    detail::raw_host_store_u32(host_be.b + 0,  f32_to_bits(vec.v[0]));
    detail::raw_host_store_u32(host_be.b + 4,  f32_to_bits(vec.v[1]));
    detail::raw_host_store_u32(host_be.b + 8,  f32_to_bits(vec.v[2]));
    detail::raw_host_store_u32(host_be.b + 12, f32_to_bits(vec.v[3]));
    const detail::SimVec128 guest_le = detail::sim_vec_perm(host_be, host_be, kPermSwap32);
    std::memcpy(ptr, guest_le.b, 16u);
#else
    uint8_t *p = static_cast<uint8_t *>(ptr);
    le_store_f32_aligned(p + 0,  vec.v[0]);
    le_store_f32_aligned(p + 4,  vec.v[1]);
    le_store_f32_aligned(p + 8,  vec.v[2]);
    le_store_f32_aligned(p + 12, vec.v[3]);
#endif
}

PS3_FORCEINLINE void le_store_v4f32(void *ptr, const V4F32 &vec) noexcept
{
#if PS3_HAS_ALTIVEC || PS3_SIMULATE_BIG_ENDIAN
    if (PS3_LIKELY((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u))
    {
        le_store_v4f32_aligned(ptr, vec);
        return;
    }
    uint8_t *p = static_cast<uint8_t *>(ptr);
    le_store_f32(p + 0,  vec.v[0]);
    le_store_f32(p + 4,  vec.v[1]);
    le_store_f32(p + 8,  vec.v[2]);
    le_store_f32(p + 12, vec.v[3]);
#else
    uint8_t *p = static_cast<uint8_t *>(ptr);
    le_store_f32(p + 0,  vec.v[0]);
    le_store_f32(p + 4,  vec.v[1]);
    le_store_f32(p + 8,  vec.v[2]);
    le_store_f32(p + 12, vec.v[3]);
#endif
}

#if PS3_HAS_ALTIVEC
// Direct AltiVec __vector float overloads for hot VU0/VU1/RSX paths on Cell PPU.
PS3_FORCEINLINE __vector float le_load_altivec_f32_aligned(const void *ptr) noexcept
{
    const __vector unsigned char raw = vec_ld(0, static_cast<const unsigned char *>(ptr));
    const __vector unsigned char perm = {
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12
    };
    const __vector unsigned char swapped = vec_perm(raw, raw, perm);
    __vector float out;
    std::memcpy(&out, &swapped, sizeof(out));
    return out;
}

PS3_FORCEINLINE void le_store_altivec_f32_aligned(void *ptr, __vector float v) noexcept
{
    const __vector unsigned char perm = {
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12
    };
    __vector unsigned char raw;
    std::memcpy(&raw, &v, sizeof(raw));
    vec_st(vec_perm(raw, raw, perm), 0, static_cast<unsigned char *>(ptr));
}
#endif

PS3_FORCEINLINE V4U32 le_load_v4u32_aligned(const void *ptr) noexcept
{
    const V4F32 vf = le_load_v4f32_aligned(ptr);
    return V4U32{{
        f32_to_bits(vf.v[0]),
        f32_to_bits(vf.v[1]),
        f32_to_bits(vf.v[2]),
        f32_to_bits(vf.v[3])
    }};
}

PS3_FORCEINLINE void le_store_v4u32_aligned(void *ptr, const V4U32 &vec) noexcept
{
    const V4F32 vf{{
        bits_to_f32(vec.v[0]),
        bits_to_f32(vec.v[1]),
        bits_to_f32(vec.v[2]),
        bits_to_f32(vec.v[3])
    }};
    le_store_v4f32_aligned(ptr, vf);
}

PS3_FORCEINLINE V4U32 le_load_v4u32(const void *ptr) noexcept
{
    const V4F32 vf = le_load_v4f32(ptr);
    return V4U32{{
        f32_to_bits(vf.v[0]),
        f32_to_bits(vf.v[1]),
        f32_to_bits(vf.v[2]),
        f32_to_bits(vf.v[3])
    }};
}

PS3_FORCEINLINE void le_store_v4u32(void *ptr, const V4U32 &vec) noexcept
{
    const V4F32 vf{{
        bits_to_f32(vec.v[0]),
        bits_to_f32(vec.v[1]),
        bits_to_f32(vec.v[2]),
        bits_to_f32(vec.v[3])
    }};
    le_store_v4f32(ptr, vf);
}

// -----------------------------------------------------------------------------
// MIPS R5900 / R3000 Little-Endian Unaligned Load / Store Helpers
// (LWL, LWR, SWL, SWR, LDL, LDR, SDL, SDR)
// -----------------------------------------------------------------------------
// All shift/mask operations act on logical integer values produced by
// le_load_u32 / le_load_u64 and written back via le_store_u32 / le_store_u64,
// guaranteeing 100% identical R5900 semantics on Little-Endian and Big-Endian
// hosts with zero UB shift counts and zero alignment traps on Cell PPU.

PS3_FORCEINLINE uint64_t mips_lwl(const uint8_t *base, uint32_t addr, uint64_t prev_rt) noexcept
{
    const uint32_t aligned = addr & ~3u;
    const uint32_t offset = addr & 3u;
    const uint32_t mem = le_load_u32(base + aligned);
    const uint32_t shift = (3u - offset) * 8u;
    const uint32_t keep_mask = (shift == 0u) ? 0u : ((1u << shift) - 1u);
    const uint32_t merged32 = (static_cast<uint32_t>(prev_rt) & keep_mask) | (mem << shift);
    return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(merged32)));
}

PS3_FORCEINLINE uint64_t mips_lwr(const uint8_t *base, uint32_t addr, uint64_t prev_rt) noexcept
{
    const uint32_t aligned = addr & ~3u;
    const uint32_t offset = addr & 3u;
    const uint32_t mem = le_load_u32(base + aligned);
    const uint32_t shift = offset * 8u;
    const uint32_t keep_mask = (offset == 0u) ? 0u : (0xFFFFFFFFu << ((4u - offset) * 8u));
    const uint32_t merged32 = (static_cast<uint32_t>(prev_rt) & keep_mask) | (mem >> shift);
    if (offset == 0u)
    {
        // R5900 / MIPS III: full 4-byte LWR sign-extends bit 31 into bits 63..32.
        return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(merged32)));
    }
    // Partial LWR preserves bits 63..32 of prev_rt.
    return (prev_rt & 0xFFFFFFFF00000000ull) | static_cast<uint64_t>(merged32);
}

PS3_FORCEINLINE void mips_swl(uint8_t *base, uint32_t addr, uint32_t val) noexcept
{
    const uint32_t aligned = addr & ~3u;
    const uint32_t offset = addr & 3u;
    const uint32_t shift = (3u - offset) * 8u;
    const uint32_t mask = 0xFFFFFFFFu >> shift;
    const uint32_t old_data = le_load_u32(base + aligned);
    const uint32_t new_data = (old_data & ~mask) | ((val >> shift) & mask);
    le_store_u32(base + aligned, new_data);
}

PS3_FORCEINLINE void mips_swr(uint8_t *base, uint32_t addr, uint32_t val) noexcept
{
    const uint32_t aligned = addr & ~3u;
    const uint32_t offset = addr & 3u;
    const uint32_t shift = offset * 8u;
    const uint32_t mask = 0xFFFFFFFFu << shift;
    const uint32_t old_data = le_load_u32(base + aligned);
    const uint32_t new_data = (old_data & ~mask) | ((val << shift) & mask);
    le_store_u32(base + aligned, new_data);
}

PS3_FORCEINLINE uint64_t mips_ldl(const uint8_t *base, uint32_t addr, uint64_t prev_rt) noexcept
{
    const uint32_t aligned = addr & ~7u;
    const uint32_t offset = addr & 7u;
    const uint64_t mem = le_load_u64(base + aligned);
    const uint32_t shift = (7u - offset) * 8u;
    const uint64_t keep_mask = (shift == 0u) ? 0ull : ((1ull << shift) - 1ull);
    return (prev_rt & keep_mask) | (mem << shift);
}

PS3_FORCEINLINE uint64_t mips_ldr(const uint8_t *base, uint32_t addr, uint64_t prev_rt) noexcept
{
    const uint32_t aligned = addr & ~7u;
    const uint32_t offset = addr & 7u;
    const uint64_t mem = le_load_u64(base + aligned);
    const uint32_t shift = offset * 8u;
    const uint64_t keep_mask = (offset == 0u) ? 0ull : (0xFFFFFFFFFFFFFFFFull << ((8u - offset) * 8u));
    return (prev_rt & keep_mask) | (mem >> shift);
}

PS3_FORCEINLINE void mips_sdl(uint8_t *base, uint32_t addr, uint64_t val) noexcept
{
    const uint32_t aligned = addr & ~7u;
    const uint32_t offset = addr & 7u;
    const uint32_t shift = (7u - offset) * 8u;
    const uint64_t mask = 0xFFFFFFFFFFFFFFFFull >> shift;
    const uint64_t old_data = le_load_u64(base + aligned);
    const uint64_t new_data = (old_data & ~mask) | ((val >> shift) & mask);
    le_store_u64(base + aligned, new_data);
}

PS3_FORCEINLINE void mips_sdr(uint8_t *base, uint32_t addr, uint64_t val) noexcept
{
    const uint32_t aligned = addr & ~7u;
    const uint32_t offset = addr & 7u;
    const uint32_t shift = offset * 8u;
    const uint64_t mask = 0xFFFFFFFFFFFFFFFFull << shift;
    const uint64_t old_data = le_load_u64(base + aligned);
    const uint64_t new_data = (old_data & ~mask) | ((val << shift) & mask);
    le_store_u64(base + aligned, new_data);
}

// -----------------------------------------------------------------------------
// PS2 Hardware Tag Decoders & Encoders (Zero C++ Bitfield Endianness UB)
// -----------------------------------------------------------------------------

// --- 1. PS2 DMAC 128-bit DMAtag ---
// Bits [15:0]   QWC   (quadword count)
// Bits [25:16]  unused
// Bits [27:26]  PCE   (priority control enable)
// Bits [30:28]  ID    (REFE/CNT/NEXT/REF/REFS/CALL/RET/END)
// Bit  [31]     IRQ   (interrupt request)
// Bits [62:32]  ADDR  (next tag or transfer address)
// Bit  [63]     SPR   (0=RDRAM, 1=Scratchpad)
// Bits [95:64]  DATA0 (lower 32-bit immediate / VIFcode if TTE=1)
// Bits [127:96] DATA1 (upper 32-bit immediate / VIFcode if TTE=1)

enum Ps2DmaTagId : uint8_t
{
    PS2_DMATAG_REFE = 0,
    PS2_DMATAG_CNT  = 1,
    PS2_DMATAG_NEXT = 2,
    PS2_DMATAG_REF  = 3,
    PS2_DMATAG_REFS = 4,
    PS2_DMATAG_CALL = 5,
    PS2_DMATAG_RET  = 6,
    PS2_DMATAG_END  = 7
};

struct Ps2DmaTag
{
    uint16_t qwc;
    uint8_t  pce;
    uint8_t  id;
    bool     irq;
    uint32_t addr;   // 31-bit address field [62:32]
    bool     spr;    // bit 63
    uint32_t data0;  // bits [95:64]
    uint32_t data1;  // bits [127:96]
};

PS3_FORCEINLINE constexpr Ps2DmaTag decode_dma_tag_qwc(const Qword128 &q) noexcept
{
    return Ps2DmaTag{
        static_cast<uint16_t>(q.lo & 0xFFFFu),
        static_cast<uint8_t>((q.lo >> 26u) & 0x3u),
        static_cast<uint8_t>((q.lo >> 28u) & 0x7u),
        ((q.lo >> 31u) & 1ull) != 0ull,
        static_cast<uint32_t>((q.lo >> 32u) & 0x7FFFFFFFu),
        ((q.lo >> 63u) & 1ull) != 0ull,
        static_cast<uint32_t>(q.hi & 0xFFFFFFFFu),
        static_cast<uint32_t>(q.hi >> 32u)
    };
}

PS3_FORCEINLINE Ps2DmaTag decode_dma_tag(const void *ptr) noexcept
{
    return decode_dma_tag_qwc(le_load_qwc128(ptr));
}

PS3_FORCEINLINE constexpr Qword128 encode_dma_tag_qwc(const Ps2DmaTag &t) noexcept
{
    const uint64_t lo =
        static_cast<uint64_t>(t.qwc) |
        (static_cast<uint64_t>(t.pce & 0x3u) << 26u) |
        (static_cast<uint64_t>(t.id & 0x7u) << 28u) |
        (static_cast<uint64_t>(t.irq ? 1u : 0u) << 31u) |
        (static_cast<uint64_t>(t.addr & 0x7FFFFFFFu) << 32u) |
        (static_cast<uint64_t>(t.spr ? 1u : 0u) << 63u);
    const uint64_t hi =
        static_cast<uint64_t>(t.data0) |
        (static_cast<uint64_t>(t.data1) << 32u);
    return Qword128{lo, hi};
}

PS3_FORCEINLINE void store_dma_tag(void *dst, const Ps2DmaTag &t) noexcept
{
    le_store_qwc128(dst, encode_dma_tag_qwc(t));
}

// --- 2. PS2 VIF 32-bit VIFcode ---
// Bits [15:0]  IMM (immediate; UNPACK: addr[9:0], usn[14], flg[15]; STCYCL: cl[7:0], wl[15:8])
// Bits [23:16] NUM (count; 0 means 256 for UNPACK/MPG)
// Bits [30:24] CMD (7-bit opcode; UNPACK when (cmd & 0x60) == 0x60)
// Bit  [31]    IRQ (interrupt flag)

struct Ps2VifCode
{
    uint16_t imm;
    uint8_t  num;
    uint8_t  cmd; // 7-bit opcode (IRQ bit stripped)
    bool     irq;

    PS3_FORCEINLINE constexpr uint32_t num_effective() const noexcept
    {
        return (num == 0u) ? 256u : static_cast<uint32_t>(num);
    }

    PS3_FORCEINLINE constexpr bool is_unpack() const noexcept
    {
        return (cmd & 0x60u) == 0x60u;
    }

    PS3_FORCEINLINE constexpr uint8_t unpack_vl() const noexcept { return cmd & 0x3u; }
    PS3_FORCEINLINE constexpr uint8_t unpack_vn() const noexcept { return (cmd >> 2u) & 0x3u; }
    PS3_FORCEINLINE constexpr uint8_t unpack_components() const noexcept { return static_cast<uint8_t>(unpack_vn() + 1u); }
    PS3_FORCEINLINE constexpr bool    unpack_mask() const noexcept { return (cmd & 0x10u) != 0u; }
    PS3_FORCEINLINE constexpr uint16_t unpack_addr() const noexcept { return static_cast<uint16_t>(imm & 0x3FFu); }
    PS3_FORCEINLINE constexpr bool    unpack_usn() const noexcept { return (imm & 0x4000u) != 0u; }
    PS3_FORCEINLINE constexpr bool    unpack_flg() const noexcept { return (imm & 0x8000u) != 0u; }

    PS3_FORCEINLINE constexpr uint8_t stcycl_cl() const noexcept { return static_cast<uint8_t>(imm & 0xFFu); }
    PS3_FORCEINLINE constexpr uint8_t stcycl_wl() const noexcept { return static_cast<uint8_t>((imm >> 8u) & 0xFFu); }
};

PS3_FORCEINLINE constexpr Ps2VifCode decode_vif_code_u32(uint32_t word) noexcept
{
    return Ps2VifCode{
        static_cast<uint16_t>(word & 0xFFFFu),
        static_cast<uint8_t>((word >> 16u) & 0xFFu),
        static_cast<uint8_t>((word >> 24u) & 0x7Fu),
        ((word >> 31u) & 1u) != 0u
    };
}

PS3_FORCEINLINE Ps2VifCode decode_vif_code(const void *ptr) noexcept
{
    return decode_vif_code_u32(le_load_u32(ptr));
}

PS3_FORCEINLINE constexpr uint32_t encode_vif_code_u32(const Ps2VifCode &v) noexcept
{
    return static_cast<uint32_t>(v.imm) |
           (static_cast<uint32_t>(v.num) << 16u) |
           (static_cast<uint32_t>(v.cmd & 0x7Fu) << 24u) |
           (static_cast<uint32_t>(v.irq ? 1u : 0u) << 31u);
}

PS3_FORCEINLINE void store_vif_code(void *dst, const Ps2VifCode &v) noexcept
{
    le_store_u32(dst, encode_vif_code_u32(v));
}

// --- 3. PS2 GIF 128-bit GIFtag ---
// Bits [14:0]   NLOOP (repeat count)
// Bit  [15]     EOP   (end of packet)
// Bits [45:16]  unused
// Bit  [46]     PRE   (PRIM field enable)
// Bits [57:47]  PRIM  (11-bit GS PRIM register value)
// Bits [59:58]  FLG   (0=PACKED, 1=REGLIST, 2=IMAGE, 3=DISABLED/IMAGE)
// Bits [63:60]  NREG  (number of register descriptors; 0 denotes 16)
// Bits [127:64] REGS  (16 x 4-bit register descriptors, REGS0..REGS15)

enum Ps2GifFlg : uint8_t
{
    PS2_GIF_PACKED   = 0,
    PS2_GIF_REGLIST  = 1,
    PS2_GIF_IMAGE    = 2,
    PS2_GIF_DISABLED = 3
};

struct Ps2GifTag
{
    uint16_t nloop; // 15-bit [14:0]
    bool     eop;   // bit 15
    bool     pre;   // bit 46
    uint16_t prim;  // 11-bit [57:47]
    uint8_t  flg;   // 2-bit  [59:58]
    uint8_t  nreg;  // 4-bit  [63:60] (raw; 0 means 16)
    uint64_t regs;  // 64-bit [127:64]

    PS3_FORCEINLINE constexpr uint32_t nreg_effective() const noexcept
    {
        return (nreg == 0u) ? 16u : static_cast<uint32_t>(nreg);
    }

    PS3_FORCEINLINE constexpr uint8_t reg(uint32_t index) const noexcept
    {
        return static_cast<uint8_t>((regs >> ((index & 15u) * 4u)) & 0xFu);
    }

    PS3_FORCEINLINE constexpr uint64_t payload_bytes() const noexcept
    {
        if (flg == PS2_GIF_PACKED)
        {
            return static_cast<uint64_t>(nloop) * nreg_effective() * 16ull;
        }
        if (flg == PS2_GIF_REGLIST)
        {
            const uint64_t raw = static_cast<uint64_t>(nloop) * nreg_effective() * 8ull;
            return (raw + 15ull) & ~15ull;
        }
        // IMAGE (2) and DISABLED (3) both transfer NLOOP quadwords.
        return static_cast<uint64_t>(nloop) * 16ull;
    }

    PS3_FORCEINLINE constexpr uint64_t payload_qwords() const noexcept
    {
        return payload_bytes() >> 4u;
    }
};

PS3_FORCEINLINE constexpr Ps2GifTag decode_gif_tag_qwc(const Qword128 &q) noexcept
{
    return Ps2GifTag{
        static_cast<uint16_t>(q.lo & 0x7FFFu),
        ((q.lo >> 15u) & 1ull) != 0ull,
        ((q.lo >> 46u) & 1ull) != 0ull,
        static_cast<uint16_t>((q.lo >> 47u) & 0x7FFu),
        static_cast<uint8_t>((q.lo >> 58u) & 0x3u),
        static_cast<uint8_t>((q.lo >> 60u) & 0xFu),
        q.hi
    };
}

PS3_FORCEINLINE Ps2GifTag decode_gif_tag(const void *ptr) noexcept
{
    return decode_gif_tag_qwc(le_load_qwc128(ptr));
}

PS3_FORCEINLINE constexpr Qword128 encode_gif_tag_qwc(const Ps2GifTag &g) noexcept
{
    const uint64_t lo =
        static_cast<uint64_t>(g.nloop & 0x7FFFu) |
        (static_cast<uint64_t>(g.eop ? 1u : 0u) << 15u) |
        (static_cast<uint64_t>(g.pre ? 1u : 0u) << 46u) |
        (static_cast<uint64_t>(g.prim & 0x7FFu) << 47u) |
        (static_cast<uint64_t>(g.flg & 0x3u) << 58u) |
        (static_cast<uint64_t>(g.nreg & 0xFu) << 60u);
    return Qword128{lo, g.regs};
}

PS3_FORCEINLINE void store_gif_tag(void *dst, const Ps2GifTag &g) noexcept
{
    le_store_qwc128(dst, encode_gif_tag_qwc(g));
}

} // namespace ps3

#endif // PS3_PORT_RUNTIME_PS3_ENDIAN_H
