// Out-of-line PS2 guest memory helpers for PS3 PPU generated code.
// Compiled at -O3 inside ps2_runtime (WITHOUT PS2X_PS3_OUTLINE_MEM defined) so
// all 20 tiny helpers stay hot in Cell PPU's 32 KiB L1 I-cache while shrinking
// recompiled codegen .text by >2x and speeding up ppu-g++ compilation ~4-5x.
//
// Performance invariants:
// - m_rdram is 16-byte aligned with a 16-byte zeroed guard tail (PS2_RAM_SIZE + 16),
//   so masking off = addr & PS2_RAM_MASK never reads/writes out of bounds and
//   eliminates Ps2FastRangeIsContiguous checks from the hot path.
// - Slow paths (special addresses / runtime->Load*/Store*) are isolated into
//   [[gnu::noinline, gnu::cold]] tail-callable helpers so GCC emits ZERO stack
//   frame (no stdu/addi/mflr/r30) on the fast path.
// - Fast path uses direct PPC64 indexed byte-reversed instructions (lhbrx/lwbrx/
//   ldbrx/sthbrx/stwbrx/stdbrx) and TOC-free AltiVec vec_ld/vec_perm/vec_st
//   without dead alignment branches.

#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"

namespace
{

// Fast-path address filter: true iff `addr` is guaranteed to map directly to
// RDRAM (cached 0x00000000..0x0FFFFFFF or uncached 0x20000000..0x2FFFFFFF) and
// is NEVER a PS2 special address (I/O, VU, GS, BIOS, Scratchpad, KSEG2/3).
// Compiles to a single PPC64 `andis.` instruction.
static inline __attribute__((always_inline)) bool ps3IsNonFastAddress(uint32_t addr) noexcept
{
    return (static_cast<uint64_t>(addr) & 0xD0000000ull) != 0ull;
}

#if (defined(__PS3__) || defined(__PPU__) || defined(__powerpc64__)) && !defined(PS3_FORCE_SIMULATE_BIG_ENDIAN)

static inline __attribute__((always_inline)) uint8_t ps3RawRead8(const uint8_t *rdram, uintptr_t off) noexcept
{
    return rdram[off];
}

static inline __attribute__((always_inline)) uint16_t ps3RawRead16(const uint8_t *rdram, uintptr_t off) noexcept
{
    uint16_t v;
    std::memcpy(&v, rdram + off, sizeof(v));
    return __builtin_bswap16(v);
}

static inline __attribute__((always_inline)) uint32_t ps3RawRead32(const uint8_t *rdram, uintptr_t off) noexcept
{
    uint32_t v;
    std::memcpy(&v, rdram + off, sizeof(v));
    return __builtin_bswap32(v);
}

static inline __attribute__((always_inline)) uint64_t ps3RawRead64(const uint8_t *rdram, uintptr_t off) noexcept
{
#if defined(PS3_HAS_PPC64_LDBRX) && !PS3_HAS_PPC64_LDBRX
    const uint64_t lo = static_cast<uint64_t>(ps3RawRead32(rdram, off));
    const uint64_t hi = static_cast<uint64_t>(ps3RawRead32(rdram, off + 4u));
    return lo | (hi << 32u);
#else
    uint64_t v;
    std::memcpy(&v, rdram + off, sizeof(v));
    return __builtin_bswap64(v);
#endif
}

static inline __attribute__((always_inline)) void ps3RawWrite8(uint8_t *rdram, uintptr_t off, uint8_t val) noexcept
{
    rdram[off] = val;
}

static inline __attribute__((always_inline)) void ps3RawWrite16(uint8_t *rdram, uintptr_t off, uint16_t val) noexcept
{
    const uint16_t v = __builtin_bswap16(val);
    std::memcpy(rdram + off, &v, sizeof(v));
}

static inline __attribute__((always_inline)) void ps3RawWrite32(uint8_t *rdram, uintptr_t off, uint32_t val) noexcept
{
    const uint32_t v = __builtin_bswap32(val);
    std::memcpy(rdram + off, &v, sizeof(v));
}

static inline __attribute__((always_inline)) void ps3RawWrite64(uint8_t *rdram, uintptr_t off, uint64_t val) noexcept
{
#if defined(PS3_HAS_PPC64_LDBRX) && !PS3_HAS_PPC64_LDBRX
    ps3RawWrite32(rdram, off, static_cast<uint32_t>(val & 0xFFFFFFFFu));
    ps3RawWrite32(rdram, off + 4u, static_cast<uint32_t>(val >> 32u));
#else
    const uint64_t v = __builtin_bswap64(val);
    std::memcpy(rdram + off, &v, sizeof(v));
#endif
}

#if defined(__ALTIVEC__)
// Constructs {3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12} purely in VMX registers
// without touching .rodata or TOC (eliminates r30 save/restore and stack frame).
// Passing a 16-byte-aligned base pointer avoids an extra `li rX, 0` instruction.
static inline __attribute__((always_inline)) __vector unsigned char ps3Swap32Perm(const uint8_t *aligned16) noexcept
{
    __vector unsigned char id;
    __asm__("lvsl %0, 0, %1" : "=v"(id) : "r"(aligned16));
    return vec_xor(id, vec_splat_u8(3));
}

static inline __attribute__((always_inline)) __m128i ps3RawRead128(const uint8_t *rdram, uintptr_t alignedOff) noexcept
{
    const __vector unsigned char raw = vec_ld(static_cast<intptr_t>(alignedOff), rdram);
    const __vector unsigned char swapped = vec_perm(raw, raw, ps3Swap32Perm(rdram));
    return reinterpret_cast<__m128i>(swapped);
}

static inline __attribute__((always_inline)) void ps3RawWrite128(uint8_t *rdram, uintptr_t alignedOff, __m128i val) noexcept
{
    const __vector unsigned char raw = reinterpret_cast<__vector unsigned char>(val);
    const __vector unsigned char swapped = vec_perm(raw, raw, ps3Swap32Perm(rdram));
    vec_st(swapped, static_cast<intptr_t>(alignedOff), rdram);
}
#else
static inline __attribute__((always_inline)) __m128i ps3RawRead128(const uint8_t *rdram, uintptr_t alignedOff) noexcept
{
    return Ps2FastRead128(rdram, static_cast<uint32_t>(alignedOff));
}

static inline __attribute__((always_inline)) void ps3RawWrite128(uint8_t *rdram, uintptr_t alignedOff, __m128i val) noexcept
{
    Ps2FastWrite128(rdram, static_cast<uint32_t>(alignedOff), val);
}
#endif

#else // Non-PPC64 fallback

static inline __attribute__((always_inline)) uint8_t ps3RawRead8(const uint8_t *rdram, uintptr_t off) noexcept
{
    return Ps2FastRead8(rdram, static_cast<uint32_t>(off));
}
static inline __attribute__((always_inline)) uint16_t ps3RawRead16(const uint8_t *rdram, uintptr_t off) noexcept
{
    return Ps2FastRead16(rdram, static_cast<uint32_t>(off));
}
static inline __attribute__((always_inline)) uint32_t ps3RawRead32(const uint8_t *rdram, uintptr_t off) noexcept
{
    return Ps2FastRead32(rdram, static_cast<uint32_t>(off));
}
static inline __attribute__((always_inline)) uint64_t ps3RawRead64(const uint8_t *rdram, uintptr_t off) noexcept
{
    return Ps2FastRead64(rdram, static_cast<uint32_t>(off));
}
static inline __attribute__((always_inline)) __m128i ps3RawRead128(const uint8_t *rdram, uintptr_t alignedOff) noexcept
{
    return Ps2FastRead128(rdram, static_cast<uint32_t>(alignedOff));
}
static inline __attribute__((always_inline)) void ps3RawWrite8(uint8_t *rdram, uintptr_t off, uint8_t val) noexcept
{
    Ps2FastWrite8(rdram, static_cast<uint32_t>(off), val);
}
static inline __attribute__((always_inline)) void ps3RawWrite16(uint8_t *rdram, uintptr_t off, uint16_t val) noexcept
{
    Ps2FastWrite16(rdram, static_cast<uint32_t>(off), val);
}
static inline __attribute__((always_inline)) void ps3RawWrite32(uint8_t *rdram, uintptr_t off, uint32_t val) noexcept
{
    Ps2FastWrite32(rdram, static_cast<uint32_t>(off), val);
}
static inline __attribute__((always_inline)) void ps3RawWrite64(uint8_t *rdram, uintptr_t off, uint64_t val) noexcept
{
    Ps2FastWrite64(rdram, static_cast<uint32_t>(off), val);
}
static inline __attribute__((always_inline)) void ps3RawWrite128(uint8_t *rdram, uintptr_t alignedOff, __m128i val) noexcept
{
    Ps2FastWrite128(rdram, static_cast<uint32_t>(alignedOff), val);
}

#endif

// Fast Scratchpad classifier for slow-path helpers: handles 0x70000000..0x70003FFF
// and KSEG alias 0xF0000000..0xF0003FFF directly without try/catch, PS2Memory
// dispatch, or drainCompletedDmacHandlers() mutex lock. Unaligned 16/32/64-bit
// accesses fall through to runtime->Load*/Store* for exact MIPS exception behavior.
static inline __attribute__((always_inline)) bool ps3TryScratchpadOffset(
    uint32_t addr, uint32_t width, uint32_t alignMask, uint32_t &spOff) noexcept
{
    const uint32_t off = (addr & 0x7FFFFFFFu) - PS2_SCRATCHPAD_BASE;
    if (__builtin_expect(off <= (PS2_SCRATCHPAD_SIZE - width) && (off & alignMask) == 0u, 1))
    {
        spOff = off;
        return true;
    }
    return false;
}

static inline __attribute__((always_inline)) bool ps3IsUncachedAccelRdram(uint32_t addr) noexcept
{
    return (addr - 0x30000000u) < 0x10000000u;
}

static inline __attribute__((always_inline)) __m128i ps3ScratchpadRead128(const uint8_t *sp, uint32_t spOff) noexcept
{
#if defined(__ALTIVEC__) && (defined(__PS3__) || defined(__PPU__) || defined(__powerpc64__)) && !defined(PS3_FORCE_SIMULATE_BIG_ENDIAN)
    if (__builtin_expect((reinterpret_cast<uintptr_t>(sp) & 15u) == 0u, 1))
        return ps3RawRead128(sp, spOff);
#endif
    return Ps2MakeM128iFromU32x4(
        ps3RawRead32(sp, spOff + 0u),
        ps3RawRead32(sp, spOff + 4u),
        ps3RawRead32(sp, spOff + 8u),
        ps3RawRead32(sp, spOff + 12u));
}

static inline __attribute__((always_inline)) void ps3ScratchpadWrite128(uint8_t *sp, uint32_t spOff, __m128i val) noexcept
{
#if defined(__ALTIVEC__) && (defined(__PS3__) || defined(__PPU__) || defined(__powerpc64__)) && !defined(PS3_FORCE_SIMULATE_BIG_ENDIAN)
    if (__builtin_expect((reinterpret_cast<uintptr_t>(sp) & 15u) == 0u, 1))
    {
        ps3RawWrite128(sp, spOff, val);
        return;
    }
#endif
    Ps2GprSlot slot;
    slot.v = val;
    ps3RawWrite32(sp, spOff + 0u, slot.w[0]);
    ps3RawWrite32(sp, spOff + 4u, slot.w[1]);
    ps3RawWrite32(sp, spOff + 8u, slot.w[2]);
    ps3RawWrite32(sp, spOff + 12u, slot.w[3]);
}

} // namespace

extern "C" {

[[gnu::noinline, gnu::cold]] uint8_t ps3SlowMemRead8(uint8_t *rdram, PS2Runtime *runtime, uint32_t addr)
{
    uint32_t spOff = 0u;
    if (ps3TryScratchpadOffset(addr, 1u, 0u, spOff))
    {
        if (const uint8_t *sp = runtime->memory().getScratchpad())
            return ps3RawRead8(sp, spOff);
    }
    if (ps3IsUncachedAccelRdram(addr) || !PS2Runtime::isSpecialAddress(addr))
        return ps3RawRead8(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK);
    return runtime->Load8(rdram, runtime->activeEeContext(), addr);
}

[[gnu::noinline, gnu::cold]] uint16_t ps3SlowMemRead16(uint8_t *rdram, PS2Runtime *runtime, uint32_t addr)
{
    uint32_t spOff = 0u;
    if (ps3TryScratchpadOffset(addr, 2u, 1u, spOff))
    {
        if (const uint8_t *sp = runtime->memory().getScratchpad())
            return ps3RawRead16(sp, spOff);
    }
    if (ps3IsUncachedAccelRdram(addr) || !PS2Runtime::isSpecialAddress(addr))
        return ps3RawRead16(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK);
    return runtime->Load16(rdram, runtime->activeEeContext(), addr);
}

[[gnu::noinline, gnu::cold]] uint32_t ps3SlowMemRead32(uint8_t *rdram, PS2Runtime *runtime, uint32_t addr)
{
    uint32_t spOff = 0u;
    if (ps3TryScratchpadOffset(addr, 4u, 3u, spOff))
    {
        if (const uint8_t *sp = runtime->memory().getScratchpad())
            return ps3RawRead32(sp, spOff);
    }
    if (ps3IsUncachedAccelRdram(addr) || !PS2Runtime::isSpecialAddress(addr))
        return ps3RawRead32(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK);
    return runtime->Load32(rdram, runtime->activeEeContext(), addr);
}

[[gnu::noinline, gnu::cold]] uint64_t ps3SlowMemRead64(uint8_t *rdram, PS2Runtime *runtime, uint32_t addr)
{
    uint32_t spOff = 0u;
    if (ps3TryScratchpadOffset(addr, 8u, 7u, spOff))
    {
        if (const uint8_t *sp = runtime->memory().getScratchpad())
            return ps3RawRead64(sp, spOff);
    }
    if (ps3IsUncachedAccelRdram(addr) || !PS2Runtime::isSpecialAddress(addr))
        return ps3RawRead64(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK);
    return runtime->Load64(rdram, runtime->activeEeContext(), addr);
}

[[gnu::noinline, gnu::cold]] __m128i ps3SlowMemRead128(uint8_t *rdram, PS2Runtime *runtime, uint32_t addr)
{
    const uint32_t a = addr & ~0xFu;
    uint32_t spOff = 0u;
    if (ps3TryScratchpadOffset(a, 16u, 0u, spOff))
    {
        if (const uint8_t *sp = runtime->memory().getScratchpad())
            return ps3ScratchpadRead128(sp, spOff);
    }
    if (ps3IsUncachedAccelRdram(a) || !PS2Runtime::isSpecialAddress(a))
        return ps3RawRead128(rdram, static_cast<uintptr_t>(a) & PS2_RAM_MASK);
    return runtime->Load128(rdram, runtime->activeEeContext(), a);
}

[[gnu::noinline, gnu::cold]] void ps3SlowMemWrite8(uint8_t *rdram, PS2Runtime *runtime, uint32_t addr, uint8_t val)
{
    uint32_t spOff = 0u;
    if (ps3TryScratchpadOffset(addr, 1u, 0u, spOff))
    {
        if (uint8_t *sp = runtime->memory().getScratchpad())
        {
            ps3RawWrite8(sp, spOff, val);
            return;
        }
    }
    if (ps3IsUncachedAccelRdram(addr) || !PS2Runtime::isSpecialAddress(addr))
        ps3RawWrite8(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK, val);
    else
        runtime->Store8(rdram, runtime->activeEeContext(), addr, val);
}

[[gnu::noinline, gnu::cold]] void ps3SlowMemWrite16(uint8_t *rdram, PS2Runtime *runtime, uint32_t addr, uint16_t val)
{
    uint32_t spOff = 0u;
    if (ps3TryScratchpadOffset(addr, 2u, 1u, spOff))
    {
        if (uint8_t *sp = runtime->memory().getScratchpad())
        {
            ps3RawWrite16(sp, spOff, val);
            return;
        }
    }
    if (ps3IsUncachedAccelRdram(addr) || !PS2Runtime::isSpecialAddress(addr))
        ps3RawWrite16(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK, val);
    else
        runtime->Store16(rdram, runtime->activeEeContext(), addr, val);
}

[[gnu::noinline, gnu::cold]] void ps3SlowMemWrite32(uint8_t *rdram, PS2Runtime *runtime, uint32_t addr, uint32_t val)
{
    uint32_t spOff = 0u;
    if (ps3TryScratchpadOffset(addr, 4u, 3u, spOff))
    {
        if (uint8_t *sp = runtime->memory().getScratchpad())
        {
            ps3RawWrite32(sp, spOff, val);
            return;
        }
    }
    if (ps3IsUncachedAccelRdram(addr) || !PS2Runtime::isSpecialAddress(addr))
        ps3RawWrite32(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK, val);
    else
        runtime->Store32(rdram, runtime->activeEeContext(), addr, val);
}

[[gnu::noinline, gnu::cold]] void ps3SlowMemWrite64(uint8_t *rdram, PS2Runtime *runtime, uint32_t addr, uint64_t val)
{
    uint32_t spOff = 0u;
    if (ps3TryScratchpadOffset(addr, 8u, 7u, spOff))
    {
        if (uint8_t *sp = runtime->memory().getScratchpad())
        {
            ps3RawWrite64(sp, spOff, val);
            return;
        }
    }
    if (ps3IsUncachedAccelRdram(addr) || !PS2Runtime::isSpecialAddress(addr))
        ps3RawWrite64(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK, val);
    else
        runtime->Store64(rdram, runtime->activeEeContext(), addr, val);
}

[[gnu::noinline, gnu::cold]] void ps3SlowMemWrite128(uint8_t *rdram, PS2Runtime *runtime, uint32_t addr, __m128i val)
{
    const uint32_t a = addr & ~0xFu;
    uint32_t spOff = 0u;
    if (ps3TryScratchpadOffset(a, 16u, 0u, spOff))
    {
        if (uint8_t *sp = runtime->memory().getScratchpad())
        {
            ps3ScratchpadWrite128(sp, spOff, val);
            return;
        }
    }
    if (ps3IsUncachedAccelRdram(a) || !PS2Runtime::isSpecialAddress(a))
        ps3RawWrite128(rdram, static_cast<uintptr_t>(a) & PS2_RAM_MASK, val);
    else
        runtime->Store128(rdram, runtime->activeEeContext(), a, val);
}

uint8_t ps3FastRead8(const uint8_t *rdram, uint32_t addr)
{
    return ps3RawRead8(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK);
}

uint16_t ps3FastRead16(const uint8_t *rdram, uint32_t addr)
{
    return ps3RawRead16(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK);
}

uint32_t ps3FastRead32(const uint8_t *rdram, uint32_t addr)
{
    return ps3RawRead32(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK);
}

uint64_t ps3FastRead64(const uint8_t *rdram, uint32_t addr)
{
    return ps3RawRead64(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK);
}

__m128i ps3FastRead128(const uint8_t *rdram, uint32_t addr)
{
    return ps3RawRead128(rdram, static_cast<uintptr_t>(addr) & (PS2_RAM_MASK & ~0xFu));
}

void ps3FastWrite8(uint8_t *rdram, uint32_t addr, uint8_t val)
{
    ps3RawWrite8(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK, val);
}

void ps3FastWrite16(uint8_t *rdram, uint32_t addr, uint16_t val)
{
    ps3RawWrite16(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK, val);
}

void ps3FastWrite32(uint8_t *rdram, uint32_t addr, uint32_t val)
{
    ps3RawWrite32(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK, val);
}

void ps3FastWrite64(uint8_t *rdram, uint32_t addr, uint64_t val)
{
    ps3RawWrite64(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK, val);
}

void ps3FastWrite128(uint8_t *rdram, uint32_t addr, __m128i val)
{
    ps3RawWrite128(rdram, static_cast<uintptr_t>(addr) & (PS2_RAM_MASK & ~0xFu), val);
}

uint8_t ps3MemRead8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr)
{
    (void)ctx;
    if (__builtin_expect(ps3IsNonFastAddress(addr), 0))
        return ps3SlowMemRead8(rdram, runtime, addr);
    return ps3RawRead8(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK);
}

uint16_t ps3MemRead16(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr)
{
    (void)ctx;
    if (__builtin_expect(ps3IsNonFastAddress(addr), 0))
        return ps3SlowMemRead16(rdram, runtime, addr);
    return ps3RawRead16(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK);
}

uint32_t ps3MemRead32(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr)
{
    (void)ctx;
    if (__builtin_expect(ps3IsNonFastAddress(addr), 0))
        return ps3SlowMemRead32(rdram, runtime, addr);
    return ps3RawRead32(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK);
}

uint64_t ps3MemRead64(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr)
{
    (void)ctx;
    if (__builtin_expect(ps3IsNonFastAddress(addr), 0))
        return ps3SlowMemRead64(rdram, runtime, addr);
    return ps3RawRead64(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK);
}

__m128i ps3MemRead128(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr)
{
    (void)ctx;
    if (__builtin_expect(ps3IsNonFastAddress(addr), 0))
        return ps3SlowMemRead128(rdram, runtime, addr);
    return ps3RawRead128(rdram, static_cast<uintptr_t>(addr) & (PS2_RAM_MASK & ~0xFu));
}

void ps3MemWrite8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr, uint8_t val)
{
    (void)ctx;
    if (__builtin_expect(ps3IsNonFastAddress(addr), 0))
        return ps3SlowMemWrite8(rdram, runtime, addr, val);
    ps3RawWrite8(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK, val);
}

void ps3MemWrite16(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr, uint16_t val)
{
    (void)ctx;
    if (__builtin_expect(ps3IsNonFastAddress(addr), 0))
        return ps3SlowMemWrite16(rdram, runtime, addr, val);
    ps3RawWrite16(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK, val);
}

void ps3MemWrite32(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr, uint32_t val)
{
    (void)ctx;
    if (__builtin_expect(ps3IsNonFastAddress(addr), 0))
        return ps3SlowMemWrite32(rdram, runtime, addr, val);
    ps3RawWrite32(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK, val);
}

void ps3MemWrite64(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr, uint64_t val)
{
    (void)ctx;
    if (__builtin_expect(ps3IsNonFastAddress(addr), 0))
        return ps3SlowMemWrite64(rdram, runtime, addr, val);
    ps3RawWrite64(rdram, static_cast<uintptr_t>(addr) & PS2_RAM_MASK, val);
}

void ps3MemWrite128(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr, __m128i val)
{
    (void)ctx;
    if (__builtin_expect(ps3IsNonFastAddress(addr), 0))
        return ps3SlowMemWrite128(rdram, runtime, addr, val);
    ps3RawWrite128(rdram, static_cast<uintptr_t>(addr) & (PS2_RAM_MASK & ~0xFu), val);
}

} // extern "C"
