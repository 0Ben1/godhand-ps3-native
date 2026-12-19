// Native Cell PPU AltiVec/VMX VU1 Microprogram Overrides for God Hand PS3 Port.
//
// Replaces the 4 hottest God Hand VU1 microprograms (~98%+ of Stage 1-1 VU1 time):
//   1. 0xA67BA8497894149E (P04 — Character 3-Bone Skinning + 3-Light Diffuse)
//      Entry PCs: 0x0000 (init), 0x00B8 / 0x0520 (draw / MSCNT resume)
//   2. 0xAD10AB6A4841D2B0 (P04-Rim — Character 3-Bone Skinning + 3-Light Diffuse + Rim Alpha)
//      Entry PCs: 0x0000 (init), 0x00B8 / 0x06F8 (draw / MSCNT resume)
//   3. 0x5DCE334B68799D95 (P17 — Stage Geometry + 6-Plane Sutherland-Hodgman Clipper)
//      Entry PCs: 0x0000 (init), 0x00C8 / 0x0358 (draw / MSCNT resume)
//   4. 0xE5DECB792CCB3FCD (P14 — High-Bank 0x2000 Effects / Particles / HUD)
//      Entry PCs: 0x2000 (init), 0x20C0 / 0x2338 / 0x2378 (draw / MSCNT resume)
//
// Architecture & Safety Invariants:
//   - Big-Endian Cell PPU host, Little-Endian 16 KiB VU1 data memory (16-byte aligned).
//   - Zero prologue/epilogue LHS stalls: unaligned AltiVec loads (vec_ld + vec_lvsl + vec_perm)
//     for VU1State::vf, vec_lde/vec_ste for scalar state fields, VMX rsqrte+NR for st.p.
//   - Zero FPR/GPR crossing & zero VMX spills in inner loops: 1x NR reciprocal with cold NaN/0
//     handler, 1-compare unclipped fast-path in vmxClip6, vandc abs reusing kNegZero, short-circuit
//     CR6 backface branch (zero mfocrf stalls).
//   - Direct VU1 -> RSX Strip emission: packs bit-exact 32B host-endian Vu1DirectVert directly
//     via 2x vec_st (skipping LE byte-swap + vuData writes + GIF parsing), with cold bit-exact
//     PACKED GIF fallback if the backend declines submission.
//   - Any unrecognized PC, odd flag/wrap/overlap corner case returns false to seamlessly
//     fall back to the AOT fastBlock.

#if defined(__ALTIVEC__)
#include <altivec.h>
#ifdef vector
#undef vector
#endif
#ifdef bool
#undef bool
#endif
#ifdef pixel
#undef pixel
#endif
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "ps2_endian.h"
#include "ps3_vsync.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/ps2_memory.h"
#include "runtime/ps2_vu1.h"

extern "C" uint64_t g_ps2Vu1XgkickNs;
extern "C" uint64_t g_ps2Vu1XgkickFastTicks;
extern "C" uint64_t g_ps2Vu1LastKickEndTb;

namespace
{
    static inline __attribute__((always_inline)) uint64_t readVu1Tb() noexcept
    {
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
        uint64_t tb = 0u;
        asm volatile("mftb %0" : "=r"(tb));
        return tb;
#else
        return ps3::vsync::monotonicNs();
#endif
    }

    static inline __attribute__((always_inline)) uint16_t loadRawU16(const uint8_t *ptr) noexcept
    {
        uint16_t v;
        std::memcpy(&v, ptr, sizeof(v));
        return v;
    }

    static inline __attribute__((always_inline)) uint32_t loadRawU32(const uint8_t *ptr) noexcept
    {
        uint32_t v;
        std::memcpy(&v, ptr, sizeof(v));
        return v;
    }

    static inline __attribute__((always_inline)) uint16_t hostToLeU16(uint16_t v) noexcept
    {
#if PS2X_BIG_ENDIAN
        return __builtin_bswap16(v);
#else
        return v;
#endif
    }

    constexpr uint32_t kWeight100Raw = PS2X_BIG_ENDIAN ? 0x64000000u : 100u;

    // Fast inline pre-check for direct Vu1DirectVert path (skips redundant cross-TU
    // gs.canAcceptDirectVu1Strip() call; GS::trySubmitDirectVu1Strip() remains authoritative
    // and cleanly falls back to fallbackEmitGifPackedFromDirect() if declined).
    static inline __attribute__((always_inline)) bool canTryDirectInline(
        uint64_t tagLo, uint64_t tagHi, uint32_t vertCount) noexcept
    {
#if defined(AGRESSIVE_LOGS) && AGRESSIVE_LOGS
        (void)tagLo;
        (void)tagHi;
        (void)vertCount;
        return false;
#else
        if (__builtin_expect(!g_gsDirectVu1StripCallback || vertCount == 0u, 0))
            return false;
        constexpr uint64_t kTagMask = (0xFull << 60u) | (0x3ull << 58u) | (1ull << 15u) | 0x7FFFull;
        const uint64_t kTagExpect = (3ull << 60u) | (1ull << 15u) | static_cast<uint64_t>(vertCount);
        if (__builtin_expect((tagLo & kTagMask) != kTagExpect || (tagHi & 0xFFFull) != 0x412ull, 0))
            return false;
        if (__builtin_expect(((tagLo >> 46u) & 1ull) != 0ull, 1))
        {
            const uint32_t primType = static_cast<uint32_t>((tagLo >> 47u) & 7ull);
            const bool fst = ((tagLo >> 55u) & 1ull) != 0ull;
            return !fst && (primType - 3u <= 2u);
        }
        return true;
#endif
    }
    constexpr uint64_t kHashP04CharSkin = 0xA67BA8497894149Eull;
    constexpr uint64_t kHashP04RimAlpha = 0xAD10AB6A4841D2B0ull;
    constexpr uint64_t kHashP17Stage    = 0x5DCE334B68799D95ull;
    constexpr uint64_t kHashP14Effects  = 0xE5DECB792CCB3FCDull;

    constexpr uint32_t kVu1DataSize = 0x4000u;
    constexpr uint32_t kVu1Qwords   = 0x400u;

    static_assert(sizeof(Vu1DirectVert) == 32u, "Vu1DirectVert must be 32 bytes (2 VMX qwords)");
    static_assert(alignof(Vu1DirectVert) == 16u, "Vu1DirectVert must be 16-byte aligned");
    static_assert(offsetof(Vu1DirectVert, x) == 0u);
    static_assert(offsetof(Vu1DirectVert, y) == 4u);
    static_assert(offsetof(Vu1DirectVert, z) == 8u);
    static_assert(offsetof(Vu1DirectVert, q) == 12u);
    static_assert(offsetof(Vu1DirectVert, s) == 16u);
    static_assert(offsetof(Vu1DirectVert, t) == 20u);
    static_assert(offsetof(Vu1DirectVert, r) == 24u);
    static_assert(offsetof(Vu1DirectVert, g) == 25u);
    static_assert(offsetof(Vu1DirectVert, b) == 26u);
    static_assert(offsetof(Vu1DirectVert, a) == 27u);
    static_assert(offsetof(Vu1DirectVert, fog) == 28u);
    static_assert(offsetof(Vu1DirectVert, adc) == 29u);
    static_assert(offsetof(Vu1DirectVert, pad0) == 30u);
    static_assert(offsetof(Vu1DirectVert, pad1) == 31u);

    static inline bool vu1OverridesEnabled() noexcept
    {
        static int enabled = -1;
        if (__builtin_expect(enabled < 0, 0))
        {
            const char *v = std::getenv("PS2X_VU1_OVERRIDES");
            enabled = (v && v[0] == '0' && v[1] == '\0') ? 0 : 1;
        }
        return enabled != 0;
    }

    // Computes total GIF packet bytes starting at `kickQw` (following EOP=0 tag chains),
    // then submits zero-copy from `vuData + byteOff` (or via a contiguous wrap buffer if it
    // crosses 0x4000) while accounting time into `g_ps2Vu1XgkickNs`.
    static inline void submitVu1Xgkick(uint8_t *vuData, uint32_t kickQw, GS &gs, PS2Memory *memory) noexcept
    {
        const uint32_t startOff = (kickQw * 16u) & (kVu1DataSize - 1u);
        uint32_t totalBytes = 0u;

        for (;;)
        {
            const uint32_t tagOff = (startOff + totalBytes) & (kVu1DataSize - 1u);
            const uint64_t tagLo = ps2x::endian::le_load_u64_aligned(vuData + tagOff);
            const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
            const uint32_t flg = static_cast<uint32_t>((tagLo >> 58u) & 3u);
            uint32_t nreg = static_cast<uint32_t>((tagLo >> 60u) & 0xFu);
            if (nreg == 0u)
                nreg = 16u;

            uint32_t tagBytes = 16u;
            if (flg == 0u)
                tagBytes += nloop * nreg * 16u;
            else if (flg == 1u)
                tagBytes += ((nloop * nreg + 1u) & ~1u) * 8u;
            else if (flg == 2u)
                tagBytes += nloop * 16u;
            else
                return;

            if (tagBytes > 0x10000u - totalBytes)
                return;

            totalBytes += tagBytes;
            if (((tagLo >> 15u) & 1u) != 0u)
                break;
        }

        if (totalBytes == 0u)
            return;

        if (__builtin_expect(startOff + totalBytes <= kVu1DataSize, 1))
        {
            const uint64_t t0 = readVu1Tb();
            if (memory)
                memory->submitGifPacket(GifPathId::Path1, vuData + startOff, totalBytes);
            else
                gs.processGIFPacket(vuData + startOff, totalBytes);
            const uint64_t t1 = readVu1Tb();
            g_ps2Vu1XgkickFastTicks += (t1 - t0);
            g_ps2Vu1LastKickEndTb = t1;
            return;
        }

        // Cold wrap-around path (packet crosses 0x4000 boundary).
        alignas(16) uint8_t wrapBuf[kVu1DataSize];
        const uint32_t copyLen = std::min<uint32_t>(totalBytes, kVu1DataSize);
        const uint32_t firstPart = std::min<uint32_t>(copyLen, kVu1DataSize - startOff);
        std::memcpy(wrapBuf, vuData + startOff, firstPart);
        if (copyLen > firstPart)
            std::memcpy(wrapBuf + firstPart, vuData, copyLen - firstPart);

        const uint64_t t0 = readVu1Tb();
        if (memory)
            memory->submitGifPacket(GifPathId::Path1, wrapBuf, copyLen);
        else
            gs.processGIFPacket(wrapBuf, copyLen);
        const uint64_t t1 = readVu1Tb();
        g_ps2Vu1XgkickFastTicks += (t1 - t0);
        g_ps2Vu1LastKickEndTb = t1;
    }

    // Cold fallback when GS::trySubmitDirectVu1Strip() declines a direct strip:
    // materializes bit-exact LE PACKED STQ/RGBAQ/XYZF2 into vuData + (outBase << 4) and kicks Path1.
    [[gnu::noinline, gnu::cold]]
    static void fallbackEmitGifPackedFromDirect(
        uint8_t *vuData, uint32_t outBase,
        uint64_t tagLo, uint64_t tagHi,
        const Vu1DirectVert *verts, uint32_t vertCount,
        GS &gs, PS2Memory *memory) noexcept
    {
        uint8_t *tagDst = vuData + ((outBase & 0x3FFu) << 4);
        ps2x::endian::le_store_u64_aligned(tagDst, tagLo);
        ps2x::endian::le_store_u64_aligned(tagDst + 8u, tagHi);

        uint8_t *outP = vuData + (((outBase + 1u) & 0x3FFu) << 4);
        for (uint32_t i = 0u; i < vertCount; ++i, outP += 48u)
        {
            const Vu1DirectVert &v = verts[i];

            // Qword 0: STQ (reg 0x2)
            ps2x::endian::le_store_u32_aligned(outP + 0u,  std::bit_cast<uint32_t>(v.s));
            ps2x::endian::le_store_u32_aligned(outP + 4u,  std::bit_cast<uint32_t>(v.t));
            ps2x::endian::le_store_u32_aligned(outP + 8u,  std::bit_cast<uint32_t>(v.q));
            ps2x::endian::le_store_u32_aligned(outP + 12u, 0u);

            // Qword 1: RGBAQ (reg 0x1)
            ps2x::endian::le_store_u32_aligned(outP + 16u, static_cast<uint32_t>(v.r));
            ps2x::endian::le_store_u32_aligned(outP + 20u, static_cast<uint32_t>(v.g));
            ps2x::endian::le_store_u32_aligned(outP + 24u, static_cast<uint32_t>(v.b));
            ps2x::endian::le_store_u32_aligned(outP + 28u, static_cast<uint32_t>(v.a));

            // Qword 2: XYZF2 (reg 0x4)
            const uint32_t x16 = static_cast<uint32_t>(v.x * 16.0f) & 0xFFFFu;
            const uint32_t y16 = static_cast<uint32_t>(v.y * 16.0f) & 0xFFFFu;
            const uint32_t z24 = static_cast<uint32_t>(v.z) & 0xFFFFFFu;
            const uint32_t w3  = (static_cast<uint32_t>(v.fog) << 4u) |
                                 (static_cast<uint32_t>(v.adc & 1u) << 15u);
            ps2x::endian::le_store_u32_aligned(outP + 32u, x16);
            ps2x::endian::le_store_u32_aligned(outP + 36u, y16);
            ps2x::endian::le_store_u32_aligned(outP + 40u, z24 << 4u);
            ps2x::endian::le_store_u32_aligned(outP + 44u, w3);
        }

        submitVu1Xgkick(vuData, outBase, gs, memory);
    }

    static inline void kickDirectOrFallback(
        uint8_t *vuData, uint32_t outBase,
        uint64_t tagLo, uint64_t tagHi,
        const Vu1DirectVert *directBuf, uint32_t vertCount,
        GS &gs, PS2Memory *memory) noexcept
    {
        const uint64_t t0 = readVu1Tb();
        const bool accepted = gs.trySubmitDirectVu1Strip(tagLo, tagHi, directBuf, vertCount, memory);
        const uint64_t t1 = readVu1Tb();
        g_ps2Vu1XgkickFastTicks += (t1 - t0);
        g_ps2Vu1LastKickEndTb = t1;
        if (__builtin_expect(!accepted, 0))
            fallbackEmitGifPackedFromDirect(vuData, outBase, tagLo, tagHi, directBuf, vertCount, gs, memory);
    }

#if defined(__ALTIVEC__)

    using v4f = __vector float;
    using v4u = __vector unsigned int;
    using v4s = __vector signed int;
    using v16u = __vector unsigned char;

    static constexpr v16u kSwap32 = {
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12
    };
    static constexpr v16u kPermYXZW = {
        4, 5, 6, 7,  0, 1, 2, 3,  8, 9, 10, 11,  12, 13, 14, 15
    };
    // Big-Endian pack of [s, t, (r<<24)|(g<<16)|(b<<8)|a, 0] from (vStq, vColOut).
    static constexpr v16u kPermStRgba = {
        0, 1, 2, 3,  4, 5, 6, 7,  19, 23, 27, 31,  0, 0, 0, 0
    };

    static constexpr v4u kMaskXYZ    = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u};
    static constexpr v4u kMaskZW     = {0x00000000u, 0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFFu};
    static constexpr v4u kMaskW      = {0x00000000u, 0x00000000u, 0x00000000u, 0xFFFFFFFFu};
    static constexpr v4u kMaskDirect = {0x0000FFFFu, 0x0000FFFFu, 0x00FFFFFFu, 0x000000FFu};
    static constexpr v4u kSignBit    = {0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};
    static constexpr v4u kAbsMask    = {0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu};
    static constexpr v4u kExpMask    = {0x7F800000u, 0x7F800000u, 0x7F800000u, 0x7F800000u};
    static constexpr v4u kDenormLim  = {0x007FFFFFu, 0x007FFFFFu, 0x007FFFFFu, 0x007FFFFFu};
    static constexpr v4u kFltMaxU    = {0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu};
    static constexpr v4u kLow16Mask  = {0x0000FFFFu, 0x0000FFFFu, 0x0000FFFFu, 0x0000FFFFu};

    static constexpr v4f kNegZero    = {-0.0f, -0.0f, -0.0f, -0.0f};
    static constexpr v4f kOne        = {1.0f, 1.0f, 1.0f, 1.0f};
    static constexpr v4f kOneZ       = {0.0f, 0.0f, 1.0f, 0.0f};
    static constexpr v4f kVf0        = {0.0f, 0.0f, 0.0f, 1.0f};
    static constexpr v4f kHalf       = {0.5f, 0.5f, 0.5f, 0.5f};
    static constexpr v4f kPosFltMax  = {3.402823466e+38f, 3.402823466e+38f, 3.402823466e+38f, 3.402823466e+38f};
    static constexpr v4f kNegFltMax  = {-3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f};
    static constexpr v4f kFltMin     = {1.175494351e-38f, 1.175494351e-38f, 1.175494351e-38f, 1.175494351e-38f};
    static constexpr v4f k255        = {255.0f, 255.0f, 255.0f, 255.0f};
    static constexpr v4f kScale001   = {0.009999999776482582f, 0.009999999776482582f, 0.009999999776482582f, 0.009999999776482582f};
    static constexpr v4f kInv127     = {0.007874015718698502f, 0.007874015718698502f, 0.007874015718698502f, 0.007874015718698502f};

    // Always use vec_perm() to splat a 32-bit lane (compiles to 1 vspltw; avoids GCC 13.2.0 vec_splat LHS bug).
    template <unsigned Lane>
    static inline __attribute__((always_inline)) v4f splatF(v4f v) noexcept
    {
        constexpr unsigned char b = static_cast<unsigned char>((Lane & 3u) * 4u);
        const v16u perm = {
            b, static_cast<unsigned char>(b + 1u), static_cast<unsigned char>(b + 2u), static_cast<unsigned char>(b + 3u),
            b, static_cast<unsigned char>(b + 1u), static_cast<unsigned char>(b + 2u), static_cast<unsigned char>(b + 3u),
            b, static_cast<unsigned char>(b + 1u), static_cast<unsigned char>(b + 2u), static_cast<unsigned char>(b + 3u),
            b, static_cast<unsigned char>(b + 1u), static_cast<unsigned char>(b + 2u), static_cast<unsigned char>(b + 3u),
        };
        return vec_perm(v, v, perm);
    }

    template <unsigned Lane>
    static inline __attribute__((always_inline)) v4u splatU(v4u v) noexcept
    {
        constexpr unsigned char b = static_cast<unsigned char>((Lane & 3u) * 4u);
        const v16u perm = {
            b, static_cast<unsigned char>(b + 1u), static_cast<unsigned char>(b + 2u), static_cast<unsigned char>(b + 3u),
            b, static_cast<unsigned char>(b + 1u), static_cast<unsigned char>(b + 2u), static_cast<unsigned char>(b + 3u),
            b, static_cast<unsigned char>(b + 1u), static_cast<unsigned char>(b + 2u), static_cast<unsigned char>(b + 3u),
            b, static_cast<unsigned char>(b + 1u), static_cast<unsigned char>(b + 2u), static_cast<unsigned char>(b + 3u),
        };
        return vec_perm(v, v, perm);
    }

    static inline __attribute__((always_inline)) v4f vmul(v4f a, v4f b) noexcept
    {
        return vec_madd(a, b, kNegZero);
    }

    // Reuses kNegZero (0x80000000) via vandc so kAbsMask never consumes a VMX register in hot loops.
    static inline __attribute__((always_inline)) v4f vabs(v4f v) noexcept
    {
        return reinterpret_cast<v4f>(vec_andc(reinterpret_cast<v4u>(v), reinterpret_cast<v4u>(kNegZero)));
    }

    static inline __attribute__((always_inline)) v4f vclampFinite(v4f v) noexcept
    {
        return vec_min(vec_max(v, kNegFltMax), kPosFltMax);
    }

    // Load/Store 16-byte aligned Little-Endian qword in vuData (byte-swapped to Big-Endian VMX).
    static inline __attribute__((always_inline)) v4f ldqF(const uint8_t *ptr) noexcept
    {
        const v16u raw = vec_ld(0, reinterpret_cast<const unsigned char *>(ptr));
        return reinterpret_cast<v4f>(vec_perm(raw, raw, kSwap32));
    }

    static inline __attribute__((always_inline)) v4s ldqS(const uint8_t *ptr) noexcept
    {
        const v16u raw = vec_ld(0, reinterpret_cast<const unsigned char *>(ptr));
        return reinterpret_cast<v4s>(vec_perm(raw, raw, kSwap32));
    }

    static inline __attribute__((always_inline)) void stqF(uint8_t *ptr, v4f v) noexcept
    {
        const v16u raw = reinterpret_cast<v16u>(v);
        vec_st(vec_perm(raw, raw, kSwap32), 0, reinterpret_cast<unsigned char *>(ptr));
    }

    static inline __attribute__((always_inline)) void stqS(uint8_t *ptr, v4s v) noexcept
    {
        const v16u raw = reinterpret_cast<v16u>(v);
        vec_st(vec_perm(raw, raw, kSwap32), 0, reinterpret_cast<unsigned char *>(ptr));
    }

    static inline __attribute__((always_inline)) void stqXYZ(uint8_t *ptr, v4f v) noexcept
    {
        const v16u cur = vec_ld(0, reinterpret_cast<const unsigned char *>(ptr));
        const v16u raw = reinterpret_cast<v16u>(v);
        const v16u swp = vec_perm(raw, raw, kSwap32);
        vec_st(vec_sel(cur, swp, reinterpret_cast<v16u>(kMaskXYZ)), 0, reinterpret_cast<unsigned char *>(ptr));
    }

    static inline __attribute__((always_inline)) void copyQwordRaw(uint8_t *dst, const uint8_t *src) noexcept
    {
        const v16u raw = vec_ld(0, reinterpret_cast<const unsigned char *>(src));
        vec_st(raw, 0, reinterpret_cast<unsigned char *>(dst));
    }

    // Zero-LHS unaligned AltiVec load/store for host-endian VU1State::vf[reg] (4/8-byte aligned).
    // Big-Endian AltiVec: works identically for aligned & unaligned src, never reads past src + 15.
    static inline __attribute__((always_inline)) v4f loadStateVf(const float *src, v16u vfPerm) noexcept
    {
        const v4f lo = vec_ld(0, src);
        const v4f hi = vec_ld(15, src);
        return vec_perm(lo, hi, vfPerm);
    }

    // Loads 4 consecutive VU1State::vf rows (64 bytes) in 5 lvx + 4 vperm (zero LHS, never reads past +63).
    static inline __attribute__((always_inline)) void loadStateMat4(
        const float (*base)[4], v16u vfPerm, v4f &r0, v4f &r1, v4f &r2, v4f &r3) noexcept
    {
        const float *p = base[0];
        const v4f q0 = vec_ld(0,  p);
        const v4f q1 = vec_ld(16, p);
        const v4f q2 = vec_ld(32, p);
        const v4f q3 = vec_ld(48, p);
        const v4f q4 = vec_ld(63, p);
        r0 = vec_perm(q0, q1, vfPerm);
        r1 = vec_perm(q1, q2, vfPerm);
        r2 = vec_perm(q2, q3, vfPerm);
        r3 = vec_perm(q3, q4, vfPerm);
    }

    static inline __attribute__((always_inline)) void storeStateVf(float *dst, v4f v) noexcept
    {
        vec_ste(splatF<0u>(v), 0, dst + 0);
        vec_ste(splatF<1u>(v), 0, dst + 1);
        vec_ste(splatF<2u>(v), 0, dst + 2);
        vec_ste(splatF<3u>(v), 0, dst + 3);
    }

    // Zero-LHS scalar float load + broadcast into all 4 VMX lanes.
    static inline __attribute__((always_inline)) v4f loadSplatF(const float *src) noexcept
    {
        const v4f v = vec_lde(0, src);
        const v16u perm = vec_lvsl(0, src);
        return splatF<0u>(vec_perm(v, v, perm));
    }

    // Cold exact reciprocal for zero/subnormal/inf/NaN inputs (inline cold block avoids
    // clobbering all 20 caller-saved VMX registers across vmxRcpExact in hot vertex loops).
    [[gnu::cold]]
    static inline v4f vmxRcpSlow(v4f vW) noexcept
    {
        const v4u uW = reinterpret_cast<v4u>(vW);
        const v4u absW = vec_and(uW, kAbsMask);
        const __vector __bool int isZero = vec_cmplt(reinterpret_cast<v4f>(absW), kFltMin);
        const __vector __bool int isInfOrNan = vec_cmpgt(absW, kFltMaxU);
        const v4f safeW = vec_sel(vW, kOne, vec_or(isZero, isInfOrNan));
        const v4f y0 = vec_re(safeW);
        const v4f y1 = vec_madd(vec_nmsub(safeW, y0, kOne), y0, y0);
        const v4f zeroFallback = reinterpret_cast<v4f>(vec_or(vec_and(uW, kSignBit), kFltMaxU));
        const v4f infFallback = reinterpret_cast<v4f>(vec_and(uW, kSignBit));
        const v4f res = vec_sel(vclampFinite(y1), zeroFallback, isZero);
        return vec_sel(res, infFallback, isInfOrNan);
    }

    // Pure VMX 24-bit reciprocal (1.0f / vW): vrefp + 1x NR (full IEEE single precision).
    // Zero/subnormal/inf produces NaN in y1 and traps into cold vmxRcpSlow (keeps hot loop at 1 constant: kOne).
    static inline __attribute__((always_inline)) v4f vmxRcpExact(v4f vW) noexcept
    {
        const v4f y0 = vec_re(vW);
        const v4f y1 = vec_madd(vec_nmsub(vW, y0, kOne), y0, y0);
        if (__builtin_expect(!vec_all_eq(y1, y1), 0))
            return vmxRcpSlow(vW);
        return y1;
    }

    // Pure VMX backface cross-Z sign test (bit-exact match to VU1 OPMULA + OPMSUB + FMAND 32).
    // flip == false: signbit(eA.x * eB.y - eB.x * eA.y)
    // flip == true : signbit(eB.x * eA.y - eA.x * eB.y)
    static inline __attribute__((always_inline)) bool vmxCrossZNegative(v4f eA, v4f eB, bool flip) noexcept
    {
        const v4f eB_yx = vec_perm(eB, eB, kPermYXZW);
        const v4f prod = vmul(eA, eB_yx); // [eA.x*eB.y, eA.y*eB.x, ...]
        const v4f p0 = splatF<0u>(prod);
        const v4f p1 = splatF<1u>(prod);
        const v4f diff = flip ? vec_sub(p1, p0) : vec_sub(p0, p1);
        return vec_any_lt(reinterpret_cast<v4s>(diff), vec_splat_s32(0)) != 0;
    }

    // Cold exact 6-bit PS2 VU1 CLIPw.xyz extractor (inline cold block avoids clobbering
    // all 20 caller-saved VMX registers across vmxClip6 in hot vertex loops).
    [[gnu::cold]]
    static inline uint32_t extractClip6Slow(v4f vClip) noexcept
    {
        const v4u vZeroU = vec_splat_u32(0);
        const v4u vW = reinterpret_cast<v4u>(splatF<3u>(vClip));
        const __vector __bool int vExpZero = vec_cmpeq(vec_and(vW, kExpMask), vZeroU);
        const v4s vLimit = reinterpret_cast<v4s>(vec_sel(vec_and(vW, kAbsMask), kDenormLim, vExpZero));
        const v4s vPos = reinterpret_cast<v4s>(vClip);
        const v4s vNeg = reinterpret_cast<v4s>(vec_xor(reinterpret_cast<v4u>(vClip), kSignBit));
        const v4u vGtPos = reinterpret_cast<v4u>(vec_cmpgt(vPos, vLimit));
        const v4u vGtNeg = reinterpret_cast<v4u>(vec_cmpgt(vNeg, vLimit));
        const v4s vZeroS = vec_splat_s32(0);
        uint32_t c = 0u;
        if (vec_any_lt(reinterpret_cast<v4s>(splatU<0u>(vGtPos)), vZeroS)) c |= 0x01u;
        if (vec_any_lt(reinterpret_cast<v4s>(splatU<0u>(vGtNeg)), vZeroS)) c |= 0x02u;
        if (vec_any_lt(reinterpret_cast<v4s>(splatU<1u>(vGtPos)), vZeroS)) c |= 0x04u;
        if (vec_any_lt(reinterpret_cast<v4s>(splatU<1u>(vGtNeg)), vZeroS)) c |= 0x08u;
        if (vec_any_lt(reinterpret_cast<v4s>(splatU<2u>(vGtPos)), vZeroS)) c |= 0x10u;
        if (vec_any_lt(reinterpret_cast<v4s>(splatU<2u>(vGtNeg)), vZeroS)) c |= 0x20u;
        return c;
    }

    static inline __attribute__((always_inline)) bool vmxIsClipped(v4f vClip) noexcept
    {
        const v4f vAbsClip = vabs(vClip);
        const v4f vWabs = splatF<3u>(vAbsClip);
        return vec_any_gt(vAbsClip, vWabs) != 0;
    }

    // Fast 1-compare unclipped path for PS2 VU1 CLIPw.xyz; traps into cold extractClip6Slow on clip.
    // Exact for all finite float32 (including +/-0 and subnormals): if |w| is zero/subnormal, PS2 CLIPw
    // compares against 0x007FFFFF so only |x|,|y|,|z| >= FLT_MIN > 0 can clip, which vec_any_gt catches.
    static inline __attribute__((always_inline)) uint32_t vmxClip6(v4f vClip) noexcept
    {
        if (__builtin_expect(vmxIsClipped(vClip), 0))
            return extractClip6Slow(vClip);
        return 0u;
    }

    // Pure VMX ADC injection for legacy PACKED path: lane 3 = uint32_t((uint16_t(v.w) + adcU16) & 0xFFFF).
    static inline __attribute__((always_inline)) v4s vmxInjectAdcW(v4s vXyzf, v4u vAdcVec) noexcept
    {
        const v4u vNewW = vec_and(vec_add(reinterpret_cast<v4u>(vXyzf), vAdcVec), kLow16Mask);
        return reinterpret_cast<v4s>(vec_sel(reinterpret_cast<v4u>(vXyzf), vNewW, kMaskW));
    }

    [[gnu::noinline, gnu::cold]]
    static v4u makeAdcWVecSlow(int16_t adcVi) noexcept
    {
        alignas(16) uint32_t tmp[4] = {0u, 0u, 0u, static_cast<uint32_t>(static_cast<uint16_t>(adcVi))};
        return vec_ld(0, tmp);
    }

    static inline __attribute__((always_inline)) v4u makeAdcWVec(int16_t adcVi) noexcept
    {
        if (__builtin_expect(adcVi == static_cast<int16_t>(0x8000), 1))
            return (v4u){0u, 0u, 0u, 0x8000u};
        return makeAdcWVecSlow(adcVi);
    }

    // Packs 1 bit-exact Vu1DirectVert (32 bytes = 2x vec_st, ZERO scalar LHS).
    // uAdc lane 3 must hold 0 or 1 (bits 31..1 == 0).
    static inline __attribute__((always_inline)) void storeDirectVert(
        Vu1DirectVert *dst, v4f vStq, v4s vColOut, v4s vXyzf, v4u uAdc, v4f vZero) noexcept
    {
        unsigned char *dstBytes = reinterpret_cast<unsigned char *>(dst);
        const v4u uXyzf = reinterpret_cast<v4u>(vXyzf);
        const v4u uShr4 = vec_sr(uXyzf, vec_splat_u32(4));
        const v4u uMasked = vec_and(
            reinterpret_cast<v4u>(vec_sel(reinterpret_cast<v4f>(uXyzf), reinterpret_cast<v4f>(uShr4), kMaskZW)),
            kMaskDirect);

        // Qword 0: { float(u16(x))/16.0f, float(u16(y))/16.0f, float(u24(z>>4)), (q==0?1:q) }
        const v4f vXY = vec_ctf(uMasked, 4);
        const v4f vZ  = vec_ctf(uMasked, 0);
        const v4f vXYZ = vec_sel(vXY, vZ, kMaskZW);
        const v4f vStqFixQ = vec_sel(vStq, kOne, vec_cmpeq(vStq, vZero));
        const v4f vQ3 = vec_sld(vStqFixQ, vStqFixQ, 12); // lane 2 (q) -> lane 3
        const v4f vQw0 = vec_sel(vXYZ, vQ3, kMaskW);
        vec_st(reinterpret_cast<v16u>(vQw0), 0, dstBytes);

        // Qword 1 (Big-Endian): { s, t, (r<<24)|(g<<16)|(b<<8)|a, (fog<<24)|(adc<<16) }
        const v4f vStRgba = reinterpret_cast<v4f>(vec_perm(
            reinterpret_cast<v16u>(vStq), reinterpret_cast<v16u>(vColOut), kPermStRgba));
        const v4u vFogAdcLow16 = vec_or(vec_sl(uMasked, vec_splat_u32(8)), uAdc);
        const v4f vFogAdc = reinterpret_cast<v4f>(vec_sld(vFogAdcLow16, reinterpret_cast<v4u>(vZero), 2));
        const v4f vQw1 = vec_sel(vStRgba, vFogAdc, kMaskW);
        vec_st(reinterpret_cast<v16u>(vQw1), 16, dstBytes);
    }

    // =========================================================================
    // 1 & 4. P04 (0xA67BA8497894149E) & P04-Rim (0xAD10AB6A4841D2B0):
    //        Character 3-Bone Skinning + 3-Light Diffuse (+ optional Rim Alpha)
    // =========================================================================

    template <bool HasRimAlpha>
    static bool runP04Init(VU1State &st, const uint8_t *vuData) noexcept
    {
        storeStateVf(st.vf[1],  ldqF(vuData + (192u << 4)));
        storeStateVf(st.vf[2],  ldqF(vuData + (193u << 4)));
        storeStateVf(st.vf[3],  ldqF(vuData + (194u << 4)));
        storeStateVf(st.vf[4],  ldqF(vuData + (195u << 4)));
        storeStateVf(st.vf[9],  ldqF(vuData + (196u << 4)));
        storeStateVf(st.vf[10], ldqF(vuData + (197u << 4)));
        storeStateVf(st.vf[11], ldqF(vuData + (198u << 4)));
        storeStateVf(st.vf[12], ldqF(vuData + (199u << 4)));
        storeStateVf(st.vf[25], ldqF(vuData + (207u << 4)));

        if constexpr (HasRimAlpha)
            st.vi[1] = 208;
        else
            st.vi[10] = 208;
        st.vi[9]  = static_cast<int16_t>(ps2x::endian::le_load_u32_aligned(vuData + (4u << 4)) & 0xFFFFu);
        st.vi[3]  = static_cast<int16_t>(0x8000);
        st.vi[8]  = 32767;
        st.pc     = 0x00B8u;
        st.cycles += 64u;
        return true;
    }

    // Computes st.p = 1.0f / sqrt(dot3(nSkin0)) for vertex 0 outside the P04 hot loop,
    // eliminating the per-vertex `if (k == 0)` branch and `nSkin0Buf` stack buffer / LHS.
    [[gnu::noinline]]
    static void computeP04NormP(const uint8_t *vuData, const uint8_t *inP0, float *outP) noexcept
    {
        const uint32_t b0 = ps2x::endian::le_load_u32_aligned(inP0 + 52u) & 0x3FFu;
        const uint32_t w1Raw = loadRawU32(inP0 + 68u);
        const uint32_t w2Raw = loadRawU32(inP0 + 72u);

        v4f m0, m1, m2;
        if (__builtin_expect((w1Raw | w2Raw) == 0u, 1))
        {
            const uint32_t w0Raw = loadRawU32(inP0 + 64u);
            if (__builtin_expect(b0 <= 0x3FDu, 1))
            {
                const uint8_t *bm = vuData + (b0 << 4);
                m0 = ldqF(bm + 0u);
                m1 = ldqF(bm + 16u);
                m2 = ldqF(bm + 32u);
            }
            else
            {
                m0 = ldqF(vuData + (((b0 + 0u) & 0x3FFu) << 4));
                m1 = ldqF(vuData + (((b0 + 1u) & 0x3FFu) << 4));
                m2 = ldqF(vuData + (((b0 + 2u) & 0x3FFu) << 4));
            }
            if (__builtin_expect(w0Raw != kWeight100Raw, 0))
            {
                const v4f vW = vmul(vec_ctf(ldqS(inP0 + 64u), 0), kScale001);
                const v4f w0 = splatF<0u>(vW);
                m0 = vmul(m0, w0);
                m1 = vmul(m1, w0);
                m2 = vmul(m2, w0);
            }
        }
        else if (w2Raw == 0u)
        {
            const v4f vW = vmul(vec_ctf(ldqS(inP0 + 64u), 0), kScale001);
            const v4f w0 = splatF<0u>(vW);
            const v4f w1 = splatF<1u>(vW);
            const uint32_t b1 = ps2x::endian::le_load_u32_aligned(inP0 + 56u) & 0x3FFu;
            m0 = vec_madd(ldqF(vuData + (((b1 + 0u) & 0x3FFu) << 4)), w1,
                          vmul(ldqF(vuData + (((b0 + 0u) & 0x3FFu) << 4)), w0));
            m1 = vec_madd(ldqF(vuData + (((b1 + 1u) & 0x3FFu) << 4)), w1,
                          vmul(ldqF(vuData + (((b0 + 1u) & 0x3FFu) << 4)), w0));
            m2 = vec_madd(ldqF(vuData + (((b1 + 2u) & 0x3FFu) << 4)), w1,
                          vmul(ldqF(vuData + (((b0 + 2u) & 0x3FFu) << 4)), w0));
        }
        else
        {
            const v4f vW = vmul(vec_ctf(ldqS(inP0 + 64u), 0), kScale001);
            const v4f w0 = splatF<0u>(vW);
            const v4f w1 = splatF<1u>(vW);
            const v4f w2 = splatF<2u>(vW);
            const uint32_t b1 = ps2x::endian::le_load_u32_aligned(inP0 + 56u) & 0x3FFu;
            const uint32_t b2 = ps2x::endian::le_load_u32_aligned(inP0 + 60u) & 0x3FFu;
            m0 = vec_madd(ldqF(vuData + (((b2 + 0u) & 0x3FFu) << 4)), w2,
                          vec_madd(ldqF(vuData + (((b1 + 0u) & 0x3FFu) << 4)), w1,
                                   vmul(ldqF(vuData + (((b0 + 0u) & 0x3FFu) << 4)), w0)));
            m1 = vec_madd(ldqF(vuData + (((b2 + 1u) & 0x3FFu) << 4)), w2,
                          vec_madd(ldqF(vuData + (((b1 + 1u) & 0x3FFu) << 4)), w1,
                                   vmul(ldqF(vuData + (((b0 + 1u) & 0x3FFu) << 4)), w0)));
            m2 = vec_madd(ldqF(vuData + (((b2 + 2u) & 0x3FFu) << 4)), w2,
                          vec_madd(ldqF(vuData + (((b1 + 2u) & 0x3FFu) << 4)), w1,
                                   vmul(ldqF(vuData + (((b0 + 2u) & 0x3FFu) << 4)), w0)));
        }

        const v4f vZero = reinterpret_cast<v4f>(vec_splat_u32(0));
        const v4f vNrm = vmul(vec_ctf(ldqS(inP0 + 80u), 0), kInv127);
        const v4f nSkin0 = vec_madd(m2, splatF<2u>(vNrm),
                                    vec_madd(m1, splatF<1u>(vNrm),
                                             vmul(m0, splatF<0u>(vNrm))));
        const v4f nSq = vmul(nSkin0, nSkin0);
        const v4f len2 = vec_add(vec_add(splatF<0u>(nSq), splatF<1u>(nSq)), splatF<2u>(nSq));
        const __vector __bool int isPos = vec_cmpgt(len2, vZero);
        const v4f safeLen2 = vec_sel(kOne, len2, isPos);
        const v4f r0 = vec_rsqrte(safeLen2);
        const v4f r1 = vec_madd(vmul(r0, kHalf), vec_nmsub(vmul(safeLen2, r0), r0, kOne), r0);
        const v4f pVec = vec_sel(vZero, r1, isPos);
        vec_ste(pVec, 0, outP);
    }

    template <bool HasRimAlpha, bool UseDirect>
    [[gnu::noinline]]
    static void runP04DrawImpl(
        VU1State &st, uint8_t *vuData, GS &gs, PS2Memory *memory,
        uint32_t top, uint32_t outBase, uint32_t inStart,
        int32_t vertCount, int16_t mask7F, int16_t adcVi,
        int16_t rimExp, uint64_t tagLo, uint64_t tagHi) noexcept
    {
        if constexpr (!UseDirect)
            copyQwordRaw(vuData + (outBase << 4), vuData + (top << 4));

        // Pin matrices and lighting constants in VMX registers (zero-LHS unaligned loads, shared lvsl).
        const v16u vfPerm = vec_lvsl(0, st.vf[0]);
        v4f mS0, mS1, mS2, mS3;
        loadStateMat4(&st.vf[1], vfPerm, mS0, mS1, mS2, mS3);
        v4f mC0, mC1, mC2, mC3;
        loadStateMat4(&st.vf[9], vfPerm, mC0, mC1, mC2, mC3);

        const v4f vAmb    = loadStateVf(st.vf[25], vfPerm);
        const v4f vLdir0  = ldqF(vuData + (200u << 4));
        const v4f vLdir1  = ldqF(vuData + (201u << 4)); // lane W also supplies fogW
        const v4f vLdir2  = ldqF(vuData + (202u << 4));
        const v4f vMatCol = ldqF(vuData + (203u << 4));
        const v4f vLcol0  = ldqF(vuData + (204u << 4));
        const v4f vLcol1  = ldqF(vuData + (205u << 4));
        const v4f vLcol2  = ldqF(vuData + (206u << 4));
        const v4f vUvOff  = ldqF(vuData + (211u << 4));
        const v4f vRimDir = HasRimAlpha ? ldqF(vuData + (208u << 4)) : kOneZ;

        v4f vPrev1 = ldqF(vuData + (215u << 4));
        v4f vPrev2 = ldqF(vuData + (216u << 4));
        v4f vOneW6 = vec_sel(kOneZ, loadStateVf(st.vf[6], vfPerm), kMaskW);

        const v4f vZero = reinterpret_cast<v4f>(vec_splat_u32(0));
        const v4u vAdcVec = UseDirect ? vec_splat_u32(0) : makeAdcWVec(adcVi);

        const uint16_t adcMaskRaw = hostToLeU16(static_cast<uint16_t>(adcVi));
        const uint16_t mask7FRaw  = hostToLeU16(static_cast<uint16_t>(mask7F));

        uint32_t clipReg = st.clip & 0xFFFFFFu;

        alignas(16) Vu1DirectVert directBuf[UseDirect ? 128u : 1u];
        Vu1DirectVert *directP = directBuf;

        const uint8_t *const inStartPtr = vuData + (inStart << 4);
        const uint8_t *inP = inStartPtr;
        uint8_t *outP = vuData + ((outBase + 1u) << 4);

        for (int32_t k = 0; k < vertCount; ++k, inP += 96u)
        {
            // Bone indices at 3(vi4) lanes y, z, w; weights at 4(vi4) lanes x, y, z.
            // Zero/equality checks on raw LE words avoid indexed lwbrx in the hot loop.
            const uint32_t b0    = ps2x::endian::le_load_u32_aligned(inP + 52u) & 0x3FFu;
            const uint32_t w1Raw = loadRawU32(inP + 68u);
            const uint32_t w2Raw = loadRawU32(inP + 72u);

            v4f m0, m1, m2, m3;
            if (__builtin_expect((w1Raw | w2Raw) == 0u, 1))
            {
                // Rigid 1-bone fast path: skip 4 bone-weight multiplies when w0i == 100 (100 * 0.01f == 1.0f).
                const uint32_t w0Raw = loadRawU32(inP + 64u);
                if (__builtin_expect(b0 <= 0x3FCu, 1))
                {
                    const uint8_t *bm = vuData + (b0 << 4);
                    m0 = ldqF(bm + 0u);
                    m1 = ldqF(bm + 16u);
                    m2 = ldqF(bm + 32u);
                    m3 = ldqF(bm + 48u);
                }
                else
                {
                    m0 = ldqF(vuData + (((b0 + 0u) & 0x3FFu) << 4));
                    m1 = ldqF(vuData + (((b0 + 1u) & 0x3FFu) << 4));
                    m2 = ldqF(vuData + (((b0 + 2u) & 0x3FFu) << 4));
                    m3 = ldqF(vuData + (((b0 + 3u) & 0x3FFu) << 4));
                }
                if (__builtin_expect(w0Raw != kWeight100Raw, 0))
                {
                    const v4f vW = vmul(vec_ctf(ldqS(inP + 64u), 0), kScale001);
                    const v4f w0 = splatF<0u>(vW);
                    m0 = vmul(m0, w0);
                    m1 = vmul(m1, w0);
                    m2 = vmul(m2, w0);
                    m3 = vmul(m3, w0);
                }
            }
            else if (w2Raw == 0u)
            {
                // 2-bone blend path.
                const v4f vW = vmul(vec_ctf(ldqS(inP + 64u), 0), kScale001);
                const v4f w0 = splatF<0u>(vW);
                const v4f w1 = splatF<1u>(vW);
                const uint32_t b1 = ps2x::endian::le_load_u32_aligned(inP + 56u) & 0x3FFu;
                m0 = vec_madd(ldqF(vuData + (((b1 + 0u) & 0x3FFu) << 4)), w1,
                              vmul(ldqF(vuData + (((b0 + 0u) & 0x3FFu) << 4)), w0));
                m1 = vec_madd(ldqF(vuData + (((b1 + 1u) & 0x3FFu) << 4)), w1,
                              vmul(ldqF(vuData + (((b0 + 1u) & 0x3FFu) << 4)), w0));
                m2 = vec_madd(ldqF(vuData + (((b1 + 2u) & 0x3FFu) << 4)), w1,
                              vmul(ldqF(vuData + (((b0 + 2u) & 0x3FFu) << 4)), w0));
                m3 = vec_madd(ldqF(vuData + (((b1 + 3u) & 0x3FFu) << 4)), w1,
                              vmul(ldqF(vuData + (((b0 + 3u) & 0x3FFu) << 4)), w0));
            }
            else
            {
                // Full 3-bone blend path.
                const v4f vW = vmul(vec_ctf(ldqS(inP + 64u), 0), kScale001);
                const v4f w0 = splatF<0u>(vW);
                const v4f w1 = splatF<1u>(vW);
                const v4f w2 = splatF<2u>(vW);
                const uint32_t b1 = ps2x::endian::le_load_u32_aligned(inP + 56u) & 0x3FFu;
                const uint32_t b2 = ps2x::endian::le_load_u32_aligned(inP + 60u) & 0x3FFu;
                m0 = vec_madd(ldqF(vuData + (((b2 + 0u) & 0x3FFu) << 4)), w2,
                              vec_madd(ldqF(vuData + (((b1 + 0u) & 0x3FFu) << 4)), w1,
                                       vmul(ldqF(vuData + (((b0 + 0u) & 0x3FFu) << 4)), w0)));
                m1 = vec_madd(ldqF(vuData + (((b2 + 1u) & 0x3FFu) << 4)), w2,
                              vec_madd(ldqF(vuData + (((b1 + 1u) & 0x3FFu) << 4)), w1,
                                       vmul(ldqF(vuData + (((b0 + 1u) & 0x3FFu) << 4)), w0)));
                m2 = vec_madd(ldqF(vuData + (((b2 + 2u) & 0x3FFu) << 4)), w2,
                              vec_madd(ldqF(vuData + (((b1 + 2u) & 0x3FFu) << 4)), w1,
                                       vmul(ldqF(vuData + (((b0 + 2u) & 0x3FFu) << 4)), w0)));
                m3 = vec_madd(ldqF(vuData + (((b2 + 3u) & 0x3FFu) << 4)), w2,
                              vec_madd(ldqF(vuData + (((b1 + 3u) & 0x3FFu) << 4)), w1,
                                       vmul(ldqF(vuData + (((b0 + 3u) & 0x3FFu) << 4)), w0)));
            }

            // Skin position (float) and normal (int32 * 1/127).
            const v4f vPos = ldqF(inP + 0u);
            const uint16_t flagsRaw = loadRawU16(inP + 12u);
            const v4f vNrm = vmul(vec_ctf(ldqS(inP + 80u), 0), kInv127);

            const v4f pSkin = vec_add(
                vec_madd(m2, splatF<2u>(vPos),
                         vec_madd(m1, splatF<1u>(vPos),
                                  vmul(m0, splatF<0u>(vPos)))),
                m3);

            const v4f nSkin = vec_madd(m2, splatF<2u>(vNrm),
                                       vec_madd(m1, splatF<1u>(vNrm),
                                                vmul(m0, splatF<0u>(vNrm))));

            // Screen & clip projection; test clip immediately so vClip dies before vQ/lighting/STQ.
            const v4f vScr = vec_add(
                vec_madd(mS2, splatF<2u>(pSkin),
                         vec_madd(mS1, splatF<1u>(pSkin),
                                  vmul(mS0, splatF<0u>(pSkin)))),
                mS3);
            const v4f vClip = vec_add(
                vec_madd(mC2, splatF<2u>(pSkin),
                         vec_madd(mC1, splatF<1u>(pSkin),
                                  vmul(mC0, splatF<0u>(pSkin)))),
                mC3);

            const uint32_t clip6 = vmxClip6(vClip);
            clipReg = ((clipReg << 6u) | clip6) & 0xFFFFFFu;
            const bool clipped = (clipReg & 0x03FFFFu) != 0u;
            const bool adcFlag = (flagsRaw & adcMaskRaw) != 0u;

            const v4f vQ = vmxRcpExact(splatF<3u>(vScr));
            const v4f vOutPos = vmul(vScr, vQ);

            // 3-directional diffuse lighting + ambient (+ optional rim alpha) + clamp to 255.
            const v4f vNdotL = vec_max(
                vec_madd(vLdir2, splatF<2u>(nSkin),
                         vec_madd(vLdir1, splatF<1u>(nSkin),
                                  vmul(vLdir0, splatF<0u>(nSkin)))),
                vZero);
            const v4f vLightRgb = vec_add(
                vec_madd(vLcol2, splatF<2u>(vNdotL),
                         vec_madd(vLcol1, splatF<1u>(vNdotL),
                                  vmul(vLcol0, splatF<0u>(vNdotL)))),
                vAmb);
            const v4f vLightRgba = vec_sel(vLightRgb, vAmb, kMaskW);
            const v4f vColBase = vmul(vec_ctf(ldqS(inP + 16u), 0), vMatCol);
            v4f vColFinal = vmul(vColBase, vLightRgba);

            if constexpr (HasRimAlpha)
            {
                // Phong/Fresnel rim alpha (ad10ab6a4841d2b0):
                // dot = clamp(dot3(nSkin, mem[208]), 0, 1); square rimExp times; alpha *= dot.
                const v4f vRimProd = vmul(nSkin, vRimDir);
                v4f vRim = vec_add(vec_add(splatF<0u>(vRimProd), splatF<1u>(vRimProd)), splatF<2u>(vRimProd));
                vRim = vec_min(vec_max(vRim, vZero), kOne);
                for (int32_t e = 0; e < rimExp; ++e)
                    vRim = vmul(vRim, vRim);
                vColFinal = vec_sel(vColFinal, vmul(vColFinal, vRim), kMaskW);
            }

            const v4s vColOut = vec_cts(vec_min(vColFinal, k255), 0);

            // STQ: ITOF12.xy + z=1.0 + uvOff.xyz, then * Q on all 4 lanes.
            const v4f vUv = vec_sel(vec_ctf(ldqS(inP + 32u), 12), vOneW6, kMaskZW);
            const v4f vUvAdded = vec_sel(vec_add(vUvOff, vUv), vUv, kMaskW);
            const v4f vStq = vmul(vUvAdded, vQ);
            vOneW6 = vec_sel(vOneW6, vStq, kMaskW);

            v4s vXyzf = vec_cts(vec_sel(vOutPos, vLdir1, kMaskW), 4);

            if constexpr (UseDirect)
            {
                // useDirect guarantees 0 <= fogW < 2048 so bit 15 of FTOI4(fogW) is 0.
                v4u uAdc = vec_splat_u32(0);
                if (clipped || adcFlag)
                {
                    uAdc = vec_splat_u32(1);
                }
                else
                {
                    const v4f e2 = vec_sub(vPrev2, vPrev1);
                    const v4f e1 = vec_sub(vOutPos, vPrev1);
                    const bool flip = (flagsRaw & mask7FRaw) != 0u;
                    if (vmxCrossZNegative(e2, e1, flip))
                        uAdc = vec_splat_u32(1);
                }
                vPrev2 = vPrev1;
                vPrev1 = vOutPos;
                storeDirectVert(directP, vStq, vColOut, vXyzf, uAdc, vZero);
                ++directP;
            }
            else
            {
                if (clipped || adcFlag)
                {
                    vXyzf = vmxInjectAdcW(vXyzf, vAdcVec);
                }
                else
                {
                    const v4f e2 = vec_sub(vPrev2, vPrev1);
                    const v4f e1 = vec_sub(vOutPos, vPrev1);
                    const bool flip = (flagsRaw & mask7FRaw) != 0u;
                    if (vmxCrossZNegative(e2, e1, flip))
                        vXyzf = vmxInjectAdcW(vXyzf, vAdcVec);
                }
                vPrev2 = vPrev1;
                vPrev1 = vOutPos;
                stqF(outP + 0u, vStq);
                stqS(outP + 16u, vColOut);
                stqS(outP + 32u, vXyzf);
                outP += 48u;
            }
        }

        // Write final screen-position history and persistent VU1 state BEFORE the GS kick
        // so kickDirectOrFallback's end timestamp captures the exact end of the override.
        stqXYZ(vuData + (215u << 4), vPrev1);
        stqXYZ(vuData + (216u << 4), vPrev2);

        st.vf[6][2] = 1.0f;
        vec_ste(splatF<3u>(vOneW6), 0, &st.vf[6][3]);
        st.vf[14][3] = 255.0f;
        st.clip = clipReg;

        if constexpr (HasRimAlpha)
        {
            st.i = std::bit_cast<float>(0x3C010204u);
            st.vi[10] = 0;
            st.pc = 0x06F8u;
        }
        else
        {
            st.i = std::bit_cast<float>(0x3C23D70Au);
            computeP04NormP(vuData, inStartPtr, &st.p);
            st.pc = 0x0520u;
        }

        st.vi[4] = static_cast<int16_t>(inStart + static_cast<uint32_t>(vertCount) * 6u);
        st.vi[5] = static_cast<int16_t>(outBase);
        st.vi[6] = static_cast<int16_t>(outBase + 1u + static_cast<uint32_t>(vertCount) * 3u);
        st.vi[7] = 0;
        st.cycles += 64u + static_cast<uint64_t>(vertCount) * 8u;

        // Kick finished strip to GS/RSX.
        if constexpr (UseDirect)
            kickDirectOrFallback(vuData, outBase, tagLo, tagHi, directBuf, static_cast<uint32_t>(vertCount), gs, memory);
        else
            submitVu1Xgkick(vuData, outBase, gs, memory);
    }

    template <bool HasRimAlpha>
    static bool runP04Draw(VU1State &st, uint8_t *vuData, GS &gs, PS2Memory *memory) noexcept
    {
        const uint32_t top = st.top & 0x3FFu;
        const uint32_t outBase = (top + 256u) & 0x3FFu;
        const int16_t mask7F = static_cast<int16_t>(st.vi[8]);
        const int16_t adcVi  = static_cast<int16_t>(st.vi[3]);
        const uint64_t tagLo = ps2x::endian::le_load_u64_aligned(vuData + (top << 4));
        const uint64_t tagHi = ps2x::endian::le_load_u64_aligned(vuData + (top << 4) + 8u);
        const int16_t rawCount = static_cast<int16_t>(tagLo & 0xFFFFu);
        const int32_t vertCount = static_cast<int16_t>(mask7F & rawCount);

        if (__builtin_expect(vertCount <= 0 || vertCount > 128, 0))
            return false;

        int16_t rimExp = 0;
        if constexpr (HasRimAlpha)
        {
            rimExp = static_cast<int16_t>(ps2x::endian::le_load_u32_aligned(vuData + (210u << 4)) & 0xFFFFu);
            if (__builtin_expect(rimExp <= 0 || rimExp > 16, 0))
                return false;
        }

        const uint32_t inStart = top + 2u;
        const uint32_t inEnd   = inStart + static_cast<uint32_t>(vertCount) * 6u;
        const uint32_t outEnd  = outBase + 1u + static_cast<uint32_t>(vertCount) * 3u;
        if (__builtin_expect(inEnd > kVu1Qwords || outEnd > kVu1Qwords, 0))
            return false;
        // Ensure output buffer never overlaps bones/lighting/history constants [0..216] or input vertices.
        if (__builtin_expect(outBase < 217u || (outBase < inEnd && outEnd > inStart), 0))
            return false;

        const float fogW = std::bit_cast<float>(ps2x::endian::le_load_u32_aligned(vuData + (201u << 4) + 12u));
        const bool useDirect = (adcVi == static_cast<int16_t>(0x8000)) &&
                               (fogW >= 0.0f && fogW < 2048.0f) &&
                               (vertCount <= 256) &&
                               canTryDirectInline(tagLo, tagHi, static_cast<uint32_t>(vertCount));
        if (__builtin_expect(useDirect, 1))
        {
            runP04DrawImpl<HasRimAlpha, true>(
                st, vuData, gs, memory, top, outBase, inStart, vertCount, mask7F, adcVi, rimExp, tagLo, tagHi);
        }
        else
        {
            runP04DrawImpl<HasRimAlpha, false>(
                st, vuData, gs, memory, top, outBase, inStart, vertCount, mask7F, adcVi, rimExp, tagLo, tagHi);
        }
        return true;
    }

    // =========================================================================
    // 2. P14 (0xE5DECB792CCB3FCD): High-Bank 0x2000 Effects / Particles / HUD
    // =========================================================================

    static bool runP14Init(VU1State &st, const uint8_t *vuData) noexcept
    {
        storeStateVf(st.vf[1],  ldqF(vuData + (0u << 4)));
        storeStateVf(st.vf[2],  ldqF(vuData + (1u << 4)));
        storeStateVf(st.vf[3],  ldqF(vuData + (2u << 4)));
        storeStateVf(st.vf[4],  ldqF(vuData + (3u << 4)));
        storeStateVf(st.vf[9],  ldqF(vuData + (4u << 4)));
        storeStateVf(st.vf[10], ldqF(vuData + (5u << 4)));
        storeStateVf(st.vf[11], ldqF(vuData + (6u << 4)));
        storeStateVf(st.vf[12], ldqF(vuData + (7u << 4)));
        storeStateVf(st.vf[15], ldqF(vuData + (8u << 4)));
        storeStateVf(st.vf[16], ldqF(vuData + (9u << 4)));
        storeStateVf(st.vf[17], ldqF(vuData + (10u << 4)));
        storeStateVf(st.vf[26], ldqF(vuData + (14u << 4)));
        storeStateVf(st.vf[21], ldqF(vuData + (15u << 4)));

        const float scale001 = std::bit_cast<float>(0x3C23D70Au);
        st.vf[23][0] = scale001;
        st.vf[23][1] = scale001;
        st.vf[23][2] = scale001;

        st.vi[10] = 16;
        st.vi[6]  = static_cast<int16_t>(0x8000);
        st.vi[8]  = 32767;
        st.i      = 255.0f;
        st.pc     = 0x20C0u;
        st.cycles += 64u;
        return true;
    }

    template <bool UseDirect>
    [[gnu::noinline]]
    static void runP14DrawImpl(
        VU1State &st, uint8_t *vuData, GS &gs, PS2Memory *memory,
        uint32_t top, uint32_t outBase, uint32_t inStart,
        int32_t vertCount, int16_t mask7F, int16_t adcVi,
        uint64_t tagLo, uint64_t tagHi) noexcept
    {
        if constexpr (!UseDirect)
            copyQwordRaw(vuData + (outBase << 4), vuData + (top << 4));
        copyQwordRaw(vuData + (30u << 4), vuData + (((top + 1u) & 0x3FFu) << 4));

        const v16u vfPerm = vec_lvsl(0, st.vf[0]);
        v4f mS0, mS1, mS2, mS3;
        loadStateMat4(&st.vf[1], vfPerm, mS0, mS1, mS2, mS3);
        v4f mC0, mC1, mC2, mC3;
        loadStateMat4(&st.vf[9], vfPerm, mC0, mC1, mC2, mC3);

        const v4f vColScale = loadStateVf(st.vf[21], vfPerm);
        const v4f vPosScale = loadStateVf(st.vf[23], vfPerm);
        const v4f vUvOff    = loadStateVf(st.vf[26], vfPerm);
        const v4f vFogOff   = ldqF(vuData + (8u << 4));
        const v4f vFogScale = ldqF(vuData + (9u << 4));
        const v4f vMaxI     = loadSplatF(&st.i);
        const v4f vZero     = reinterpret_cast<v4f>(vec_splat_u32(0));
        const v4f vOneW6    = UseDirect ? kOneZ : vec_sel(kOneZ, loadStateVf(st.vf[6], vfPerm), kMaskW);

        v4f vPrev1 = ldqF(vuData + (20u << 4));
        v4f vPrev2 = ldqF(vuData + (21u << 4));

        const v4u vAdcVec = UseDirect ? vec_splat_u32(0) : makeAdcWVec(adcVi);
        const uint16_t adcMaskRaw = hostToLeU16(static_cast<uint16_t>(adcVi));
        const uint16_t mask7FRaw  = hostToLeU16(static_cast<uint16_t>(mask7F));
        uint32_t clipReg = st.clip & 0xFFFFFFu;
        bool lastSetAdc = false;

        alignas(16) Vu1DirectVert directBuf[UseDirect ? 200u : 1u];
        Vu1DirectVert *directP = directBuf;

        const uint8_t *inP = vuData + (inStart << 4);
        uint8_t *outP = vuData + ((outBase + 1u) << 4);

        for (int32_t k = 0; k < vertCount; ++k, inP += 48u)
        {
            const v4f vPos = vmul(vec_ctf(ldqS(inP + 0u), 0), vPosScale);
            const uint16_t flagsRaw = loadRawU16(inP + 12u);

            const v4f vScr = vec_add(
                vec_madd(mS2, splatF<2u>(vPos),
                         vec_madd(mS1, splatF<1u>(vPos),
                                  vmul(mS0, splatF<0u>(vPos)))),
                mS3);
            const v4f vClip = vec_add(
                vec_madd(mC2, splatF<2u>(vPos),
                         vec_madd(mC1, splatF<1u>(vPos),
                                  vmul(mC0, splatF<0u>(vPos)))),
                mC3);

            // Immediately test clip status so vClip dies before vQ/color/UV.
            const uint32_t clip6 = vmxClip6(vClip);
            clipReg = ((clipReg << 6u) | clip6) & 0xFFFFFFu;
            const bool clipped = (clipReg & 0x03FFFFu) != 0u;
            const bool adcFlag = (flagsRaw & adcMaskRaw) != 0u;

            const v4f vQ = vmxRcpExact(splatF<3u>(vScr));
            const v4f vOutPos = vmul(vScr, vQ);

            // Fog + XYZF2 (vScr dies immediately).
            const v4f vFog = vec_max(vec_min(vec_madd(vFogScale, vScr, vFogOff), vMaxI), vZero);
            v4s vXyzf = vec_cts(vec_sel(vOutPos, vFog, kMaskW), 4);

            // Color & STQ (loaded AFTER all cold calls).
            const v4s vColOut = vec_cts(vec_min(vmul(vec_ctf(ldqS(inP + 16u), 0), vColScale), vMaxI), 0);
            const v4f vUv = vec_sel(vec_ctf(ldqS(inP + 32u), 12), vOneW6, kMaskZW);
            const v4f vStqAdded = vec_add(vUv, vUvOff);
            const v4f vStq = UseDirect ? vmul(vStqAdded, vQ) : vec_sel(vmul(vStqAdded, vQ), vStqAdded, kMaskW);

            if constexpr (UseDirect)
            {
                // useDirect guarantees st.i <= 255.0f so bit 15 of FTOI4(vFog) is always 0.
                v4u uAdc = vec_splat_u32(0);
                lastSetAdc = false;
                if (adcFlag || clipped)
                {
                    uAdc = vec_splat_u32(1);
                    lastSetAdc = true;
                }
                else
                {
                    const v4f e1 = vec_sub(vOutPos, vPrev1);
                    const v4f e2 = vec_sub(vPrev2, vPrev1);
                    const bool flip = (flagsRaw & mask7FRaw) != 0u;
                    if (vmxCrossZNegative(e2, e1, flip))
                    {
                        uAdc = vec_splat_u32(1);
                        lastSetAdc = true;
                    }
                }
                vPrev2 = vPrev1;
                vPrev1 = vOutPos;
                storeDirectVert(directP, vStq, vColOut, vXyzf, uAdc, vZero);
                ++directP;
            }
            else
            {
                lastSetAdc = false;
                if (adcFlag || clipped)
                {
                    vXyzf = vmxInjectAdcW(vXyzf, vAdcVec);
                    lastSetAdc = true;
                }
                else
                {
                    const v4f e1 = vec_sub(vOutPos, vPrev1);
                    const v4f e2 = vec_sub(vPrev2, vPrev1);
                    const bool flip = (flagsRaw & mask7FRaw) != 0u;
                    if (vmxCrossZNegative(e2, e1, flip))
                    {
                        vXyzf = vmxInjectAdcW(vXyzf, vAdcVec);
                        lastSetAdc = true;
                    }
                }
                vPrev2 = vPrev1;
                vPrev1 = vOutPos;
                stqF(outP + 0u, vStq);
                stqS(outP + 16u, vColOut);
                stqS(outP + 32u, vXyzf);
                outP += 48u;
            }
        }

        // Write final screen-position history and VU1 state BEFORE the GS kick.
        const v4f vVf18W = loadStateVf(st.vf[18], vec_lvsl(0, st.vf[0]));
        stqXYZ(vuData + (20u << 4), vPrev1);
        stqF(vuData + (21u << 4), vec_sel(vPrev2, vVf18W, kMaskW));

        st.clip = clipReg;
        st.vf[6][2] = 1.0f;
        st.vi[3] = static_cast<int16_t>(outBase + 1u + static_cast<uint32_t>(vertCount) * 3u);
        st.vi[4] = static_cast<int16_t>(inStart + static_cast<uint32_t>(vertCount) * 3u);
        st.vi[5] = static_cast<int16_t>(outBase);
        st.vi[7] = 0;
        st.pc = lastSetAdc ? 0x2378u : 0x2338u;
        st.cycles += 64u + static_cast<uint64_t>(vertCount) * 8u;

        // Kick finished strip to GS/RSX.
        if constexpr (UseDirect)
            kickDirectOrFallback(vuData, outBase, tagLo, tagHi, directBuf, static_cast<uint32_t>(vertCount), gs, memory);
        else
            submitVu1Xgkick(vuData, outBase, gs, memory);
    }

    static bool runP14Draw(VU1State &st, uint8_t *vuData, GS &gs, PS2Memory *memory) noexcept
    {
        const uint32_t top = st.top & 0x3FFu;
        const uint32_t outBase = (top + 208u) & 0x3FFu;
        const int16_t mask7F = static_cast<int16_t>(st.vi[8]);
        const int16_t adcVi  = static_cast<int16_t>(st.vi[6]);
        const uint64_t tagLo = ps2x::endian::le_load_u64_aligned(vuData + (top << 4));
        const uint64_t tagHi = ps2x::endian::le_load_u64_aligned(vuData + (top << 4) + 8u);
        const int16_t rawCount = static_cast<int16_t>(tagLo & 0xFFFFu);
        const int32_t vertCount = static_cast<int16_t>(mask7F & rawCount);

        if (__builtin_expect(vertCount <= 0 || vertCount > 200, 0))
            return false;

        const uint32_t inStart = top + 2u;
        const uint32_t inEnd   = inStart + static_cast<uint32_t>(vertCount) * 3u;
        const uint32_t outEnd  = outBase + 1u + static_cast<uint32_t>(vertCount) * 3u;
        if (__builtin_expect(inEnd > kVu1Qwords || outBase < 31u || outEnd > kVu1Qwords, 0))
            return false;
        if (__builtin_expect(outBase < inEnd && outEnd > inStart, 0))
            return false;

        const bool useDirect = (adcVi == static_cast<int16_t>(0x8000)) &&
                               (st.i <= 255.0f) &&
                               (vertCount <= 256) &&
                               canTryDirectInline(tagLo, tagHi, static_cast<uint32_t>(vertCount));
        if (__builtin_expect(useDirect, 1))
        {
            runP14DrawImpl<true>(
                st, vuData, gs, memory, top, outBase, inStart, vertCount, mask7F, adcVi, tagLo, tagHi);
        }
        else
        {
            runP14DrawImpl<false>(
                st, vuData, gs, memory, top, outBase, inStart, vertCount, mask7F, adcVi, tagLo, tagHi);
        }
        return true;
    }

    // =========================================================================
    // 3. P17 (0x5DCE334B68799D95): Stage Geometry + 6-Plane Frustum Clipper
    // =========================================================================

    static bool runP17Init(VU1State &st, const uint8_t *vuData) noexcept
    {
        storeStateVf(st.vf[1],  ldqF(vuData + (0u << 4)));
        storeStateVf(st.vf[2],  ldqF(vuData + (1u << 4)));
        storeStateVf(st.vf[3],  ldqF(vuData + (2u << 4)));
        storeStateVf(st.vf[4],  ldqF(vuData + (3u << 4)));
        storeStateVf(st.vf[9],  ldqF(vuData + (4u << 4)));
        storeStateVf(st.vf[10], ldqF(vuData + (5u << 4)));
        storeStateVf(st.vf[11], ldqF(vuData + (6u << 4)));
        storeStateVf(st.vf[12], ldqF(vuData + (7u << 4)));
        storeStateVf(st.vf[15], ldqF(vuData + (8u << 4)));
        storeStateVf(st.vf[16], ldqF(vuData + (9u << 4)));
        storeStateVf(st.vf[17], ldqF(vuData + (10u << 4)));
        storeStateVf(st.vf[26], ldqF(vuData + (14u << 4)));
        storeStateVf(st.vf[21], ldqF(vuData + (15u << 4)));

        st.vf[31][0] = 0.0f;
        st.vf[31][1] = 0.0f;
        st.vf[31][2] = 0.0f;
        st.vf[31][3] = 0.0f;

        st.vi[10] = 16;
        st.vi[9]  = static_cast<int16_t>(ps2x::endian::le_load_u32_aligned(vuData + (20u << 4)) & 0xFFFFu);
        st.vi[6]  = static_cast<int16_t>(0x8000);
        st.vi[8]  = 32767;
        st.vi[14] = 1024;
        st.pc     = 0x00C8u;
        st.cycles += 64u;
        return true;
    }

    // 6-plane Sutherland-Hodgman frustum clipper (exact match to P17 0x0448..0x0FC8).
    // Kept noinline/cold so it never spills VMX registers in the hot unclipped stage loop.
    [[gnu::noinline]]
    static void p17ClipAndEmitTriangle(
        uint8_t *vuData, GS &gs, PS2Memory *memory,
        v4f clipPos0, v4s colI0, v4f uv0,
        v4f clipPos1, v4s colI1, v4f uv1,
        v4f clipPos2, v4s colI2, v4f uv2,
        bool flip, v4f vFogOff, v4f vFogScale) noexcept
    {
        struct ClipPoly
        {
            v4f pos[16];
            v4f col[16];
            v4f uv[16];
        };

        alignas(16) ClipPoly bufs[2];
        int src = 0;

        // Winding parity order matches P17 0x0458..0x0580:
        //   flip == false: [v_{k-1}, v_{k-2}, v_k]
        //   flip == true : [v_{k-2}, v_{k-1}, v_k]
        const v4f colF0 = vec_ctf(colI0, 0);
        const v4f colF1 = vec_ctf(colI1, 0);
        const v4f colF2 = vec_ctf(colI2, 0);

        if (!flip)
        {
            bufs[0].pos[0] = clipPos1; bufs[0].col[0] = colF1; bufs[0].uv[0] = uv1;
            bufs[0].pos[1] = clipPos0; bufs[0].col[1] = colF0; bufs[0].uv[1] = uv0;
            bufs[0].pos[2] = clipPos2; bufs[0].col[2] = colF2; bufs[0].uv[2] = uv2;
        }
        else
        {
            bufs[0].pos[0] = clipPos0; bufs[0].col[0] = colF0; bufs[0].uv[0] = uv0;
            bufs[0].pos[1] = clipPos1; bufs[0].col[1] = colF1; bufs[0].uv[1] = uv1;
            bufs[0].pos[2] = clipPos2; bufs[0].col[2] = colF2; bufs[0].uv[2] = uv2;
        }
        bufs[0].pos[3] = bufs[0].pos[0];
        bufs[0].col[3] = bufs[0].col[0];
        bufs[0].uv[3]  = bufs[0].uv[0];

        int count = 3;

        // Exact 6 plane passes in P17 order: -Z, +Z, -X, +X, -Y, +Y.
        static constexpr struct PlaneSpec
        {
            uint32_t bit;
            uint8_t axis;
            float sign;
        } kPlanes[6] = {
            {0x20u, 2u, -1.0f}, // -Z
            {0x10u, 2u, +1.0f}, // +Z
            {0x02u, 0u, -1.0f}, // -X
            {0x01u, 0u, +1.0f}, // +X
            {0x08u, 1u, -1.0f}, // -Y
            {0x04u, 1u, +1.0f}, // +Y
        };

        const v4f vZero   = reinterpret_cast<v4f>(vec_splat_u32(0));
        const v4f vPosOne = kOne;
        const v4f vNegOne = {-1.0f, -1.0f, -1.0f, -1.0f};

        for (int p = 0; p < 6; ++p)
        {
            const uint32_t bit = kPlanes[p].bit;
            const uint8_t axis = kPlanes[p].axis;
            const v4f vPlaneSign = (kPlanes[p].sign < 0.0f) ? vNegOne : vPosOne;

            const ClipPoly &in = bufs[src];
            ClipPoly &out = bufs[src ^ 1];
            int outCount = 0;

            uint32_t clipA = vmxClip6(in.pos[0]);
            for (int i = 0; i < count; ++i)
            {
                const uint32_t clipB = vmxClip6(in.pos[i + 1]);
                const bool aOut = (clipA & bit) != 0u;
                const bool bOut = (clipB & bit) != 0u;

                if (!aOut && !bOut)
                {
                    if (outCount < 14)
                    {
                        out.pos[outCount] = in.pos[i];
                        out.col[outCount] = in.col[i];
                        out.uv[outCount]  = in.uv[i];
                        ++outCount;
                    }
                }
                else if (aOut != bOut)
                {
                    // Edge crosses plane: compute intersection I = A + (B - A) * |dA / (dB - dA)|.
                    const v4f posA = in.pos[i];
                    const v4f posB = in.pos[i + 1];
                    v4f aCoord, bCoord;
                    if (axis == 0u)
                    {
                        aCoord = splatF<0u>(posA);
                        bCoord = splatF<0u>(posB);
                    }
                    else if (axis == 1u)
                    {
                        aCoord = splatF<1u>(posA);
                        bCoord = splatF<1u>(posB);
                    }
                    else
                    {
                        aCoord = splatF<2u>(posA);
                        bCoord = splatF<2u>(posB);
                    }
                    const v4f dA = vec_sub(aCoord, vmul(splatF<3u>(posA), vPlaneSign));
                    const v4f dB = vec_sub(bCoord, vmul(splatF<3u>(posB), vPlaneSign));
                    const v4f vT = vabs(vmul(dA, vmxRcpExact(vec_sub(dB, dA))));

                    const v4f iPos = vec_madd(vec_sub(posB, posA), vT, posA);
                    const v4f iCol = vec_madd(vec_sub(in.col[i + 1], in.col[i]), vT, in.col[i]);
                    const v4f iUv  = vec_madd(vec_sub(in.uv[i + 1],  in.uv[i]),  vT, in.uv[i]);

                    if (!aOut && outCount < 14)
                    {
                        out.pos[outCount] = posA;
                        out.col[outCount] = in.col[i];
                        out.uv[outCount]  = in.uv[i];
                        ++outCount;
                    }
                    if (outCount < 14)
                    {
                        out.pos[outCount] = iPos;
                        out.col[outCount] = iCol;
                        out.uv[outCount]  = iUv;
                        ++outCount;
                    }
                }
                clipA = clipB;
            }

            if (outCount == 0)
                return;

            // Close ring for next pass.
            out.pos[outCount] = out.pos[0];
            out.col[outCount] = out.col[0];
            out.uv[outCount]  = out.uv[0];
            count = outCount;
            src ^= 1;
        }

        if (count < 3)
            return;
        if (count > 10)
            count = 10; // Fits cleanly in mem[31..60] (30 qwords = 10 verts).

        const ClipPoly &poly = bufs[src];

        // Load Clip-to-Screen 4x4 matrix from mem[16..19] (note MADDw uses clipPos.w!).
        const v4f c2s0 = ldqF(vuData + (16u << 4));
        const v4f c2s1 = ldqF(vuData + (17u << 4));
        const v4f c2s2 = ldqF(vuData + (18u << 4));
        const v4f c2s3 = ldqF(vuData + (19u << 4));

        const auto xformClipToScr = [&](v4f p) -> v4f
        {
            return vec_madd(c2s3, splatF<3u>(p),
                            vec_madd(c2s2, splatF<2u>(p),
                                     vec_madd(c2s1, splatF<1u>(p),
                                              vmul(c2s0, splatF<0u>(p)))));
        };

        const v4f scr0 = xformClipToScr(poly.pos[0]);
        const v4f scr1 = xformClipToScr(poly.pos[1]);
        const v4f scr2 = xformClipToScr(poly.pos[2]);

        const v4f q0 = vmxRcpExact(splatF<3u>(scr0));
        const v4f q1 = vmxRcpExact(splatF<3u>(scr1));
        const v4f q2 = vmxRcpExact(splatF<3u>(scr2));

        const v4f s0 = vmul(scr0, q0);
        const v4f s1 = vmul(scr1, q1);
        const v4f s2 = vmul(scr2, q2);

        // P17 0x0E08..0x0E68: eA = s0 - s1 (vf20), eB = s2 - s1 (vf5); OPMULA(eB, eA), OPMSUB(eA, eB).
        const v4f eA = vec_sub(s0, s1);
        const v4f eB = vec_sub(s2, s1);
        if (vmxCrossZNegative(eB, eA, false))
            return;

        // Patch clipped fan GIFtag NLOOP = count | 0x8000 (EOP = 1) into mem[30].x.
        const uint32_t fanTagWord0 = static_cast<uint32_t>(static_cast<uint16_t>((count + 0x8000) & 0xFFFF));
        ps2x::endian::le_store_u32_aligned(vuData + (30u << 4), fanTagWord0);
        const uint64_t fanTagLo = ps2x::endian::le_load_u64_aligned(vuData + (30u << 4));
        const uint64_t fanTagHi = ps2x::endian::le_load_u64_aligned(vuData + (30u << 4) + 8u);

        const bool useDirectFan = canTryDirectInline(
            fanTagLo, fanTagHi, static_cast<uint32_t>(count));

        if (__builtin_expect(useDirectFan, 1))
        {
            alignas(16) Vu1DirectVert fanBuf[16];
            const v4u vZeroU = vec_splat_u32(0);

            for (int i = 0; i < count; ++i)
            {
                const v4f scr = (i == 0) ? scr0 : (i == 1) ? scr1 : (i == 2) ? scr2 : xformClipToScr(poly.pos[i]);
                const v4f vQ  = (i == 0) ? q0   : (i == 1) ? q1   : (i == 2) ? q2   : vmxRcpExact(splatF<3u>(scr));
                const v4f vOutPos = (i == 0) ? s0 : (i == 1) ? s1 : (i == 2) ? s2 : vmul(scr, vQ);

                const v4f vStq = vmul(vec_sel(poly.uv[i], kOneZ, kMaskZW), vQ);
                const v4s vColOut = vec_cts(poly.col[i], 0);
                const v4f vFog = vec_max(vec_min(vec_madd(vFogScale, scr, vFogOff), k255), vZero);
                const v4s vXyzf = vec_cts(vec_sel(vOutPos, vFog, kMaskW), 4);
                storeDirectVert(&fanBuf[i], vStq, vColOut, vXyzf, vZeroU, vZero);
            }

            // Kick clipped triangle fan immediately (preserving exact GS draw order before main strip).
            kickDirectOrFallback(vuData, 30u, fanTagLo, fanTagHi, fanBuf, static_cast<uint32_t>(count), gs, memory);
            return;
        }

        // Legacy PACKED fallback: emit `count` fan vertices to mem[31..30 + 3*count]: (STQ, RGBAQ, XYZF2).
        uint8_t *fanOut = vuData + (31u << 4);
        for (int i = 0; i < count; ++i, fanOut += 48u)
        {
            const v4f scr = (i == 0) ? scr0 : (i == 1) ? scr1 : (i == 2) ? scr2 : xformClipToScr(poly.pos[i]);
            const v4f vQ  = (i == 0) ? q0   : (i == 1) ? q1   : (i == 2) ? q2   : vmxRcpExact(splatF<3u>(scr));
            const v4f vOutPos = (i == 0) ? s0 : (i == 1) ? s1 : (i == 2) ? s2 : vmul(scr, vQ);

            const v4f vStq = vmul(vec_sel(poly.uv[i], kOneZ, kMaskZW), vQ);
            stqF(fanOut + 0u, vStq);
            stqS(fanOut + 16u, vec_cts(poly.col[i], 0));
            const v4f vFog = vec_max(vec_min(vec_madd(vFogScale, scr, vFogOff), k255), vZero);
            stqS(fanOut + 32u, vec_cts(vec_sel(vOutPos, vFog, kMaskW), 4));
        }

        submitVu1Xgkick(vuData, 30u, gs, memory);
    }

    // Cold clipped-triangle helper: recomputes clipPos/col/uv for the 3-vertex window
    // [inP-96, inP-48, inP] ONLY on the rare clipped branch, freeing 6 VMX registers and
    // eliminating 11 VMX call-argument shuffles from the hot unclipped runP17DrawImpl loop.
    [[gnu::noinline, gnu::cold]]
    static void p17ClipWindowFromInput(
        const VU1State &st, uint8_t *vuData, GS &gs, PS2Memory *memory,
        const uint8_t *inP, bool flip) noexcept
    {
        const v16u vfPerm = vec_lvsl(0, st.vf[0]);
        v4f mC0, mC1, mC2, mC3;
        loadStateMat4(&st.vf[9], vfPerm, mC0, mC1, mC2, mC3);
        const v4f vColScale = loadStateVf(st.vf[21], vfPerm);
        const v4f vUvOff    = loadStateVf(st.vf[26], vfPerm);
        const v4f vFogOff   = ldqF(vuData + (8u << 4));
        const v4f vFogScale = ldqF(vuData + (9u << 4));

        auto evalVert = [&](const uint8_t *vp, v4f &outClip, v4s &outCol, v4f &outUv) noexcept
        {
            const v4f vPos = vmul(vec_ctf(ldqS(vp + 0u), 0), kScale001);
            outClip = vec_add(
                vec_madd(mC2, splatF<2u>(vPos),
                         vec_madd(mC1, splatF<1u>(vPos),
                                  vmul(mC0, splatF<0u>(vPos)))),
                mC3);
            outCol = vec_cts(vec_min(vmul(vec_ctf(ldqS(vp + 16u), 0), vColScale), k255), 0);
            const v4f vUv = vec_sel(vec_ctf(ldqS(vp + 32u), 12), kOneZ, kMaskZW);
            outUv = vec_add(vUv, vUvOff);
        };

        v4f clip0, uv0, clip1, uv1, clip2, uv2;
        v4s col0, col1, col2;
        evalVert(inP - 96u, clip0, col0, uv0);
        evalVert(inP - 48u, clip1, col1, uv1);
        evalVert(inP,       clip2, col2, uv2);

        p17ClipAndEmitTriangle(
            vuData, gs, memory,
            clip0, col0, uv0,
            clip1, col1, uv1,
            clip2, col2, uv2,
            flip, vFogOff, vFogScale);
    }

    template <bool UseDirect>
    [[gnu::noinline]]
    static void runP17DrawImpl(
        VU1State &st, uint8_t *vuData, GS &gs, PS2Memory *memory,
        uint32_t top, uint32_t outBase, uint32_t inStart,
        int32_t vertCount, int16_t mask7F, int16_t adcVi,
        uint64_t tagLo, uint64_t tagHi) noexcept
    {
        if constexpr (!UseDirect)
            copyQwordRaw(vuData + (outBase << 4), vuData + (top << 4));
        copyQwordRaw(vuData + (30u << 4), vuData + (((top + 1u) & 0x3FFu) << 4));

        const v16u vfPerm = vec_lvsl(0, st.vf[0]);
        v4f mS0, mS1, mS2, mS3;
        loadStateMat4(&st.vf[1], vfPerm, mS0, mS1, mS2, mS3);
        v4f mC0, mC1, mC2, mC3;
        loadStateMat4(&st.vf[9], vfPerm, mC0, mC1, mC2, mC3);

        const v4f vColScale = loadStateVf(st.vf[21], vfPerm);
        const v4f vUvOff    = loadStateVf(st.vf[26], vfPerm);
        const v4f vFogOff   = ldqF(vuData + (8u << 4));
        const v4f vFogScale = ldqF(vuData + (9u << 4));
        const v4f vZero     = reinterpret_cast<v4f>(vec_splat_u32(0));
        const v4f vOneW14   = UseDirect ? kOneZ : vec_sel(kOneZ, loadStateVf(st.vf[14], vfPerm), kMaskW);

        v4f vPrev1 = ldqF(vuData + (20u << 4));
        v4f vPrev2 = ldqF(vuData + (21u << 4));

        // Only the two scalar 6-bit clip masks stay live across iterations;
        // full clipPos/col/uv history is recomputed inside cold p17ClipWindowFromInput().
        uint32_t clip6Prev2 = 0u;
        uint32_t clip6Prev1 = 0u;
        uint32_t triOk = 0u; // bit 2 set iff k >= 2 (avoids GCC loop-splitting at k == 2)

        const v4u vAdcVec = UseDirect ? vec_splat_u32(0) : makeAdcWVec(adcVi);
        const uint16_t adcMaskRaw = hostToLeU16(static_cast<uint16_t>(adcVi));
        const uint16_t mask7FRaw  = hostToLeU16(static_cast<uint16_t>(mask7F));
        uint32_t clipReg = st.clip & 0xFFFFFFu;

        alignas(16) Vu1DirectVert directBuf[UseDirect ? 200u : 1u];
        Vu1DirectVert *directP = directBuf;

        const uint8_t *inP = vuData + (inStart << 4);
        uint8_t *outP = vuData + ((outBase + 1u) << 4);

        for (int32_t k = 0; k < vertCount; ++k, inP += 48u)
        {
            const v4f vPos = vmul(vec_ctf(ldqS(inP + 0u), 0), kScale001);
            const uint16_t flagsRaw = loadRawU16(inP + 12u);

            const v4f vScr = vec_add(
                vec_madd(mS2, splatF<2u>(vPos),
                         vec_madd(mS1, splatF<1u>(vPos),
                                  vmul(mS0, splatF<0u>(vPos)))),
                mS3);
            const v4f vClip = vec_add(
                vec_madd(mC2, splatF<2u>(vPos),
                         vec_madd(mC1, splatF<1u>(vPos),
                                  vmul(mC0, splatF<0u>(vPos)))),
                mC3);

            // Evaluate clip status immediately so vClip dies before vQ/fog/color/UV.
            const uint32_t clip6Curr = vmxClip6(vClip);
            const uint32_t anyOut = clip6Prev2 | clip6Prev1 | clip6Curr;
            clipReg = ((clip6Curr << 18u) | (clip6Prev2 << 12u) | (clip6Prev1 << 6u) | clip6Curr) & 0xFFFFFFu;

            const v4f vQ = vmxRcpExact(splatF<3u>(vScr));
            const v4f vOutPos = vmul(vScr, vQ);

            // Fog + FTOI4 screen coordinates (vScr dies immediately).
            const v4f vFog = vec_max(vec_min(vec_madd(vFogScale, vScr, vFogOff), k255), vZero);
            v4s vXyzf = vec_cts(vec_sel(vOutPos, vFog, kMaskW), 4);

            // Color & STQ (computed cleanly before ADC branch -> direct CR6 branch, zero mfocrf).
            const v4s vColI = vec_cts(vec_min(vmul(vec_ctf(ldqS(inP + 16u), 0), vColScale), k255), 0);
            const v4f vUv = vec_sel(vec_ctf(ldqS(inP + 32u), 12), vOneW14, kMaskZW);
            const v4f vUvAdd = vec_add(vUv, vUvOff);
            const v4f vStq = UseDirect ? vmul(vUvAdd, vQ) : vec_sel(vmul(vUvAdd, vQ), vUvAdd, kMaskW);

            triOk = (triOk << 1u) | 1u;
            const bool adcFlag = (flagsRaw & adcMaskRaw) != 0u;
            bool needClipFan = false;

            if constexpr (UseDirect)
            {
                v4u uAdc = vec_splat_u32(0);
                if (adcFlag)
                {
                    uAdc = vec_splat_u32(1);
                }
                else if (__builtin_expect(anyOut != 0u && ((triOk & 4u) != 0u), 0))
                {
                    const uint32_t allOut = clip6Prev2 & clip6Prev1 & clip6Curr;
                    if (((allOut & 0x2Fu) == 0u) && ((anyOut & 0x10u) == 0u))
                        needClipFan = true;
                    uAdc = vec_splat_u32(1);
                }
                else
                {
                    const v4f e1 = vec_sub(vOutPos, vPrev1);
                    const v4f e2 = vec_sub(vPrev2, vPrev1);
                    const bool flip = (flagsRaw & mask7FRaw) != 0u;
                    if (vmxCrossZNegative(e2, e1, flip))
                        uAdc = vec_splat_u32(1);
                }
                vPrev2 = vPrev1;
                vPrev1 = vOutPos;
                storeDirectVert(directP, vStq, vColI, vXyzf, uAdc, vZero);
                ++directP;
            }
            else
            {
                if (adcFlag)
                {
                    vXyzf = vmxInjectAdcW(vXyzf, vAdcVec);
                }
                else if (__builtin_expect(anyOut != 0u && ((triOk & 4u) != 0u), 0))
                {
                    const uint32_t allOut = clip6Prev2 & clip6Prev1 & clip6Curr;
                    if (((allOut & 0x2Fu) == 0u) && ((anyOut & 0x10u) == 0u))
                        needClipFan = true;
                    vXyzf = vmxInjectAdcW(vXyzf, vAdcVec);
                }
                else
                {
                    const v4f e1 = vec_sub(vOutPos, vPrev1);
                    const v4f e2 = vec_sub(vPrev2, vPrev1);
                    const bool flip = (flagsRaw & mask7FRaw) != 0u;
                    if (vmxCrossZNegative(e2, e1, flip))
                        vXyzf = vmxInjectAdcW(vXyzf, vAdcVec);
                }
                vPrev2 = vPrev1;
                vPrev1 = vOutPos;
                stqF(outP + 0u, vStq);
                stqS(outP + 16u, vColI);
                stqS(outP + 32u, vXyzf);
                outP += 48u;
            }

            clip6Prev2 = clip6Prev1;
            clip6Prev1 = clip6Curr;

            // Emit clipped triangle fan at the very bottom of the loop when ZERO per-vertex
            // temporaries are live, preserving exact GS draw order before the main strip kick.
            if (__builtin_expect(needClipFan, 0))
            {
                const bool flip = (flagsRaw & mask7FRaw) != 0u;
                p17ClipWindowFromInput(st, vuData, gs, memory, inP, flip);
            }
        }

        // Write final screen-position history and persistent VU1 state BEFORE the GS kick.
        stqF(vuData + (20u << 4), vPrev1);
        stqF(vuData + (21u << 4), vPrev2);

        const int32_t cPrev2 = (vertCount >= 2) ? ((clip6Prev2 != 0u) ? 1 : 0) : -2;
        const int32_t cPrev1 = (clip6Prev1 != 0u) ? 1 : 0;

        st.clip = clipReg;
        st.vf[14][2] = 1.0f;
        st.vf[31][0] = 0.0f;
        st.vf[31][1] = 0.0f;
        st.vf[31][2] = 0.0f;
        st.vf[31][3] = 0.0f;
        st.i = 255.0f;
        st.vi[3]  = static_cast<int16_t>(outBase + 1u + static_cast<uint32_t>(vertCount) * 3u);
        st.vi[4]  = static_cast<int16_t>(inStart + static_cast<uint32_t>(vertCount) * 3u);
        st.vi[5]  = static_cast<int16_t>(outBase);
        st.vi[7]  = 0;
        st.vi[11] = static_cast<int16_t>(cPrev2 + cPrev1);
        st.vi[12] = static_cast<int16_t>(cPrev2);
        st.vi[13] = static_cast<int16_t>(cPrev1);
        st.vi[14] = 1024;
        st.pc = 0x0358u;
        st.cycles += 64u + static_cast<uint64_t>(vertCount) * 8u;

        // Kick main unclipped strip to GS/RSX.
        if constexpr (UseDirect)
            kickDirectOrFallback(vuData, outBase, tagLo, tagHi, directBuf, static_cast<uint32_t>(vertCount), gs, memory);
        else
            submitVu1Xgkick(vuData, outBase, gs, memory);
    }

    static bool runP17Draw(VU1State &st, uint8_t *vuData, GS &gs, PS2Memory *memory) noexcept
    {
        const uint32_t top = st.top & 0x3FFu;
        const uint32_t outBase = (top + 208u) & 0x3FFu;
        const int16_t mask7F = static_cast<int16_t>(st.vi[8]);
        const int16_t adcVi  = static_cast<int16_t>(st.vi[6]);
        const uint64_t tagLo = ps2x::endian::le_load_u64_aligned(vuData + (top << 4));
        const uint64_t tagHi = ps2x::endian::le_load_u64_aligned(vuData + (top << 4) + 8u);
        const int16_t rawCount = static_cast<int16_t>(tagLo & 0xFFFFu);
        const int32_t vertCount = static_cast<int16_t>(mask7F & rawCount);

        if (__builtin_expect(vertCount <= 0 || vertCount > 200, 0))
            return false;

        const uint32_t inStart = top + 2u;
        const uint32_t inEnd   = inStart + static_cast<uint32_t>(vertCount) * 3u;
        const uint32_t outEnd  = outBase + 1u + static_cast<uint32_t>(vertCount) * 3u;
        if (__builtin_expect(inStart < 61u || inEnd > kVu1Qwords || outBase < 61u || outEnd > kVu1Qwords, 0))
            return false;
        if (__builtin_expect(outBase < inEnd && outEnd > inStart, 0))
            return false;

        const bool useDirect = (adcVi == static_cast<int16_t>(0x8000)) &&
                               (vertCount <= 256) &&
                               canTryDirectInline(tagLo, tagHi, static_cast<uint32_t>(vertCount));
        if (__builtin_expect(useDirect, 1))
        {
            runP17DrawImpl<true>(
                st, vuData, gs, memory, top, outBase, inStart, vertCount, mask7F, adcVi, tagLo, tagHi);
        }
        else
        {
            runP17DrawImpl<false>(
                st, vuData, gs, memory, top, outBase, inStart, vertCount, mask7F, adcVi, tagLo, tagHi);
        }
        return true;
    }

#endif // defined(__ALTIVEC__)

} // namespace

extern "C" bool ps3RunVu1OverrideBySlot(int32_t slot, VU1State &st,
                                        uint8_t *vuData, GS &gs, PS2Memory *memory) noexcept
{
#if defined(__ALTIVEC__)
    if (__builtin_expect(!vu1OverridesEnabled(), 0))
        return false;
    if (__builtin_expect(!vuData || (reinterpret_cast<uintptr_t>(vuData) & 15u) != 0u, 0))
        return false;

    const uint32_t pc = st.pc;
    switch (slot)
    {
    case 0: // kHashP04CharSkin
        if (__builtin_expect(pc == 0x00B8u || pc == 0x0520u, 1))
            return runP04Draw<false>(st, vuData, gs, memory);
        if (pc == 0x0000u)
            return runP04Init<false>(st, vuData);
        return false;

    case 1: // kHashP04RimAlpha
        if (__builtin_expect(pc == 0x00B8u || pc == 0x06F8u, 1))
            return runP04Draw<true>(st, vuData, gs, memory);
        if (pc == 0x0000u)
            return runP04Init<true>(st, vuData);
        return false;

    case 2: // kHashP17Stage
        if (__builtin_expect(pc == 0x00C8u || pc == 0x0358u, 1))
            return runP17Draw(st, vuData, gs, memory);
        if (pc == 0x0000u)
            return runP17Init(st, vuData);
        return false;

    case 3: // kHashP14Effects
        if (__builtin_expect(pc == 0x20C0u || pc == 0x2338u || pc == 0x2378u, 1))
            return runP14Draw(st, vuData, gs, memory);
        if (pc == 0x2000u)
            return runP14Init(st, vuData);
        return false;

    default:
        return false;
    }
#else
    (void)slot;
    (void)st;
    (void)vuData;
    (void)gs;
    (void)memory;
    return false;
#endif
}

bool ps3TryRunVu1Override(uint64_t imageHash, VU1Interpreter &vu,
                          uint8_t *vuData, uint32_t dataSize,
                          GS &gs, PS2Memory *memory, bool &outEnded)
{
#if defined(__ALTIVEC__)
    if (__builtin_expect(!vu1OverridesEnabled(), 0))
        return false;
    if (__builtin_expect(!vuData || dataSize != kVu1DataSize ||
                         (reinterpret_cast<uintptr_t>(vuData) & 15u) != 0u, 0))
        return false;

    VU1State &st = vu.state();
    if (__builtin_expect(st.branchPending || st.ebit || st.haltAfterDelaySlot, 0))
        return false;

    const uint32_t pc = st.pc;
    bool handled = false;

    switch (imageHash)
    {
    case kHashP04CharSkin:
        if (pc == 0x00B8u || pc == 0x0520u)
            handled = runP04Draw<false>(st, vuData, gs, memory);
        else if (pc == 0x0000u)
            handled = runP04Init<false>(st, vuData);
        break;

    case kHashP04RimAlpha:
        if (pc == 0x00B8u || pc == 0x06F8u)
            handled = runP04Draw<true>(st, vuData, gs, memory);
        else if (pc == 0x0000u)
            handled = runP04Init<true>(st, vuData);
        break;

    case kHashP17Stage:
        if (pc == 0x00C8u || pc == 0x0358u)
            handled = runP17Draw(st, vuData, gs, memory);
        else if (pc == 0x0000u)
            handled = runP17Init(st, vuData);
        break;

    case kHashP14Effects:
        if (pc == 0x20C0u || pc == 0x2338u || pc == 0x2378u)
            handled = runP14Draw(st, vuData, gs, memory);
        else if (pc == 0x2000u)
            handled = runP14Init(st, vuData);
        break;

    default:
        return false;
    }

    if (handled)
    {
        outEnded = true;
        return true;
    }
    return false;
#else
    (void)imageHash;
    (void)vu;
    (void)vuData;
    (void)dataSize;
    (void)gs;
    (void)memory;
    (void)outEnded;
    return false;
#endif
}
