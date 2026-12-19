// Pass 17 Track D: Bit-exact Native HLEs for Sony libmpeg (Clover FMV) and
// CRI ADXM / CRI lock primitives on Cell PPU.

#include "ps3_fmv_cri_hooks.h"
#include "ps3_endian.h"
#include "ps3_fast_hooks_decl.h"

#include "ipu/ps2_ipu_compat.h"
#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include "runtime/ps2_memory.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace
{
    static inline __attribute__((always_inline)) uint8_t *resolveGuestRange(
        uint8_t *rdram, PS2Runtime *runtime, uint32_t addr, uint32_t size) noexcept
    {
        if (__builtin_expect(addr < PS2_RAM_SIZE && size <= PS2_RAM_SIZE - addr, 1))
        {
            return rdram + addr;
        }
        const uint32_t top = addr >> 28u;
        if (top == 0x2u || top == 0x3u || top == 0x8u || top == 0xAu)
        {
            const uint32_t phys = addr & 0x0FFFFFFFu;
            if (phys < PS2_RAM_SIZE && size <= PS2_RAM_SIZE - phys)
            {
                return rdram + phys;
            }
            return nullptr;
        }
        const uint32_t spOff = (addr & 0x7FFFFFFFu) - PS2_SCRATCHPAD_BASE;
        if (spOff < PS2_SCRATCHPAD_SIZE && size <= PS2_SCRATCHPAD_SIZE - spOff)
        {
            if (uint8_t *sp = runtime ? runtime->memory().getScratchpad() : nullptr)
            {
                return sp + spOff;
            }
        }
        return nullptr;
    }

    static inline __attribute__((always_inline)) bool ipuIsIdle() noexcept
    {
        return (ps2_ipu_read32(0x10002010u) & 0x80004000u) != 0x80000000u;
    }

    // Updates mpeg's cached IPU_TOP (0x848) and avail bit count (0x84C) after a VDEC command,
    // matching libmpeg's exact 64-bit IPU_TOP / IPU_BP sequence bit-for-bit.
    static inline __attribute__((always_inline)) void storeMpegTopCache(
        uint8_t *mpeg, uint32_t topLo, uint32_t availBits) noexcept
    {
        ::ps3::le_store_u32(mpeg + 0x828u, 0u);
        ::ps3::le_store_u32(mpeg + 0x82Cu, 0u);
        ::ps3::le_store_u32(mpeg + 0x848u, topLo);
        const uint32_t cachedAvail = (availBits >= 32u)
                                         ? 32u
                                         : ((0u - (ps2_ipu_read32(0x10002020u) & 31u)) & 31u);
        ::ps3::le_store_u32(mpeg + 0x84Cu, cachedAvail);
    }

    // Inline bit-exact equivalent of _sceMpegNextBit(mpeg, nbits) (0x39EAA8).
    // Returns false only if IPU FDEC cannot execute fast (caller handles slow IPU path).
    static inline bool mpegReadBits(
        uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
        uint8_t *mpeg, uint32_t nbits, uint32_t *outVal)
    {
        const uint32_t dirty = ::ps3::le_load_u32(mpeg + 0x828u);
        const int32_t avail = static_cast<int32_t>(::ps3::le_load_u32(mpeg + 0x84Cu));
        uint32_t cur = 0u;
        if (dirty != 0u || avail < static_cast<int32_t>(nbits))
        {
            if (__builtin_expect(!ps2_ipu_try_fast_fdec(0u, &cur), 0))
            {
                runtime->Store32(rdram, ctx, 0x10002000u, 0x40000000u);
                cur = ps2_ipu_read32(0x10002000u);
            }
        }
        else
        {
            cur = ::ps3::le_load_u32(mpeg + 0x848u);
        }

        uint32_t nextBits = 0u;
        if (__builtin_expect(!ps2_ipu_try_fast_fdec(nbits, &nextBits), 0))
        {
            runtime->Store32(rdram, ctx, 0x10002000u, 0x40000000u | (nbits & 0x3Fu));
            nextBits = ps2_ipu_read32(0x10002000u);
        }

        ::ps3::le_store_u32(mpeg + 0x828u, 0u);
        ::ps3::le_store_u32(mpeg + 0x82Cu, 0u);
        ::ps3::le_store_u32(mpeg + 0x84Cu, 32u);
        ::ps3::le_store_u32(mpeg + 0x848u, nextBits);
        *outVal = cur >> ((32u - nbits) & 31u);
        return true;
    }

    // Slow-path fallback for a single MV axis (also supports rare dmv != 0).
    static void decodeMotionAxisSlow(
        uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
        uint8_t *mpeg, uint8_t *pmvPtr, uint32_t pmvOff,
        uint8_t *dmvectorPtr, uint32_t dmvOff,
        uint32_t rSize, uint32_t dmv, bool doScale, uint32_t fullPel)
    {
        uint32_t vdecData = 0u;
        uint32_t topLo = 0u;
        uint32_t avail = 0u;
        if (!ps2_ipu_try_fast_vdec_tbl(2u, &vdecData, &topLo, &avail))
        {
            runtime->Store32(rdram, ctx, 0x10002000u, 0x38000000u);
            vdecData = ps2_ipu_read32(0x10002000u);
            topLo = ps2_ipu_read32(0x10002030u);
            avail = (static_cast<int32_t>(ps2_ipu_read32(0x10002034u)) >= 0) ? 32u : 0u;
        }
        storeMpegTopCache(mpeg, topLo, avail);
        ::ps3::le_store_u32(mpeg + 0x12Cu, (vdecData == 0u) ? 1u : 0u);

        const int32_t motionCode = static_cast<int32_t>(static_cast<int16_t>(vdecData & 0xFFFFu));
        int32_t res = 0;
        if (rSize != 0u && motionCode != 0)
        {
            uint32_t tmpRes = 0u;
            mpegReadBits(rdram, ctx, runtime, mpeg, rSize, &tmpRes);
            res = static_cast<int32_t>(tmpRes);
        }

        if (dmv != 0u && dmvectorPtr != nullptr)
        {
            uint32_t dmvVdec = 0u;
            uint32_t dTop = 0u;
            uint32_t dAvail = 0u;
            if (!ps2_ipu_try_fast_vdec_tbl(3u, &dmvVdec, &dTop, &dAvail))
            {
                runtime->Store32(rdram, ctx, 0x10002000u, 0x3C000000u);
                dmvVdec = ps2_ipu_read32(0x10002000u);
                dTop = ps2_ipu_read32(0x10002030u);
                dAvail = (static_cast<int32_t>(ps2_ipu_read32(0x10002034u)) >= 0) ? 32u : 0u;
            }
            storeMpegTopCache(mpeg, dTop, dAvail);
            ::ps3::le_store_u32(mpeg + 0x12Cu, (dmvVdec == 0u) ? 1u : 0u);
            const int32_t dmvVal = static_cast<int32_t>(static_cast<int16_t>(dmvVdec & 0xFFFFu));
            ::ps3::le_store_u32(dmvectorPtr + dmvOff, static_cast<uint32_t>(dmvVal));
        }

        int32_t pmvVal = static_cast<int32_t>(::ps3::le_load_u32(pmvPtr + pmvOff));
        if (doScale)
            pmvVal >>= 1;
        const int32_t limit = 16 << rSize;
        int32_t vec = (fullPel != 0u) ? (pmvVal >> 1) : pmvVal;
        if (motionCode > 0)
        {
            vec += ((motionCode - 1) << rSize) + res + 1;
            if (vec >= limit)
                vec -= (limit << 1);
        }
        else if (motionCode < 0)
        {
            vec -= (((~motionCode) << rSize) + res + 1);
            if (vec < -limit)
                vec += (limit << 1);
        }
        int32_t outVal = (fullPel != 0u) ? (vec << 1) : vec;
        if (doScale)
            outVal <<= 1;
        ::ps3::le_store_u32(pmvPtr + pmvOff, static_cast<uint32_t>(outVal));
    }

    static inline void decodeMotionVectorPair(
        uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
        uint8_t *mpeg, uint8_t *pmvPair, uint8_t *dmvectorPtr,
        uint32_t hRSize, uint32_t vRSize, uint32_t dmv, uint32_t mvscale, uint32_t fullPel)
    {
        if (__builtin_expect(dmv == 0u, 1))
        {
            int32_t pmvH = static_cast<int32_t>(::ps3::le_load_u32(pmvPair + 0u));
            int32_t pmvV = static_cast<int32_t>(::ps3::le_load_u32(pmvPair + 4u));
            uint32_t zeroH = 0u;
            uint32_t topLo = 0u;
            uint32_t avail = 0u;
            if (__builtin_expect(ps2_ipu_try_fast_motion_hv(hRSize, vRSize, mvscale, fullPel,
                                                            &pmvH, &pmvV, &zeroH, &topLo, &avail) != 0,
                                 1))
            {
                ::ps3::le_store_u32(pmvPair + 0u, static_cast<uint32_t>(pmvH));
                ::ps3::le_store_u32(pmvPair + 4u, static_cast<uint32_t>(pmvV));
                storeMpegTopCache(mpeg, topLo, avail);
                ::ps3::le_store_u32(mpeg + 0x12Cu, zeroH);
                return;
            }
        }
        decodeMotionAxisSlow(rdram, ctx, runtime, mpeg, pmvPair, 0u, dmvectorPtr, 0u,
                             hRSize, dmv, false, fullPel);
        decodeMotionAxisSlow(rdram, ctx, runtime, mpeg, pmvPair, 4u, dmvectorPtr, 4u,
                             vRSize, dmv, mvscale != 0u, fullPel);
    }

    // Inline implementation of _motionVectors (0x39DF50) shared by ps3_fast_motionVectors and ps3_fast_decMB0.
    static inline void runMotionVectorsInline(
        uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
        uint8_t *mpeg, uint8_t *pmvBase, uint8_t *dmvectorPtr, uint8_t *mvFieldSel,
        uint32_t s, uint32_t mvCount, uint32_t mvFormat,
        uint32_t hRSize, uint32_t vRSize, uint32_t dmv, uint32_t mvscale)
    {
        if (mvCount == 1u)
        {
            if (mvFormat == 0u && dmv == 0u)
            {
                uint32_t sel = 0u;
                mpegReadBits(rdram, ctx, runtime, mpeg, 1u, &sel);
                ::ps3::le_store_u32(mvFieldSel + s * 4u + 0u, sel);
                ::ps3::le_store_u32(mvFieldSel + s * 4u + 8u, sel);
            }
            uint8_t *pmv0 = pmvBase + s * 8u;
            decodeMotionVectorPair(rdram, ctx, runtime, mpeg, pmv0, dmvectorPtr,
                                   hRSize, vRSize, dmv, mvscale, 0u);
            ::ps3::le_store_u32(pmv0 + 16u, ::ps3::le_load_u32(pmv0 + 0u));
            ::ps3::le_store_u32(pmv0 + 20u, ::ps3::le_load_u32(pmv0 + 4u));
        }
        else
        {
            uint32_t sel0 = 0u;
            mpegReadBits(rdram, ctx, runtime, mpeg, 1u, &sel0);
            ::ps3::le_store_u32(mvFieldSel + s * 4u + 0u, sel0);
            decodeMotionVectorPair(rdram, ctx, runtime, mpeg, pmvBase + s * 8u, dmvectorPtr,
                                   hRSize, vRSize, dmv, mvscale, 0u);

            uint32_t sel1 = 0u;
            mpegReadBits(rdram, ctx, runtime, mpeg, 1u, &sel1);
            ::ps3::le_store_u32(mvFieldSel + s * 4u + 8u, sel1);
            decodeMotionVectorPair(rdram, ctx, runtime, mpeg, pmvBase + s * 8u + 16u, dmvectorPtr,
                                   hRSize, vRSize, dmv, mvscale, 0u);
        }
    }

    using FastHookFn = bool (*)(uint8_t *, R5900Context *, PS2Runtime *);

    static inline FastHookFn lookupRixFastFn(uint32_t addr) noexcept
    {
        switch (addr)
        {
        case 0x0039F0E8u: return &::ps3_fast_rix_000;
        case 0x0039F1F8u: return &::ps3_fast_rix_001;
        case 0x0039F380u: return &::ps3_fast_rix_010;
        case 0x0039F4E8u: return &::ps3_fast_rix_011;
        case 0x0039F6E0u: return &::ps3_fast_rix_100;
        case 0x0039F830u: return &::ps3_fast_rix_101;
        case 0x0039F9F8u: return &::ps3_fast_rix_110;
        case 0x0039FBA0u: return &::ps3_fast_rix_111;
        default:          return nullptr;
        }
    }

    static inline FastHookFn lookupRi0FastFn(uint32_t addr) noexcept
    {
        switch (addr)
        {
        case 0x0039F160u: return &::ps3_fast_ri0_000;
        case 0x0039F2B0u: return &::ps3_fast_ri0_001;
        case 0x0039F430u: return &::ps3_fast_ri0_010;
        case 0x0039F5E0u: return &::ps3_fast_ri0_011;
        case 0x0039F780u: return &::ps3_fast_ri0_100;
        case 0x0039F910u: return &::ps3_fast_ri0_101;
        case 0x0039FAD0u: return &::ps3_fast_ri0_110;
        case 0x0039FCC0u: return &::ps3_fast_ri0_111;
        default:          return nullptr;
        }
    }

    // Shared ADXM_Lock body (used by both ps3_fast_ADXM_Lock and ps3_fast_CRI_Lock).
    // Returns false with ZERO memory/scheduler mutations if fallback is needed.
    static inline bool adxmLockBody(uint8_t *rdram, PS2Runtime *runtime, bool *needReschedOut) noexcept
    {
        *needReschedOut = false;
        const int32_t lockCnt = static_cast<int32_t>(::ps3::le_load_u32(rdram + 0x3C80E0u));
        if (__builtin_expect(lockCnt != 0, 0))
        {
            ::ps3::le_store_u32(rdram + 0x3C80E0u, static_cast<uint32_t>(lockCnt + 1));
            return true;
        }

        const int32_t lockPrio = static_cast<int32_t>(::ps3::le_load_u32(rdram + 0x3C80B0u));
        const int32_t otherTid = static_cast<int32_t>(::ps3::le_load_u32(rdram + 0x3C8138u));
        if (__builtin_expect(!ps2xEeFastCheckLockSafe(runtime, lockPrio, otherTid), 0))
        {
            return false;
        }

        const int tid = ps2xEeFastCurrentThreadId(runtime);
        int oldPrio = 0;
        bool needResched = false;
        const int rc = ps2xEeFastChangeCurrentPriority(runtime, lockPrio, &oldPrio, &needResched);
        if (__builtin_expect(rc < 0, 0))
        {
            return false;
        }

        ::ps3::le_store_u32(rdram + 0x3CF9D0u, static_cast<uint32_t>(oldPrio));
        ::ps3::le_store_u32(rdram + 0x3CF9D4u, static_cast<uint32_t>(tid));
        (void)ps2xEeFastSetThreadSuspended(runtime, otherTid, /*suspend=*/false, &needResched);
        const int32_t curCnt = static_cast<int32_t>(::ps3::le_load_u32(rdram + 0x3C80E0u));
        ::ps3::le_store_u32(rdram + 0x3C80E0u, static_cast<uint32_t>(curCnt + 1));
        *needReschedOut = needResched;
        return true;
    }

    // Pre-check for ADXM_Unlock before mutating CRI or ADXM counters.
    static inline bool adxmUnlockCanRunFast(uint8_t *rdram, PS2Runtime *runtime) noexcept
    {
        const int32_t lockCnt = static_cast<int32_t>(::ps3::le_load_u32(rdram + 0x3C80E0u));
        if (lockCnt != 1)
            return true;
        const int32_t oldPrio = static_cast<int32_t>(::ps3::le_load_u32(rdram + 0x3CF9D0u));
        if (__builtin_expect(oldPrio < 0 || oldPrio >= 128, 0))
            return false;
        const int32_t otherTid = static_cast<int32_t>(::ps3::le_load_u32(rdram + 0x3C8138u));
        if (__builtin_expect(otherTid != 0 && otherTid == ps2xEeFastCurrentThreadId(runtime), 0))
            return false;
        return true;
    }

    // Shared ADXM_Unlock body (call after adxmUnlockCanRunFast returns true).
    static inline bool adxmUnlockBody(uint8_t *rdram, PS2Runtime *runtime, bool *needReschedOut) noexcept
    {
        *needReschedOut = false;
        const int32_t nextCnt = static_cast<int32_t>(::ps3::le_load_u32(rdram + 0x3C80E0u)) - 1;
        if (__builtin_expect(nextCnt != 0, 0))
        {
            ::ps3::le_store_u32(rdram + 0x3C80E0u, (nextCnt < 0) ? 0u : static_cast<uint32_t>(nextCnt));
            return true;
        }

        const int32_t otherTid = static_cast<int32_t>(::ps3::le_load_u32(rdram + 0x3C8138u));
        const int32_t oldPrio  = static_cast<int32_t>(::ps3::le_load_u32(rdram + 0x3CF9D0u));
        bool needResched = false;
        if (__builtin_expect(!ps2xEeFastSetThreadSuspended(runtime, otherTid, /*suspend=*/true, &needResched), 0))
        {
            return false;
        }
        ::ps3::le_store_u32(rdram + 0x3C80E0u, 0u);
        int prevPrio = 0;
        (void)ps2xEeFastChangeCurrentPriority(runtime, oldPrio, &prevPrio, &needResched);
        *needReschedOut = needResched;
        return true;
    }
} // namespace

extern "C" {

// =============================================================================
// 1. ps3_fast_doMC (0x0039D398)
// =============================================================================
bool ps3_fast_doMC(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
{
    const uint32_t mpegAddr = GPR_U32(ctx, 4);
    const int32_t idx = static_cast<int32_t>(GPR_U32(ctx, 5));
    if (__builtin_expect(idx < 0 || idx > 3, 0))
        return false;

    const uint32_t slotOff = static_cast<uint32_t>(idx) * 0x140u;
    const uint32_t needSpan = (slotOff + 0x6E0u > 0x834u) ? (slotOff + 0x6E0u) : 0x834u;
    uint8_t *mpeg = resolveGuestRange(rdram, runtime, mpegAddr, needSpan);
    if (__builtin_expect(mpeg == nullptr, 0))
        return false;

    const uint8_t *slot = mpeg + slotOff;
    const uint32_t hasMc = ::ps3::le_load_u32(slot + 0x6D8u);
    const int32_t nBlocks = (hasMc != 0u) ? static_cast<int32_t>(::ps3::le_load_u32(slot + 0x6CCu)) : 0;
    const uint32_t isIntraOrDirect = ::ps3::le_load_u32(slot + 0x6D0u);
    const uint32_t isNotCoded = ::ps3::le_load_u32(slot + 0x6DCu);

    // Error case (isIntraOrDirect != 0 && isNotCoded != 0 -> _sceMpegError): fall back cleanly.
    if (__builtin_expect(isIntraOrDirect != 0u && isNotCoded != 0u, 0))
        return false;

    const uint32_t dstAddr = ::ps3::le_load_u32(slot + 0x6C8u);
    const uint32_t decBufAddr = ::ps3::le_load_u32(slot + 0x5A4u);
    const uint32_t refBufAddr = ::ps3::le_load_u32(mpeg + 0x830u);
    if (__builtin_expect(((dstAddr | decBufAddr | refBufAddr) & 0xFu) != 0u, 0))
        return false;

    FastHookFn lumaFns[4];
    FastHookFn chromaFns[4];
    uint32_t lumaAddrs[4];
    uint32_t chromaAddrs[4];
    if (nBlocks > 0)
    {
        if (__builtin_expect(nBlocks > 4, 0))
            return false;
        for (int32_t j = 0; j < nBlocks; ++j)
        {
            const uint32_t lf = ::ps3::le_load_u32(slot + 0x5C8u + static_cast<uint32_t>(j) * 4u);
            const uint32_t cf = ::ps3::le_load_u32(slot + 0x5D8u + static_cast<uint32_t>(j) * 4u);
            FastHookFn lfn = lookupRixFastFn(lf);
            FastHookFn cfn = lookupRi0FastFn(cf);
            if (__builtin_expect(lfn == nullptr || cfn == nullptr, 0))
                return false;
            lumaFns[j] = lfn;
            chromaFns[j] = cfn;
            lumaAddrs[j] = lf;
            chromaAddrs[j] = cf;
        }
    }

    const uint32_t savedRa = GPR_U32(ctx, 31);
    const uint32_t base5A0 = mpegAddr + slotOff + 0x5A0u;

    for (int32_t j = 0; j < nBlocks; ++j)
    {
        const uint32_t lumaParam = base5A0 + static_cast<uint32_t>(j) * 28u + 0x48u;
        SET_GPR_U32(ctx, 4, lumaParam);
        if (__builtin_expect(!lumaFns[j](rdram, ctx, runtime), 0))
        {
            ctx->pc = lumaAddrs[j];
            SET_GPR_U32(ctx, 31, savedRa);
            runtime->lookupFunction(lumaAddrs[j])(rdram, ctx, runtime);
        }

        const uint32_t chromaParam = base5A0 + static_cast<uint32_t>(j) * 28u + 0xB8u;
        SET_GPR_U32(ctx, 4, chromaParam);
        if (__builtin_expect(!chromaFns[j](rdram, ctx, runtime), 0))
        {
            ctx->pc = chromaAddrs[j];
            SET_GPR_U32(ctx, 31, savedRa);
            runtime->lookupFunction(chromaAddrs[j])(rdram, ctx, runtime);
        }
    }

    SET_GPR_U32(ctx, 31, savedRa);
    if (isIntraOrDirect != 0u)
    {
        SET_GPR_U32(ctx, 4, dstAddr);
        SET_GPR_U32(ctx, 5, decBufAddr);
        if (__builtin_expect(!ps3_fast_copyRefImage(rdram, ctx, runtime), 0))
        {
            ctx->pc = 0x0039EEA8u;
            runtime->lookupFunction(0x0039EEA8u)(rdram, ctx, runtime);
        }
    }
    else if (isNotCoded != 0u)
    {
        SET_GPR_U32(ctx, 4, dstAddr);
        SET_GPR_U32(ctx, 5, refBufAddr);
        if (__builtin_expect(!ps3_fast_copyRefImage(rdram, ctx, runtime), 0))
        {
            ctx->pc = 0x0039EEA8u;
            runtime->lookupFunction(0x0039EEA8u)(rdram, ctx, runtime);
        }
    }
    else
    {
        SET_GPR_U32(ctx, 4, dstAddr);
        SET_GPR_U32(ctx, 5, refBufAddr);
        SET_GPR_U32(ctx, 6, decBufAddr);
        if (__builtin_expect(!ps3_fast_copyAddRefImage(rdram, ctx, runtime), 0))
        {
            ctx->pc = 0x0039EDB8u;
            runtime->lookupFunction(0x0039EDB8u)(rdram, ctx, runtime);
        }
    }

    ctx->pc = savedRa;
    return true;
}

// =============================================================================
// 2. ps3_fast_decMB0 (0x0039E0F0)
// =============================================================================
bool ps3_fast_decMB0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
{
    if (__builtin_expect(!ipuIsIdle(), 0))
        return false;

    uint8_t *mpeg = resolveGuestRange(rdram, runtime, GPR_U32(ctx, 4), 0x860u);
    uint8_t *mbTypePtr = resolveGuestRange(rdram, runtime, GPR_U32(ctx, 5), 4u);
    uint8_t *motionTypePtr = resolveGuestRange(rdram, runtime, GPR_U32(ctx, 6), 4u);
    uint8_t *dctTypePtr = resolveGuestRange(rdram, runtime, GPR_U32(ctx, 7), 4u);
    uint8_t *pmvPtr = resolveGuestRange(rdram, runtime, GPR_U32(ctx, 8), 32u);
    uint8_t *mvFieldSelPtr = resolveGuestRange(rdram, runtime, GPR_U32(ctx, 9), 16u);
    uint8_t *dmvectorPtr = resolveGuestRange(rdram, runtime, GPR_U32(ctx, 10), 8u);
    if (__builtin_expect(!mpeg || !mbTypePtr || !motionTypePtr || !dctTypePtr ||
                         !pmvPtr || !mvFieldSelPtr || !dmvectorPtr, 0))
    {
        return false;
    }

    const uint32_t picType = ::ps3::le_load_u32(mpeg + 0x160u);
    const uint32_t picStruct = ::ps3::le_load_u32(mpeg + 0x184u);
    const uint32_t framePredFrameDct = ::ps3::le_load_u32(mpeg + 0x18Cu);
    const uint32_t concealmentMVs = ::ps3::le_load_u32(mpeg + 0x190u);
    const uint32_t isMpeg2 = ::ps3::le_load_u32(mpeg + 0x858u);
    const int32_t slotIdx = static_cast<int32_t>(::ps3::le_load_u32(mpeg + 0x820u));

    // Fall back cleanly on rare concealment MVs, MPEG-1 streams, or non-SPR destinations.
    if (__builtin_expect(concealmentMVs != 0u || isMpeg2 == 0u || slotIdx < 0 || slotIdx > 1, 0))
        return false;

    const uint32_t slotOff = static_cast<uint32_t>(slotIdx) * 0x140u;
    const uint32_t decDstAddr = ::ps3::le_load_u32(mpeg + slotOff + 0x5A4u);
    const uint32_t sprOff = decDstAddr - PS2_SCRATCHPAD_BASE;
    if (__builtin_expect((decDstAddr & 0xFu) != 0u || sprOff > PS2_SCRATCHPAD_SIZE - 768u, 0))
        return false;

    // Set IPU_CTRL.PCT and attempt VDEC tbl=1 (macroblock_type) atomically before mutating guest memory.
    ps2_ipu_set_ctrl_pct(picType);
    uint32_t vdecData = 0u;
    uint32_t topLo = 0u;
    uint32_t avail = 0u;
    if (__builtin_expect(ps2_ipu_try_fast_vdec_tbl(1u, &vdecData, &topLo, &avail) == 0, 0))
        return false;

    storeMpegTopCache(mpeg, topLo, avail);
    ::ps3::le_store_u32(mpeg + 0x12Cu, (vdecData == 0u) ? 1u : 0u);

    const int32_t mbType = static_cast<int32_t>(static_cast<int16_t>(vdecData & 0xFFFFu));
    ::ps3::le_store_u32(mbTypePtr, static_cast<uint32_t>(mbType));

    // Step 2: Motion type
    uint32_t motionType = ::ps3::le_load_u32(motionTypePtr);
    if ((static_cast<uint32_t>(mbType) & 0xCu) != 0u)
    {
        if (picStruct == 3u && framePredFrameDct != 0u)
        {
            motionType = 2u;
        }
        else
        {
            mpegReadBits(rdram, ctx, runtime, mpeg, 2u, &motionType);
        }
        ::ps3::le_store_u32(motionTypePtr, motionType);
    }

    // Step 3: Derive mvCount, mvFormat, dmv, mvscale
    uint32_t mvCount = 1u;
    uint32_t mvFormat = 0u;
    if (picStruct == 3u)
    {
        mvCount = (motionType == 1u) ? 2u : 1u;
        mvFormat = (motionType == 2u) ? 1u : 0u;
    }
    else
    {
        mvCount = (motionType == 2u) ? 2u : 1u;
        mvFormat = 0u;
    }
    const uint32_t dmv = (motionType == 3u) ? 1u : 0u;
    const uint32_t mvscale = (mvFormat == 0u && picStruct == 3u) ? 1u : 0u;

    // Step 4: DCT type
    uint32_t dctType = 0u;
    if (picStruct == 3u && framePredFrameDct == 0u && (static_cast<uint32_t>(mbType) & 0x3u) != 0u)
    {
        mpegReadBits(rdram, ctx, runtime, mpeg, 1u, &dctType);
    }
    ::ps3::le_store_u32(dctTypePtr, dctType);

    // Step 5: Quantizer scale code
    if ((static_cast<uint32_t>(mbType) & 0x10u) != 0u)
    {
        uint32_t qsc = 0u;
        mpegReadBits(rdram, ctx, runtime, mpeg, 5u, &qsc);
        ::ps3::le_store_u32(mpeg + 0x1C4u, qsc);
    }

    // Step 6: Forward & backward motion vectors (isMpeg2 != 0, concealmentMVs == 0)
    if ((static_cast<uint32_t>(mbType) & 0x8u) != 0u)
    {
        const uint32_t hRSize = ::ps3::le_load_u32(mpeg + 0x174u) - 1u;
        const uint32_t vRSize = ::ps3::le_load_u32(mpeg + 0x178u) - 1u;
        runMotionVectorsInline(rdram, ctx, runtime, mpeg, pmvPtr, dmvectorPtr, mvFieldSelPtr,
                               0u, mvCount, mvFormat, hRSize, vRSize, dmv, mvscale);
    }
    if (__builtin_expect(::ps3::le_load_u32(mpeg + 0x12Cu) != 0u, 0))
    {
        SET_GPR_S32(ctx, 2, 0);
        ctx->pc = GPR_U32(ctx, 31);
        return true;
    }

    if ((static_cast<uint32_t>(mbType) & 0x4u) != 0u)
    {
        const uint32_t hRSize = ::ps3::le_load_u32(mpeg + 0x17Cu) - 1u;
        const uint32_t vRSize = ::ps3::le_load_u32(mpeg + 0x180u) - 1u;
        runMotionVectorsInline(rdram, ctx, runtime, mpeg, pmvPtr, dmvectorPtr, mvFieldSelPtr,
                               1u, mvCount, mvFormat, hRSize, vRSize, 0u, mvscale);
    }
    if (__builtin_expect(::ps3::le_load_u32(mpeg + 0x12Cu) != 0u, 0))
    {
        SET_GPR_S32(ctx, 2, 0);
        ctx->pc = GPR_U32(ctx, 31);
        return true;
    }

    // Step 7: Direct-to-SPR BDEC or mark not-coded
    if ((static_cast<uint32_t>(mbType) & 0x3u) != 0u)
    {
        const uint32_t dcr = ::ps3::le_load_u32(mpeg + 0x1C0u);
        const uint32_t qsc = ::ps3::le_load_u32(mpeg + 0x1C4u);
        const uint32_t mbi = static_cast<uint32_t>(mbType) & 1u;
        const uint32_t opt = (mbi << 27u) | (dcr << 26u) | (dctType << 25u) | (qsc << 16u);
        uint8_t *sprDst = runtime->memory().getScratchpad() + sprOff;
        const uint32_t madrStart = (decDstAddr & 0x0FFFFFFFu) | 0x80000000u;

        if (__builtin_expect(ps2_ipu_try_fast_bdec_direct(opt, sprDst) != 0, 1))
        {
            ps2xIpuDirectFinishFromIpu(&runtime->memory(), madrStart + 768u);
            ::ps3::le_store_u32(mpeg + 0x82Cu, 0x20000000u);
            ::ps3::le_store_u32(mpeg + 0x828u, 0u);
            ps2xEeAddIpuCycles(2500u);
        }
        else
        {
            // Safe fallback to standard fromIPU DMA + ipu_command BDEC (handles starve/error rollback).
            PS2Memory &mem = runtime->memory();
            mem.writeIORegister(0x1000B010u, madrStart);
            mem.writeIORegister(0x1000B020u, 768u >> 4u);
            mem.writeIORegister(0x1000B000u, 0x100u);
            mem.writeIORegister(0x10002000u, 0x20000000u | opt);
            ::ps3::le_store_u32(mpeg + 0x82Cu, 0x20000000u);
            ::ps3::le_store_u32(mpeg + 0x828u, 0u);
        }
    }
    else
    {
        ::ps3::le_store_u32(mpeg + slotOff + 0x6DCu, 1u);
    }

    // Step 8: Post-BDEC DCR & PMV updates
    const uint32_t errFlag = ::ps3::le_load_u32(mpeg + 0x12Cu);
    ::ps3::le_store_u32(mpeg + 0x1C0u, 0u);
    if (__builtin_expect(errFlag != 0u, 0))
    {
        SET_GPR_S32(ctx, 2, 0);
        ctx->pc = GPR_U32(ctx, 31);
        return true;
    }

    if ((static_cast<uint32_t>(mbType) & 1u) == 0u)
    {
        ::ps3::le_store_u32(mpeg + 0x1C0u, 1u);
    }
    else
    {
        // Intra MB (concealmentMVs == 0): clear all 8 PMV entries.
        std::memset(pmvPtr, 0, 32u);
    }

    if (picType == 2u && (static_cast<uint32_t>(mbType) & 0x9u) == 0u)
    {
        ::ps3::le_store_u32(pmvPtr + 0u, 0u);
        ::ps3::le_store_u32(pmvPtr + 4u, 0u);
        ::ps3::le_store_u32(pmvPtr + 16u, 0u);
        ::ps3::le_store_u32(pmvPtr + 20u, 0u);
        if (picStruct == 3u)
        {
            ::ps3::le_store_u32(motionTypePtr, 2u);
        }
        else
        {
            ::ps3::le_store_u32(motionTypePtr, 1u);
            ::ps3::le_store_u32(mvFieldSelPtr, (picStruct == 2u) ? 1u : 0u);
        }
    }

    SET_GPR_S32(ctx, 2, 1);
    ctx->pc = GPR_U32(ctx, 31);
    return true;
}

// =============================================================================
// 3. ps3_fast_sceMpegMbAddressIncrement (0x0039E648)
// =============================================================================
bool ps3_fast_sceMpegMbAddressIncrement(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
{
    if (__builtin_expect(!ipuIsIdle(), 0))
        return false;
    uint8_t *mpeg = resolveGuestRange(rdram, runtime, GPR_U32(ctx, 4), 0x860u);
    if (__builtin_expect(mpeg == nullptr, 0))
        return false;

    int32_t total = 0;
    for (;;)
    {
        uint32_t vdecData = 0u;
        uint32_t topLo = 0u;
        uint32_t avail = 0u;
        if (__builtin_expect(ps2_ipu_try_fast_vdec_tbl(0u, &vdecData, &topLo, &avail) == 0, 0))
        {
            if (total == 0)
                return false; // 100% atomic fallback before any bits consumed
            runtime->Store32(rdram, ctx, 0x10002000u, 0x30000000u);
            vdecData = ps2_ipu_read32(0x10002000u);
            topLo = ps2_ipu_read32(0x10002030u);
            avail = (static_cast<int32_t>(ps2_ipu_read32(0x10002034u)) >= 0) ? 32u : 0u;
        }

        storeMpegTopCache(mpeg, topLo, avail);
        ::ps3::le_store_u32(mpeg + 0x12Cu, (vdecData == 0u) ? 1u : 0u);

        const int32_t val = static_cast<int32_t>(static_cast<int16_t>(vdecData & 0xFFFFu));
        if (__builtin_expect(val >= 1 && val <= 33, 1))
        {
            total += val;
            SET_GPR_S32(ctx, 2, total);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }
        if (val == 34)
        {
            // Macroblock stuffing: loop again
            continue;
        }
        if (val == 35)
        {
            // Macroblock escape (+33): loop again
            total += 33;
            continue;
        }
        if (val == 0)
        {
            // Rare MPEG-1 stuffing or decode error after an escape: handle cleanly
            const uint32_t isMpeg2 = ::ps3::le_load_u32(mpeg + 0x858u);
            uint32_t peek11 = 0u;
            uint32_t pTop = 0u;
            if (!ps2_ipu_try_fast_fdec(0u, &pTop))
            {
                runtime->Store32(rdram, ctx, 0x10002000u, 0x40000000u);
                pTop = ps2_ipu_read32(0x10002000u);
            }
            peek11 = pTop >> (32u - 11u);
            if (isMpeg2 != 0u && peek11 == 15u)
            {
                uint32_t dummy = 0u;
                mpegReadBits(rdram, ctx, runtime, mpeg, 11u, &dummy);
                continue;
            }
            ::ps3::le_store_u32(mpeg + 0x12Cu, 1u);
            SET_GPR_S32(ctx, 2, 1);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }
        total += val;
        SET_GPR_S32(ctx, 2, total);
        ctx->pc = GPR_U32(ctx, 31);
        return true;
    }
}

// =============================================================================
// 4. ps3_fast_sceMpegPeepBit (0x0039EB90)
// =============================================================================
bool ps3_fast_sceMpegPeepBit(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
{
    uint8_t *mpeg = resolveGuestRange(rdram, runtime, GPR_U32(ctx, 4), 0x850u);
    if (__builtin_expect(mpeg == nullptr, 0))
        return false;

    const int32_t nbits = static_cast<int32_t>(GPR_U32(ctx, 5));
    const uint32_t dirty = ::ps3::le_load_u32(mpeg + 0x828u);
    const int32_t avail = static_cast<int32_t>(::ps3::le_load_u32(mpeg + 0x84Cu));
    uint32_t bits = 0u;

    if (dirty == 0u && avail >= nbits)
    {
        bits = ::ps3::le_load_u32(mpeg + 0x848u);
    }
    else
    {
        if (__builtin_expect(!ipuIsIdle(), 0))
            return false;
        if (__builtin_expect(ps2_ipu_try_fast_fdec(0u, &bits) == 0, 0))
            return false;
        ::ps3::le_store_u32(mpeg + 0x828u, 0u);
        ::ps3::le_store_u32(mpeg + 0x82Cu, 0u);
        ::ps3::le_store_u32(mpeg + 0x848u, bits);
        ::ps3::le_store_u32(mpeg + 0x84Cu, 32u);
    }

    const uint32_t shift = (0u - static_cast<uint32_t>(nbits)) & 31u;
    SET_GPR_S32(ctx, 2, static_cast<int32_t>(bits >> shift));
    ctx->pc = GPR_U32(ctx, 31);
    return true;
}

// =============================================================================
// 5. ps3_fast_receiveDataFromIPU (0x0039FDD8)
// =============================================================================
bool ps3_fast_receiveDataFromIPU(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
{
    const uint32_t dstAddr = GPR_U32(ctx, 4);
    const int32_t sizeBytes = static_cast<int32_t>(GPR_U32(ctx, 5));
    const bool intrWasEnabled = (ctx->cop0_status & 0x10000u) != 0u;
    if (intrWasEnabled)
        ctx->cop0_status &= ~0x10000u;

    const uint32_t madr = ((dstAddr >> 28u) == 7u)
                              ? ((dstAddr & 0x0FFFFFFFu) | 0x80000000u)
                              : (dstAddr & 0x0FFFFFFFu);
    const uint32_t qwc = static_cast<uint32_t>(sizeBytes >> 4);

    PS2Memory &mem = runtime->memory();
    mem.writeIORegister(0x1000B010u, madr);
    mem.writeIORegister(0x1000B020u, qwc);
    mem.writeIORegister(0x1000B000u, 0x100u);

    if (intrWasEnabled)
        ctx->cop0_status |= 0x10000u;

    ctx->pc = GPR_U32(ctx, 31);
    return true;
}

// =============================================================================
// 6. ps3_fast_motionVectors (0x0039DF50)
// =============================================================================
bool ps3_fast_motionVectors(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
{
    if (__builtin_expect(!ipuIsIdle(), 0))
        return false;

    const uint32_t sp = GPR_U32(ctx, 29);
    const uint8_t *stackArgs = resolveGuestRange(rdram, runtime, sp, 20u);
    if (__builtin_expect(stackArgs == nullptr, 0))
        return false;

    const uint32_t hRSize = GPR_U32(ctx, 11);
    const uint32_t vRSize = ::ps3::le_load_u32(stackArgs + 0u);
    const uint32_t dmv    = ::ps3::le_load_u32(stackArgs + 8u);
    const uint32_t mvscale = ::ps3::le_load_u32(stackArgs + 16u);
    if (__builtin_expect(dmv != 0u || hRSize > 31u || vRSize > 31u, 0))
        return false;

    uint8_t *mpeg = resolveGuestRange(rdram, runtime, GPR_U32(ctx, 4), 0x850u);
    uint8_t *pmvBase = resolveGuestRange(rdram, runtime, GPR_U32(ctx, 5), 32u);
    uint8_t *dmvectorPtr = resolveGuestRange(rdram, runtime, GPR_U32(ctx, 6), 8u);
    uint8_t *mvFieldSel = resolveGuestRange(rdram, runtime, GPR_U32(ctx, 7), 16u);
    if (__builtin_expect(!mpeg || !pmvBase || !mvFieldSel, 0))
        return false;

    const uint32_t s = GPR_U32(ctx, 8);
    const uint32_t mvCount = GPR_U32(ctx, 9);
    const uint32_t mvFormat = GPR_U32(ctx, 10);
    if (__builtin_expect(s > 1u, 0))
        return false;

    // Ensure enough bits are available before consuming anything so we never fail mid-call.
    uint32_t dummyTop = 0u;
    uint32_t avail = 0u;
    if (__builtin_expect(ps2_ipu_peek_top(&dummyTop, &avail) == 0 || avail < 64u, 0))
        return false;

    runMotionVectorsInline(rdram, ctx, runtime, mpeg, pmvBase, dmvectorPtr, mvFieldSel,
                           s, mvCount, mvFormat, hRSize, vRSize, 0u, mvscale);

    ctx->pc = GPR_U32(ctx, 31);
    return true;
}

// =============================================================================
// 7. ps3_fast_ADXM_Lock (0x00324C90)
// =============================================================================
bool ps3_fast_ADXM_Lock(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
{
    bool needResched = false;
    if (__builtin_expect(!adxmLockBody(rdram, runtime, &needResched), 0))
        return false;
    ctx->pc = GPR_U32(ctx, 31);
    if (__builtin_expect(needResched, 0))
        ps2xEeYieldToScheduler(runtime);
    return true;
}

// =============================================================================
// 8. ps3_fast_ADXM_Unlock (0x00324D18)
// =============================================================================
bool ps3_fast_ADXM_Unlock(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
{
    if (__builtin_expect(!adxmUnlockCanRunFast(rdram, runtime), 0))
        return false;
    bool needResched = false;
    if (__builtin_expect(!adxmUnlockBody(rdram, runtime, &needResched), 0))
        return false;
    ctx->pc = GPR_U32(ctx, 31);
    if (__builtin_expect(needResched, 0))
        ps2xEeYieldToScheduler(runtime);
    return true;
}

// =============================================================================
// 9. ps3_fast_CRI_Lock (0x0033B568)
// =============================================================================
bool ps3_fast_CRI_Lock(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
{
    const uint32_t lockFn = ::ps3::le_load_u32(rdram + 0x7588A0u);
    if (__builtin_expect(lockFn == 0u, 0))
    {
        ctx->pc = GPR_U32(ctx, 31);
        return true;
    }
    if (__builtin_expect(lockFn != 0x00324C90u, 0))
        return false;

    const uint32_t ownerArg = GPR_U32(ctx, 4);
    bool needResched = false;
    if (__builtin_expect(!adxmLockBody(rdram, runtime, &needResched), 0))
        return false;

    const int32_t criCnt = static_cast<int32_t>(::ps3::le_load_u32(rdram + 0x3E9948u));
    if (criCnt == 0)
    {
        ::ps3::le_store_u32(rdram + 0x3E994Cu, ownerArg);
    }
    ::ps3::le_store_u32(rdram + 0x3E9948u, static_cast<uint32_t>(criCnt + 1));

    ctx->pc = GPR_U32(ctx, 31);
    if (__builtin_expect(needResched, 0))
        ps2xEeYieldToScheduler(runtime);
    return true;
}

// =============================================================================
// 10. ps3_fast_CRI_Unlock (0x0033B5C8)
// =============================================================================
bool ps3_fast_CRI_Unlock(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
{
    const uint32_t unlockFn = ::ps3::le_load_u32(rdram + 0x7588A8u);
    if (__builtin_expect(unlockFn == 0u, 0))
    {
        ctx->pc = GPR_U32(ctx, 31);
        return true;
    }
    if (__builtin_expect(unlockFn != 0x00324D18u, 0))
        return false;

    const int32_t nextCriCnt = static_cast<int32_t>(::ps3::le_load_u32(rdram + 0x3E9948u)) - 1;
    if (nextCriCnt == 0 && ::ps3::le_load_u32(rdram + 0x3E994Cu) != GPR_U32(ctx, 4))
    {
        // Lock owner mismatch: fall back to MIPS to emit CRI error callback (0x33B6E8).
        return false;
    }
    if (__builtin_expect(!adxmUnlockCanRunFast(rdram, runtime), 0))
        return false;

    bool needResched = false;
    if (__builtin_expect(!adxmUnlockBody(rdram, runtime, &needResched), 0))
        return false;

    ::ps3::le_store_u32(rdram + 0x3E9948u, static_cast<uint32_t>(nextCriCnt));
    if (nextCriCnt == 0)
    {
        ::ps3::le_store_u32(rdram + 0x3E994Cu, 0u);
    }

    ctx->pc = GPR_U32(ctx, 31);
    if (__builtin_expect(needResched, 0))
        ps2xEeYieldToScheduler(runtime);
    return true;
}

} // extern "C"
