// Cell SPU (SPE 2) MIPS-I R3000A IOP Offload Engine for God Hand PS3 Port.
//
// Compiled with spu-g++ 9.5.0 (-std=gnu++17 -O3 -fno-exceptions -fno-rtti -mdual-nops).
// Architecture:
//   - Big-Endian 32-bit Cell SPU, 256 KiB Local Store (< 200 KiB footprint).
//   - 64 KiB 4-way Read-Only I-Cache (128 sets x 4 ways x 128 B):
//       pre-byte-swaps LE32 -> BE32 via spu_shuffle on refill (0 per-insn byte-swap).
//   - 64 KiB 4-way Write-Back D-Cache (128 sets x 4 ways x 128 B):
//       stores raw LE bytes matching XDR IopMemory::m_ram; branchless spu_shuffle
//       scalar swaps (ZERO __bswap libgcc calls!).
//   - 100% bit-exact MIPS-I R3000A interpreter:
//       load delay slots (incl. LWL/LWR forwarding), branch delay slots, HI/LO,
//       signed overflow / unaligned / COP0 / SYSCALL / BREAK / non-RAM MMIO traps.
//   - Low-trap-rate inline accelerators:
//       * 256-slot IopFastImportSlot table (intrman, sysclib, thbase GetThreadId/GetSystemTime, JumpToGuest)
//       * All 11 CRI_ADXI HLE mixer/clamp/copy64 loops through D-cache
//       * 1 KiB resident IOP scratchpad (0x1F800000..0x1F8003FF)
//       * Inline I_STAT / I_MASK / I_CTRL (0x1F801070..78) & Spu2DmaProgress (0x1F8010C0..C8, 0x1F801500..08)
//       * 64-entry SPU2 MMIO write buffer (0x1F900000..0x1F9007FF)
//   - Zero-SMT1 blocking handshake via Signal 1 (PPU -> SPE 2) + spu_thread_send_event (SPE 2 -> PPU).

#include <spu_intrinsics.h>
#include <spu_mfcio.h>
#include <sys/spu_event.h>
#include <sys/spu_thread.h>

#include <cstdint>
#include <cstring>

#include "spu_iop_shared.h"

using namespace ps3::spu;

namespace
{
    // =========================================================================
    // MFC DMA Tags
    // =========================================================================
    constexpr uint32_t kTagCtrl    = 0u;
    constexpr uint32_t kTagIcGet   = 1u;
    constexpr uint32_t kTagDcGet   = 2u;
    constexpr uint32_t kTagDcEvict = 3u;
    constexpr uint32_t kTagDcPut   = 4u;
    constexpr uint32_t kTagAux     = 5u;
    constexpr uint32_t kTagReply   = 6u;

    // =========================================================================
    // SIMD Byte-Swap Patterns (ZERO __bswap calls!)
    // =========================================================================
    static constexpr vec_uchar16 kSwap32 = {
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12
    };
    static constexpr vec_uchar16 kSwap16Low = {
        0x80, 0x80, 3, 2,  0x80, 0x80, 7, 6,  0x80, 0x80, 11, 10,  0x80, 0x80, 15, 14
    };

    static inline __attribute__((always_inline)) uint32_t spuSwap32(uint32_t v) noexcept
    {
        const vec_uchar16 vb = reinterpret_cast<vec_uchar16>(spu_promote(v, 0));
        const vec_uchar16 sw = spu_shuffle(vb, vb, kSwap32);
        return spu_extract(reinterpret_cast<vec_uint4>(sw), 0);
    }

    static inline __attribute__((always_inline)) uint16_t spuSwap16(uint16_t v) noexcept
    {
        const vec_uchar16 vb = reinterpret_cast<vec_uchar16>(spu_promote(static_cast<uint32_t>(v), 0));
        const vec_uchar16 sw = spu_shuffle(vb, vb, kSwap16Low);
        return static_cast<uint16_t>(spu_extract(reinterpret_cast<vec_uint4>(sw), 0));
    }

    static inline __attribute__((always_inline)) uint32_t loadLe32(const uint8_t *p) noexcept
    {
        uint32_t raw;
        std::memcpy(&raw, p, 4u);
        return spuSwap32(raw);
    }

    static inline __attribute__((always_inline)) void storeLe32(uint8_t *p, uint32_t v) noexcept
    {
        const uint32_t raw = spuSwap32(v);
        std::memcpy(p, &raw, 4u);
    }

    static inline __attribute__((always_inline)) uint16_t loadLe16(const uint8_t *p) noexcept
    {
        uint16_t raw;
        std::memcpy(&raw, p, 2u);
        return spuSwap16(raw);
    }

    static inline __attribute__((always_inline)) void storeLe16(uint8_t *p, uint16_t v) noexcept
    {
        const uint16_t raw = spuSwap16(v);
        std::memcpy(p, &raw, 2u);
    }

    // =========================================================================
    // MFC Helpers
    // =========================================================================
    static inline __attribute__((always_inline)) void dmaWaitTag(uint32_t tag) noexcept
    {
        mfc_write_tag_mask(1u << tag);
        mfc_read_tag_status_all();
    }

    static inline __attribute__((always_inline)) uint32_t physAddr(uint32_t addr) noexcept
    {
        return addr & 0x1FFFFFFFu;
    }

    // =========================================================================
    // Local Store State & 64 KiB I-Cache + 64 KiB Write-Back D-Cache
    // =========================================================================
    constexpr uint32_t kCacheSets    = 128u;
    constexpr uint32_t kCacheSetMask = kCacheSets - 1u;
    constexpr uint32_t kCacheWays    = 4u;
    constexpr uint32_t kTagValidBit  = 0x80000000u;

    // 64 KiB 4-way Read-Only I-Cache (pre-swapped host BE uint32_t instruction words).
    alignas(128) uint32_t  g_icData[kCacheSets][kCacheWays][32];
    alignas(128) vec_uint4 g_icTags[kCacheSets];
    alignas(16)  uint8_t   g_icRr[kCacheSets];

    // 64 KiB 4-way Write-Back D-Cache (raw LE bytes matching XDR m_ram).
    alignas(128) uint8_t   g_dcData[kCacheSets][kCacheWays][128];
    alignas(128) vec_uint4 g_dcTags[kCacheSets];
    alignas(16)  uint8_t   g_dcDirty[kCacheSets];
    alignas(16)  uint8_t   g_dcRr[kCacheSets];
    alignas(128) uint8_t   g_dcEvictLine[128];
    uint32_t               g_dcEvictLineAddr = 0xFFFFFFFFu;
    uint32_t               g_dcAnyDirty      = 0u;

    // Control / Scratchpad / Fast Imports / SPU2 MMIO Write Buffer in LS.
    alignas(128) SpuIopInitConfig     g_lsInit;
    alignas(128) SpuIopRequest        g_lsReq;
    alignas(128) SpuIopReply          g_lsReply;
    alignas(128) SpuIopFastImportSlot g_fastImports[kIopSpuFastImportCap];
    alignas(128) uint8_t              g_scratch[kIopSpuScratchSize];
    alignas(128) SpuIopMmioWrite      g_mmioBuf[kIopSpuMmioBufCap];

    uint64_t g_ctrlEa        = 0ull;
    uint64_t g_ramEa         = 0ull;
    uint8_t  g_spup          = kIopSpuEventPort;
    uint32_t g_lastIcEpoch   = 0xFFFFFFFFu;
    uint32_t g_lastDcEpoch   = 0xFFFFFFFFu;
    uint32_t g_mmioCount     = 0u;
    uint32_t g_scratchDirty  = 0u;

    // Track dirty set indices in a 128-bit bitmask (4 x uint32_t) so dcFlush() skips clean sets
    // in O(dirty_sets) via __builtin_ctz instead of scanning all 128 sets linearly!
    alignas(16) uint32_t g_dcDirtySetBits[4] = {0u, 0u, 0u, 0u};

    static inline __attribute__((always_inline)) void dcMarkDirty(uint32_t setIdx, uint32_t way) noexcept
    {
        g_dcDirty[setIdx] |= static_cast<uint8_t>(1u << way);
        g_dcDirtySetBits[setIdx >> 5u] |= (1u << (setIdx & 31u));
        g_dcAnyDirty = 1u;
    }

    // =========================================================================
    // 64 KiB 4-Way Write-Back D-Cache Operations
    // =========================================================================
    static void dcInvalidateOnly() noexcept
    {
        if (g_dcEvictLineAddr != 0xFFFFFFFFu)
        {
            dmaWaitTag(kTagDcEvict);
            g_dcEvictLineAddr = 0xFFFFFFFFu;
        }
        const vec_uint4 zero = spu_splats(0u);
        for (uint32_t s = 0u; s < kCacheSets; ++s)
        {
            g_dcTags[s]  = zero;
            g_dcDirty[s] = 0u;
            g_dcRr[s]    = 0u;
        }
        g_dcDirtySetBits[0] = 0u;
        g_dcDirtySetBits[1] = 0u;
        g_dcDirtySetBits[2] = 0u;
        g_dcDirtySetBits[3] = 0u;
        g_dcAnyDirty = 0u;
    }

    static void dcFlush(bool invalidate) noexcept
    {
        if (g_dcEvictLineAddr != 0xFFFFFFFFu)
        {
            dmaWaitTag(kTagDcEvict);
            g_dcEvictLineAddr = 0xFFFFFFFFu;
        }
        if (g_dcAnyDirty != 0u)
        {
            uint32_t inFlight = 0u;
            for (uint32_t wIdx = 0u; wIdx < 4u; ++wIdx)
            {
                uint32_t bits = g_dcDirtySetBits[wIdx];
                if (bits == 0u)
                    continue;
                g_dcDirtySetBits[wIdx] = 0u;
                const uint32_t baseSet = wIdx << 5u;
                while (bits != 0u)
                {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctz(bits));
                    bits &= bits - 1u;
                    const uint32_t s = baseSet + b;
                    uint8_t dirty = g_dcDirty[s];
                    g_dcDirty[s] = 0u;
                    const vec_uint4 tags = g_dcTags[s];
                    while (dirty != 0u)
                    {
                        const uint32_t w = static_cast<uint32_t>(__builtin_ctz(dirty));
                        dirty &= static_cast<uint8_t>(dirty - 1u);
                        const uint32_t tag = spu_extract(tags, static_cast<int>(w)) & 0x7FFFFFFFu;
                        const uint32_t lineAddr = (tag << 7u) | s;
                        mfc_put(g_dcData[s][w],
                                g_ramEa + static_cast<uint64_t>(lineAddr) * 128ull,
                                128u, kTagDcPut, 0, 0);
                        if (++inFlight == 12u)
                        {
                            dmaWaitTag(kTagDcPut);
                            inFlight = 0u;
                        }
                    }
                }
            }
            if (inFlight != 0u)
                dmaWaitTag(kTagDcPut);
            g_dcAnyDirty = 0u;
        }
        if (invalidate)
        {
            const vec_uint4 zero = spu_splats(0u);
            for (uint32_t s = 0u; s < kCacheSets; ++s)
            {
                g_dcTags[s] = zero;
                g_dcRr[s]   = 0u;
            }
        }
    }

    [[gnu::noinline]]
    static uint8_t *dcMissSlow(uint32_t lineAddr, uint32_t setIdx, uint32_t tag, bool markDirty) noexcept
    {
        const uint32_t way = g_dcRr[setIdx] & 3u;
        g_dcRr[setIdx] = static_cast<uint8_t>((way + 1u) & 3u);

        uint8_t *const linePtr = g_dcData[setIdx][way];

        if ((g_dcDirty[setIdx] & (1u << way)) != 0u)
        {
            if (g_dcEvictLineAddr != 0xFFFFFFFFu)
                dmaWaitTag(kTagDcEvict);

            const vec_uchar16 *src = reinterpret_cast<const vec_uchar16 *>(linePtr);
            vec_uchar16 *dst = reinterpret_cast<vec_uchar16 *>(g_dcEvictLine);
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
            dst[4] = src[4]; dst[5] = src[5]; dst[6] = src[6]; dst[7] = src[7];

            const uint32_t oldTag = spu_extract(g_dcTags[setIdx], static_cast<int>(way)) & 0x7FFFFFFFu;
            const uint32_t oldLineAddr = (oldTag << 7u) | setIdx;
            g_dcEvictLineAddr = oldLineAddr;
            g_dcDirty[setIdx] &= static_cast<uint8_t>(~(1u << way));
            if (g_dcDirty[setIdx] == 0u)
                g_dcDirtySetBits[setIdx >> 5u] &= ~(1u << (setIdx & 31u));

            mfc_put(g_dcEvictLine,
                    g_ramEa + static_cast<uint64_t>(oldLineAddr) * 128ull,
                    128u, kTagDcEvict, 0, 0);
        }

        if (__builtin_expect(lineAddr == g_dcEvictLineAddr, 0))
        {
            dmaWaitTag(kTagDcEvict);
            g_dcEvictLineAddr = 0xFFFFFFFFu;
        }

        mfc_get(linePtr,
                g_ramEa + static_cast<uint64_t>(lineAddr) * 128ull,
                128u, kTagDcGet, 0, 0);
        dmaWaitTag(kTagDcGet);

        g_dcTags[setIdx] = spu_insert(tag | kTagValidBit, g_dcTags[setIdx], static_cast<int>(way));
        if (markDirty)
            dcMarkDirty(setIdx, way);
        return linePtr;
    }

    static inline __attribute__((always_inline)) uint8_t *dcLookupLine(uint32_t lineAddr, bool markDirty) noexcept
    {
        const uint32_t setIdx = lineAddr & kCacheSetMask;
        const uint32_t tag    = lineAddr >> 7u;
        const vec_uint4 vMatch = spu_cmpeq(g_dcTags[setIdx], spu_splats(tag | kTagValidBit));
        const uint32_t gMask   = spu_extract(spu_gather(vMatch), 0);
        if (__builtin_expect(gMask != 0u, 1))
        {
            const uint32_t way = spu_extract(spu_cntlz(spu_splats(gMask)), 0) - 28u;
            if (markDirty)
                dcMarkDirty(setIdx, way);
            return g_dcData[setIdx][way];
        }
        return dcMissSlow(lineAddr, setIdx, tag, markDirty);
    }

    static inline __attribute__((always_inline)) uint8_t dcRead8(uint32_t phys) noexcept
    {
        return dcLookupLine(phys >> 7u, false)[phys & 127u];
    }

    static inline __attribute__((always_inline)) uint16_t dcRead16(uint32_t phys) noexcept
    {
        return loadLe16(dcLookupLine(phys >> 7u, false) + (phys & 127u));
    }

    static inline __attribute__((always_inline)) uint32_t dcRead32(uint32_t phys) noexcept
    {
        return loadLe32(dcLookupLine(phys >> 7u, false) + (phys & 127u));
    }

    static inline __attribute__((always_inline)) void dcWrite8(uint32_t phys, uint8_t val) noexcept
    {
        dcLookupLine(phys >> 7u, true)[phys & 127u] = val;
    }

    static inline __attribute__((always_inline)) void dcWrite16(uint32_t phys, uint16_t val) noexcept
    {
        storeLe16(dcLookupLine(phys >> 7u, true) + (phys & 127u), val);
    }

    static inline __attribute__((always_inline)) void dcWrite32(uint32_t phys, uint32_t val) noexcept
    {
        storeLe32(dcLookupLine(phys >> 7u, true) + (phys & 127u), val);
    }

    static void dcReadBytes(uint32_t phys, uint8_t *dst, uint32_t count) noexcept
    {
        while (count != 0u)
        {
            const uint32_t off   = phys & 127u;
            const uint32_t avail = 128u - off;
            const uint32_t take  = (count < avail) ? count : avail;
            const uint8_t *line  = dcLookupLine(phys >> 7u, false);
            std::memcpy(dst, line + off, take);
            phys  += take;
            dst   += take;
            count -= take;
        }
    }

    static void dcWriteBytes(uint32_t phys, const uint8_t *src, uint32_t count) noexcept
    {
        while (count != 0u)
        {
            const uint32_t off   = phys & 127u;
            const uint32_t avail = 128u - off;
            const uint32_t take  = (count < avail) ? count : avail;
            uint8_t *line        = dcLookupLine(phys >> 7u, true);
            std::memcpy(line + off, src, take);
            phys  += take;
            src   += take;
            count -= take;
        }
    }

    static void dcFillBytes(uint32_t phys, uint8_t fillVal, uint32_t count) noexcept
    {
        while (count != 0u)
        {
            const uint32_t off   = phys & 127u;
            const uint32_t avail = 128u - off;
            const uint32_t take  = (count < avail) ? count : avail;
            uint8_t *line        = dcLookupLine(phys >> 7u, true);
            std::memset(line + off, fillVal, take);
            phys  += take;
            count -= take;
        }
    }

    // Eviction-safe & overlap-safe D-cache block copy/move using a 128-byte stack bounce buffer.
    static void dcMoveBytes(uint32_t dstPhys, uint32_t srcPhys, uint32_t count) noexcept
    {
        if (count == 0u || dstPhys == srcPhys)
            return;
        alignas(16) uint8_t tmp[128];
        if (dstPhys > srcPhys && dstPhys < srcPhys + count)
        {
            // Overlapping backward copy.
            uint32_t sEnd = srcPhys + count;
            uint32_t dEnd = dstPhys + count;
            uint32_t rem  = count;
            while (rem != 0u)
            {
                const uint32_t sTake = ((sEnd - 1u) & 127u) + 1u;
                const uint32_t dTake = ((dEnd - 1u) & 127u) + 1u;
                uint32_t take = (sTake < dTake) ? sTake : dTake;
                if (rem < take)
                    take = rem;
                sEnd -= take;
                dEnd -= take;
                const uint8_t *sLine = dcLookupLine(sEnd >> 7u, false);
                std::memcpy(tmp, sLine + (sEnd & 127u), take);
                uint8_t *dLine = dcLookupLine(dEnd >> 7u, true);
                std::memcpy(dLine + (dEnd & 127u), tmp, take);
                rem -= take;
            }
        }
        else
        {
            // Forward copy.
            uint32_t s = srcPhys;
            uint32_t d = dstPhys;
            uint32_t rem = count;
            while (rem != 0u)
            {
                const uint32_t sTake = 128u - (s & 127u);
                const uint32_t dTake = 128u - (d & 127u);
                uint32_t take = (sTake < dTake) ? sTake : dTake;
                if (rem < take)
                    take = rem;
                const uint8_t *sLine = dcLookupLine(s >> 7u, false);
                std::memcpy(tmp, sLine + (s & 127u), take);
                uint8_t *dLine = dcLookupLine(d >> 7u, true);
                std::memcpy(dLine + (d & 127u), tmp, take);
                s   += take;
                d   += take;
                rem -= take;
            }
        }
    }

    // =========================================================================
    // 64 KiB 4-Way Read-Only Pre-Swapped I-Cache Operations
    // =========================================================================
    static void icInvalidateAll() noexcept
    {
        const vec_uint4 zero = spu_splats(0u);
        for (uint32_t s = 0u; s < kCacheSets; ++s)
        {
            g_icTags[s] = zero;
            g_icRr[s]   = 0u;
        }
    }

    [[gnu::noinline]]
    static const uint32_t *icMissSlow(uint32_t lineAddr, uint32_t setIdx, uint32_t tag) noexcept
    {
        const uint32_t way = g_icRr[setIdx] & 3u;
        g_icRr[setIdx] = static_cast<uint8_t>((way + 1u) & 3u);

        uint32_t *const linePtr = g_icData[setIdx][way];

        // Coherency safety: if this code line is currently dirty in SPE 2's D-cache,
        // copy from D-cache instead of XDR; otherwise guard against in-flight eviction.
        const vec_uint4 dcMatch = spu_cmpeq(g_dcTags[setIdx], spu_splats(tag | kTagValidBit));
        const uint32_t  dcMask  = spu_extract(spu_gather(dcMatch), 0);
        if (__builtin_expect(dcMask != 0u, 0))
        {
            const uint32_t dWay = spu_extract(spu_cntlz(spu_splats(dcMask)), 0) - 28u;
            if ((g_dcDirty[setIdx] & (1u << dWay)) != 0u)
            {
                const vec_uchar16 *src = reinterpret_cast<const vec_uchar16 *>(g_dcData[setIdx][dWay]);
                vec_uchar16 *dst = reinterpret_cast<vec_uchar16 *>(linePtr);
                dst[0] = spu_shuffle(src[0], src[0], kSwap32);
                dst[1] = spu_shuffle(src[1], src[1], kSwap32);
                dst[2] = spu_shuffle(src[2], src[2], kSwap32);
                dst[3] = spu_shuffle(src[3], src[3], kSwap32);
                dst[4] = spu_shuffle(src[4], src[4], kSwap32);
                dst[5] = spu_shuffle(src[5], src[5], kSwap32);
                dst[6] = spu_shuffle(src[6], src[6], kSwap32);
                dst[7] = spu_shuffle(src[7], src[7], kSwap32);
                g_icTags[setIdx] = spu_insert(tag | kTagValidBit, g_icTags[setIdx], static_cast<int>(way));
                return linePtr;
            }
        }

        if (__builtin_expect(lineAddr == g_dcEvictLineAddr, 0))
        {
            dmaWaitTag(kTagDcEvict);
            g_dcEvictLineAddr = 0xFFFFFFFFu;
        }

        mfc_get(linePtr,
                g_ramEa + static_cast<uint64_t>(lineAddr) * 128ull,
                128u, kTagIcGet, 0, 0);
        dmaWaitTag(kTagIcGet);

        // Pre-byte-swap 32 LE instruction words -> host BE via 8x spu_shuffle (0 per-insn byte-swap).
        vec_uchar16 *const q = reinterpret_cast<vec_uchar16 *>(linePtr);
        q[0] = spu_shuffle(q[0], q[0], kSwap32);
        q[1] = spu_shuffle(q[1], q[1], kSwap32);
        q[2] = spu_shuffle(q[2], q[2], kSwap32);
        q[3] = spu_shuffle(q[3], q[3], kSwap32);
        q[4] = spu_shuffle(q[4], q[4], kSwap32);
        q[5] = spu_shuffle(q[5], q[5], kSwap32);
        q[6] = spu_shuffle(q[6], q[6], kSwap32);
        q[7] = spu_shuffle(q[7], q[7], kSwap32);

        g_icTags[setIdx] = spu_insert(tag | kTagValidBit, g_icTags[setIdx], static_cast<int>(way));
        return linePtr;
    }

    static inline __attribute__((always_inline)) const uint32_t *icLookupLine(uint32_t lineAddr) noexcept
    {
        const uint32_t setIdx  = lineAddr & kCacheSetMask;
        const uint32_t tag     = lineAddr >> 7u;
        const vec_uint4 vMatch = spu_cmpeq(g_icTags[setIdx], spu_splats(tag | kTagValidBit));
        const uint32_t gMask   = spu_extract(spu_gather(vMatch), 0);
        if (__builtin_expect(gMask != 0u, 1))
        {
            const uint32_t way = spu_extract(spu_cntlz(spu_splats(gMask)), 0) - 28u;
            return g_icData[setIdx][way];
        }
        return icMissSlow(lineAddr, setIdx, tag);
    }

    static inline __attribute__((always_inline)) uint32_t icRead32(uint32_t phys) noexcept
    {
        return icLookupLine(phys >> 7u)[(phys >> 2u) & 31u];
    }

    // =========================================================================
    // CRI_ADXI.IRX 17 Inline HLE Loops (Bit-Exact, Through SPE 2 D-Cache)
    // =========================================================================
    constexpr uint32_t kCriOffVoiceScan   = 0x33F8u; // 32-voice pointer scan (9 insns/null slot)
    constexpr uint32_t kCriOffLoop0       = 0x36A0u;
    constexpr uint32_t kCriOffLoopA       = 0x37D4u;
    constexpr uint32_t kCriOffLoopB       = 0x3888u;
    constexpr uint32_t kCriOffLoopC       = 0x3AC4u;
    constexpr uint32_t kCriOffLoopD       = 0x3CF0u;
    constexpr uint32_t kCriOffLoopE       = 0x4058u;
    constexpr uint32_t kCriOffLoopF       = 0x429Cu;
    constexpr uint32_t kCriOffLoopG       = 0x45D8u;
    constexpr uint32_t kCriOffLoopH       = 0x4908u;
    constexpr uint32_t kCriOffLoopI       = 0x4D6Cu;
    constexpr uint32_t kCriOff64SlotPoll  = 0x63C4u; // 64-slot poll (11 insns/idle slot)
    constexpr uint32_t kCriOffNestedEnter = 0x6930u; // nested lock enter (13/15 insns)
    constexpr uint32_t kCriOffNestedExit  = 0x696Cu; // nested lock exit  (12/14 insns)
    constexpr uint32_t kCriOffLock        = 0x69A8u; // CRI_Lock          (13/18 insns, ~30% IOP)
    constexpr uint32_t kCriOffUnlock      = 0x69F4u; // CRI_Unlock        (15/19/26 insns, ~25% IOP)
    constexpr uint32_t kCriOffLoopCopy64  = 0xA710u;
    constexpr uint32_t kCriRangeBaseOff   = kCriOffVoiceScan;
    constexpr uint32_t kCriMaxRel         = kCriOffLoopCopy64 - kCriRangeBaseOff; // 0x7318
    constexpr uint32_t kCriIntrEnabledBit = 0x80000000u;

    constexpr uint32_t criExactSlot(uint32_t rel) noexcept
    {
        return ((rel >> 2u) + (rel >> 12u)) & 63u;
    }

    struct alignas(16) CriExactTable
    {
        uint16_t rel[64];
    };

    constexpr CriExactTable buildCriExactTable() noexcept
    {
        CriExactTable t{};
        for (uint32_t i = 0u; i < 64u; ++i)
            t.rel[i] = 0xFFFFu;
        constexpr uint32_t kEntries[17] = {
            kCriOffVoiceScan   - kCriRangeBaseOff,
            kCriOffLoop0       - kCriRangeBaseOff,
            kCriOffLoopA       - kCriRangeBaseOff,
            kCriOffLoopB       - kCriRangeBaseOff,
            kCriOffLoopC       - kCriRangeBaseOff,
            kCriOffLoopD       - kCriRangeBaseOff,
            kCriOffLoopE       - kCriRangeBaseOff,
            kCriOffLoopF       - kCriRangeBaseOff,
            kCriOffLoopG       - kCriRangeBaseOff,
            kCriOffLoopH       - kCriRangeBaseOff,
            kCriOffLoopI       - kCriRangeBaseOff,
            kCriOff64SlotPoll  - kCriRangeBaseOff,
            kCriOffNestedEnter - kCriRangeBaseOff,
            kCriOffNestedExit  - kCriRangeBaseOff,
            kCriOffLock        - kCriRangeBaseOff,
            kCriOffUnlock      - kCriRangeBaseOff,
            kCriOffLoopCopy64  - kCriRangeBaseOff,
        };
        for (uint32_t i = 0u; i < 17u; ++i)
            t.rel[criExactSlot(kEntries[i])] = static_cast<uint16_t>(kEntries[i]);
        return t;
    }

    static constexpr CriExactTable kCriExactTable = buildCriExactTable();
    static_assert(kCriExactTable.rel[criExactSlot(kCriOffVoiceScan   - kCriRangeBaseOff)] == (kCriOffVoiceScan   - kCriRangeBaseOff));
    static_assert(kCriExactTable.rel[criExactSlot(kCriOffLoop0       - kCriRangeBaseOff)] == (kCriOffLoop0       - kCriRangeBaseOff));
    static_assert(kCriExactTable.rel[criExactSlot(kCriOffLoopA       - kCriRangeBaseOff)] == (kCriOffLoopA       - kCriRangeBaseOff));
    static_assert(kCriExactTable.rel[criExactSlot(kCriOffLoopB       - kCriRangeBaseOff)] == (kCriOffLoopB       - kCriRangeBaseOff));
    static_assert(kCriExactTable.rel[criExactSlot(kCriOffLoopC       - kCriRangeBaseOff)] == (kCriOffLoopC       - kCriRangeBaseOff));
    static_assert(kCriExactTable.rel[criExactSlot(kCriOffLoopD       - kCriRangeBaseOff)] == (kCriOffLoopD       - kCriRangeBaseOff));
    static_assert(kCriExactTable.rel[criExactSlot(kCriOffLoopE       - kCriRangeBaseOff)] == (kCriOffLoopE       - kCriRangeBaseOff));
    static_assert(kCriExactTable.rel[criExactSlot(kCriOffLoopF       - kCriRangeBaseOff)] == (kCriOffLoopF       - kCriRangeBaseOff));
    static_assert(kCriExactTable.rel[criExactSlot(kCriOffLoopG       - kCriRangeBaseOff)] == (kCriOffLoopG       - kCriRangeBaseOff));
    static_assert(kCriExactTable.rel[criExactSlot(kCriOffLoopH       - kCriRangeBaseOff)] == (kCriOffLoopH       - kCriRangeBaseOff));
    static_assert(kCriExactTable.rel[criExactSlot(kCriOffLoopI       - kCriRangeBaseOff)] == (kCriOffLoopI       - kCriRangeBaseOff));
    static_assert(kCriExactTable.rel[criExactSlot(kCriOff64SlotPoll  - kCriRangeBaseOff)] == (kCriOff64SlotPoll  - kCriRangeBaseOff));
    static_assert(kCriExactTable.rel[criExactSlot(kCriOffNestedEnter - kCriRangeBaseOff)] == (kCriOffNestedEnter - kCriRangeBaseOff));
    static_assert(kCriExactTable.rel[criExactSlot(kCriOffNestedExit  - kCriRangeBaseOff)] == (kCriOffNestedExit  - kCriRangeBaseOff));
    static_assert(kCriExactTable.rel[criExactSlot(kCriOffLock        - kCriRangeBaseOff)] == (kCriOffLock        - kCriRangeBaseOff));
    static_assert(kCriExactTable.rel[criExactSlot(kCriOffUnlock      - kCriRangeBaseOff)] == (kCriOffUnlock      - kCriRangeBaseOff));
    static_assert(kCriExactTable.rel[criExactSlot(kCriOffLoopCopy64  - kCriRangeBaseOff)] == (kCriOffLoopCopy64  - kCriRangeBaseOff));

    static inline __attribute__((always_inline)) uint32_t decodeMipsHiLoAddr(uint32_t luiInsn, uint32_t loInsn) noexcept
    {
        const uint32_t hi = (luiInsn & 0xFFFFu) << 16u;
        const int32_t  lo = static_cast<int32_t>(static_cast<int16_t>(loInsn & 0xFFFFu));
        return hi + static_cast<uint32_t>(lo);
    }

    static inline bool criCheckRamRanges(uint32_t srcPhys, uint32_t srcBytes,
                                         uint32_t dstPhys, uint32_t dstBytes) noexcept
    {
        if (srcPhys + srcBytes > kIopSpuRamSize || dstPhys + dstBytes > kIopSpuRamSize)
            return false;
        if (srcPhys < dstPhys + dstBytes && dstPhys < srcPhys + srcBytes)
            return false;
        return true;
    }

    [[gnu::noinline]]
    static uint64_t tryExecCriAdxiMixLoopSpu(uint32_t *gpr,
                                             uint32_t &cpuHi,
                                             uint32_t &cpuLo,
                                             uint32_t &iCtrl,
                                             uint32_t criBase,
                                             uint32_t phys,
                                             uint32_t pc,
                                             uint32_t stepsLeft) noexcept
    {
        const uint32_t rel = phys - criBase;
        alignas(16) uint8_t sRaw[64];
        alignas(16) uint8_t dRaw[128];

        switch (rel)
        {
        case kCriOffLock: // CRI_Lock (+0x69A8, ~30% of real-PS3 IOP samples)
        {
            if (phys + 0x4Cu > kIopSpuRamSize ||
                icRead32(phys + 0x08u) != 0x27BDFFE8u ||
                icRead32(phys + 0x0Cu) != 0x14400007u ||
                icRead32(phys + 0x10u) != 0xAFBF0010u ||
                icRead32(phys + 0x44u) != 0x03E00008u ||
                icRead32(phys + 0x48u) != 0x27BD0018u)
                return 0ull;
            const uint32_t jalInsn = icRead32(phys + 0x1Cu);
            if ((jalInsn >> 26u) != 3u)
                return 0ull;
            const uint32_t importPhys = physAddr((pc & 0xF0000000u) | ((jalInsn & 0x03FFFFFFu) << 2u));
            if ((importPhys & 3u) != 0u || importPhys + 8u > kIopSpuRamSize ||
                icRead32(importPhys) != 0x03E00008u ||
                icRead32(importPhys + 4u) != 0x24000011u)
                return 0ull;

            const uint32_t lockCntAddr    = decodeMipsHiLoAddr(icRead32(phys + 0x00u), icRead32(phys + 0x04u));
            const uint32_t savedIntrAddr  = decodeMipsHiLoAddr(icRead32(phys + 0x14u), icRead32(phys + 0x18u));
            const uint32_t suspendRetAddr = decodeMipsHiLoAddr(icRead32(phys + 0x24u), icRead32(phys + 0x28u));
            const uint32_t lockCntPhys    = physAddr(lockCntAddr);
            const uint32_t savedIntrPhys  = physAddr(savedIntrAddr);
            const uint32_t suspendRetPhys = physAddr(suspendRetAddr);
            if (((lockCntPhys | savedIntrPhys | suspendRetPhys) & 3u) != 0u ||
                lockCntPhys + 4u > kIopSpuRamSize ||
                savedIntrPhys + 4u > kIopSpuRamSize ||
                suspendRetPhys + 4u > kIopSpuRamSize)
                return 0ull;

            const uint32_t lockCnt = dcRead32(lockCntPhys);
            uint32_t cycles = 13u;
            if (lockCnt == 0u)
            {
                dcWrite32(savedIntrPhys, iCtrl);
                iCtrl = 0u;
                dcWrite32(suspendRetPhys, 0u);
                gpr[4] = savedIntrAddr;
                cycles = 18u;
            }
            const uint32_t nextCnt = lockCnt + 1u;
            dcWrite32(lockCntPhys, nextCnt);
            gpr[2] = nextCnt;
            gpr[1] = icRead32(phys + 0x3Cu) << 16u;
            return (static_cast<uint64_t>(gpr[31]) << 32u) | cycles;
        }

        case kCriOffUnlock: // CRI_Unlock (+0x69F4, ~25% of real-PS3 IOP samples)
        {
            if (phys + 0x68u > kIopSpuRamSize ||
                icRead32(phys + 0x0Cu) != 0x2442FFFFu ||
                icRead32(phys + 0x20u) != 0x27BDFFE8u ||
                icRead32(phys + 0x24u) != 0x1440000Cu ||
                icRead32(phys + 0x60u) != 0x03E00008u ||
                icRead32(phys + 0x64u) != 0x27BD0018u)
                return 0ull;
            const uint32_t jalInsn = icRead32(phys + 0x48u);
            if ((jalInsn >> 26u) != 3u)
                return 0ull;
            const uint32_t importPhys = physAddr((pc & 0xF0000000u) | ((jalInsn & 0x03FFFFFFu) << 2u));
            if ((importPhys & 3u) != 0u || importPhys + 8u > kIopSpuRamSize ||
                icRead32(importPhys) != 0x03E00008u ||
                icRead32(importPhys + 4u) != 0x24000012u)
                return 0ull;

            const uint32_t lockCntAddr    = decodeMipsHiLoAddr(icRead32(phys + 0x00u), icRead32(phys + 0x04u));
            const uint32_t suspendRetAddr = decodeMipsHiLoAddr(icRead32(phys + 0x2Cu), icRead32(phys + 0x30u));
            const uint32_t savedIntrAddr  = decodeMipsHiLoAddr(icRead32(phys + 0x40u), icRead32(phys + 0x44u));
            const uint32_t lockCntPhys    = physAddr(lockCntAddr);
            const uint32_t suspendRetPhys = physAddr(suspendRetAddr);
            const uint32_t savedIntrPhys  = physAddr(savedIntrAddr);
            if (((lockCntPhys | suspendRetPhys | savedIntrPhys) & 3u) != 0u ||
                lockCntPhys + 4u > kIopSpuRamSize ||
                suspendRetPhys + 4u > kIopSpuRamSize ||
                savedIntrPhys + 4u > kIopSpuRamSize)
                return 0ull;

            const uint32_t newCnt = dcRead32(lockCntPhys) - 1u;
            dcWrite32(lockCntPhys, newCnt);
            gpr[1] = icRead32(phys + 0x10u) << 16u;
            gpr[2] = newCnt;
            uint32_t cycles = 15u;
            uint32_t flags = 0u;
            if (newCnt == 0u)
            {
                const uint32_t suspRet = dcRead32(suspendRetPhys);
                gpr[2] = suspRet;
                if (suspRet == 0u)
                {
                    const uint32_t savedIntr = dcRead32(savedIntrPhys);
                    gpr[4] = savedIntr;
                    const uint32_t en = (savedIntr != 0u) ? 1u : 0u;
                    iCtrl = en;
                    dcWrite32(suspendRetPhys, 0u);
                    gpr[1] = icRead32(phys + 0x50u) << 16u;
                    gpr[2] = 0u;
                    cycles = 26u;
                    if (en != 0u)
                        flags = kCriIntrEnabledBit;
                }
                else
                {
                    cycles = 19u;
                }
            }
            return (static_cast<uint64_t>(gpr[31]) << 32u) | (cycles | flags);
        }

        case kCriOffNestedEnter: // +0x6930
        {
            if (phys + 0x3Cu > kIopSpuRamSize ||
                icRead32(phys + 0x0Cu) != 0x24420001u ||
                icRead32(phys + 0x24u) != 0x14620003u ||
                icRead32(phys + 0x34u) != 0x03E00008u)
                return 0ull;
            const uint32_t nestedPhys  = physAddr(decodeMipsHiLoAddr(icRead32(phys + 0x00u), icRead32(phys + 0x04u)));
            const uint32_t lockCntPhys = physAddr(decodeMipsHiLoAddr(icRead32(phys + 0x2Cu), icRead32(phys + 0x30u)));
            if (((nestedPhys | lockCntPhys) & 3u) != 0u ||
                nestedPhys + 4u > kIopSpuRamSize || lockCntPhys + 4u > kIopSpuRamSize)
                return 0ull;
            const uint32_t next = dcRead32(nestedPhys) + 1u;
            dcWrite32(nestedPhys, next);
            gpr[2] = 1u;
            gpr[3] = next;
            if (next == 1u)
            {
                dcWrite32(lockCntPhys, 0u);
                gpr[1] = icRead32(phys + 0x2Cu) << 16u;
                return (static_cast<uint64_t>(gpr[31]) << 32u) | 15u;
            }
            gpr[1] = icRead32(phys + 0x10u) << 16u;
            return (static_cast<uint64_t>(gpr[31]) << 32u) | 13u;
        }

        case kCriOffNestedExit: // +0x696C
        {
            if (phys + 0x3Cu > kIopSpuRamSize ||
                icRead32(phys + 0x0Cu) != 0x2442FFFFu ||
                icRead32(phys + 0x24u) != 0x14400003u ||
                icRead32(phys + 0x34u) != 0x03E00008u)
                return 0ull;
            const uint32_t nestedPhys  = physAddr(decodeMipsHiLoAddr(icRead32(phys + 0x00u), icRead32(phys + 0x04u)));
            const uint32_t lockCntPhys = physAddr(decodeMipsHiLoAddr(icRead32(phys + 0x2Cu), icRead32(phys + 0x30u)));
            if (((nestedPhys | lockCntPhys) & 3u) != 0u ||
                nestedPhys + 4u > kIopSpuRamSize || lockCntPhys + 4u > kIopSpuRamSize)
                return 0ull;
            const uint32_t next = dcRead32(nestedPhys) - 1u;
            dcWrite32(nestedPhys, next);
            gpr[2] = next;
            if (next == 0u)
            {
                dcWrite32(lockCntPhys, 0u);
                gpr[1] = icRead32(phys + 0x2Cu) << 16u;
                return (static_cast<uint64_t>(gpr[31]) << 32u) | 14u;
            }
            gpr[1] = icRead32(phys + 0x10u) << 16u;
            return (static_cast<uint64_t>(gpr[31]) << 32u) | 12u;
        }

        case kCriOff64SlotPoll: // 64-slot CRI poll (+0x63C4)
        {
            if (phys + 0x38u > kIopSpuRamSize ||
                icRead32(phys + 0x04u) != 0x00501021u ||
                icRead32(phys + 0x10u) != 0x14530003u ||
                icRead32(phys + 0x20u) != 0x26310024u ||
                icRead32(phys + 0x28u) != 0x2A420040u ||
                icRead32(phys + 0x2Cu) != 0x1440FFF4u)
                return 0ull;
            const int32_t s2 = static_cast<int32_t>(gpr[18]);
            if (s2 < 0 || s2 >= 64)
                return 0ull;
            const uint32_t rem = static_cast<uint32_t>(64 - s2);
            const uint32_t tableBase = decodeMipsHiLoAddr(icRead32(phys + 0x00u), icRead32(phys + 0x08u));
            const uint32_t firstPhys = physAddr(tableBase + gpr[16]);
            if (firstPhys + (rem - 1u) * 36u >= kIopSpuRamSize)
                return 0ull;

            constexpr uint32_t kInsnsPerIdle = 11u;
            const uint32_t maxSlots = (stepsLeft + kInsnsPerIdle - 1u) / kInsnsPerIdle;
            const uint32_t limit = (rem < maxSlots) ? rem : maxSlots;
            const int32_t s3 = static_cast<int32_t>(gpr[19]);
            for (uint32_t i = 0u; i < limit; ++i)
            {
                const int32_t st = static_cast<int32_t>(static_cast<int8_t>(dcRead8(firstPhys + i * 36u)));
                if (st == s3)
                {
                    gpr[16] += i * 36u;
                    gpr[17] += i * 36u;
                    gpr[18] += i;
                    gpr[2]   = static_cast<uint32_t>(st);
                    return (static_cast<uint64_t>(pc + 0x18u) << 32u) | (i * kInsnsPerIdle + 6u);
                }
            }
            gpr[16] += limit * 36u;
            gpr[17] += limit * 36u;
            gpr[18] += limit;
            gpr[2]   = (limit == rem) ? 0u : 1u;
            return (static_cast<uint64_t>((limit == rem) ? (pc + 0x34u) : pc) << 32u) | (limit * kInsnsPerIdle);
        }

        case kCriOffVoiceScan: // 32-voice pointer scan (+0x33F8)
        {
            if (phys + 0xE8u > kIopSpuRamSize ||
                icRead32(phys + 0x00u) != 0x8E240010u ||
                icRead32(phys + 0x08u) != 0x10800032u ||
                icRead32(phys + 0x0Cu) != 0x24060200u ||
                icRead32(phys + 0xD4u) != 0x26310004u ||
                icRead32(phys + 0xD8u) != 0x26520001u ||
                icRead32(phys + 0xDCu) != 0x2A420020u ||
                icRead32(phys + 0xE0u) != 0x1440FFC7u)
                return 0ull;
            const int32_t s2 = static_cast<int32_t>(gpr[18]);
            if (s2 < 0 || s2 >= 32)
                return 0ull;
            const uint32_t rem = static_cast<uint32_t>(32 - s2);
            const uint32_t firstPhys = physAddr(gpr[17] + 16u);
            if ((firstPhys & 3u) != 0u || firstPhys + rem * 4u > kIopSpuRamSize)
                return 0ull;

            constexpr uint32_t kInsnsPerNull = 9u;
            const uint32_t maxSlots = (stepsLeft + kInsnsPerNull - 1u) / kInsnsPerNull;
            const uint32_t limit = (rem < maxSlots) ? rem : maxSlots;
            for (uint32_t i = 0u; i < limit; ++i)
            {
                const uint32_t voice = dcRead32(firstPhys + i * 4u);
                if (voice != 0u)
                {
                    gpr[17] += i * 4u;
                    gpr[18] += i;
                    gpr[4]   = voice;
                    gpr[6]   = 512u;
                    if (i != 0u)
                        gpr[2] = 1u;
                    return (static_cast<uint64_t>(pc + 0x10u) << 32u) | (i * kInsnsPerNull + 4u);
                }
            }
            gpr[17] += limit * 4u;
            gpr[18] += limit;
            gpr[4]   = 0u;
            gpr[6]   = 512u;
            gpr[2]   = (limit == rem) ? 0u : 1u;
            return (static_cast<uint64_t>((limit == rem) ? (pc + 0xE8u) : pc) << 32u) | (limit * kInsnsPerNull);
        }
        case kCriOffLoopD: // dst32[i] = ((int32_t)src16[i] * vol) >> 8
        {
            if (icRead32(phys)          != 0x84C20000u ||
                icRead32(phys + 0x008u) != 0x00450018u ||
                icRead32(phys + 0x010u) != 0x000C1203u ||
                icRead32(phys + 0x310u) != 0x1500FF3Bu)
                return 0ull;
            const uint32_t remIters = gpr[8];
            if (remIters == 0u || remIters > 64u)
                return 0ull;
            const uint32_t srcAddr = gpr[6];
            const uint32_t dstAddr = gpr[7];
            if (gpr[4] != srcAddr + 62u || gpr[3] != dstAddr + 124u || (srcAddr & 1u) != 0u || (dstAddr & 3u) != 0u)
                return 0ull;
            constexpr uint32_t kInsnsPerIter = 198u;
            const uint32_t maxIters = (stepsLeft + kInsnsPerIter - 1u) / kInsnsPerIter;
            const uint32_t iters    = (remIters < maxIters) ? remIters : maxIters;
            uint32_t srcPhys = physAddr(srcAddr);
            uint32_t dstPhys = physAddr(dstAddr);
            if (!criCheckRamRanges(srcPhys, iters * 64u, dstPhys, iters * 128u))
                return 0ull;

            const int32_t vol = static_cast<int32_t>(gpr[5]);
            int64_t lastProd = 0;
            for (uint32_t it = 0u; it < iters; ++it)
            {
                dcReadBytes(srcPhys, sRaw, 64u);
                for (uint32_t i = 0u; i < 32u; ++i)
                {
                    const int32_t s = static_cast<int16_t>(loadLe16(sRaw + i * 2u));
                    lastProd = static_cast<int64_t>(s) * static_cast<int64_t>(vol);
                    const int32_t out = static_cast<int32_t>(static_cast<uint32_t>(lastProd)) >> 8;
                    storeLe32(dRaw + i * 4u, static_cast<uint32_t>(out));
                }
                dcWriteBytes(dstPhys, dRaw, 128u);
                srcPhys += 64u;
                dstPhys += 128u;
            }
            const uint32_t lo = static_cast<uint32_t>(lastProd);
            cpuLo   = lo;
            cpuHi   = static_cast<uint32_t>(static_cast<uint64_t>(lastProd) >> 32u);
            gpr[12] = lo;
            gpr[2]  = static_cast<uint32_t>(static_cast<int32_t>(lo) >> 8);
            gpr[6]  += iters * 64u;
            gpr[4]  += iters * 64u;
            gpr[7]  += iters * 128u;
            gpr[3]  += iters * 128u;
            gpr[8]  -= iters;
            if (iters == remIters)
                pc += 0x318u;
            return (static_cast<uint64_t>(pc) << 32u) | (iters * kInsnsPerIter);
        }

        case kCriOffLoopH: // dst32[i] += ((int32_t)src16[i] * vol) >> 8
        {
            if (icRead32(phys)          != 0x85020000u ||
                icRead32(phys + 0x008u) != 0x00450018u ||
                icRead32(phys + 0x014u) != 0x000C1203u ||
                icRead32(phys + 0x410u) != 0x1520FEFBu)
                return 0ull;
            const uint32_t remIters = gpr[9];
            if (remIters == 0u || remIters > 64u)
                return 0ull;
            const uint32_t srcAddr = gpr[8];
            const uint32_t dstAddr = gpr[7];
            if (gpr[6] != srcAddr + 62u || gpr[4] != dstAddr + 124u || (srcAddr & 1u) != 0u || (dstAddr & 3u) != 0u)
                return 0ull;
            constexpr uint32_t kInsnsPerIter = 262u;
            const uint32_t maxIters = (stepsLeft + kInsnsPerIter - 1u) / kInsnsPerIter;
            const uint32_t iters    = (remIters < maxIters) ? remIters : maxIters;
            uint32_t srcPhys = physAddr(srcAddr);
            uint32_t dstPhys = physAddr(dstAddr);
            if (!criCheckRamRanges(srcPhys, iters * 64u, dstPhys, iters * 128u))
                return 0ull;

            const int32_t vol = static_cast<int32_t>(gpr[5]);
            int64_t lastProd = 0;
            uint32_t lastDst = 0u;
            for (uint32_t it = 0u; it < iters; ++it)
            {
                dcReadBytes(srcPhys, sRaw, 64u);
                dcReadBytes(dstPhys, dRaw, 128u);
                for (uint32_t i = 0u; i < 32u; ++i)
                {
                    const int32_t s = static_cast<int16_t>(loadLe16(sRaw + i * 2u));
                    lastProd = static_cast<int64_t>(s) * static_cast<int64_t>(vol);
                    const uint32_t scaled = static_cast<uint32_t>(static_cast<int32_t>(static_cast<uint32_t>(lastProd)) >> 8);
                    lastDst = loadLe32(dRaw + i * 4u) + scaled;
                    storeLe32(dRaw + i * 4u, lastDst);
                }
                dcWriteBytes(dstPhys, dRaw, 128u);
                srcPhys += 64u;
                dstPhys += 128u;
            }
            const uint32_t lo = static_cast<uint32_t>(lastProd);
            cpuLo   = lo;
            cpuHi   = static_cast<uint32_t>(static_cast<uint64_t>(lastProd) >> 32u);
            gpr[12] = lo;
            gpr[2]  = static_cast<uint32_t>(static_cast<int32_t>(lo) >> 8);
            gpr[3]  = lastDst;
            gpr[8]  += iters * 64u;
            gpr[6]  += iters * 64u;
            gpr[7]  += iters * 128u;
            gpr[4]  += iters * 128u;
            gpr[9]  -= iters;
            if (iters == remIters)
                pc += 0x418u;
            return (static_cast<uint64_t>(pc) << 32u) | (iters * kInsnsPerIter);
        }

        case kCriOffLoopF: // dst32[i] += ((int32_t)src16[i]) >> 1
        case kCriOffLoopG: // dst32[i] += ((int32_t)src16[i]) >> 2
        {
            const bool isShift2 = (rel == kCriOffLoopG);
            const uint32_t expectSra = isShift2 ? 0x00032483u : 0x00032443u;
            if (icRead32(phys)          != 0x95430000u ||
                icRead32(phys + 0x01Cu) != expectSra   ||
                icRead32(phys + 0x310u) != 0x1560FF3Bu ||
                icRead32(phys + 0x314u) != 0x24A50080u)
                return 0ull;
            const uint32_t remIters = gpr[11];
            if (remIters == 0u || remIters > 64u)
                return 0ull;
            const uint32_t srcAddr = gpr[10];
            const uint32_t dstAddr = gpr[9];
            if (gpr[8] != srcAddr + 62u || gpr[5] != dstAddr + 124u || (srcAddr & 1u) != 0u || (dstAddr & 3u) != 0u)
                return 0ull;
            constexpr uint32_t kInsnsPerIter = 198u;
            const uint32_t maxIters = (stepsLeft + kInsnsPerIter - 1u) / kInsnsPerIter;
            const uint32_t iters    = (remIters < maxIters) ? remIters : maxIters;
            uint32_t srcPhys = physAddr(srcAddr);
            uint32_t dstPhys = physAddr(dstAddr);
            if (!criCheckRamRanges(srcPhys, iters * 64u, dstPhys, iters * 128u))
                return 0ull;

            const uint32_t sh = isShift2 ? 2u : 1u;
            uint32_t prevD0 = 0u, prevD1 = 0u, newD0 = 0u, newD1 = 0u;
            int32_t penShifted = 0;
            for (uint32_t it = 0u; it < iters; ++it)
            {
                dcReadBytes(srcPhys, sRaw, 64u);
                dcReadBytes(dstPhys, dRaw, 128u);
                for (uint32_t i = 0u; i < 32u; i += 2u)
                {
                    const int32_t s0 = static_cast<int32_t>(static_cast<int16_t>(loadLe16(sRaw + i * 2u))) >> sh;
                    const int32_t s1 = static_cast<int32_t>(static_cast<int16_t>(loadLe16(sRaw + (i + 1u) * 2u))) >> sh;
                    prevD0 = loadLe32(dRaw + i * 4u);
                    prevD1 = loadLe32(dRaw + (i + 1u) * 4u);
                    newD0  = prevD0 + static_cast<uint32_t>(s0);
                    newD1  = prevD1 + static_cast<uint32_t>(s1);
                    storeLe32(dRaw + i * 4u, newD0);
                    storeLe32(dRaw + (i + 1u) * 4u, newD1);
                    penShifted = s0;
                }
                dcWriteBytes(dstPhys, dRaw, 128u);
                srcPhys += 64u;
                dstPhys += 128u;
            }
            gpr[7]  = prevD0;
            gpr[6]  = prevD1;
            gpr[4]  = static_cast<uint32_t>(penShifted);
            gpr[3]  = newD0;
            gpr[2]  = newD1;
            gpr[10] += iters * 64u;
            gpr[8]  += iters * 64u;
            gpr[9]  += iters * 128u;
            gpr[5]  += iters * 128u;
            gpr[11] -= iters;
            if (iters == remIters)
                pc += 0x318u;
            return (static_cast<uint64_t>(pc) << 32u) | (iters * kInsnsPerIter);
        }

        case kCriOffLoopI: // dst16[i] = clamp(src32[i], -32767, +32767)
        {
            if (icRead32(phys)          != 0x8D030000u ||
                icRead32(phys + 0x004u) != 0x8CC5FFC8u ||
                icRead32(phys + 0x008u) != 0x0203102Au ||
                icRead32(phys + 0x010u) != 0x28628001u ||
                icRead32(phys + 0x2D0u) != 0x1520FF4Bu ||
                icRead32(phys + 0x2D4u) != 0x24E70020u)
                return 0ull;
            const uint32_t remIters = gpr[9];
            if (remIters == 0u || remIters > 64u)
                return 0ull;
            if (gpr[16] != 32767u || gpr[17] != static_cast<uint32_t>(-32767))
                return 0ull;
            const uint32_t srcAddr = gpr[8];
            const uint32_t dstAddr = gpr[7];
            if (gpr[6] != srcAddr + 60u || gpr[4] != dstAddr + 30u || (srcAddr & 3u) != 0u || (dstAddr & 1u) != 0u)
                return 0ull;
            constexpr uint32_t kAvgInsnsPerIter = 118u;
            const uint32_t maxIters = (stepsLeft + kAvgInsnsPerIter - 1u) / kAvgInsnsPerIter;
            const uint32_t iters    = (remIters < maxIters) ? remIters : maxIters;
            uint32_t srcPhys = physAddr(srcAddr);
            uint32_t dstPhys = physAddr(dstAddr);
            if (!criCheckRamRanges(srcPhys, iters * 64u, dstPhys, iters * 32u))
                return 0ull;

            uint32_t cycles = iters * 22u;
            int32_t lastV1 = 0, lastA1 = 0;
            for (uint32_t it = 0u; it < iters; ++it)
            {
                dcReadBytes(srcPhys, sRaw, 64u);
                for (uint32_t i = 0u; i < 16u; i += 2u)
                {
                    const int32_t x0 = static_cast<int32_t>(loadLe32(sRaw + i * 4u));
                    const int32_t x1 = static_cast<int32_t>(loadLe32(sRaw + (i + 1u) * 4u));
                    int16_t y0, y1;
                    if (x0 > 32767)       { y0 =  32767; cycles += 5u; }
                    else if (x0 < -32767) { y0 = -32767; cycles += 7u; }
                    else                  { y0 = static_cast<int16_t>(x0); cycles += 6u; }
                    if (x1 > 32767)       { y1 =  32767; cycles += 5u; }
                    else if (x1 < -32767) { y1 = -32767; cycles += 7u; }
                    else                  { y1 = static_cast<int16_t>(x1); cycles += 6u; }
                    storeLe16(dRaw + i * 2u, static_cast<uint16_t>(y0));
                    storeLe16(dRaw + (i + 1u) * 2u, static_cast<uint16_t>(y1));
                    lastV1 = x0;
                    lastA1 = x1;
                }
                dcWriteBytes(dstPhys, dRaw, 32u);
                srcPhys += 64u;
                dstPhys += 32u;
            }
            gpr[3] = static_cast<uint32_t>(lastV1);
            gpr[5] = static_cast<uint32_t>(lastA1);
            gpr[2] = (lastA1 < -32767) ? 1u : 0u;
            gpr[8] += iters * 64u;
            gpr[6] += iters * 64u;
            gpr[7] += iters * 32u;
            gpr[4] += iters * 32u;
            gpr[9] -= iters;
            if (iters == remIters)
                pc += 0x2D8u;
            return (static_cast<uint64_t>(pc) << 32u) | cycles;
        }

        case kCriOffLoopB: // dst32[i] = ((int32_t)src16[i]) >> 1
        case kCriOffLoopC: // dst32[i] = ((int32_t)src16[i]) >> 2
        {
            const bool isShift2 = (rel == kCriOffLoopC);
            const uint32_t expectSra = isShift2 ? 0x00022483u : 0x00022443u;
            if (icRead32(phys)          != 0x94E20000u ||
                icRead32(phys + 0x014u) != expectSra   ||
                icRead32(phys + 0x210u) != 0x1520FF7Bu ||
                icRead32(phys + 0x214u) != 0x24A50080u)
                return 0ull;
            const uint32_t remIters = gpr[9];
            if (remIters == 0u || remIters > 64u)
                return 0ull;
            const uint32_t srcAddr = gpr[7];
            const uint32_t dstAddr = gpr[8];
            if (gpr[6] != srcAddr + 62u || gpr[5] != dstAddr + 124u || (srcAddr & 1u) != 0u || (dstAddr & 3u) != 0u)
                return 0ull;
            constexpr uint32_t kInsnsPerIter = 134u;
            const uint32_t maxIters = (stepsLeft + kInsnsPerIter - 1u) / kInsnsPerIter;
            const uint32_t iters    = (remIters < maxIters) ? remIters : maxIters;
            uint32_t srcPhys = physAddr(srcAddr);
            uint32_t dstPhys = physAddr(dstAddr);
            if (!criCheckRamRanges(srcPhys, iters * 64u, dstPhys, iters * 128u))
                return 0ull;

            const uint32_t sh = isShift2 ? 2u : 1u;
            int32_t sPen = 0, sLast = 0;
            for (uint32_t it = 0u; it < iters; ++it)
            {
                dcReadBytes(srcPhys, sRaw, 64u);
                for (uint32_t i = 0u; i < 32u; i += 2u)
                {
                    sPen  = static_cast<int16_t>(loadLe16(sRaw + i * 2u));
                    sLast = static_cast<int16_t>(loadLe16(sRaw + (i + 1u) * 2u));
                    storeLe32(dRaw + i * 4u, static_cast<uint32_t>(sPen >> sh));
                    storeLe32(dRaw + (i + 1u) * 4u, static_cast<uint32_t>(sLast >> sh));
                }
                dcWriteBytes(dstPhys, dRaw, 128u);
                srcPhys += 64u;
                dstPhys += 128u;
            }
            gpr[4] = static_cast<uint32_t>(sPen >> sh);
            gpr[3] = static_cast<uint32_t>(sLast & 0xFFFF) << 16u;
            gpr[2] = static_cast<uint32_t>(sLast >> sh);
            gpr[7] += iters * 64u;
            gpr[6] += iters * 64u;
            gpr[8] += iters * 128u;
            gpr[5] += iters * 128u;
            gpr[9] -= iters;
            if (iters == remIters)
                pc += 0x218u;
            return (static_cast<uint64_t>(pc) << 32u) | (iters * kInsnsPerIter);
        }

        case kCriOffLoopE: // dst32[i] += (int32_t)src16[i]
        {
            if (icRead32(phys)          != 0x85260000u ||
                icRead32(phys + 0x018u) != 0x00C21021u ||
                icRead32(phys + 0x210u) != 0x1540FF7Bu ||
                icRead32(phys + 0x214u) != 0x24840080u)
                return 0ull;
            const uint32_t remIters = gpr[10];
            if (remIters == 0u || remIters > 64u)
                return 0ull;
            const uint32_t srcAddr = gpr[9];
            const uint32_t dstAddr = gpr[8];
            if (gpr[7] != srcAddr + 62u || gpr[4] != dstAddr + 124u || (srcAddr & 1u) != 0u || (dstAddr & 3u) != 0u)
                return 0ull;
            constexpr uint32_t kInsnsPerIter = 134u;
            const uint32_t maxIters = (stepsLeft + kInsnsPerIter - 1u) / kInsnsPerIter;
            const uint32_t iters    = (remIters < maxIters) ? remIters : maxIters;
            uint32_t srcPhys = physAddr(srcAddr);
            uint32_t dstPhys = physAddr(dstAddr);
            if (!criCheckRamRanges(srcPhys, iters * 64u, dstPhys, iters * 128u))
                return 0ull;

            int32_t s0 = 0, s1 = 0;
            uint32_t d0 = 0u, d1 = 0u;
            for (uint32_t it = 0u; it < iters; ++it)
            {
                dcReadBytes(srcPhys, sRaw, 64u);
                dcReadBytes(dstPhys, dRaw, 128u);
                for (uint32_t i = 0u; i < 32u; i += 2u)
                {
                    s0 = static_cast<int16_t>(loadLe16(sRaw + i * 2u));
                    s1 = static_cast<int16_t>(loadLe16(sRaw + (i + 1u) * 2u));
                    d0 = loadLe32(dRaw + i * 4u) + static_cast<uint32_t>(s0);
                    d1 = loadLe32(dRaw + (i + 1u) * 4u) + static_cast<uint32_t>(s1);
                    storeLe32(dRaw + i * 4u, d0);
                    storeLe32(dRaw + (i + 1u) * 4u, d1);
                }
                dcWriteBytes(dstPhys, dRaw, 128u);
                srcPhys += 64u;
                dstPhys += 128u;
            }
            gpr[6]  = static_cast<uint32_t>(s0);
            gpr[5]  = static_cast<uint32_t>(s1);
            gpr[2]  = d0;
            gpr[3]  = d1;
            gpr[9]  += iters * 64u;
            gpr[7]  += iters * 64u;
            gpr[8]  += iters * 128u;
            gpr[4]  += iters * 128u;
            gpr[10] -= iters;
            if (iters == remIters)
                pc += 0x218u;
            return (static_cast<uint64_t>(pc) << 32u) | (iters * kInsnsPerIter);
        }

        case kCriOffLoop0: // dst32[i] = (int32_t)src16[i]
        {
            if (icRead32(phys)          != 0x85040000u ||
                icRead32(phys + 0x004u) != 0x8465FFC4u ||
                icRead32(phys + 0x110u) != 0x1540FFBBu ||
                icRead32(phys + 0x114u) != 0x24420080u)
                return 0ull;
            const uint32_t remIters = gpr[10];
            if (remIters == 0u || remIters > 64u)
                return 0ull;
            const uint32_t srcAddr = gpr[8];
            const uint32_t dstAddr = gpr[9];
            if (gpr[3] != srcAddr + 62u || gpr[2] != dstAddr + 124u || (srcAddr & 1u) != 0u || (dstAddr & 3u) != 0u)
                return 0ull;
            constexpr uint32_t kInsnsPerIter = 70u;
            const uint32_t maxIters = (stepsLeft + kInsnsPerIter - 1u) / kInsnsPerIter;
            const uint32_t iters    = (remIters < maxIters) ? remIters : maxIters;
            uint32_t srcPhys = physAddr(srcAddr);
            uint32_t dstPhys = physAddr(dstAddr);
            if (!criCheckRamRanges(srcPhys, iters * 64u, dstPhys, iters * 128u))
                return 0ull;

            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (uint32_t it = 0u; it < iters; ++it)
            {
                dcReadBytes(srcPhys, sRaw, 64u);
                for (uint32_t i = 0u; i < 32u; i += 4u)
                {
                    s0 = static_cast<int16_t>(loadLe16(sRaw + i * 2u));
                    s1 = static_cast<int16_t>(loadLe16(sRaw + (i + 1u) * 2u));
                    s2 = static_cast<int16_t>(loadLe16(sRaw + (i + 2u) * 2u));
                    s3 = static_cast<int16_t>(loadLe16(sRaw + (i + 3u) * 2u));
                    storeLe32(dRaw + i * 4u, static_cast<uint32_t>(s0));
                    storeLe32(dRaw + (i + 1u) * 4u, static_cast<uint32_t>(s1));
                    storeLe32(dRaw + (i + 2u) * 4u, static_cast<uint32_t>(s2));
                    storeLe32(dRaw + (i + 3u) * 4u, static_cast<uint32_t>(s3));
                }
                dcWriteBytes(dstPhys, dRaw, 128u);
                srcPhys += 64u;
                dstPhys += 128u;
            }
            gpr[4]  = static_cast<uint32_t>(s0);
            gpr[5]  = static_cast<uint32_t>(s1);
            gpr[6]  = static_cast<uint32_t>(s2);
            gpr[7]  = static_cast<uint32_t>(s3);
            gpr[8]  += iters * 64u;
            gpr[3]  += iters * 64u;
            gpr[9]  += iters * 128u;
            gpr[2]  += iters * 128u;
            gpr[10] -= iters;
            if (iters == remIters)
                pc += 0x118u;
            return (static_cast<uint64_t>(pc) << 32u) | (iters * kInsnsPerIter);
        }

        case kCriOffLoopA: // dst32[i] = 0
        {
            if (icRead32(phys)          != 0xAC600000u ||
                icRead32(phys + 0x004u) != 0xAC40FF88u ||
                icRead32(phys + 0x088u) != 0x14A0FFDDu ||
                icRead32(phys + 0x08Cu) != 0x24630080u)
                return 0ull;
            const uint32_t remIters = gpr[5];
            if (remIters == 0u || remIters > 64u)
                return 0ull;
            const uint32_t dstAddr = gpr[3];
            if (gpr[2] != dstAddr + 124u || (dstAddr & 3u) != 0u)
                return 0ull;
            constexpr uint32_t kInsnsPerIter = 36u;
            const uint32_t maxIters = (stepsLeft + kInsnsPerIter - 1u) / kInsnsPerIter;
            const uint32_t iters    = (remIters < maxIters) ? remIters : maxIters;
            const uint32_t dstPhys  = physAddr(dstAddr);
            if (dstPhys + iters * 128u > kIopSpuRamSize)
                return 0ull;

            dcFillBytes(dstPhys, 0u, iters * 128u);
            gpr[3] += iters * 128u;
            gpr[2] += iters * 128u;
            gpr[5] -= iters;
            if (iters == remIters)
                pc += 0x90u;
            return (static_cast<uint64_t>(pc) << 32u) | (iters * kInsnsPerIter);
        }

        case kCriOffLoopCopy64: // 64-byte unrolled ring-buffer copy
        {
            if (phys + 0x98u > kIopSpuRamSize ||
                icRead32(phys)          != 0x8CA60000u ||
                icRead32(phys + 0x010u) != 0x24A50040u ||
                icRead32(phys + 0x090u) != 0x1560FFDBu ||
                icRead32(phys + 0x094u) != 0x24420040u)
                return 0ull;
            const uint32_t remIters = gpr[11];
            if (remIters == 0u || remIters > 4096u)
                return 0ull;
            const uint32_t srcAddr = gpr[5];
            const uint32_t dstAddr = gpr[7];
            if (gpr[3] != srcAddr + 60u || gpr[2] != dstAddr + 60u || (srcAddr & 3u) != 0u || (dstAddr & 3u) != 0u)
                return 0ull;
            constexpr uint32_t kInsnsPerIter = 38u;
            const uint32_t maxIters = (stepsLeft + kInsnsPerIter - 1u) / kInsnsPerIter;
            const uint32_t iters    = (remIters < maxIters) ? remIters : maxIters;
            const uint32_t bytes    = iters * 64u;
            const uint32_t srcPhys  = physAddr(srcAddr);
            const uint32_t dstPhys  = physAddr(dstAddr);
            if (!criCheckRamRanges(srcPhys, bytes, dstPhys, bytes))
                return 0ull;

            dcMoveBytes(dstPhys, srcPhys, bytes);
            alignas(16) uint8_t tail[16];
            dcReadBytes(srcPhys + bytes - 16u, tail, 16u);
            gpr[6]  = loadLe32(tail + 0u);
            gpr[8]  = loadLe32(tail + 4u);
            gpr[9]  = loadLe32(tail + 8u);
            gpr[10] = loadLe32(tail + 12u);
            gpr[5]  += bytes;
            gpr[3]  += bytes;
            gpr[7]  += bytes;
            gpr[2]  += bytes;
            gpr[11] -= iters;
            if (iters == remIters)
                pc += 0x98u;
            return (static_cast<uint64_t>(pc) << 32u) | (iters * kInsnsPerIter);
        }

        default:
            return 0ull;
        }
    }

    // =========================================================================
    // Inline Fast Import Execution on SPE 2
    // Returns true if handled inline (updates gpr, iCtrl, nextPc, intrJustEnabled).
    // =========================================================================
    [[gnu::noinline]]
    static bool tryExecFastImportSpu(const SpuIopFastImportSlot &slot,
                                     uint32_t *gpr,
                                     uint32_t &iCtrl,
                                     uint64_t nowCycle,
                                     uint32_t &nextPcOut,
                                     bool &intrJustEnabledOut) noexcept
    {
        nextPcOut = gpr[31];
        intrJustEnabledOut = false;

        switch (slot.kind)
        {
        case kIopFastImpCpuSuspendIntr:
        {
            const uint32_t a0 = gpr[4];
            if (a0 != 0u)
            {
                const uint32_t dstPhys = physAddr(a0);
                if (__builtin_expect((dstPhys & 3u) == 0u && dstPhys + 3u < kIopSpuRamSize, 1))
                    dcWrite32(dstPhys, iCtrl);
                else if ((dstPhys & 3u) == 0u && dstPhys >= kIopSpuScratchBase && dstPhys + 3u < kIopSpuScratchBase + kIopSpuScratchSize)
                {
                    storeLe32(g_scratch + (dstPhys - kIopSpuScratchBase), iCtrl);
                    g_scratchDirty = 1u;
                }
                else
                    return false;
            }
            iCtrl  = 0u;
            gpr[2] = 0u;
            return true;
        }
        case kIopFastImpCpuResumeIntr:
        {
            const uint32_t en = (gpr[4] != 0u) ? 1u : 0u;
            iCtrl  = en;
            gpr[2] = 0u;
            intrJustEnabledOut = (en != 0u);
            return true;
        }
        case kIopFastImpCpuDisableIntr:
            iCtrl  = 0u;
            gpr[2] = 0u;
            return true;
        case kIopFastImpCpuEnableIntr:
            iCtrl  = 1u;
            gpr[2] = 0u;
            intrJustEnabledOut = true;
            return true;
        case kIopFastImpJumpToGuest:
            nextPcOut = slot.guestTarget;
            return true;
        case kIopFastImpGetThreadId:
            gpr[2] = g_lsReq.currentThreadId;
            return true;
        case kIopFastImpGetSystemTime:
        {
            const uint32_t dstPhys = physAddr(gpr[4]);
            if ((dstPhys & 3u) != 0u || dstPhys + 8u > kIopSpuRamSize)
                return false;
            dcWrite32(dstPhys, static_cast<uint32_t>(nowCycle));
            dcWrite32(dstPhys + 4u, static_cast<uint32_t>(nowCycle >> 32u));
            gpr[2] = 0u;
            return true;
        }
        case kIopFastImpMemcpy:
        case kIopFastImpMemmove:
        case kIopFastImpBcopy:
        {
            const bool isBcopy = (slot.kind == kIopFastImpBcopy);
            const uint32_t dstAddr = isBcopy ? gpr[5] : gpr[4];
            const uint32_t srcAddr = isBcopy ? gpr[4] : gpr[5];
            const uint32_t count   = gpr[6];
            if (count != 0u)
            {
                const uint32_t dstPhys = physAddr(dstAddr);
                const uint32_t srcPhys = physAddr(srcAddr);
                if (__builtin_expect(dstPhys <= kIopSpuRamSize && count <= kIopSpuRamSize - dstPhys &&
                                     srcPhys <= kIopSpuRamSize && count <= kIopSpuRamSize - srcPhys, 1))
                {
                    dcMoveBytes(dstPhys, srcPhys, count);
                }
                else
                    return false;
            }
            gpr[2] = isBcopy ? 0u : dstAddr;
            return true;
        }
        case kIopFastImpMemset:
        case kIopFastImpBzero:
        {
            const bool isBzero = (slot.kind == kIopFastImpBzero);
            const uint32_t dstAddr = gpr[4];
            const uint8_t  fillVal = isBzero ? 0u : static_cast<uint8_t>(gpr[5]);
            const uint32_t count   = isBzero ? gpr[5] : gpr[6];
            if (count != 0u)
            {
                const uint32_t dstPhys = physAddr(dstAddr);
                if (__builtin_expect(dstPhys <= kIopSpuRamSize && count <= kIopSpuRamSize - dstPhys, 1))
                    dcFillBytes(dstPhys, fillVal, count);
                else
                    return false;
            }
            gpr[2] = isBzero ? 0u : dstAddr;
            return true;
        }
        case kIopFastImpWmemcopy:
        {
            const uint32_t dstAddr = gpr[4];
            const uint32_t srcAddr = gpr[5];
            const uint32_t words   = gpr[6];
            const uint64_t bytes64 = static_cast<uint64_t>(words) * 4ull;
            if (bytes64 != 0ull)
            {
                const uint32_t dstPhys = physAddr(dstAddr);
                const uint32_t srcPhys = physAddr(srcAddr);
                if (__builtin_expect((dstPhys & 3u) == 0u && (srcPhys & 3u) == 0u &&
                                     dstPhys <= kIopSpuRamSize && bytes64 <= kIopSpuRamSize - dstPhys &&
                                     srcPhys <= kIopSpuRamSize && bytes64 <= kIopSpuRamSize - srcPhys, 1))
                {
                    dcMoveBytes(dstPhys, srcPhys, static_cast<uint32_t>(bytes64));
                }
                else
                    return false;
            }
            gpr[2] = dstAddr;
            return true;
        }
        case kIopFastImpWmemset:
        {
            const uint32_t dstAddr = gpr[4];
            const uint32_t val     = gpr[5];
            const uint32_t words   = gpr[6];
            const uint64_t bytes64 = static_cast<uint64_t>(words) * 4ull;
            if (bytes64 != 0ull)
            {
                const uint32_t dstPhys = physAddr(dstAddr);
                if (__builtin_expect((dstPhys & 3u) == 0u &&
                                     dstPhys <= kIopSpuRamSize && bytes64 <= kIopSpuRamSize - dstPhys, 1))
                {
                    const uint32_t bytes = static_cast<uint32_t>(bytes64);
                    if (val == 0u)
                        dcFillBytes(dstPhys, 0u, bytes);
                    else
                    {
                        const uint32_t rawLe = spuSwap32(val);
                        uint32_t p = dstPhys;
                        uint32_t rem = words;
                        while (rem != 0u)
                        {
                            const uint32_t off = p & 127u;
                            const uint32_t availWords = (128u - off) >> 2u;
                            const uint32_t take = (rem < availWords) ? rem : availWords;
                            uint8_t *line = dcLookupLine(p >> 7u, true) + off;
                            for (uint32_t i = 0u; i < take; ++i)
                                std::memcpy(line + i * 4u, &rawLe, 4u);
                            p   += take * 4u;
                            rem -= take;
                        }
                    }
                }
                else
                    return false;
            }
            gpr[2] = dstAddr;
            return true;
        }
        case kIopFastImpStrlen:
        {
            const uint32_t p0 = physAddr(gpr[4]);
            if (p0 >= kIopSpuRamSize)
                return false;
            const uint32_t maxLen = ((kIopSpuRamSize - p0) < 4096u) ? (kIopSpuRamSize - p0) : 4096u;
            uint32_t len = 0u;
            while (len < maxLen)
            {
                const uint32_t cur = p0 + len;
                const uint32_t off = cur & 127u;
                uint32_t chunk = 128u - off;
                if (chunk > maxLen - len)
                    chunk = maxLen - len;
                const uint8_t *line = dcLookupLine(cur >> 7u, false) + off;
                for (uint32_t i = 0u; i < chunk; ++i)
                {
                    if (line[i] == 0u)
                    {
                        gpr[2] = len + i;
                        return true;
                    }
                }
                len += chunk;
            }
            return false;
        }
        case kIopFastImpStrcmp:
        case kIopFastImpStrncmp:
        {
            const uint32_t limit = (slot.kind == kIopFastImpStrncmp) ? gpr[6] : 4096u;
            if (limit == 0u)
            {
                gpr[2] = 0u;
                return true;
            }
            const uint32_t p1 = physAddr(gpr[4]);
            const uint32_t p2 = physAddr(gpr[5]);
            if (p1 >= kIopSpuRamSize || p2 >= kIopSpuRamSize)
                return false;
            uint32_t maxLen = (limit < 4096u) ? limit : 4096u;
            if (kIopSpuRamSize - p1 < maxLen) maxLen = kIopSpuRamSize - p1;
            if (kIopSpuRamSize - p2 < maxLen) maxLen = kIopSpuRamSize - p2;
            for (uint32_t i = 0u; i < maxLen; ++i)
            {
                const uint8_t c1 = dcRead8(p1 + i);
                const uint8_t c2 = dcRead8(p2 + i);
                if (c1 != c2)
                {
                    gpr[2] = static_cast<uint32_t>(static_cast<int32_t>(c1) - static_cast<int32_t>(c2));
                    return true;
                }
                if (c1 == 0u)
                {
                    gpr[2] = 0u;
                    return true;
                }
            }
            if (slot.kind == kIopFastImpStrncmp && maxLen == limit)
            {
                gpr[2] = 0u;
                return true;
            }
            return false;
        }
        case kIopFastImpStrcpy:
        {
            const uint32_t dstAddr = gpr[4];
            const uint32_t dstPhys = physAddr(dstAddr);
            const uint32_t srcPhys = physAddr(gpr[5]);
            if (dstPhys >= kIopSpuRamSize || srcPhys >= kIopSpuRamSize)
                return false;
            const uint32_t maxSrc = ((kIopSpuRamSize - srcPhys) < 4096u) ? (kIopSpuRamSize - srcPhys) : 4096u;
            uint32_t total = 0u;
            bool foundNul = false;
            while (total < maxSrc)
            {
                if (dcRead8(srcPhys + total) == 0u)
                {
                    ++total;
                    foundNul = true;
                    break;
                }
                ++total;
            }
            if (!foundNul || total > kIopSpuRamSize - dstPhys)
                return false;
            // Disallow overlapping src/dst for safety (matches C semantics; fallback if ever aliased).
            if (srcPhys < dstPhys + total && dstPhys < srcPhys + total)
                return false;
            dcMoveBytes(dstPhys, srcPhys, total);
            gpr[2] = dstAddr;
            return true;
        }
        case kIopFastImpStrncpy:
        {
            const uint32_t dstAddr = gpr[4];
            const uint32_t n       = gpr[6];
            if (n == 0u)
            {
                gpr[2] = dstAddr;
                return true;
            }
            const uint32_t dstPhys = physAddr(dstAddr);
            const uint32_t srcPhys = physAddr(gpr[5]);
            if (n > 4096u || dstPhys > kIopSpuRamSize || n > kIopSpuRamSize - dstPhys || srcPhys >= kIopSpuRamSize)
                return false;
            if (srcPhys < dstPhys + n && dstPhys < srcPhys + n)
                return false;
            const uint32_t maxSrc = (kIopSpuRamSize - srcPhys < n) ? (kIopSpuRamSize - srcPhys) : n;
            uint32_t copyLen = 0u;
            bool hitNul = false;
            while (copyLen < maxSrc)
            {
                if (dcRead8(srcPhys + copyLen) == 0u)
                {
                    hitNul = true;
                    break;
                }
                ++copyLen;
            }
            if (!hitNul && copyLen < n)
                return false; // source string extends past end of RAM
            if (copyLen != 0u)
                dcMoveBytes(dstPhys, srcPhys, copyLen);
            if (copyLen < n)
                dcFillBytes(dstPhys + copyLen, 0u, n - copyLen);
            gpr[2] = dstAddr;
            return true;
        }
        default:
            return false;
        }
    }

    // =========================================================================
    // Inline Spu2DmaProgress Read (0x1F8010C0..C8, 0x1F801500..08)
    // =========================================================================
    [[gnu::noinline]]
    static uint32_t readSpu2DmaReg(uint32_t phys, uint64_t nowCycle) noexcept
    {
        const uint32_t ch = (phys >= 0x1F801500u) ? 1u : 0u;
        const uint32_t regOff = (ch == 0u) ? (phys - 0x1F8010C0u) : (phys - 0x1F801500u);
        const SpuIopDmaProgress &dma = g_lsReq.spu2Dma[ch];
        if ((g_lsReq.flags & kIopSpuFlagSpu2DmaProgressOn) != 0u && dma.active != 0u)
        {
            uint32_t done;
            if (nowCycle >= dma.endCycle || dma.endCycle <= dma.startCycle)
                done = dma.blocks;
            else
                done = static_cast<uint32_t>(((nowCycle - dma.startCycle) * dma.blocks) / (dma.endCycle - dma.startCycle));
            if (regOff == 0u)
                return dma.madr + done * dma.blockWords * 4u;
            if (regOff == 4u)
                return (dma.storedBcr & 0xFFFFu) | ((dma.blocks - done) << 16u);
            const bool running = nowCycle < dma.endCycle;
            return running ? (dma.storedChcr | (1u << 24u)) : (dma.storedChcr & ~(1u << 24u));
        }
        if (regOff == 0u)
            return dma.storedMadr;
        if (regOff == 4u)
            return dma.storedBcr;
        return dma.storedChcr;
    }

    // =========================================================================
    // Core MIPS-I R3000A Slice Executor
    // =========================================================================
    static void execSlice() noexcept
    {
        // Synchronize cache epochs before executing.
        if (__builtin_expect(g_lsReq.icacheEpoch != g_lastIcEpoch, 0))
        {
            icInvalidateAll();
            g_lastIcEpoch = g_lsReq.icacheEpoch;
        }
        if (__builtin_expect(g_lsReq.dcacheEpoch != g_lastDcEpoch, 0))
        {
            dcInvalidateOnly();
            g_lastDcEpoch = g_lsReq.dcacheEpoch;
        }
        if (__builtin_expect((g_lsReq.flags & kIopSpuFlagSyncFastImports) != 0u, 0))
        {
            mfc_get(g_fastImports, g_lsInit.fastImportsEa, sizeof(g_fastImports), kTagAux, 0, 0);
            dmaWaitTag(kTagAux);
        }
        if (__builtin_expect((g_lsReq.flags & kIopSpuFlagSyncScratchIn) != 0u, 0))
        {
            mfc_get(g_scratch, g_lsInit.scratchEa, sizeof(g_scratch), kTagAux, 0, 0);
            dmaWaitTag(kTagAux);
        }

        g_mmioCount    = 0u;
        g_scratchDirty = 0u;

        alignas(16) uint32_t gpr[32];
        std::memcpy(gpr, g_lsReq.gpr, sizeof(gpr));
        gpr[0] = 0u;

        uint32_t hi             = g_lsReq.hi;
        uint32_t lo             = g_lsReq.lo;
        uint32_t pc             = g_lsReq.pc;
        uint32_t branchPending  = g_lsReq.branchPending;
        uint32_t branchTarget   = g_lsReq.branchTarget;
        uint32_t pendingLoadReg = g_lsReq.pendingLoadReg;
        uint32_t pendingLoadVal = g_lsReq.pendingLoadVal;
        const bool canHwIrq     = ((g_lsReq.cop0Status & 3u) == 1u);
        const bool checkIntrBrk = ((g_lsReq.flags & kIopSpuFlagCheckIntrEnableBreak) != 0u);
        uint32_t iStat          = g_lsReq.iStat;
        uint32_t iMask          = g_lsReq.iMask;
        uint32_t iCtrl          = g_lsReq.iCtrl;

        const uint32_t criBase       = g_lsReq.criBase;
        const uint32_t criRangeStart = (criBase != 0xFFFFFFFFu) ? (criBase + kCriRangeBaseOff) : 0x80000000u;

        uint32_t stepsLeft  = g_lsReq.maxSteps;
        uint32_t ranCycles  = 0u;
        uint32_t sampledPc  = 0u;
        uint32_t stopReason = kIopSpuStopBudgetReached;
        uint32_t trapPhys   = 0u;
        uint32_t trapCode   = kIopSpuTrapGeneric;

        // L0 single-line instruction cache pointer for sequential fetch speed.
        const uint32_t *curIcLine = nullptr;
        uint32_t curIcLineAddr = 0xFFFFFFFFu;

        uint32_t phys = physAddr(pc);
        if (__builtin_expect(stepsLeft == 0u, 0))
            goto finish_slice;
        if (__builtin_expect(phys >= kIopSpuRamSize, 0))
        {
            stopReason = (pc == kIopSpuThreadSentinel || pc == kIopSpuCallSentinel)
                             ? kIopSpuStopSentinel
                             : kIopSpuStopOutOfRam;
            goto finish_slice;
        }
        if (__builtin_expect((phys & 3u) != 0u, 0))
        {
            stopReason = kIopSpuStopTrapInstruction;
            trapPhys   = phys;
            goto finish_slice;
        }

        for (;;)
        {
            if (__builtin_expect(canHwIrq && iCtrl != 0u && (iStat & iMask) != 0u, 0))
            {
                stopReason = kIopSpuStopHardwareInterrupt;
                break;
            }

            // Fast exact-PC CRI_ADXI HLE pre-filter (ZERO false calls).
            const uint32_t criRel = phys - criRangeStart;
            if (__builtin_expect(criRel <= kCriMaxRel &&
                                 kCriExactTable.rel[criExactSlot(criRel)] == criRel &&
                                 (branchPending | pendingLoadReg) == 0u, 0))
            {
                const uint64_t criRes = tryExecCriAdxiMixLoopSpu(gpr, hi, lo, iCtrl, criBase, phys, pc, stepsLeft);
                if (criRes != 0ull)
                {
                    const uint32_t ranRaw = static_cast<uint32_t>(criRes);
                    const bool criIntrEnabled = (ranRaw & kCriIntrEnabledBit) != 0u;
                    const uint32_t c = ranRaw & ~kCriIntrEnabledBit;
                    pc = static_cast<uint32_t>(criRes >> 32u);
                    ranCycles += c;
                    stepsLeft = (c >= stepsLeft) ? 0u : (stepsLeft - c);
                    if (__builtin_expect((stepsLeft & 63u) == 0u, 0))
                        sampledPc = pc;
                    if (__builtin_expect(criIntrEnabled && checkIntrBrk, 0))
                    {
                        stopReason = kIopSpuStopIntrEnabled;
                        break;
                    }
                    if (stepsLeft == 0u)
                    {
                        stopReason = kIopSpuStopBudgetReached;
                        break;
                    }
                    phys = physAddr(pc);
                    if (__builtin_expect(phys >= kIopSpuRamSize, 0))
                    {
                        stopReason = (pc == kIopSpuThreadSentinel || pc == kIopSpuCallSentinel)
                                         ? kIopSpuStopSentinel
                                         : kIopSpuStopOutOfRam;
                        break;
                    }
                    if (__builtin_expect((phys & 3u) != 0u, 0))
                    {
                        stopReason = kIopSpuStopTrapInstruction;
                        trapPhys   = phys;
                        break;
                    }
                    continue;
                }
            }

            // Fetch 32-bit pre-swapped BE MIPS instruction via L0 + 64 KiB 4-way I-cache.
            const uint32_t lineAddr = phys >> 7u;
            if (__builtin_expect(lineAddr != curIcLineAddr, 0))
            {
                curIcLine     = icLookupLine(lineAddr);
                curIcLineAddr = lineAddr;
            }
            const uint32_t inst = curIcLine[(phys >> 2u) & 31u];

            // Fast path: MIPS NOP (0x00000000).
            if (inst == 0u)
            {
                if (pendingLoadReg != 0u)
                {
                    gpr[pendingLoadReg] = pendingLoadVal;
                    pendingLoadReg = 0u;
                }
                const uint32_t wasDelay = branchPending;
                const uint32_t delayMask = -wasDelay;
                pc = (branchTarget & delayMask) | ((pc + 4u) & ~delayMask);
                branchPending = 0u;
                ++ranCycles;
                --stepsLeft;
                if (__builtin_expect((stepsLeft & 63u) == 0u, 0))
                    sampledPc = pc;
                if (stepsLeft == 0u)
                {
                    stopReason = kIopSpuStopBudgetReached;
                    break;
                }
                if (wasDelay != 0u)
                {
                    phys = physAddr(pc);
                    if (__builtin_expect(phys >= kIopSpuRamSize, 0))
                    {
                        stopReason = (pc == kIopSpuThreadSentinel || pc == kIopSpuCallSentinel)
                                         ? kIopSpuStopSentinel
                                         : kIopSpuStopOutOfRam;
                        break;
                    }
                    if (__builtin_expect((phys & 3u) != 0u, 0))
                    {
                        stopReason = kIopSpuStopTrapInstruction;
                        trapPhys   = phys;
                        break;
                    }
                }
                else
                {
                    phys += 4u;
                    if (__builtin_expect(phys >= kIopSpuRamSize, 0))
                    {
                        stopReason = kIopSpuStopOutOfRam;
                        break;
                    }
                }
                continue;
            }

            // Fast path: JR $ra (0x03E00008) — import stub detection OR normal function return.
            if (__builtin_expect(inst == 0x03E00008u, 0))
            {
                const uint32_t nextPhys = physAddr(pc + 4u);
                if (__builtin_expect(nextPhys >= kIopSpuRamSize, 0))
                {
                    stopReason = kIopSpuStopTrapInstruction;
                    trapPhys   = nextPhys;
                    break;
                }
                const uint32_t delayWord = icRead32(nextPhys);
                if ((delayWord & 0xFFFF0000u) == 0x24000000u)
                {
                    if (__builtin_expect((branchPending | pendingLoadReg) == 0u, 1))
                    {
                        const SpuIopFastImportSlot &slot = g_fastImports[(phys >> 3u) & (kIopSpuFastImportCap - 1u)];
                        if (slot.physPc == phys && slot.delayWord == delayWord && slot.kind != kIopFastImpNone)
                        {
                            uint32_t nextPcAfter = 0u;
                            bool intrEnabledNow = false;
                            if (tryExecFastImportSpu(slot, gpr, iCtrl, g_lsReq.baseTotalCycles + ranCycles, nextPcAfter, intrEnabledNow))
                            {
                                pc = nextPcAfter;
                                branchPending = 0u;
                                ++ranCycles;
                                --stepsLeft;
                                if (__builtin_expect(intrEnabledNow && checkIntrBrk, 0))
                                {
                                    stopReason = kIopSpuStopIntrEnabled;
                                    break;
                                }
                                if (stepsLeft == 0u)
                                {
                                    stopReason = kIopSpuStopBudgetReached;
                                    break;
                                }
                                phys = physAddr(pc);
                                if (__builtin_expect(phys >= kIopSpuRamSize, 0))
                                {
                                    stopReason = (pc == kIopSpuThreadSentinel || pc == kIopSpuCallSentinel)
                                                     ? kIopSpuStopSentinel
                                                     : kIopSpuStopOutOfRam;
                                    break;
                                }
                                if (__builtin_expect((phys & 3u) != 0u, 0))
                                {
                                    stopReason = kIopSpuStopTrapInstruction;
                                    trapPhys   = phys;
                                    break;
                                }
                                continue;
                            }
                        }
                    }
                    stopReason = kIopSpuStopImportCandidate;
                    break;
                }

                // Normal JR $ra return.
                const uint32_t wasDelay = branchPending;
                const uint32_t priorTarget = branchTarget;
                const uint32_t raTarget = gpr[31];
                if (pendingLoadReg != 0u)
                {
                    gpr[pendingLoadReg] = pendingLoadVal;
                    pendingLoadReg = 0u;
                }
                const uint32_t delayMask = -wasDelay;
                pc = (priorTarget & delayMask) | ((pc + 4u) & ~delayMask);
                branchPending = wasDelay ^ 1u;
                branchTarget = raTarget;
                ++ranCycles;
                --stepsLeft;
                if (__builtin_expect((stepsLeft & 63u) == 0u, 0))
                    sampledPc = pc;
                if (stepsLeft == 0u)
                {
                    stopReason = kIopSpuStopBudgetReached;
                    break;
                }
                if (__builtin_expect(wasDelay != 0u, 0))
                {
                    phys = physAddr(pc);
                    if (__builtin_expect(phys >= kIopSpuRamSize, 0))
                    {
                        stopReason = (pc == kIopSpuThreadSentinel || pc == kIopSpuCallSentinel)
                                         ? kIopSpuStopSentinel
                                         : kIopSpuStopOutOfRam;
                        break;
                    }
                    if (__builtin_expect((phys & 3u) != 0u, 0))
                    {
                        stopReason = kIopSpuStopTrapInstruction;
                        trapPhys   = phys;
                        break;
                    }
                }
                else
                {
                    phys += 4u;
                    if (__builtin_expect(phys >= kIopSpuRamSize, 0))
                    {
                        stopReason = kIopSpuStopOutOfRam;
                        break;
                    }
                }
                continue;
            }

            // =================================================================
            // General MIPS-I Instruction Decode & Execute
            // =================================================================
            const uint32_t curPc       = pc;
            const uint32_t nextPc      = curPc + 4u;
            const uint32_t wasDelay    = branchPending;
            const uint32_t priorTarget = branchTarget;
            const uint32_t opcode      = inst >> 26u;
            const uint32_t rs          = (inst >> 21u) & 31u;
            const uint32_t rt          = (inst >> 16u) & 31u;
            const uint32_t rd          = (inst >> 11u) & 31u;
            const uint32_t sa          = (inst >> 6u) & 31u;
            const uint32_t imm         = inst & 0xFFFFu;
            const int32_t  simm        = static_cast<int32_t>(static_cast<int16_t>(imm));

            uint32_t writtenReg     = 0u;
            uint32_t scheduledReg   = 0u;
            uint32_t scheduledVal   = 0u;
            uint32_t newBranch      = 0u;
            uint32_t newBranchTgt   = 0u;
            bool     mmioFull       = false;
            bool     intrCtrlWrote  = false;
            bool     intrMaskWrote  = false;

#define SPU_WRITE(r, v) do { const uint32_t _r = (r); const uint32_t _v = (v); if (_r != 0u) { gpr[_r] = _v; writtenReg = _r; } } while (0)
#define SPU_LOAD(r, v)  do { const uint32_t _r = (r); const uint32_t _v = (v); if (_r != 0u) { scheduledReg = _r; scheduledVal = _v; } } while (0)
#define SPU_BRANCH(c)   do { if (c) { newBranch = 1u; newBranchTgt = nextPc + (static_cast<uint32_t>(simm) << 2u); } } while (0)
#define SPU_TRAP(p, c)  do { stopReason = kIopSpuStopTrapInstruction; trapPhys = (p); trapCode = (c); goto finish_slice; } while (0)

            switch (opcode)
            {
            case 0x00u: // SPECIAL
            {
                const uint32_t funct = inst & 63u;
                switch (funct)
                {
                case 0x00u: SPU_WRITE(rd, gpr[rt] << sa); break;
                case 0x02u: SPU_WRITE(rd, gpr[rt] >> sa); break;
                case 0x03u: SPU_WRITE(rd, static_cast<uint32_t>(static_cast<int32_t>(gpr[rt]) >> sa)); break;
                case 0x04u: SPU_WRITE(rd, gpr[rt] << (gpr[rs] & 31u)); break;
                case 0x06u: SPU_WRITE(rd, gpr[rt] >> (gpr[rs] & 31u)); break;
                case 0x07u: SPU_WRITE(rd, static_cast<uint32_t>(static_cast<int32_t>(gpr[rt]) >> (gpr[rs] & 31u))); break;
                case 0x08u: // JR
                    newBranch = 1u;
                    newBranchTgt = gpr[rs];
                    break;
                case 0x09u: // JALR
                {
                    const uint32_t tgt = gpr[rs];
                    SPU_WRITE(rd ? rd : 31u, curPc + 8u);
                    newBranch = 1u;
                    newBranchTgt = tgt;
                    break;
                }
                case 0x10u: SPU_WRITE(rd, hi); break;
                case 0x11u: hi = gpr[rs]; break;
                case 0x12u: SPU_WRITE(rd, lo); break;
                case 0x13u: lo = gpr[rs]; break;
                case 0x18u: // MULT
                {
                    const int64_t r = static_cast<int64_t>(static_cast<int32_t>(gpr[rs])) *
                                      static_cast<int64_t>(static_cast<int32_t>(gpr[rt]));
                    lo = static_cast<uint32_t>(r);
                    hi = static_cast<uint32_t>(static_cast<uint64_t>(r) >> 32u);
                    break;
                }
                case 0x19u: // MULTU
                {
                    const uint64_t r = static_cast<uint64_t>(gpr[rs]) * static_cast<uint64_t>(gpr[rt]);
                    lo = static_cast<uint32_t>(r);
                    hi = static_cast<uint32_t>(r >> 32u);
                    break;
                }
                case 0x1Au: // DIV
                {
                    const int32_t a = static_cast<int32_t>(gpr[rs]);
                    const int32_t b = static_cast<int32_t>(gpr[rt]);
                    if (b == 0)
                    {
                        lo = (a >= 0) ? 0xFFFFFFFFu : 1u;
                        hi = static_cast<uint32_t>(a);
                    }
                    else if (a == static_cast<int32_t>(0x80000000u) && b == -1)
                    {
                        lo = 0x80000000u;
                        hi = 0u;
                    }
                    else
                    {
                        lo = static_cast<uint32_t>(a / b);
                        hi = static_cast<uint32_t>(a % b);
                    }
                    break;
                }
                case 0x1Bu: // DIVU
                {
                    const uint32_t a = gpr[rs];
                    const uint32_t b = gpr[rt];
                    if (b == 0u)
                    {
                        lo = 0xFFFFFFFFu;
                        hi = a;
                    }
                    else
                    {
                        lo = a / b;
                        hi = a % b;
                    }
                    break;
                }
                case 0x20u: // ADD (traps on signed overflow)
                {
                    const uint32_t a = gpr[rs];
                    const uint32_t b = gpr[rt];
                    const uint32_t r = a + b;
                    if (__builtin_expect((((r ^ a) & (r ^ b)) & 0x80000000u) != 0u, 0))
                        SPU_TRAP(phys, kIopSpuTrapGeneric);
                    SPU_WRITE(rd, r);
                    break;
                }
                case 0x21u: SPU_WRITE(rd, gpr[rs] + gpr[rt]); break;
                case 0x22u: // SUB (traps on signed overflow)
                {
                    const uint32_t a = gpr[rs];
                    const uint32_t b = gpr[rt];
                    const uint32_t r = a - b;
                    if (__builtin_expect((((a ^ b) & (a ^ r)) & 0x80000000u) != 0u, 0))
                        SPU_TRAP(phys, kIopSpuTrapGeneric);
                    SPU_WRITE(rd, r);
                    break;
                }
                case 0x23u: SPU_WRITE(rd, gpr[rs] - gpr[rt]); break;
                case 0x24u: SPU_WRITE(rd, gpr[rs] & gpr[rt]); break;
                case 0x25u: SPU_WRITE(rd, gpr[rs] | gpr[rt]); break;
                case 0x26u: SPU_WRITE(rd, gpr[rs] ^ gpr[rt]); break;
                case 0x27u: SPU_WRITE(rd, ~(gpr[rs] | gpr[rt])); break;
                case 0x2Au: SPU_WRITE(rd, static_cast<int32_t>(gpr[rs]) < static_cast<int32_t>(gpr[rt]) ? 1u : 0u); break;
                case 0x2Bu: SPU_WRITE(rd, gpr[rs] < gpr[rt] ? 1u : 0u); break;
                default: // SYSCALL (0x0C), BREAK (0x0D), reserved -> trap cleanly to PPU
                    SPU_TRAP(phys, kIopSpuTrapGeneric);
                }
                break;
            }
            case 0x01u: // REGIMM
            {
                const int32_t v = static_cast<int32_t>(gpr[rs]);
                switch (rt)
                {
                case 0x00u: SPU_BRANCH(v < 0); break;
                case 0x01u: SPU_BRANCH(v >= 0); break;
                case 0x10u: SPU_WRITE(31u, curPc + 8u); SPU_BRANCH(v < 0); break;
                case 0x11u: SPU_WRITE(31u, curPc + 8u); SPU_BRANCH(v >= 0); break;
                default: SPU_TRAP(phys, kIopSpuTrapGeneric);
                }
                break;
            }
            case 0x02u: // J
                newBranch = 1u;
                newBranchTgt = (nextPc & 0xF0000000u) | ((inst & 0x03FFFFFFu) << 2u);
                break;
            case 0x03u: // JAL
                SPU_WRITE(31u, curPc + 8u);
                newBranch = 1u;
                newBranchTgt = (nextPc & 0xF0000000u) | ((inst & 0x03FFFFFFu) << 2u);
                break;
            case 0x04u: SPU_BRANCH(gpr[rs] == gpr[rt]); break;
            case 0x05u: SPU_BRANCH(gpr[rs] != gpr[rt]); break;
            case 0x06u: SPU_BRANCH(static_cast<int32_t>(gpr[rs]) <= 0); break;
            case 0x07u: SPU_BRANCH(static_cast<int32_t>(gpr[rs]) > 0); break;
            case 0x08u: // ADDI (traps on signed overflow)
            {
                const uint32_t a = gpr[rs];
                const uint32_t b = static_cast<uint32_t>(simm);
                const uint32_t r = a + b;
                if (__builtin_expect((((r ^ a) & (r ^ b)) & 0x80000000u) != 0u, 0))
                    SPU_TRAP(phys, kIopSpuTrapGeneric);
                SPU_WRITE(rt, r);
                break;
            }
            case 0x09u: SPU_WRITE(rt, gpr[rs] + static_cast<uint32_t>(simm)); break;
            case 0x0Au: SPU_WRITE(rt, static_cast<int32_t>(gpr[rs]) < simm ? 1u : 0u); break;
            case 0x0Bu: SPU_WRITE(rt, gpr[rs] < static_cast<uint32_t>(simm) ? 1u : 0u); break;
            case 0x0Cu: SPU_WRITE(rt, gpr[rs] & imm); break;
            case 0x0Du: SPU_WRITE(rt, gpr[rs] | imm); break;
            case 0x0Eu: SPU_WRITE(rt, gpr[rs] ^ imm); break;
            case 0x0Fu: SPU_WRITE(rt, imm << 16u); break;

            case 0x20u: // LB
            case 0x24u: // LBU
            {
                const uint32_t addr = gpr[rs] + static_cast<uint32_t>(simm);
                const uint32_t p    = physAddr(addr);
                uint8_t b;
                if (__builtin_expect(p < kIopSpuRamSize, 1))
                    b = dcRead8(p);
                else if (p >= kIopSpuScratchBase && p < kIopSpuScratchBase + kIopSpuScratchSize)
                    b = g_scratch[p - kIopSpuScratchBase];
                else if (p >= kIopSpuSpu2Base && p < kIopSpuSpu2End)
                    SPU_TRAP(p, kIopSpuTrapSpu2Read);
                else
                    SPU_TRAP(p, kIopSpuTrapGeneric);
                SPU_LOAD(rt, (opcode == 0x20u)
                                 ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(b)))
                                 : static_cast<uint32_t>(b));
                break;
            }
            case 0x21u: // LH
            case 0x25u: // LHU
            {
                const uint32_t addr = gpr[rs] + static_cast<uint32_t>(simm);
                if (__builtin_expect((addr & 1u) != 0u, 0))
                    SPU_TRAP(addr, kIopSpuTrapGeneric);
                const uint32_t p = physAddr(addr);
                uint16_t h;
                if (__builtin_expect(p < kIopSpuRamSize, 1))
                    h = dcRead16(p);
                else if (p >= kIopSpuScratchBase && p < kIopSpuScratchBase + kIopSpuScratchSize)
                    h = loadLe16(g_scratch + (p - kIopSpuScratchBase));
                else if (p >= kIopSpuSpu2Base && p < kIopSpuSpu2End)
                    SPU_TRAP(p, kIopSpuTrapSpu2Read);
                else
                    SPU_TRAP(p, kIopSpuTrapGeneric);
                SPU_LOAD(rt, (opcode == 0x21u)
                                 ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(h)))
                                 : static_cast<uint32_t>(h));
                break;
            }
            case 0x23u: // LW
            {
                const uint32_t addr = gpr[rs] + static_cast<uint32_t>(simm);
                if (__builtin_expect((addr & 3u) != 0u, 0))
                    SPU_TRAP(addr, kIopSpuTrapGeneric);
                const uint32_t p = physAddr(addr);
                uint32_t w;
                if (__builtin_expect(p < kIopSpuRamSize, 1))
                    w = dcRead32(p);
                else if (p >= kIopSpuScratchBase && p < kIopSpuScratchBase + kIopSpuScratchSize)
                    w = loadLe32(g_scratch + (p - kIopSpuScratchBase));
                else if (p == 0x1F801070u)
                    w = iStat;
                else if (p == 0x1F801074u)
                    w = iMask;
                else if (p == 0x1F801078u)
                    w = iCtrl;
                else if ((p >= 0x1F8010C0u && p <= 0x1F8010C8u) || (p >= 0x1F801500u && p <= 0x1F801508u))
                    w = readSpu2DmaReg(p, g_lsReq.baseTotalCycles + ranCycles);
                else if (p >= kIopSpuSpu2Base && p < kIopSpuSpu2End)
                    SPU_TRAP(p, kIopSpuTrapSpu2Read);
                else
                    SPU_TRAP(p, kIopSpuTrapGeneric);
                SPU_LOAD(rt, w);
                break;
            }
            case 0x22u: // LWL (with exact MIPS-I load delay forwarding!)
            {
                const uint32_t addr    = gpr[rs] + static_cast<uint32_t>(simm);
                const uint32_t aligned = physAddr(addr & ~3u);
                uint32_t mem;
                if (__builtin_expect(aligned < kIopSpuRamSize, 1))
                    mem = dcRead32(aligned);
                else if (aligned >= kIopSpuScratchBase && aligned < kIopSpuScratchBase + kIopSpuScratchSize)
                    mem = loadLe32(g_scratch + (aligned - kIopSpuScratchBase));
                else
                    SPU_TRAP(aligned, kIopSpuTrapGeneric);
                const uint32_t old = (pendingLoadReg != 0u && pendingLoadReg == rt) ? pendingLoadVal : gpr[rt];
                static constexpr uint32_t masks[4]  = {0x00FFFFFFu, 0x0000FFFFu, 0x000000FFu, 0x00000000u};
                static constexpr uint32_t shifts[4] = {24u, 16u, 8u, 0u};
                const uint32_t lane = addr & 3u;
                SPU_LOAD(rt, (old & masks[lane]) | (mem << shifts[lane]));
                break;
            }
            case 0x26u: // LWR (with exact MIPS-I load delay forwarding!)
            {
                const uint32_t addr    = gpr[rs] + static_cast<uint32_t>(simm);
                const uint32_t aligned = physAddr(addr & ~3u);
                uint32_t mem;
                if (__builtin_expect(aligned < kIopSpuRamSize, 1))
                    mem = dcRead32(aligned);
                else if (aligned >= kIopSpuScratchBase && aligned < kIopSpuScratchBase + kIopSpuScratchSize)
                    mem = loadLe32(g_scratch + (aligned - kIopSpuScratchBase));
                else
                    SPU_TRAP(aligned, kIopSpuTrapGeneric);
                const uint32_t old = (pendingLoadReg != 0u && pendingLoadReg == rt) ? pendingLoadVal : gpr[rt];
                static constexpr uint32_t masks[4]  = {0x00000000u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
                static constexpr uint32_t shifts[4] = {0u, 8u, 16u, 24u};
                const uint32_t lane = addr & 3u;
                SPU_LOAD(rt, (old & masks[lane]) | (mem >> shifts[lane]));
                break;
            }
            case 0x28u: // SB
            {
                const uint32_t addr = gpr[rs] + static_cast<uint32_t>(simm);
                const uint32_t p    = physAddr(addr);
                if (__builtin_expect(p < kIopSpuRamSize, 1))
                    dcWrite8(p, static_cast<uint8_t>(gpr[rt]));
                else if (p >= kIopSpuScratchBase && p < kIopSpuScratchBase + kIopSpuScratchSize)
                {
                    g_scratch[p - kIopSpuScratchBase] = static_cast<uint8_t>(gpr[rt]);
                    g_scratchDirty = 1u;
                }
                else
                    SPU_TRAP(p, kIopSpuTrapGeneric);
                break;
            }
            case 0x29u: // SH
            {
                const uint32_t addr = gpr[rs] + static_cast<uint32_t>(simm);
                if (__builtin_expect((addr & 1u) != 0u, 0))
                    SPU_TRAP(addr, kIopSpuTrapGeneric);
                const uint32_t p = physAddr(addr);
                if (__builtin_expect(p < kIopSpuRamSize, 1))
                    dcWrite16(p, static_cast<uint16_t>(gpr[rt]));
                else if (p >= kIopSpuScratchBase && p < kIopSpuScratchBase + kIopSpuScratchSize)
                {
                    storeLe16(g_scratch + (p - kIopSpuScratchBase), static_cast<uint16_t>(gpr[rt]));
                    g_scratchDirty = 1u;
                }
                else if (p >= kIopSpuSpu2Base && p < kIopSpuSpu2End)
                {
                    SpuIopMmioWrite &e = g_mmioBuf[g_mmioCount++];
                    e.phys        = p;
                    e.val         = gpr[rt] & 0xFFFFu;
                    e.width       = 2u;
                    e.cycleOffset = ranCycles;
                    if (g_mmioCount == kIopSpuMmioBufCap)
                        mmioFull = true;
                }
                else
                    SPU_TRAP(p, kIopSpuTrapGeneric);
                break;
            }
            case 0x2Bu: // SW
            {
                const uint32_t addr = gpr[rs] + static_cast<uint32_t>(simm);
                if (__builtin_expect((addr & 3u) != 0u, 0))
                    SPU_TRAP(addr, kIopSpuTrapGeneric);
                const uint32_t p = physAddr(addr);
                if (__builtin_expect(p < kIopSpuRamSize, 1))
                    dcWrite32(p, gpr[rt]);
                else if (p >= kIopSpuScratchBase && p < kIopSpuScratchBase + kIopSpuScratchSize)
                {
                    storeLe32(g_scratch + (p - kIopSpuScratchBase), gpr[rt]);
                    g_scratchDirty = 1u;
                }
                else if (p == 0x1F801070u)
                {
                    iStat &= gpr[rt];
                }
                else if (p == 0x1F801074u)
                {
                    iMask = gpr[rt];
                    intrMaskWrote = true;
                }
                else if (p == 0x1F801078u)
                {
                    iCtrl = gpr[rt] & 1u;
                    intrCtrlWrote = true;
                }
                else if (p >= kIopSpuSpu2Base && p < kIopSpuSpu2End)
                {
                    SpuIopMmioWrite &e = g_mmioBuf[g_mmioCount++];
                    e.phys        = p;
                    e.val         = gpr[rt];
                    e.width       = 4u;
                    e.cycleOffset = ranCycles;
                    if (g_mmioCount == kIopSpuMmioBufCap)
                        mmioFull = true;
                }
                else
                    SPU_TRAP(p, kIopSpuTrapGeneric);
                break;
            }
            case 0x2Au: // SWL
            {
                const uint32_t addr    = gpr[rs] + static_cast<uint32_t>(simm);
                const uint32_t aligned = physAddr(addr & ~3u);
                const uint32_t val     = gpr[rt];
                const uint32_t lane    = addr & 3u;
                uint32_t old;
                bool inRam = (aligned < kIopSpuRamSize);
                if (inRam)
                    old = dcRead32(aligned);
                else if (aligned >= kIopSpuScratchBase && aligned < kIopSpuScratchBase + kIopSpuScratchSize)
                    old = loadLe32(g_scratch + (aligned - kIopSpuScratchBase));
                else
                    SPU_TRAP(aligned, kIopSpuTrapGeneric);
                static constexpr uint32_t masks[4]  = {0xFFFFFF00u, 0xFFFF0000u, 0xFF000000u, 0x00000000u};
                static constexpr uint32_t shifts[4] = {24u, 16u, 8u, 0u};
                const uint32_t res = (old & masks[lane]) | (val >> shifts[lane]);
                if (inRam)
                    dcWrite32(aligned, res);
                else
                {
                    storeLe32(g_scratch + (aligned - kIopSpuScratchBase), res);
                    g_scratchDirty = 1u;
                }
                break;
            }
            case 0x2Eu: // SWR
            {
                const uint32_t addr    = gpr[rs] + static_cast<uint32_t>(simm);
                const uint32_t aligned = physAddr(addr & ~3u);
                const uint32_t val     = gpr[rt];
                const uint32_t lane    = addr & 3u;
                uint32_t old;
                bool inRam = (aligned < kIopSpuRamSize);
                if (inRam)
                    old = dcRead32(aligned);
                else if (aligned >= kIopSpuScratchBase && aligned < kIopSpuScratchBase + kIopSpuScratchSize)
                    old = loadLe32(g_scratch + (aligned - kIopSpuScratchBase));
                else
                    SPU_TRAP(aligned, kIopSpuTrapGeneric);
                static constexpr uint32_t masks[4]  = {0x00000000u, 0x000000FFu, 0x0000FFFFu, 0x00FFFFFFu};
                static constexpr uint32_t shifts[4] = {0u, 8u, 16u, 24u};
                const uint32_t res = (old & masks[lane]) | (val << shifts[lane]);
                if (inRam)
                    dcWrite32(aligned, res);
                else
                {
                    storeLe32(g_scratch + (aligned - kIopSpuScratchBase), res);
                    g_scratchDirty = 1u;
                }
                break;
            }
            default: // COP0 (0x10) or reserved -> trap cleanly to PPU
                SPU_TRAP(phys, kIopSpuTrapGeneric);
            }

#undef SPU_TRAP
#undef SPU_BRANCH
#undef SPU_LOAD
#undef SPU_WRITE

            // Commit pending load delay slot (cancelled if overwritten by this instruction).
            if (pendingLoadReg != 0u)
            {
                if (__builtin_expect(pendingLoadReg != writtenReg, 1))
                    gpr[pendingLoadReg] = pendingLoadVal;
            }
            pendingLoadReg = scheduledReg;
            pendingLoadVal = scheduledVal;

            // Branchless delay-slot PC/branch state update.
            const uint32_t delayMask = -wasDelay;
            pc = (priorTarget & delayMask) | (nextPc & ~delayMask);
            branchPending = newBranch & (wasDelay ^ 1u);
            branchTarget = newBranchTgt;

            ++ranCycles;
            --stepsLeft;
            if (__builtin_expect((stepsLeft & 63u) == 0u, 0))
                sampledPc = pc;

            if (__builtin_expect(intrCtrlWrote && checkIntrBrk && iCtrl != 0u, 0))
            {
                stopReason = kIopSpuStopIntrEnabled;
                break;
            }
            if (__builtin_expect((intrCtrlWrote || intrMaskWrote) && canHwIrq && iCtrl != 0u && (iStat & iMask) != 0u, 0))
            {
                stopReason = kIopSpuStopHardwareInterrupt;
                break;
            }
            if (__builtin_expect(mmioFull, 0))
            {
                stopReason = kIopSpuStopMmioBufFull;
                break;
            }
            if (__builtin_expect(stepsLeft == 0u, 0))
            {
                stopReason = kIopSpuStopBudgetReached;
                break;
            }

            if (__builtin_expect(wasDelay != 0u, 0))
            {
                phys = physAddr(pc);
                if (__builtin_expect(phys >= kIopSpuRamSize, 0))
                {
                    stopReason = (pc == kIopSpuThreadSentinel || pc == kIopSpuCallSentinel)
                                     ? kIopSpuStopSentinel
                                     : kIopSpuStopOutOfRam;
                    break;
                }
                if (__builtin_expect((phys & 3u) != 0u, 0))
                {
                    stopReason = kIopSpuStopTrapInstruction;
                    trapPhys   = phys;
                    break;
                }
            }
            else
            {
                phys += 4u;
                if (__builtin_expect(phys >= kIopSpuRamSize, 0))
                {
                    stopReason = kIopSpuStopOutOfRam;
                    break;
                }
            }
        }

    finish_slice:
        // If we are returning to PPU with buffered SPU2 MMIO writes or a non-SPU2-read trap,
        // PPU is guaranteed to call flushIopSpuDcache() immediately upon receiving this reply!
        // Piggybacking dcFlush(false) right here eliminates a FULL PPU->SPE->PPU LV2 event
        // round-trip on every single SPU2 MMIO write burst and every trap instruction!
        if (__builtin_expect(g_dcAnyDirty != 0u &&
                             (g_mmioCount != 0u ||
                              stopReason == kIopSpuStopTrapInstruction ||
                              stopReason == kIopSpuStopHardwareInterrupt), 0))
        {
            dcFlush(false);
        }

        // DMA modified scratchpad and buffered SPU2 MMIO writes BEFORE fenced reply put.
        if (__builtin_expect(g_scratchDirty != 0u, 0))
        {
            mfc_put(g_scratch, g_lsInit.scratchEa, sizeof(g_scratch), kTagReply, 0, 0);
        }
        if (__builtin_expect(g_mmioCount != 0u, 0))
        {
            mfc_put(g_mmioBuf, g_lsInit.mmioBufEa, g_mmioCount * sizeof(SpuIopMmioWrite), kTagReply, 0, 0);
        }

        g_lsReply.readyMagic     = kIopSpuReadyMagic;
        g_lsReply.seqAck         = g_lsReq.seq;
        g_lsReply.stopReason     = stopReason;
        g_lsReply.ranCycles      = ranCycles;
        std::memcpy(g_lsReply.gpr, gpr, sizeof(gpr));
        g_lsReply.hi             = hi;
        g_lsReply.lo             = lo;
        g_lsReply.pc             = pc;
        g_lsReply.sampledPc      = sampledPc;
        g_lsReply.branchPending  = branchPending;
        g_lsReply.branchTarget   = branchTarget;
        g_lsReply.pendingLoadReg = pendingLoadReg;
        g_lsReply.pendingLoadVal = pendingLoadVal;
        g_lsReply.iStat          = iStat;
        g_lsReply.iMask          = iMask;
        g_lsReply.iCtrl          = iCtrl;
        g_lsReply.mmioWriteCount = g_mmioCount;
        g_lsReply.scratchDirty   = g_scratchDirty;
        g_lsReply.dcacheDirty    = g_dcAnyDirty;
        g_lsReply.trapPhys       = trapPhys;
        g_lsReply.trapCode       = trapCode;
    }

    static void publishReplyAndSignal() noexcept
    {
        mfc_putf(&g_lsReply,
                 g_ctrlEa + offsetof(SpuIopControlBlock, reply),
                 sizeof(SpuIopReply), kTagReply, 0, 0);
        dmaWaitTag(kTagReply);
        spu_thread_send_event(g_spup, kIopSpuEvtDone, g_lsReq.seq);
    }

} // namespace

// Cell SPU crt1.o passes sysSpuThreadArgument {arg0, arg1, arg2} in $3, $4, $5.
int main(uint64_t arg0, uint64_t /*arg1*/, uint64_t /*arg2*/)
{
    g_ctrlEa = arg0;

    mfc_get(&g_lsInit, g_ctrlEa + offsetof(SpuIopControlBlock, initCfg), sizeof(SpuIopInitConfig), kTagCtrl, 0, 0);
    dmaWaitTag(kTagCtrl);

    g_ramEa = g_lsInit.ramEa;
    g_spup  = static_cast<uint8_t>(g_lsInit.spup);

    icInvalidateAll();
    dcInvalidateOnly();
    std::memset(g_fastImports, 0xFF, sizeof(g_fastImports));
    for (uint32_t i = 0u; i < kIopSpuFastImportCap; ++i)
        g_fastImports[i].kind = kIopFastImpNone;
    std::memset(g_scratch, 0, sizeof(g_scratch));
    std::memset(&g_lsReply, 0, sizeof(g_lsReply));

    // Publish ready handshake to XDR and notify PPU event queue.
    g_lsReply.readyMagic = kIopSpuReadyMagic;
    mfc_putf(&g_lsReply, g_ctrlEa + offsetof(SpuIopControlBlock, reply), sizeof(SpuIopReply), kTagReply, 0, 0);
    dmaWaitTag(kTagReply);
    spu_thread_send_event(g_spup, kIopSpuEvtReady, 0u);

    for (;;)
    {
        // Hardware-stall on Signal 1 (0 EIB bus traffic while idle).
        const uint32_t sig = spu_read_signal1();
        if (__builtin_expect(sig == kIopSpuSigShutdown, 0))
            break;

        mfc_get(&g_lsReq, g_ctrlEa + offsetof(SpuIopControlBlock, req), sizeof(SpuIopRequest), kTagCtrl, 0, 0);
        dmaWaitTag(kTagCtrl);

        switch (g_lsReq.cmd)
        {
        case kIopSpuCmdExecSlice:
            execSlice();
            publishReplyAndSignal();
            break;

        case kIopSpuCmdFlushDirty:
            dcFlush(false);
            g_lsReply.readyMagic  = kIopSpuReadyMagic;
            g_lsReply.seqAck      = g_lsReq.seq;
            g_lsReply.dcacheDirty = 0u;
            publishReplyAndSignal();
            break;

        case kIopSpuCmdInvalidateDcache:
            dcInvalidateOnly();
            g_lastDcEpoch = g_lsReq.dcacheEpoch;
            if ((g_lsReq.flags & kIopSpuFlagInvalidateIcache) != 0u)
            {
                icInvalidateAll();
                g_lastIcEpoch = g_lsReq.icacheEpoch;
            }
            g_lsReply.readyMagic  = kIopSpuReadyMagic;
            g_lsReply.seqAck      = g_lsReq.seq;
            g_lsReply.dcacheDirty = 0u;
            publishReplyAndSignal();
            break;

        case kIopSpuCmdFlushAndInvalidate:
            dcFlush(true);
            g_lastDcEpoch = g_lsReq.dcacheEpoch;
            if ((g_lsReq.flags & kIopSpuFlagInvalidateIcache) != 0u)
            {
                icInvalidateAll();
                g_lastIcEpoch = g_lsReq.icacheEpoch;
            }
            g_lsReply.readyMagic  = kIopSpuReadyMagic;
            g_lsReply.seqAck      = g_lsReq.seq;
            g_lsReply.dcacheDirty = 0u;
            publishReplyAndSignal();
            break;

        case kIopSpuCmdUpdateRamEa:
            dcFlush(true);
            icInvalidateAll();
            g_ramEa       = g_lsReq.newRamEa;
            g_lastDcEpoch = g_lsReq.dcacheEpoch;
            g_lastIcEpoch = g_lsReq.icacheEpoch;
            g_lsReply.readyMagic  = kIopSpuReadyMagic;
            g_lsReply.seqAck      = g_lsReq.seq;
            g_lsReply.dcacheDirty = 0u;
            publishReplyAndSignal();
            break;

        default:
            g_lsReply.readyMagic  = kIopSpuReadyMagic;
            g_lsReply.seqAck      = g_lsReq.seq;
            g_lsReply.dcacheDirty = g_dcAnyDirty;
            publishReplyAndSignal();
            break;
        }
    }

    // Flush any remaining dirty D-cache lines before exiting cleanly.
    dcFlush(false);
    spu_thread_exit(0);
    return 0;
}
