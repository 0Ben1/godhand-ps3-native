// Cell SPU (SPE 1) Asynchronous SPU2 Audio Synthesizer for God Hand PS3 Port.
//
// Compiled with spu-g++ 9.5.0 (-O3 -fno-exceptions -fno-rtti -mdual-nops).
// Architecture:
//   - Big-Endian 32-bit Cell SPU, 256 KiB Local Store, 128 x 128-bit SIMD registers.
//   - 4-way set-associative 64 KiB write-back software cache (128 sets x 4 ways x 128 B)
//     backing the 2 MiB XDR SPU2 RAM (m_ram) with 4-insn SIMD tag lookup.
//   - Exact 2-core x 24-voice PS2 SPU2 synthesis matching iop_spu2.cpp bit-for-bit:
//       * ADPCM 28-sample block decoding (1 cache lookup per block)
//       * SIMD 4-tap Gaussian interpolation (spu_mulo + spu_rlmaska)
//       * Pure 32-bit bit-exact ADSR envelope stepping
//       * AutoDMA (ADMA) LE16->BE16 SIMD byte-swap via spu_shuffle (0 __bswap calls)
//       * SIMD 39-tap half-band FIR reverb (spu_madd on mirrored history buffer)
//   - Lock-free PPU -> SPE 1 command ring (2048 x 16 B) & ADMA block ring (128 x 1 KiB),
//     double-buffered fenced MFC output to 16384-frame PCM ring (SPE 1 -> PPU).

#include <spu_intrinsics.h>
#include <spu_mfcio.h>
#include <sys/spu_event.h>
#include <sys/spu_thread.h>

#include <cstdint>
#include <cstring>

#include "spu_spu2_shared.h"

using namespace ps3::spu2;

namespace
{
    // =========================================================================
    // MFC DMA Tags
    // =========================================================================
    constexpr uint32_t kTagCtrl     = 0u;
    constexpr uint32_t kTagCmd      = 1u;
    constexpr uint32_t kTagAdma     = 2u;
    constexpr uint32_t kTagRamGet   = 3u;
    constexpr uint32_t kTagRamEvict = 4u;
    constexpr uint32_t kTagRamPut   = 5u;
    constexpr uint32_t kTagPcm0     = 6u;
    constexpr uint32_t kTagPcm1     = 7u;
    constexpr uint32_t kTagSync     = 8u;

    // =========================================================================
    // SPU2 Hardware Register Constants (exact match to iop_spu2.cpp)
    // =========================================================================
    constexpr uint32_t kCoreStride          = 0x400u;
    constexpr uint32_t kSharedBase          = 0x760u;
    constexpr uint32_t kVoiceParamsEnd      = 0x180u;
    constexpr uint32_t kVoiceAddressBase    = 0x1C0u;
    constexpr uint32_t kVoiceAddressStride  = 0xCu;
    constexpr uint32_t kVoiceAddressEnd     = kVoiceAddressBase + kSpu2Voices * kVoiceAddressStride;
    constexpr uint32_t kKeyOn0              = 0x1A0u;
    constexpr uint32_t kKeyOn1              = 0x1A2u;
    constexpr uint32_t kKeyOff0             = 0x1A4u;
    constexpr uint32_t kKeyOff1             = 0x1A6u;
    constexpr uint32_t kTransferAddressHigh = 0x1A8u;
    constexpr uint32_t kTransferAddressLow  = 0x1AAu;
    constexpr uint32_t kTransferData        = 0x1ACu;
    constexpr uint32_t kAutoDma             = 0x1B0u;
    constexpr uint32_t kEndFlags0           = 0x340u;
    constexpr uint32_t kEndFlags1           = 0x342u;

    constexpr uint32_t kParamPitch          = 2u;
    constexpr uint32_t kParamAdsr1          = 3u;
    constexpr uint32_t kParamAdsr2          = 4u;
    constexpr uint32_t kParamEnvelope       = 5u;

    constexpr uint32_t kAddressMask         = 0xFFFFFu;
    constexpr uint8_t  kLoopEnd             = 0x1u;
    constexpr uint8_t  kLoopRepeat          = 0x2u;
    constexpr uint8_t  kLoopStart           = 0x4u;
    constexpr uint32_t kSamplesPerBlock     = 28u;
    constexpr int32_t  kPitchStep           = 4096;
    constexpr int32_t  kMaxPitch            = 0x3FFF;
    constexpr int32_t  kEnvelopeMax         = 0x7FFFFFFF;

    constexpr uint8_t  kPhaseOff            = 0u;
    constexpr uint8_t  kPhaseAttack         = 1u;
    constexpr uint8_t  kPhaseDecay          = 2u;
    constexpr uint8_t  kPhaseSustain        = 3u;
    constexpr uint8_t  kPhaseSustainEnd     = 4u;
    constexpr uint8_t  kPhaseRelease        = 5u;

    constexpr int32_t  kInverseExpOffsets[8] = {0, 4, 6, 8, 9, 10, 11, 12};

    // =========================================================================
    // 4-Way Set-Associative 64 KiB Write-Back SPU2 RAM Cache in Local Store
    //   128 sets x 4 ways x 128 B (64 halfwords/line) = 65,536 B
    // =========================================================================
    constexpr uint32_t kCacheSets     = 128u;
    constexpr uint32_t kCacheSetMask  = kCacheSets - 1u;
    constexpr uint32_t kCacheWays     = 4u;
    constexpr uint32_t kCacheLineHws  = 64u;
    constexpr uint32_t kTagValidBit   = 0x80000000u;

    alignas(128) uint16_t  g_cacheData[kCacheSets][kCacheWays][kCacheLineHws];
    alignas(128) vec_uint4 g_cacheTags[kCacheSets];
    alignas(16)  uint8_t   g_cacheDirty[kCacheSets];
    alignas(16)  uint8_t   g_cacheRr[kCacheSets];
    alignas(128) uint16_t  g_evictLine[kCacheLineHws];
    uint32_t               g_evictLineAddr = 0xFFFFFFFFu;

    // =========================================================================
    // Shared Control / Ring Staging Buffers in Local Store
    // =========================================================================
    constexpr uint32_t kCmdBatchCap = 64u;
    constexpr uint32_t kPcmBufCap   = 256u;

    alignas(128) Spu2ProducerState  g_lsProd;
    alignas(128) Spu2ProducerState  g_lsProdBuf[2];
    alignas(128) Spu2ConsumerState  g_lsCons;
    alignas(128) Spu2InitConfig     g_lsInit;
    alignas(128) Spu2StatusSnapshot g_lsSnapshot;
    alignas(128) Spu2Cmd            g_lsCmdBatch[kCmdBatchCap];
    alignas(128) uint32_t           g_lsPcmBuf[2][kPcmBufCap];
    alignas(128) uint8_t            g_lsAdmaRaw[kSpu2AdmaBlockBytes];
    alignas(128) int16_t            g_lsInterpRaw[256][4];
    alignas(128) vec_short8         g_interpVec[256];
    alignas(128) Spu2FullState      g_lsFullState;

    uint64_t g_ctrlEa      = 0ull;
    uint64_t g_ramEa       = 0ull;
    uint32_t g_configFlags = kSpu2CfgReverbEnable | kSpu2CfgAdmaHold;

    uint32_t g_pcmBufSlot  = 0u;
    uint32_t g_pcmBufCount = 0u;
    bool     g_pcmTagBusy[2] = {false, false};

    // =========================================================================
    // SPU2 Engine State in Local Store
    // =========================================================================
    struct Voice
    {
        uint32_t startA;
        uint32_t loopStartA;
        uint32_t nextA;
        uint32_t sampleIndex;
        int32_t  counter;
        int32_t  envelope;
        uint8_t  loopFlags;
        uint8_t  manualLoop;
        uint8_t  phase;
        uint8_t  pad;
    };

    struct Decoder
    {
        int16_t pcm[28];
        int32_t history1;
        int32_t history2;
        int32_t previous;
        int32_t current;
    };

    struct AdmaState
    {
        uint32_t index;
        uint32_t active;
        alignas(16) int16_t left[256];
        alignas(16) int16_t right[256];
    };

    // Mirrored 64-entry circular buffers (144 halfwords = 18 qwords) allow
    // branchless, wrap-free SIMD 39-tap half-band FIR via 5x spu_madd!
    struct ReverbState
    {
        alignas(16) int16_t in[2][144];
        alignas(16) int16_t out[2][144];
        uint32_t current;
        uint32_t frame;
    };

    struct ReverbParams
    {
        uint32_t esa;
        uint32_t end;
        uint32_t size;
        uint32_t valid;
        uint32_t write;
        int32_t  vIIR;
        int32_t  vC1;
        int32_t  vC2;
        int32_t  vC3;
        int32_t  vC4;
        int32_t  vWALL;
        int32_t  vAPF1;
        int32_t  vAPF2;
        int32_t  vIN[2];
        uint32_t sameDst[2];
        uint32_t sameSrc[2];
        uint32_t diffDst[2];
        uint32_t diffSrc[2];
        uint32_t comb1[2];
        uint32_t comb2[2];
        uint32_t comb3[2];
        uint32_t comb4[2];
        uint32_t apf1Dst[2];
        uint32_t apf1Src[2];
        uint32_t apf2Dst[2];
        uint32_t apf2Src[2];
    };

    alignas(16) uint16_t    g_regs[kSpu2RegHalfwords];
    alignas(16) Voice       g_voices[kSpu2Cores][kSpu2Voices];
    alignas(16) Decoder     g_decoders[kSpu2Cores][kSpu2Voices];
    alignas(16) vec_short8  g_interpHist[kSpu2Cores][kSpu2Voices]; // odd lanes 1,3,5,7 = h0,h1,h2,h3
    alignas(16) uint32_t    g_endx[kSpu2Cores];
    alignas(16) uint32_t    g_transferAddress[kSpu2Cores];
    alignas(16) AdmaState   g_adma[kSpu2Cores];
    alignas(16) ReverbState g_reverb[kSpu2Cores];

    // =========================================================================
    // SIMD Constants
    // =========================================================================
    static constexpr vec_uchar16 kSwap16 = {
        1, 0,  3, 2,  5, 4,  7, 6,  9, 8,  11, 10,  13, 12,  15, 14
    };

    // Shift left by 0, 4, 8, or 12 bytes across two consecutive vec_short8 qwords
    // so odd halfword lanes align directly with 20 FIR taps [p-38, p-36, ..., p-0].
    alignas(16) static constexpr vec_uchar16 kFirShiftPerm[4] = {
        { 0, 1,  2, 3,  4, 5,  6, 7,  8, 9, 10,11, 12,13, 14,15},
        { 4, 5,  6, 7,  8, 9, 10,11, 12,13, 14,15, 16,17, 18,19},
        { 8, 9, 10,11, 12,13, 14,15, 16,17, 18,19, 20,21, 22,23},
        {12,13, 14,15, 16,17, 18,19, 20,21, 22,23, 24,25, 26,27},
    };

    // Push a new int16_t sample (in lane 7 of b, i.e., bytes 30..31) into odd lanes
    // of a={0,h0,0,h1,0,h2,0,h3} -> {0,h1,0,h2,0,h3,0,newS}.
    static constexpr vec_uchar16 kPushHistPerm = {
        0x80, 0x80,  6,  7,
        0x80, 0x80, 10, 11,
        0x80, 0x80, 14, 15,
        0x80, 0x80, 30, 31
    };

    static constexpr vec_short8 kFirCoef0 = {0,    -1, 0,     2, 0,   -10, 0,    35};
    static constexpr vec_short8 kFirCoef1 = {0,  -103, 0,   266, 0,  -616, 0,  1332};
    static constexpr vec_short8 kFirCoef2 = {0, -2960, 0, 10246, 0, 10246, 0, -2960};
    static constexpr vec_short8 kFirCoef3 = {0,  1332, 0,  -616, 0,   266, 0,  -103};
    static constexpr vec_short8 kFirCoef4 = {0,    35, 0,   -10, 0,     2, 0,    -1};

    // =========================================================================
    // Low-Level MFC Wait & Scalar Helpers
    // =========================================================================
    static inline __attribute__((always_inline)) void dmaWaitTag(uint32_t tag) noexcept
    {
        mfc_write_tag_mask(1u << tag);
        mfc_read_tag_status_all();
    }

    static inline __attribute__((always_inline)) void dmaWaitMask(uint32_t mask) noexcept
    {
        mfc_write_tag_mask(mask);
        mfc_read_tag_status_all();
    }

    static inline __attribute__((always_inline)) void fetchConsumerState() noexcept
    {
        mfc_get(&g_lsCons, g_ctrlEa + offsetof(Spu2ControlBlock, consumer), sizeof(Spu2ConsumerState), kTagCtrl, 0, 0);
        dmaWaitTag(kTagCtrl);
    }

    static inline __attribute__((always_inline)) void waitAllPcmDmas() noexcept
    {
        uint32_t mask = 0u;
        if (g_pcmTagBusy[0]) { mask |= (1u << kTagPcm0); g_pcmTagBusy[0] = false; }
        if (g_pcmTagBusy[1]) { mask |= (1u << kTagPcm1); g_pcmTagBusy[1] = false; }
        if (mask != 0u)
            dmaWaitMask(mask);
    }

    static inline __attribute__((always_inline)) uint16_t &reg(uint32_t offset) noexcept
    {
        return g_regs[(offset & 0x7FEu) >> 1u];
    }

    static inline __attribute__((always_inline)) int32_t volume(uint16_t value) noexcept
    {
        if (value & 0x8000u)
            return 0;
        return static_cast<int16_t>(value << 1u);
    }

    static inline __attribute__((always_inline)) int32_t scale(int32_t sample, int32_t gain) noexcept
    {
        return (sample * gain) >> 15;
    }

    static inline __attribute__((always_inline)) int32_t saturate(int32_t sample) noexcept
    {
        if (sample > 32767) return 32767;
        if (sample < -32768) return -32768;
        return sample;
    }

    static inline __attribute__((always_inline)) bool autoDma(uint32_t core) noexcept
    {
        return (reg(core * kCoreStride + kAutoDma) & (core + 1u)) != 0u;
    }

    static inline __attribute__((always_inline)) vec_short8 makeHistVec(int16_t h0, int16_t h1, int16_t h2, int16_t h3) noexcept
    {
        const vec_short8 v = {0, h0, 0, h1, 0, h2, 0, h3};
        return v;
    }

    static inline __attribute__((always_inline)) void extractHistVec(vec_short8 v, int16_t out[4]) noexcept
    {
        out[0] = spu_extract(v, 1);
        out[1] = spu_extract(v, 3);
        out[2] = spu_extract(v, 5);
        out[3] = spu_extract(v, 7);
    }

    // =========================================================================
    // 4-Way Set-Associative 64 KiB Write-Back SPU2 RAM Cache
    // =========================================================================
    static void ramCacheInvalidateOnly() noexcept
    {
        if (g_evictLineAddr != 0xFFFFFFFFu)
        {
            dmaWaitTag(kTagRamEvict);
            g_evictLineAddr = 0xFFFFFFFFu;
        }
        const vec_uint4 zero = spu_splats(0u);
        for (uint32_t s = 0u; s < kCacheSets; ++s)
        {
            g_cacheTags[s]  = zero;
            g_cacheDirty[s] = 0u;
            g_cacheRr[s]    = 0u;
        }
    }

    static void ramCacheFlush(bool invalidate) noexcept
    {
        if (g_evictLineAddr != 0xFFFFFFFFu)
        {
            dmaWaitTag(kTagRamEvict);
            g_evictLineAddr = 0xFFFFFFFFu;
        }
        uint32_t inFlight = 0u;
        for (uint32_t s = 0u; s < kCacheSets; ++s)
        {
            uint8_t dirty = g_cacheDirty[s];
            if (dirty == 0u)
                continue;
            const vec_uint4 tags = g_cacheTags[s];
            for (uint32_t w = 0u; w < kCacheWays; ++w)
            {
                if ((dirty & (1u << w)) == 0u)
                    continue;
                const uint32_t tag = spu_extract(tags, static_cast<int>(w)) & 0x7FFFFFFFu;
                const uint32_t lineAddr = (tag << 7u) | s;
                mfc_put(g_cacheData[s][w],
                        g_ramEa + static_cast<uint64_t>(lineAddr) * 128ull,
                        128u, kTagRamPut, 0, 0);
                if (++inFlight == 8u)
                {
                    dmaWaitTag(kTagRamPut);
                    inFlight = 0u;
                }
            }
            g_cacheDirty[s] = 0u;
        }
        if (inFlight != 0u)
            dmaWaitTag(kTagRamPut);

        if (invalidate)
        {
            const vec_uint4 zero = spu_splats(0u);
            for (uint32_t s = 0u; s < kCacheSets; ++s)
            {
                g_cacheTags[s] = zero;
                g_cacheRr[s]   = 0u;
            }
        }
    }

    [[gnu::noinline]]
    static uint16_t *ramCacheMissSlow(uint32_t lineAddr, uint32_t setIdx, uint32_t tag, bool markDirty) noexcept
    {
        const uint32_t way = g_cacheRr[setIdx] & 3u;
        g_cacheRr[setIdx] = static_cast<uint8_t>((way + 1u) & 3u);

        uint16_t *const linePtr = g_cacheData[setIdx][way];

        if ((g_cacheDirty[setIdx] & (1u << way)) != 0u)
        {
            if (g_evictLineAddr != 0xFFFFFFFFu)
                dmaWaitTag(kTagRamEvict);

            const vec_uchar16 *src = reinterpret_cast<const vec_uchar16 *>(linePtr);
            vec_uchar16 *dst = reinterpret_cast<vec_uchar16 *>(g_evictLine);
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
            dst[4] = src[4]; dst[5] = src[5]; dst[6] = src[6]; dst[7] = src[7];

            const uint32_t oldTag = spu_extract(g_cacheTags[setIdx], static_cast<int>(way)) & 0x7FFFFFFFu;
            const uint32_t oldLineAddr = (oldTag << 7u) | setIdx;
            g_evictLineAddr = oldLineAddr;
            g_cacheDirty[setIdx] &= static_cast<uint8_t>(~(1u << way));

            mfc_put(g_evictLine,
                    g_ramEa + static_cast<uint64_t>(oldLineAddr) * 128ull,
                    128u, kTagRamEvict, 0, 0);
        }

        // Guard against re-reading a line that is currently being written back from g_evictLine.
        if (__builtin_expect(lineAddr == g_evictLineAddr, 0))
        {
            dmaWaitTag(kTagRamEvict);
            g_evictLineAddr = 0xFFFFFFFFu;
        }

        mfc_get(linePtr,
                g_ramEa + static_cast<uint64_t>(lineAddr) * 128ull,
                128u, kTagRamGet, 0, 0);
        dmaWaitTag(kTagRamGet);

        g_cacheTags[setIdx] = spu_insert(tag | kTagValidBit, g_cacheTags[setIdx], static_cast<int>(way));
        if (markDirty)
            g_cacheDirty[setIdx] |= static_cast<uint8_t>(1u << way);
        return linePtr;
    }

    static inline __attribute__((always_inline)) uint16_t *ramCacheLookupLine(uint32_t hwAddr, bool markDirty) noexcept
    {
        const uint32_t lineAddr = hwAddr >> 6u;
        const uint32_t setIdx   = lineAddr & kCacheSetMask;
        const uint32_t tag      = lineAddr >> 7u;
        const vec_uint4 vMatch  = spu_cmpeq(g_cacheTags[setIdx], spu_splats(tag | kTagValidBit));
        const uint32_t  gMask   = spu_extract(spu_gather(vMatch), 0);
        if (__builtin_expect(gMask != 0u, 1))
        {
            const uint32_t way = spu_extract(spu_cntlz(spu_splats(gMask)), 0) - 28u;
            if (markDirty)
                g_cacheDirty[setIdx] |= static_cast<uint8_t>(1u << way);
            return g_cacheData[setIdx][way];
        }
        return ramCacheMissSlow(lineAddr, setIdx, tag, markDirty);
    }

    static inline __attribute__((always_inline)) uint16_t ramRead16(uint32_t hwAddr) noexcept
    {
        const uint16_t *const line = ramCacheLookupLine(hwAddr, false);
        return line[hwAddr & 63u];
    }

    static inline __attribute__((always_inline)) void ramWrite16(uint32_t hwAddr, uint16_t value) noexcept
    {
        uint16_t *const line = ramCacheLookupLine(hwAddr, true);
        line[hwAddr & 63u] = value;
    }

    // =========================================================================
    // Double-Buffered Fenced PCM Ring Producer (16-Byte Aligned Multiples of 4 Frames)
    // =========================================================================
    static void flushPcmFrames() noexcept
    {
        const uint32_t flushCount = g_pcmBufCount & ~3u;
        if (flushCount == 0u)
            return;

        // Backpressure if XDR PCM ring (16384 frames = 341 ms) is full.
        while ((g_lsProd.pcmWriteIdx - g_lsCons.pcmReadIdx) + flushCount > kSpu2PcmRingFrames)
        {
            fetchConsumerState();
            if (__builtin_expect(g_lsCons.shutdownReq != 0u, 0))
                return;
            for (volatile uint32_t d = 0u; d < 48u; ++d) {}
        }

        const uint32_t curSlot  = g_pcmBufSlot;
        const uint32_t nextSlot = curSlot ^ 1u;
        const uint32_t curTag   = (curSlot == 0u) ? kTagPcm0 : kTagPcm1;
        const uint32_t nextTag  = (nextSlot == 0u) ? kTagPcm0 : kTagPcm1;

        // Ensure the prior buffer's DMA (and its producer.pcmWriteIdx update) completed
        // BEFORE we either publish a newer pcmWriteIdx or reuse nextSlot!
        if (g_pcmTagBusy[nextSlot])
        {
            dmaWaitTag(nextTag);
            g_pcmTagBusy[nextSlot] = false;
        }

        const uint32_t ringPos    = g_lsProd.pcmWriteIdx & kSpu2PcmRingMask;
        const uint32_t availWrap  = kSpu2PcmRingFrames - ringPos;
        const uint32_t firstPart  = (flushCount <= availWrap) ? flushCount : availWrap;
        const uint32_t secondPart = flushCount - firstPart;

        mfc_put(g_lsPcmBuf[curSlot],
                g_lsInit.pcmRingEa + static_cast<uint64_t>(ringPos) * 4ull,
                firstPart * 4u, curTag, 0, 0);
        if (__builtin_expect(secondPart != 0u, 0))
        {
            mfc_put(g_lsPcmBuf[curSlot] + firstPart,
                    g_lsInit.pcmRingEa,
                    secondPart * 4u, curTag, 0, 0);
        }

        g_lsProd.pcmWriteIdx += flushCount;
        g_lsProdBuf[curSlot] = g_lsProd;
        mfc_putf(&g_lsProdBuf[curSlot],
                 g_ctrlEa + offsetof(Spu2ControlBlock, producer),
                 sizeof(Spu2ProducerState), curTag, 0, 0);
        g_pcmTagBusy[curSlot] = true;

        // Carry 0..3 tail frames into nextSlot so zero frames are dropped or delayed.
        const uint32_t rem = g_pcmBufCount - flushCount;
        for (uint32_t i = 0u; i < rem; ++i)
            g_lsPcmBuf[nextSlot][i] = g_lsPcmBuf[curSlot][flushCount + i];

        g_pcmBufSlot  = nextSlot;
        g_pcmBufCount = rem;
    }

    static inline __attribute__((always_inline)) void emitPcmFrames(const int32_t *outL, const int32_t *outR, uint32_t count) noexcept
    {
        uint32_t idx = 0u;
        while (idx < count)
        {
            const uint32_t space = kPcmBufCap - g_pcmBufCount;
            const uint32_t rem   = count - idx;
            const uint32_t take  = (rem < space) ? rem : space;
            uint32_t *const dst  = g_lsPcmBuf[g_pcmBufSlot] + g_pcmBufCount;
            for (uint32_t i = 0u; i < take; ++i)
            {
                const uint32_t l = static_cast<uint16_t>(static_cast<int16_t>(outL[idx + i]));
                const uint32_t r = static_cast<uint16_t>(static_cast<int16_t>(outR[idx + i]));
                dst[i] = (l << 16u) | r;
            }
            idx += take;
            g_pcmBufCount += take;
            if (g_pcmBufCount == kPcmBufCap)
                flushPcmFrames();
        }
    }

    // =========================================================================
    // Pure 32-Bit Bit-Exact ADSR Envelope & ADPCM Decode
    // =========================================================================
    static inline __attribute__((always_inline)) int32_t envelopeRate32(int32_t index) noexcept
    {
        const int32_t shift = index >> 2;
        const int32_t base  = (index & 3) + 4;
        if (shift < 0)
        {
            if (shift <= -3)
                return 0;
            return base >> (-shift);
        }
        if (shift >= 28)
            return 0x3FFFFFFF;
        return base << shift;
    }

    static inline __attribute__((always_inline)) void stepEnvelopeFast(int32_t &env, uint8_t &phase, uint16_t adsr1, uint16_t adsr2) noexcept
    {
        if (__builtin_expect(phase == kPhaseSustainEnd, 1))
        {
            env = (adsr2 & 0x4000u) ? 0 : kEnvelopeMax;
            return;
        }
        int32_t value = env;
        const int32_t expOffset = kInverseExpOffsets[(value >> 28) & 7];
        switch (phase)
        {
        case kPhaseSustain:
        {
            const bool sustainExp  = (adsr2 & 0x8000u) != 0u;
            const bool sustainDown = (adsr2 & 0x4000u) != 0u;
            const int32_t sustainRate = (adsr2 >> 6) & 0x7F;
            if (sustainDown)
            {
                const int32_t rate = sustainExp
                    ? envelopeRate32((sustainRate ^ 0x7F) - 0x1B + expOffset)
                    : envelopeRate32((sustainRate ^ 0x7F) - 0xF);
                value -= rate;
                if (value <= 0)
                {
                    value = 0;
                    phase = kPhaseSustainEnd;
                }
            }
            else
            {
                const int32_t rate = envelopeRate32((sustainRate ^ 0x7F) - ((sustainExp && value >= 0x60000000) ? 0x18 : 0x10));
                const uint32_t sum = static_cast<uint32_t>(value) + static_cast<uint32_t>(rate);
                if (sum >= static_cast<uint32_t>(kEnvelopeMax))
                {
                    value = kEnvelopeMax;
                    phase = kPhaseSustainEnd;
                }
                else
                {
                    value = static_cast<int32_t>(sum);
                }
            }
            break;
        }
        case kPhaseAttack:
        {
            if (value >= kEnvelopeMax)
            {
                phase = kPhaseDecay;
                break;
            }
            const bool attackExp = (adsr1 & 0x8000u) != 0u;
            const int32_t attackRate = (adsr1 >> 8) & 0x7F;
            const int32_t rate = envelopeRate32((attackRate ^ 0x7F) - ((attackExp && value >= 0x60000000) ? 0x18 : 0x10));
            const uint32_t sum = static_cast<uint32_t>(value) + static_cast<uint32_t>(rate);
            if (sum >= static_cast<uint32_t>(kEnvelopeMax))
            {
                value = kEnvelopeMax;
                phase = kPhaseDecay;
            }
            else
            {
                value = static_cast<int32_t>(sum);
            }
            break;
        }
        case kPhaseDecay:
        {
            const int32_t decayRate    = (adsr1 >> 4) & 0xF;
            const int32_t sustainLevel = adsr1 & 0xF;
            value -= envelopeRate32(((decayRate ^ 0x1F) * 4) - 0x18 + expOffset);
            const int32_t level = (sustainLevel == 0xF) ? kEnvelopeMax : ((sustainLevel + 1) << 27);
            if (value <= level)
            {
                if (value < 0)
                    value = 0;
                phase = kPhaseSustain;
            }
            break;
        }
        case kPhaseRelease:
        {
            const bool releaseExp = (adsr2 & 0x20u) != 0u;
            const int32_t releaseRate = adsr2 & 0x1F;
            const int32_t rate = releaseExp
                ? envelopeRate32(((releaseRate ^ 0x1F) * 4) - 0x18 + expOffset)
                : envelopeRate32(((releaseRate ^ 0x1F) * 4) - 0xC);
            value -= rate;
            if (value <= 0)
            {
                value = 0;
                phase = kPhaseOff;
            }
            break;
        }
        default:
            value = 0;
            break;
        }
        env = value;
    }

    static inline void decodeBlock(Decoder &decoder, const uint16_t *blk) noexcept
    {
        static constexpr int32_t kFirst[5]  = {0, 60, 115, 98, 122};
        static constexpr int32_t kSecond[5] = {0, 0, -52, -55, -60};

        const uint16_t header    = blk[0];
        const uint32_t predictor = (header >> 4u) & 0xFu;
        const int32_t  c1        = (predictor < 5u) ? kFirst[predictor] : 0;
        const int32_t  c2        = (predictor < 5u) ? kSecond[predictor] : 0;
        const uint32_t shift     = header & 0xFu;

        int32_t h1 = decoder.history1;
        int32_t h2 = decoder.history2;
        int16_t *const pcm = decoder.pcm;

        for (uint32_t word = 0u; word < 7u; ++word)
        {
            uint32_t packed = blk[1u + word];
            for (uint32_t n = 0u; n < 4u; ++n)
            {
                const int32_t signedScaled = static_cast<int16_t>((packed & 0xFu) << 12u);
                packed >>= 4u;
                const int32_t raw      = signedScaled >> shift;
                const int32_t filtered = raw + ((h1 * c1 + h2 * c2 + 32) >> 6);
                const int32_t decoded  = saturate(filtered);
                pcm[word * 4u + n] = static_cast<int16_t>(decoded);
                h2 = h1;
                h1 = decoded;
            }
        }
        decoder.history1 = h1;
        decoder.history2 = h2;
    }

    // =========================================================================
    // SIMD 39-Tap Half-Band FIR (5x spu_madd on mirrored odd-index buffer)
    // =========================================================================
    static inline __attribute__((always_inline)) int32_t reverbFirEvenSimd(const int16_t *hMirrored, uint32_t oddPos) noexcept
    {
        // oddPos is odd in [1..63]; p = oddPos + 64 is odd in [65..127]; p - 38 is odd in [27..89].
        const uint32_t startIdx = oddPos + 26u; // (oddPos + 64) - 38
        const uint32_t baseQ    = startIdx >> 3u;
        const uint32_t phase    = (startIdx & 7u) >> 1u; // 0, 1, 2, or 3

        const vec_short8 *const q = reinterpret_cast<const vec_short8 *>(hMirrored) + baseQ;
        const vec_uchar16 perm = kFirShiftPerm[phase];

        const vec_short8 q0 = q[0];
        const vec_short8 q1 = q[1];
        const vec_short8 q2 = q[2];
        const vec_short8 q3 = q[3];
        const vec_short8 q4 = q[4];
        const vec_short8 q5 = q[5];

        const vec_short8 v0 = spu_shuffle(q0, q1, perm);
        const vec_short8 v1 = spu_shuffle(q1, q2, perm);
        const vec_short8 v2 = spu_shuffle(q2, q3, perm);
        const vec_short8 v3 = spu_shuffle(q3, q4, perm);
        const vec_short8 v4 = spu_shuffle(q4, q5, perm);

        vec_int4 acc = spu_mulo(v0, kFirCoef0);
        acc = spu_madd(v1, kFirCoef1, acc);
        acc = spu_madd(v2, kFirCoef2, acc);
        acc = spu_madd(v3, kFirCoef3, acc);
        acc = spu_madd(v4, kFirCoef4, acc);

        acc = spu_add(acc, spu_rlqwbyte(acc, 8));
        acc = spu_add(acc, spu_rlqwbyte(acc, 4));
        return spu_extract(acc, 0);
    }

    static uint32_t wrapReverbSlowPos(uint32_t a, uint32_t size) noexcept
    {
        return a % size;
    }

    static uint32_t wrapReverbSlowNeg(int32_t a, uint32_t size) noexcept
    {
        const int32_t s = static_cast<int32_t>(size);
        int32_t r = a % s;
        if (r < 0)
            r += s;
        return static_cast<uint32_t>(r);
    }

    static void loadReverbParams(uint32_t core, ReverbParams &rp) noexcept
    {
        const uint32_t base   = core * kCoreStride;
        const uint32_t shared = kSharedBase + core * 0x28u;
        auto pair = [base](uint32_t offset) noexcept -> uint32_t {
            return ((static_cast<uint32_t>(reg(base + offset)) & 0xFu) << 16u) | reg(base + offset + 2u);
        };
        const uint32_t esa = pair(0x2E0u);
        const uint32_t end = ((static_cast<uint32_t>(reg(base + 0x33Cu)) & 0xFu) << 16u) | 0xFFFFu;
        rp.esa   = esa;
        rp.end   = end;
        rp.valid = (esa <= end) ? 1u : 0u;
        if (!rp.valid)
            return;
        const uint32_t size = end - esa + 1u;
        rp.size  = size;
        rp.write = (reg(base + 0x19Au) & 0x80u) ? 1u : 0u;

        auto vol = [shared](uint32_t offset) noexcept -> int32_t {
            return static_cast<int16_t>(reg(shared + offset));
        };
        rp.vIIR   = vol(0x14u);
        rp.vC1    = vol(0x16u);
        rp.vC2    = vol(0x18u);
        rp.vC3    = vol(0x1Au);
        rp.vC4    = vol(0x1Cu);
        rp.vWALL  = vol(0x1Eu);
        rp.vAPF1  = vol(0x20u);
        rp.vAPF2  = vol(0x22u);
        rp.vIN[0] = vol(0x24u);
        rp.vIN[1] = vol(0x26u);

        auto areg = [&](uint32_t index) noexcept -> uint32_t { return pair(0x2E4u + 4u * index); };
        auto modPos = [size](uint32_t v) noexcept -> uint32_t {
            if (__builtin_expect(v < size, 1))
                return v;
            const uint32_t sub = v - size;
            return (sub < size) ? sub : wrapReverbSlowPos(sub, size);
        };
        auto modSigned = [size](int32_t v) noexcept -> uint32_t {
            if (v < 0)
            {
                const int32_t a = v + static_cast<int32_t>(size);
                return (a >= 0) ? static_cast<uint32_t>(a) : wrapReverbSlowNeg(a, size);
            }
            if (__builtin_expect(static_cast<uint32_t>(v) < size, 1))
                return static_cast<uint32_t>(v);
            const uint32_t sub = static_cast<uint32_t>(v) - size;
            return (sub < size) ? sub : wrapReverbSlowPos(sub, size);
        };

        const int32_t apf1Size = static_cast<int32_t>(areg(0u));
        const int32_t apf2Size = static_cast<int32_t>(areg(1u));
        for (uint32_t ch = 0u; ch < 2u; ++ch)
        {
            rp.sameDst[ch] = modPos(areg(2u + ch));
            rp.comb1[ch]   = modPos(areg(4u + ch));
            rp.comb2[ch]   = modPos(areg(6u + ch));
            rp.sameSrc[ch] = modPos(areg(8u + ch));
            rp.diffDst[ch] = modPos(areg(10u + ch));
            rp.comb3[ch]   = modPos(areg(12u + ch));
            rp.comb4[ch]   = modPos(areg(14u + ch));
            rp.diffSrc[ch] = modPos(areg(ch ? 16u : 17u));
            const uint32_t d1 = areg(18u + ch);
            const uint32_t d2 = areg(20u + ch);
            rp.apf1Dst[ch] = modPos(d1);
            rp.apf1Src[ch] = modSigned(static_cast<int32_t>(d1) - apf1Size);
            rp.apf2Dst[ch] = modPos(d2);
            rp.apf2Src[ch] = modSigned(static_cast<int32_t>(d2) - apf2Size);
        }
    }

    // =========================================================================
    // SPU2 Commands: Reset, Write16, ADMA Load, Advance, Sync
    // =========================================================================
    static void resetEngine() noexcept
    {
        waitAllPcmDmas();
        g_pcmBufCount = 0u;
        g_pcmBufSlot  = 0u;

        std::memset(g_regs, 0, sizeof(g_regs));
        std::memset(g_voices, 0, sizeof(g_voices));
        std::memset(g_decoders, 0, sizeof(g_decoders));
        std::memset(g_interpHist, 0, sizeof(g_interpHist));
        std::memset(g_endx, 0, sizeof(g_endx));
        std::memset(g_transferAddress, 0, sizeof(g_transferAddress));
        std::memset(g_adma, 0, sizeof(g_adma));
        std::memset(g_reverb, 0, sizeof(g_reverb));

        for (uint32_t c = 0u; c < kSpu2Cores; ++c)
        {
            g_adma[c].index = 256u;
            for (uint32_t v = 0u; v < kSpu2Voices; ++v)
                g_voices[c][v].sampleIndex = kSamplesPerBlock;
        }
        ramCacheInvalidateOnly();
    }

    static void keyOn(uint32_t core, uint32_t index) noexcept
    {
        Voice &voice = g_voices[core][index];
        if (voice.startA & 7u)
            voice.startA = ((voice.startA + 8u) & ~7u) & kAddressMask;
        voice.nextA       = voice.startA;
        voice.sampleIndex = kSamplesPerBlock;
        voice.counter     = 0;
        voice.loopFlags   = 0u;
        voice.manualLoop  = 0u;
        voice.envelope    = 0;
        voice.phase       = kPhaseAttack;
        std::memset(&g_decoders[core][index], 0, sizeof(Decoder));
        g_interpHist[core][index] = spu_splats(static_cast<int16_t>(0));
        g_endx[core] &= ~(1u << index);
    }

    static void keyOff(uint32_t core, uint32_t index) noexcept
    {
        Voice &voice = g_voices[core][index];
        if (voice.phase != kPhaseOff)
            voice.phase = kPhaseRelease;
    }

    static void applyWrite16(uint32_t offset, uint16_t value) noexcept
    {
        offset &= 0x7FEu;
        reg(offset) = value;
        if (offset >= kSharedBase)
        {
            for (uint32_t sharedCore = 0u; sharedCore < kSpu2Cores; ++sharedCore)
            {
                const uint32_t shared = kSharedBase + sharedCore * 0x28u;
                if (offset == shared || offset == shared + 2u)
                    reg(offset + 0x10u) = static_cast<uint16_t>(volume(value));
            }
            return;
        }
        const uint32_t core  = offset >> 10u;
        const uint32_t local = offset & 0x3FEu;
        if (local < kVoiceParamsEnd)
        {
            const uint32_t voice = local >> 4u;
            if ((local & 0xFu) <= 2u && voice < kSpu2Voices)
                reg(offset + 0xCu) = static_cast<uint16_t>(volume(value));
            if (((local & 0xFu) >> 1u) == kParamEnvelope && voice < kSpu2Voices)
                g_voices[core][voice].envelope = static_cast<int32_t>((static_cast<uint32_t>(value) << 16u) | value) & 0x7FFFFFFF;
            return;
        }
        if (local >= kVoiceAddressBase && local < kVoiceAddressEnd)
        {
            const uint32_t rel = local - kVoiceAddressBase;
            Voice &voice = g_voices[core][rel / kVoiceAddressStride];
            const uint32_t high = (static_cast<uint32_t>(value) & 0xFu) << 16u;
            switch ((rel % kVoiceAddressStride) >> 1u)
            {
            case 0u:
                voice.startA = high | (voice.startA & 0xFFF8u);
                break;
            case 1u:
                voice.startA = (voice.startA & 0xF0000u) | (value & 0xFFF8u);
                break;
            case 2u:
                voice.loopStartA = high | (voice.loopStartA & 0xFFF8u);
                voice.manualLoop = 1u;
                break;
            case 3u:
                voice.loopStartA = (voice.loopStartA & 0xF0000u) | (value & 0xFFF8u);
                voice.manualLoop = 1u;
                break;
            case 4u:
                voice.nextA = high | (voice.nextA & 0xFFFFu);
                voice.sampleIndex = kSamplesPerBlock;
                break;
            default:
                voice.nextA = (voice.nextA & 0xF0000u) | value;
                voice.sampleIndex = kSamplesPerBlock;
                break;
            }
            return;
        }
        switch (local)
        {
        case kKeyOn0:
        case kKeyOn1:
        {
            const uint32_t first = (local == kKeyOn0) ? 0u : 16u;
            for (uint32_t bit = 0u; bit < 16u && first + bit < kSpu2Voices; ++bit)
                if ((value >> bit) & 1u)
                    keyOn(core, first + bit);
            break;
        }
        case kKeyOff0:
        case kKeyOff1:
        {
            const uint32_t first = (local == kKeyOff0) ? 0u : 16u;
            for (uint32_t bit = 0u; bit < 16u && first + bit < kSpu2Voices; ++bit)
                if ((value >> bit) & 1u)
                    keyOff(core, first + bit);
            break;
        }
        case kTransferAddressHigh:
            g_transferAddress[core] = ((static_cast<uint32_t>(value) & 0xFu) << 16u) | (g_transferAddress[core] & 0xFFFFu);
            break;
        case kTransferAddressLow:
            g_transferAddress[core] = (g_transferAddress[core] & 0xF0000u) | value;
            break;
        case kTransferData:
            ramWrite16(g_transferAddress[core], value);
            g_transferAddress[core] = (g_transferAddress[core] + 1u) & kAddressMask;
            break;
        case kEndFlags0:
            g_endx[core] &= 0xFF0000u;
            break;
        case kEndFlags1:
            g_endx[core] &= 0xFFFFu;
            break;
        default:
            break;
        }
    }

    // DMA 1024-byte LE16 ADMA block from admaRing[slot] and SIMD byte-swap to BE16 via spu_shuffle.
    static void loadAdmaBlock(uint32_t core, uint32_t slot) noexcept
    {
        const uint32_t c = core & 1u;
        const uint64_t ea = g_lsInit.admaRingEa + static_cast<uint64_t>(slot & kSpu2AdmaRingMask) * kSpu2AdmaBlockBytes;
        mfc_get(g_lsAdmaRaw, ea, kSpu2AdmaBlockBytes, kTagAdma, 0, 0);
        dmaWaitTag(kTagAdma);

        const vec_uchar16 *const srcL = reinterpret_cast<const vec_uchar16 *>(g_lsAdmaRaw);
        const vec_uchar16 *const srcR = reinterpret_cast<const vec_uchar16 *>(g_lsAdmaRaw + 0x200u);
        vec_uchar16 *const dstL       = reinterpret_cast<vec_uchar16 *>(g_adma[c].left);
        vec_uchar16 *const dstR       = reinterpret_cast<vec_uchar16 *>(g_adma[c].right);

        for (uint32_t i = 0u; i < 32u; ++i)
        {
            const vec_uchar16 rawL = srcL[i];
            const vec_uchar16 rawR = srcR[i];
            dstL[i] = spu_shuffle(rawL, rawL, kSwap16);
            dstR[i] = spu_shuffle(rawR, rawR, kSwap16);
        }

        g_adma[c].index  = 0u;
        g_adma[c].active = 1u;
        ++g_lsProd.admaReadIdx;
    }

    // Mix `totalSamples` stereo 48 kHz frames (exact match to IopSpu2::advanceTo).
    static void mixSamples(uint32_t totalSamples) noexcept
    {
        if (totalSamples == 0u)
            return;

        // Cap batch at 4096 so silent-voice `count * pitch` stays strictly within int32_t.
        while (totalSamples > 4096u)
        {
            mixSamples(4096u);
            totalSamples -= 4096u;
        }

        const bool reverbOn   = (g_configFlags & kSpu2CfgReverbEnable) != 0u;
        const bool honourMute = (g_configFlags & kSpu2CfgHonourAttrMute) != 0u;
        const bool admaHold   = (g_configFlags & kSpu2CfgAdmaHold) != 0u;

        struct CoreBatch
        {
            uint32_t base;
            uint32_t leftMask;
            uint32_t leftWetMask;
            uint32_t rightMask;
            uint32_t rightWetMask;
            uint16_t mixer;
            uint16_t attr;
            int32_t  avol[2];
            int32_t  bvol[2];
            int32_t  evol[2];
            int32_t  mvol[2];
            bool     reverbActive;
            bool     admaIdle;
            bool     attrMuteClear;
        };

        CoreBatch    coreCache[kSpu2Cores];
        ReverbParams revParams[kSpu2Cores];
        uint32_t     activeMask[kSpu2Cores] = {0u, 0u};
        uint32_t     silentMask[kSpu2Cores] = {0u, 0u};
        uint32_t     silentSamples[kSpu2Cores][kSpu2Voices];

        for (uint32_t core = 0u; core < kSpu2Cores; ++core)
        {
            const uint32_t base   = core * kCoreStride;
            const uint32_t shared = kSharedBase + core * 0x28u;
            CoreBatch &cb = coreCache[core];
            cb.base         = base;
            cb.leftMask     = reg(base + 0x188u) | (static_cast<uint32_t>(reg(base + 0x18Au)) << 16u);
            cb.leftWetMask  = reg(base + 0x18Cu) | (static_cast<uint32_t>(reg(base + 0x18Eu)) << 16u);
            cb.rightMask    = reg(base + 0x190u) | (static_cast<uint32_t>(reg(base + 0x192u)) << 16u);
            cb.rightWetMask = reg(base + 0x194u) | (static_cast<uint32_t>(reg(base + 0x196u)) << 16u);
            cb.mixer        = reg(base + 0x198u);
            cb.attr         = reg(base + 0x19Au);
            cb.mvol[0]      = volume(reg(shared));
            cb.mvol[1]      = volume(reg(shared + 2u));
            cb.evol[0]      = static_cast<int16_t>(reg(shared + 4u));
            cb.evol[1]      = static_cast<int16_t>(reg(shared + 6u));
            cb.avol[0]      = static_cast<int16_t>(reg(shared + 8u));
            cb.avol[1]      = static_cast<int16_t>(reg(shared + 10u));
            cb.bvol[0]      = static_cast<int16_t>(reg(shared + 12u));
            cb.bvol[1]      = static_cast<int16_t>(reg(shared + 14u));
            const bool reverbWrite = (cb.attr & 0x80u) != 0u;
            cb.reverbActive  = reverbOn && (reverbWrite || cb.evol[0] != 0 || cb.evol[1] != 0);
            cb.admaIdle      = (g_adma[core].active == 0u) && !autoDma(core);
            cb.attrMuteClear = (cb.attr & 0x4000u) == 0u;
            if (cb.reverbActive)
                loadReverbParams(core, revParams[core]);

            for (uint32_t v = 0u; v < kSpu2Voices; ++v)
            {
                if (g_voices[core][v].phase != kPhaseOff)
                {
                    activeMask[core] |= (1u << v);
                }
                else
                {
                    const uint32_t params = base + v * 0x10u;
                    if (reg(params + kParamPitch * 2u) != 0u)
                    {
                        silentMask[core] |= (1u << v);
                        silentSamples[core][v] = totalSamples;
                    }
                }
            }
        }

        constexpr uint32_t kChunkSamples = 64u;
        constexpr uint32_t kHistMask     = 63u;

        alignas(16) int32_t core0OutL[kChunkSamples];
        alignas(16) int32_t core0OutR[kChunkSamples];
        alignas(16) int32_t core1OutL[kChunkSamples];
        alignas(16) int32_t core1OutR[kChunkSamples];
        alignas(16) int32_t voiceDryL[kChunkSamples];
        alignas(16) int32_t voiceDryR[kChunkSamples];
        alignas(16) int32_t voiceWetL[kChunkSamples];
        alignas(16) int32_t voiceWetR[kChunkSamples];
        alignas(16) int32_t dryL[kChunkSamples];
        alignas(16) int32_t dryR[kChunkSamples];
        alignas(16) int32_t wetL[kChunkSamples];
        alignas(16) int32_t wetR[kChunkSamples];
        alignas(16) int32_t revL[kChunkSamples];
        alignas(16) int32_t revR[kChunkSamples];

        for (uint32_t chunkBase = 0u; chunkBase < totalSamples; chunkBase += kChunkSamples)
        {
            const uint32_t rem    = totalSamples - chunkBase;
            const uint32_t chunkN = (rem < kChunkSamples) ? rem : kChunkSamples;

            for (uint32_t core = 0u; core < kSpu2Cores; ++core)
            {
                const CoreBatch &cb = coreCache[core];
                int32_t *const outL       = (core == 0u) ? core0OutL : core1OutL;
                int32_t *const outR       = (core == 0u) ? core0OutR : core1OutR;
                const int32_t *const extL = (core == 0u) ? nullptr : core0OutL;
                const int32_t *const extR = (core == 0u) ? nullptr : core0OutR;

                uint32_t mask = activeMask[core];
                const bool hadActiveVoices = (mask != 0u);
                if (hadActiveVoices)
                {
                    std::memset(voiceDryL, 0, chunkN * sizeof(int32_t));
                    std::memset(voiceDryR, 0, chunkN * sizeof(int32_t));
                    std::memset(voiceWetL, 0, chunkN * sizeof(int32_t));
                    std::memset(voiceWetR, 0, chunkN * sizeof(int32_t));

                    uint32_t endxBits = g_endx[core];
                    while (mask != 0u)
                    {
                        const uint32_t index = static_cast<uint32_t>(__builtin_ctz(mask));
                        mask &= mask - 1u;
                        const uint32_t bit = 1u << index;

                        Voice   &voice   = g_voices[core][index];
                        Decoder &decoder = g_decoders[core][index];
                        const uint32_t params = cb.base + index * 0x10u;

                        const int32_t  rawPitch = static_cast<int32_t>(reg(params + kParamPitch * 2u));
                        const int32_t  pitch    = (rawPitch < kMaxPitch) ? rawPitch : kMaxPitch;
                        const uint16_t adsr1    = reg(params + kParamAdsr1 * 2u);
                        const uint16_t adsr2    = reg(params + kParamAdsr2 * 2u);
                        const int32_t  volL     = volume(reg(params));
                        const int32_t  volR     = volume(reg(params + 2u));
                        const bool     toDryL   = ((cb.leftMask & bit) != 0u) && (volL != 0);
                        const bool     toDryR   = ((cb.rightMask & bit) != 0u) && (volR != 0);
                        const bool     toWetL   = ((cb.leftWetMask & bit) != 0u) && (volL != 0);
                        const bool     toWetR   = ((cb.rightWetMask & bit) != 0u) && (volR != 0);

                        int32_t    counter     = voice.counter;
                        int32_t    env         = voice.envelope;
                        uint8_t    phase       = voice.phase;
                        uint32_t   sampleIndex = voice.sampleIndex;
                        uint32_t   nextA       = voice.nextA;
                        uint32_t   loopStartA  = voice.loopStartA;
                        uint8_t    loopFlags   = voice.loopFlags;
                        const bool manualLoop  = (voice.manualLoop != 0u);
                        vec_short8 vHist       = g_interpHist[core][index];
                        int32_t    decPrev     = decoder.previous;
                        int32_t    decCurr     = decoder.current;
                        const int16_t *const pcmBuf = decoder.pcm;

                        for (uint32_t s = 0u; s < chunkN; ++s)
                        {
                            stepEnvelopeFast(env, phase, adsr1, adsr2);
                            counter += pitch;
                            while (counter > 0)
                            {
                                if (__builtin_expect(sampleIndex >= kSamplesPerBlock, 0))
                                {
                                    const uint32_t block = nextA & ~7u & kAddressMask;
                                    const uint16_t *const line = ramCacheLookupLine(block, false);
                                    const uint16_t *const blk  = line + (block & 63u);
                                    if (phase != kPhaseOff)
                                        decodeBlock(decoder, blk);
                                    loopFlags = static_cast<uint8_t>(blk[0] >> 8u);
                                    if ((loopFlags & kLoopStart) && !manualLoop)
                                        loopStartA = block;
                                    sampleIndex = 0u;
                                    nextA = (block + 1u) & kAddressMask;
                                }
                                if (__builtin_expect(phase != kPhaseOff, 1))
                                {
                                    decPrev = decCurr;
                                    decCurr = pcmBuf[sampleIndex];
                                    const vec_short8 vNew = spu_splats(static_cast<int16_t>(decCurr));
                                    vHist = spu_shuffle(vHist, vNew, kPushHistPerm);
                                }
                                ++sampleIndex;
                                if ((sampleIndex & 3u) == 0u)
                                {
                                    nextA = (nextA + 1u) & kAddressMask;
                                    if (__builtin_expect((nextA & 7u) == 0u && (loopFlags & kLoopEnd), 0))
                                    {
                                        endxBits |= bit;
                                        nextA = loopStartA;
                                        if (!(loopFlags & kLoopRepeat))
                                        {
                                            env   = 0;
                                            phase = kPhaseOff;
                                        }
                                    }
                                }
                                counter -= kPitchStep;
                            }
                            if (__builtin_expect(phase == kPhaseOff, 0))
                            {
                                activeMask[core] &= ~bit;
                                const uint32_t sampleIdx = chunkBase + s;
                                if (pitch != 0 && sampleIdx + 1u < totalSamples)
                                {
                                    silentMask[core] |= bit;
                                    silentSamples[core][index] = totalSamples - 1u - sampleIdx;
                                }
                                break;
                            }
                            if (env == 0)
                                continue;

                            // SIMD 4-tap Gaussian interpolation (bit-exact with scalar sum of 4 scales).
                            const int32_t  fraction = counter + kPitchStep;
                            const uint32_t fIdx     = ((fraction >> 4) < 255) ? static_cast<uint32_t>(fraction >> 4) : 255u;
                            const vec_int4 prod     = spu_mulo(vHist, g_interpVec[fIdx]);
                            const vec_int4 sc4      = spu_rlmaska(prod, -15);
                            const vec_int4 s2       = spu_add(sc4, spu_rlqwbyte(sc4, 8));
                            const vec_int4 s1       = spu_add(s2, spu_rlqwbyte(s2, 4));
                            const int32_t  pcm      = spu_extract(s1, 0);

                            const int32_t voiceSample = scale(saturate(pcm), env >> 16);
                            if (voiceSample == 0)
                                continue;
                            if (toDryL || toWetL)
                            {
                                const int32_t left = scale(voiceSample, volL);
                                if (toDryL) voiceDryL[s] += left;
                                if (toWetL) voiceWetL[s] += left;
                            }
                            if (toDryR || toWetR)
                            {
                                const int32_t right = scale(voiceSample, volR);
                                if (toDryR) voiceDryR[s] += right;
                                if (toWetR) voiceWetR[s] += right;
                            }
                        }

                        voice.counter     = counter;
                        voice.envelope    = env;
                        voice.phase       = phase;
                        voice.sampleIndex = sampleIndex;
                        voice.nextA       = nextA;
                        voice.loopStartA  = loopStartA;
                        voice.loopFlags   = loopFlags;
                        g_interpHist[core][index] = vHist;
                        decoder.previous  = decPrev;
                        decoder.current   = decCurr;
                    }
                    g_endx[core] = endxBits;
                }

                // Combine voice sums + ADMA input + external input (core 0 -> core 1).
                const uint16_t mixer = cb.mixer;
                const bool useVoiceDryL = hadActiveVoices && ((mixer & 0x800u) != 0u);
                const bool useVoiceDryR = hadActiveVoices && ((mixer & 0x400u) != 0u);
                const bool useVoiceWetL = cb.reverbActive && hadActiveVoices && ((mixer & 0x200u) != 0u);
                const bool useVoiceWetR = cb.reverbActive && hadActiveVoices && ((mixer & 0x100u) != 0u);
                const bool useAdmaDryL  = !cb.admaIdle && ((mixer & 0x080u) != 0u);
                const bool useAdmaDryR  = !cb.admaIdle && ((mixer & 0x040u) != 0u);
                const bool useAdmaWetL  = cb.reverbActive && !cb.admaIdle && ((mixer & 0x020u) != 0u);
                const bool useAdmaWetR  = cb.reverbActive && !cb.admaIdle && ((mixer & 0x010u) != 0u);
                const bool useExtDryL   = (core != 0u) && ((mixer & 0x008u) != 0u);
                const bool useExtDryR   = (core != 0u) && ((mixer & 0x004u) != 0u);
                const bool useExtWetL   = cb.reverbActive && (core != 0u) && ((mixer & 0x002u) != 0u);
                const bool useExtWetR   = cb.reverbActive && (core != 0u) && ((mixer & 0x001u) != 0u);
                const int32_t bvolL = cb.bvol[0];
                const int32_t bvolR = cb.bvol[1];
                const int32_t avolL = cb.avol[0];
                const int32_t avolR = cb.avol[1];

                // PPU splits kSpu2CmdAdvance at every 256-sample ADMA boundary, so each chunk
                // either stays strictly inside adma.left/right[index..255] or holds the last sample.
                AdmaState &adma = g_adma[core];
                const bool admaPlaying = !cb.admaIdle && (adma.index < 256u);
                const int32_t holdL = (adma.active != 0u && admaHold) ? adma.left[255] : 0;
                const int32_t holdR = (adma.active != 0u && admaHold) ? adma.right[255] : 0;

                for (uint32_t s = 0u; s < chunkN; ++s)
                {
                    int32_t admaScaledL = 0;
                    int32_t admaScaledR = 0;
                    if (!cb.admaIdle)
                    {
                        int32_t inL, inR;
                        if (admaPlaying && adma.index < 256u)
                        {
                            const uint32_t ai = adma.index++;
                            inL = adma.left[ai];
                            inR = adma.right[ai];
                        }
                        else
                        {
                            inL = holdL;
                            inR = holdR;
                        }
                        admaScaledL = scale(inL, bvolL);
                        admaScaledR = scale(inR, bvolR);
                    }
                    const int32_t extScaledL = (core == 0u) ? 0 : scale(extL[s], avolL);
                    const int32_t extScaledR = (core == 0u) ? 0 : scale(extR[s], avolR);

                    int32_t dL = 0, dR = 0;
                    if (useVoiceDryL) dL += saturate(voiceDryL[s]);
                    if (useAdmaDryL)  dL += admaScaledL;
                    if (useExtDryL)   dL += extScaledL;
                    if (useVoiceDryR) dR += saturate(voiceDryR[s]);
                    if (useAdmaDryR)  dR += admaScaledR;
                    if (useExtDryR)   dR += extScaledR;
                    dryL[s] = dL;
                    dryR[s] = dR;

                    if (cb.reverbActive)
                    {
                        int32_t wL = 0, wR = 0;
                        if (useVoiceWetL) wL += saturate(voiceWetL[s]);
                        if (useAdmaWetL)  wL += admaScaledL;
                        if (useExtWetL)   wL += extScaledL;
                        if (useVoiceWetR) wR += saturate(voiceWetR[s]);
                        if (useAdmaWetR)  wR += admaScaledR;
                        if (useExtWetR)   wR += extScaledR;
                        wetL[s] = saturate(wL);
                        wetR[s] = saturate(wR);
                    }
                }

                // Batch reverb over the chunk using 4-way LS cache + SIMD 39-tap FIR.
                if (cb.reverbActive)
                {
                    ReverbState &rv = g_reverb[core];
                    const ReverbParams &rp = revParams[core];
                    const bool needOutL = (cb.evol[0] != 0);
                    const bool needOutR = (cb.evol[1] != 0);
                    uint32_t rvFrame = rv.frame;
                    const bool hasOdd = (chunkN >= 2u) || ((rvFrame & 1u) != 0u);
                    uint32_t rel = 0u;
                    if (rp.valid && hasOdd)
                    {
                        uint32_t cur = rv.current;
                        if (cur < rp.esa || cur > rp.end)
                            cur = rp.esa;
                        rel = cur - rp.esa;
                    }
                    const uint32_t esa  = rp.esa;
                    const uint32_t end  = rp.end;
                    const uint32_t size = rp.size;

                    auto addrMod = [esa, size](uint32_t curRel, uint32_t offsetMod) noexcept -> uint32_t {
                        uint32_t a = curRel + offsetMod;
                        if (a >= size)
                            a -= size;
                        return (esa + a) & kAddressMask;
                    };
                    auto prevAddr = [esa, end](uint32_t a) noexcept -> uint32_t {
                        return (a == esa) ? end : (a - 1u);
                    };

                    int16_t *const rvIn0  = rv.in[0];
                    int16_t *const rvIn1  = rv.in[1];
                    int16_t *const rvOut0 = rv.out[0];
                    int16_t *const rvOut1 = rv.out[1];

                    for (uint32_t s = 0u; s < chunkN; ++s)
                    {
                        const uint32_t pos = rvFrame++ & kHistMask;
                        const int16_t wLs = static_cast<int16_t>(wetL[s]);
                        const int16_t wRs = static_cast<int16_t>(wetR[s]);
                        rvIn0[pos]       = wLs;
                        rvIn0[pos + 64u] = wLs;
                        rvIn1[pos]       = wRs;
                        rvIn1[pos + 64u] = wRs;

                        int32_t oL = 0;
                        int32_t oR = 0;
                        if ((pos & 1u) == 0u)
                        {
                            rvOut0[pos]       = 0;
                            rvOut0[pos + 64u] = 0;
                            rvOut1[pos]       = 0;
                            rvOut1[pos + 64u] = 0;
                            oL = rvOut0[(pos - 19u) & kHistMask];
                            oR = rvOut1[(pos - 19u) & kHistMask];
                        }
                        else
                        {
                            int32_t step0 = 0;
                            int32_t step1 = 0;
                            if (rp.valid)
                            {
                                if (rp.write)
                                {
                                    for (uint32_t ch = 0u; ch < 2u; ++ch)
                                    {
                                        int32_t input = 0;
                                        if (rp.vIN[ch] != 0)
                                        {
                                            const int16_t *const inHist = (ch == 0u) ? rvIn0 : rvIn1;
                                            const int32_t fir  = reverbFirEvenSimd(inHist, pos);
                                            const int32_t inCh = saturate((fir + 0x4000 * inHist[(pos - 19u) & kHistMask]) >> 15);
                                            input = scale(rp.vIN[ch], inCh);
                                        }
                                        const uint32_t sameDstAddr = addrMod(rel, rp.sameDst[ch]);
                                        const uint32_t sameSrcAddr = addrMod(rel, rp.sameSrc[ch]);
                                        int32_t prev = static_cast<int16_t>(ramRead16(prevAddr(sameDstAddr)));
                                        int32_t t    = saturate(input + scale(static_cast<int16_t>(ramRead16(sameSrcAddr)), rp.vWALL) - prev);
                                        ramWrite16(sameDstAddr, static_cast<uint16_t>(saturate(scale(t, rp.vIIR) + prev)));

                                        const uint32_t diffDstAddr = addrMod(rel, rp.diffDst[ch]);
                                        const uint32_t diffSrcAddr = addrMod(rel, rp.diffSrc[ch]);
                                        prev = static_cast<int16_t>(ramRead16(prevAddr(diffDstAddr)));
                                        t    = saturate(input + scale(static_cast<int16_t>(ramRead16(diffSrcAddr)), rp.vWALL) - prev);
                                        ramWrite16(diffDstAddr, static_cast<uint16_t>(saturate(scale(t, rp.vIIR) + prev)));
                                    }
                                }
                                for (uint32_t ch = 0u; ch < 2u; ++ch)
                                {
                                    int32_t o = scale(rp.vC1, static_cast<int16_t>(ramRead16(addrMod(rel, rp.comb1[ch]))))
                                              + scale(rp.vC2, static_cast<int16_t>(ramRead16(addrMod(rel, rp.comb2[ch]))))
                                              + scale(rp.vC3, static_cast<int16_t>(ramRead16(addrMod(rel, rp.comb3[ch]))))
                                              + scale(rp.vC4, static_cast<int16_t>(ramRead16(addrMod(rel, rp.comb4[ch]))));
                                    o = saturate(o);
                                    int32_t a = static_cast<int16_t>(ramRead16(addrMod(rel, rp.apf1Src[ch])));
                                    o = saturate(o - scale(rp.vAPF1, a));
                                    if (rp.write)
                                        ramWrite16(addrMod(rel, rp.apf1Dst[ch]), static_cast<uint16_t>(o));
                                    o = saturate(scale(o, rp.vAPF1) + a);
                                    a = static_cast<int16_t>(ramRead16(addrMod(rel, rp.apf2Src[ch])));
                                    o = saturate(o - scale(rp.vAPF2, a));
                                    if (rp.write)
                                        ramWrite16(addrMod(rel, rp.apf2Dst[ch]), static_cast<uint16_t>(o));
                                    o = saturate(scale(o, rp.vAPF2) + a);
                                    if (ch == 0u) step0 = o;
                                    else          step1 = o;
                                }
                                if (++rel == size)
                                    rel = 0u;
                            }
                            const int16_t s0 = static_cast<int16_t>(step0);
                            const int16_t s1 = static_cast<int16_t>(step1);
                            rvOut0[pos]       = s0;
                            rvOut0[pos + 64u] = s0;
                            rvOut1[pos]       = s1;
                            rvOut1[pos + 64u] = s1;
                            if (needOutL)
                                oL = saturate(reverbFirEvenSimd(rvOut0, pos) >> 14);
                            if (needOutR)
                                oR = saturate(reverbFirEvenSimd(rvOut1, pos) >> 14);
                        }
                        revL[s] = oL;
                        revR[s] = oR;
                    }
                    rv.frame = rvFrame;
                    if (rp.valid && hasOdd)
                        rv.current = esa + rel;

                    const int32_t evolL = cb.evol[0];
                    const int32_t evolR = cb.evol[1];
                    const int32_t mvolL = cb.mvol[0];
                    const int32_t mvolR = cb.mvol[1];
                    for (uint32_t s = 0u; s < chunkN; ++s)
                    {
                        const int32_t mixedL = saturate(dryL[s]) + scale(revL[s], evolL);
                        const int32_t mixedR = saturate(dryR[s]) + scale(revR[s], evolR);
                        outL[s] = scale(saturate(mixedL), mvolL);
                        outR[s] = scale(saturate(mixedR), mvolR);
                    }
                }
                else
                {
                    const int32_t mvolL = cb.mvol[0];
                    const int32_t mvolR = cb.mvol[1];
                    for (uint32_t s = 0u; s < chunkN; ++s)
                    {
                        outL[s] = scale(saturate(dryL[s]), mvolL);
                        outR[s] = scale(saturate(dryR[s]), mvolR);
                    }
                }

                if (__builtin_expect(cb.attrMuteClear && honourMute, 0))
                {
                    std::memset(outL, 0, chunkN * sizeof(int32_t));
                    std::memset(outR, 0, chunkN * sizeof(int32_t));
                }
            }

            emitPcmFrames(core1OutL, core1OutR, chunkN);
        }

        // Batch-advance NAX / LSAX / ENDX for voices with phase == kPhaseOff && pitch != 0.
        for (uint32_t core = 0u; core < kSpu2Cores; ++core)
        {
            uint32_t mask = silentMask[core];
            const uint32_t base = core * kCoreStride;
            while (mask != 0u)
            {
                const uint32_t index = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= mask - 1u;
                const uint32_t params   = base + index * 0x10u;
                const int32_t  rawPitch = static_cast<int32_t>(reg(params + kParamPitch * 2u));
                const int32_t  pitch    = (rawPitch < kMaxPitch) ? rawPitch : kMaxPitch;
                const uint32_t count    = silentSamples[core][index];
                Voice &voice = g_voices[core][index];

                // count <= 4096 and pitch <= 16383 -> product <= 67,104,768 (strictly in int32_t!).
                const int32_t total = voice.counter + static_cast<int32_t>(count) * pitch;
                if (total <= 0)
                {
                    voice.counter = total;
                    continue;
                }
                uint32_t steps = static_cast<uint32_t>((total + kPitchStep - 1) >> 12);
                voice.counter = total - static_cast<int32_t>(steps) * kPitchStep;

                while (steps > 0u)
                {
                    uint32_t loadedBlock = 0xFFFFFFFFu;
                    if (voice.sampleIndex >= kSamplesPerBlock)
                    {
                        const uint32_t block = voice.nextA & ~7u & kAddressMask;
                        loadedBlock = block;
                        voice.loopFlags = static_cast<uint8_t>(ramRead16(block) >> 8u);
                        if ((voice.loopFlags & kLoopStart) && !voice.manualLoop)
                            voice.loopStartA = block;
                        voice.sampleIndex = 0u;
                        voice.nextA = (block + 1u) & kAddressMask;
                    }
                    const uint32_t remInBlock = kSamplesPerBlock - voice.sampleIndex;
                    const uint32_t stepNow    = (steps < remInBlock) ? steps : remInBlock;
                    const uint32_t prevIndex  = voice.sampleIndex;
                    const uint32_t newIndex   = prevIndex + stepNow;
                    voice.sampleIndex = newIndex;
                    const uint32_t wordInc = (newIndex >> 2u) - (prevIndex >> 2u);
                    if (wordInc != 0u)
                    {
                        voice.nextA = (voice.nextA + wordInc) & kAddressMask;
                        if (newIndex == kSamplesPerBlock && (voice.nextA & 7u) == 0u && (voice.loopFlags & kLoopEnd))
                        {
                            g_endx[core] |= (1u << index);
                            voice.nextA = voice.loopStartA;
                            if (!(voice.loopFlags & kLoopRepeat))
                                voice.envelope = 0;
                            steps -= stepNow;
                            if (steps >= kSamplesPerBlock && loadedBlock != 0xFFFFFFFFu && voice.loopStartA == loadedBlock)
                                steps %= kSamplesPerBlock;
                            continue;
                        }
                    }
                    steps -= stepNow;
                }
            }
        }
    }

    static void packFullStateToXdr() noexcept
    {
        std::memcpy(g_lsFullState.regs, g_regs, sizeof(g_regs));
        for (uint32_t c = 0u; c < kSpu2Cores; ++c)
        {
            g_lsFullState.endx[c]            = g_endx[c];
            g_lsFullState.transferAddress[c] = g_transferAddress[c];
            for (uint32_t v = 0u; v < kSpu2Voices; ++v)
            {
                const Voice &vs = g_voices[c][v];
                Spu2VoicePod &vd = g_lsFullState.voices[c][v];
                vd.startA      = vs.startA;
                vd.loopStartA  = vs.loopStartA;
                vd.nextA       = vs.nextA;
                vd.sampleIndex = vs.sampleIndex;
                vd.counter     = vs.counter;
                vd.envelope    = vs.envelope;
                vd.loopFlags   = vs.loopFlags;
                vd.manualLoop  = vs.manualLoop;
                vd.phase       = vs.phase;
                vd.pad0        = 0u;
                vd.pad1        = 0u;

                const Decoder &ds = g_decoders[c][v];
                Spu2DecoderPod &dd = g_lsFullState.decoders[c][v];
                std::memcpy(dd.pcm, ds.pcm, sizeof(dd.pcm));
                dd.history1 = ds.history1;
                dd.history2 = ds.history2;
                dd.previous = ds.previous;
                dd.current  = ds.current;
                dd.pad[0]   = 0u;
                dd.pad[1]   = 0u;

                extractHistVec(g_interpHist[c][v], g_lsFullState.interpolation[c][v]);
            }
            for (uint32_t ch = 0u; ch < 2u; ++ch)
            {
                std::memcpy(g_lsFullState.reverb[c].in[ch],  g_reverb[c].in[ch],  64u * sizeof(int16_t));
                std::memcpy(g_lsFullState.reverb[c].out[ch], g_reverb[c].out[ch], 64u * sizeof(int16_t));
            }
            g_lsFullState.reverb[c].current = g_reverb[c].current;
            g_lsFullState.reverb[c].frame   = g_reverb[c].frame;
            g_lsFullState.reverb[c].pad[0]  = 0u;
            g_lsFullState.reverb[c].pad[1]  = 0u;
        }
        mfc_put(&g_lsFullState, g_lsInit.fullStateEa, sizeof(Spu2FullState), kTagSync, 0, 0);
    }

    static void unpackFullStateFromXdr() noexcept
    {
        mfc_get(&g_lsFullState, g_lsInit.fullStateEa, sizeof(Spu2FullState), kTagSync, 0, 0);
        dmaWaitTag(kTagSync);

        std::memcpy(g_regs, g_lsFullState.regs, sizeof(g_regs));
        for (uint32_t c = 0u; c < kSpu2Cores; ++c)
        {
            g_endx[c]            = g_lsFullState.endx[c];
            g_transferAddress[c] = g_lsFullState.transferAddress[c];
            for (uint32_t v = 0u; v < kSpu2Voices; ++v)
            {
                const Spu2VoicePod &vs = g_lsFullState.voices[c][v];
                Voice &vd = g_voices[c][v];
                vd.startA      = vs.startA;
                vd.loopStartA  = vs.loopStartA;
                vd.nextA       = vs.nextA;
                vd.sampleIndex = vs.sampleIndex;
                vd.counter     = vs.counter;
                vd.envelope    = vs.envelope;
                vd.loopFlags   = vs.loopFlags;
                vd.manualLoop  = vs.manualLoop;
                vd.phase       = vs.phase;
                vd.pad         = 0u;

                const Spu2DecoderPod &ds = g_lsFullState.decoders[c][v];
                Decoder &dd = g_decoders[c][v];
                std::memcpy(dd.pcm, ds.pcm, sizeof(dd.pcm));
                dd.history1 = ds.history1;
                dd.history2 = ds.history2;
                dd.previous = ds.previous;
                dd.current  = ds.current;

                const int16_t *h = g_lsFullState.interpolation[c][v];
                g_interpHist[c][v] = makeHistVec(h[0], h[1], h[2], h[3]);
            }
            for (uint32_t ch = 0u; ch < 2u; ++ch)
            {
                std::memcpy(g_reverb[c].in[ch],        g_lsFullState.reverb[c].in[ch],  64u * sizeof(int16_t));
                std::memcpy(g_reverb[c].in[ch] + 64u,  g_lsFullState.reverb[c].in[ch],  64u * sizeof(int16_t));
                std::memcpy(g_reverb[c].out[ch],       g_lsFullState.reverb[c].out[ch], 64u * sizeof(int16_t));
                std::memcpy(g_reverb[c].out[ch] + 64u, g_lsFullState.reverb[c].out[ch], 64u * sizeof(int16_t));
            }
            g_reverb[c].current = g_lsFullState.reverb[c].current;
            g_reverb[c].frame   = g_lsFullState.reverb[c].frame;
        }
        g_pcmBufCount = 0u;
    }

    static void handleSync(uint32_t syncSeq, uint32_t flags) noexcept
    {
        flushPcmFrames();
        waitAllPcmDmas();

        if ((flags & kSpu2SyncFlagFlushRam) != 0u)
            ramCacheFlush((flags & kSpu2SyncFlagInvalidateRam) != 0u);
        else if ((flags & kSpu2SyncFlagInvalidateRam) != 0u)
            ramCacheInvalidateOnly();

        if ((flags & kSpu2SyncFlagLoadFullState) != 0u)
        {
            ramCacheInvalidateOnly();
            unpackFullStateFromXdr();
        }
        if ((flags & kSpu2SyncFlagDumpFullState) != 0u)
        {
            packFullStateToXdr();
        }

        // Write dynamic voice/endx snapshot to shared control block.
        for (uint32_t c = 0u; c < kSpu2Cores; ++c)
        {
            g_lsSnapshot.endx[c]            = g_endx[c];
            g_lsSnapshot.transferAddress[c] = g_transferAddress[c];
            for (uint32_t v = 0u; v < kSpu2Voices; ++v)
            {
                g_lsSnapshot.envelope[c][v]   = g_voices[c][v].envelope;
                g_lsSnapshot.nextA[c][v]      = g_voices[c][v].nextA;
                g_lsSnapshot.loopStartA[c][v] = g_voices[c][v].loopStartA;
            }
        }
        mfc_put(&g_lsSnapshot,
                g_ctrlEa + offsetof(Spu2ControlBlock, snapshot),
                sizeof(Spu2StatusSnapshot), kTagSync, 0, 0);

        g_lsProd.syncSeqAck = syncSeq;
        mfc_putf(&g_lsProd,
                 g_ctrlEa + offsetof(Spu2ControlBlock, producer),
                 sizeof(Spu2ProducerState), kTagSync, 0, 0);
        dmaWaitTag(kTagSync);
        // Notify PPU sync() waiter on SPU event port 3 (non-blocking if queue disconnected/full).
        spu_thread_send_event(3u, 1u, syncSeq);
    }

    static void publishProducerStateSync() noexcept
    {
        waitAllPcmDmas();
        mfc_putf(&g_lsProd,
                 g_ctrlEa + offsetof(Spu2ControlBlock, producer),
                 sizeof(Spu2ProducerState), kTagSync, 0, 0);
        dmaWaitTag(kTagSync);
    }

    static void processPendingCommands() noexcept
    {
        while (g_lsProd.cmdReadIdx != g_lsCons.cmdWriteIdx)
        {
            const uint32_t pending = g_lsCons.cmdWriteIdx - g_lsProd.cmdReadIdx;
            const uint32_t slot    = g_lsProd.cmdReadIdx & kSpu2CmdRingMask;
            const uint32_t toWrap  = kSpu2CmdRingCap - slot;
            uint32_t batch = (pending < kCmdBatchCap) ? pending : kCmdBatchCap;
            if (batch > toWrap)
                batch = toWrap;

            mfc_get(g_lsCmdBatch,
                    g_lsInit.cmdRingEa + static_cast<uint64_t>(slot) * sizeof(Spu2Cmd),
                    batch * sizeof(Spu2Cmd), kTagCmd, 0, 0);
            dmaWaitTag(kTagCmd);

            for (uint32_t i = 0u; i < batch; ++i)
            {
                const Spu2Cmd &cmd = g_lsCmdBatch[i];
                ++g_lsProd.cmdReadIdx;

                switch (cmd.op)
                {
                case kSpu2CmdWrite16:
                    applyWrite16(cmd.arg0, static_cast<uint16_t>(cmd.arg1));
                    break;
                case kSpu2CmdAdvance:
                    mixSamples(cmd.arg0);
                    break;
                case kSpu2CmdAdmaBlock:
                    loadAdmaBlock(cmd.arg0, cmd.arg1);
                    break;
                case kSpu2CmdAdmaActive:
                    g_adma[cmd.arg0 & 1u].active = cmd.arg1 ? 1u : 0u;
                    break;
                case kSpu2CmdSetTransferAddr:
                    g_transferAddress[cmd.arg0 & 1u] = cmd.arg1 & kAddressMask;
                    break;
                case kSpu2CmdReset:
                    resetEngine();
                    break;
                case kSpu2CmdSync:
                    handleSync(cmd.arg0, cmd.arg1);
                    break;
                case kSpu2CmdSetConfig:
                    g_configFlags = cmd.arg0;
                    break;
                case kSpu2CmdSetRamEa:
                    ramCacheFlush(true);
                    g_ramEa = static_cast<uint64_t>(cmd.arg0) | (static_cast<uint64_t>(cmd.arg1) << 32u);
                    break;
                default:
                    break;
                }
            }

            // Refresh consumer index so we keep draining newly arrived commands without sleeping.
            fetchConsumerState();
            if (__builtin_expect(g_lsCons.shutdownReq != 0u, 0))
                break;
        }

        // Flush accumulated PCM frames and publish latest cmdReadIdx / admaReadIdx before going idle.
        flushPcmFrames();
        publishProducerStateSync();
    }

} // namespace

// Cell SPU crt1.o passes sysSpuThreadArgument {arg0, arg1, arg2} in $3, $4, $5.
int main(uint64_t arg0, uint64_t /*arg1*/, uint64_t /*arg2*/)
{
    g_ctrlEa = arg0;

    // Load immutable init configuration and Gaussian interpolation weights from XDR.
    mfc_get(&g_lsInit, g_ctrlEa + offsetof(Spu2ControlBlock, initCfg), sizeof(Spu2InitConfig), kTagCtrl, 0, 0);
    dmaWaitTag(kTagCtrl);

    g_ramEa       = g_lsInit.ramEa;
    g_configFlags = g_lsInit.configFlags;

    mfc_get(g_lsInterpRaw, g_lsInit.interpTableEa, sizeof(g_lsInterpRaw), kTagCtrl, 0, 0);
    dmaWaitTag(kTagCtrl);
    for (uint32_t p = 0u; p < 256u; ++p)
    {
        const vec_short8 w = {
            0, g_lsInterpRaw[p][0],
            0, g_lsInterpRaw[p][1],
            0, g_lsInterpRaw[p][2],
            0, g_lsInterpRaw[p][3]
        };
        g_interpVec[p] = w;
    }

    resetEngine();

    std::memset(&g_lsProd, 0, sizeof(g_lsProd));
    g_lsProd.readyMagic = kSpu2ReadyMagic;
    mfc_put(&g_lsProd, g_ctrlEa + offsetof(Spu2ControlBlock, producer), sizeof(Spu2ProducerState), kTagSync, 0, 0);
    dmaWaitTag(kTagSync);

    for (;;)
    {
        fetchConsumerState();
        if (g_lsCons.cmdWriteIdx != g_lsProd.cmdReadIdx)
        {
            if (g_lsProd.sleeping != 0u)
                g_lsProd.sleeping = 0u;
            processPendingCommands();
            continue;
        }
        if (__builtin_expect(g_lsCons.shutdownReq != 0u, 0))
            break;

        // Dekker wakeup protocol: publish sleeping=1 with fenced MFC put, wait for visibility,
        // then re-check consumer state before blocking in spu_read_signal1() (0 lost wakeups!).
        g_lsProd.sleeping = 1u;
        publishProducerStateSync();

        fetchConsumerState();
        if (g_lsCons.cmdWriteIdx != g_lsProd.cmdReadIdx)
        {
            g_lsProd.sleeping = 0u;
            processPendingCommands();
            continue;
        }
        if (__builtin_expect(g_lsCons.shutdownReq != 0u, 0))
            break;

        // Hardware-stall on Signal 1 (0 EIB bus traffic while idle).
        const uint32_t sig = spu_read_signal1();
        g_lsProd.sleeping = 0u;
        if (__builtin_expect(sig == kSpu2SigShutdown, 0))
            break;
    }

    // Flush dirty SPU2 RAM cache lines back to XDR before exiting cleanly.
    flushPcmFrames();
    waitAllPcmDmas();
    ramCacheFlush(false);

    spu_thread_exit(0);
    return 0;
}
