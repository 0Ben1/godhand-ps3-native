// Cell SPU (SPE 0) Streaming VIF1 + 4-VU1-Override Worker for God Hand PS3 Port.
//
// Compiled with spu-g++ 9.5.0 (-O3 -fno-exceptions -fno-rtti -ffast-math -mdual-nops).
// Architecture:
//   - Big-Endian 32-bit Cell SPU, 256 KiB Local Store, 128 x 128-bit SIMD registers.
//   - Persistent 16 KiB Little-Endian `ls_vuData` in Local Store.
//   - Double-buffered MFC DMA input streaming (`2 x 16 KiB` aligned staging) with
//     arbitrary 4-byte-aligned RDRAM slice support (EA/LS low-4-bit alignment rule).
//   - Full VIF1 command decoder + SIMD UNPACK (all formats V4-32..S-8 + V4-5, Mode 0/1/2,
//     masking/STMASK/STROW/STCOL, skipping & filling writes, FLG TOPS offset).
//   - All 4 God Hand VU1 microprogram overrides bit-exact with ps3_vu1_overrides.cpp:
//       Slot 0: 0xA67BA8497894149E (P04 — 3-Bone Skinning + 3-Light Diffuse)
//       Slot 1: 0xAD10AB6A4841D2B0 (P04-Rim — 3-Bone Skinning + 3-Light + Rim Alpha)
//       Slot 2: 0x5DCE334B68799D95 (P17 — Stage Geometry + 6-Plane S-H Frustum Clipper)
//       Slot 3: 0xE5DECB792CCB3FCD (P14 — High-Bank 0x2000 Effects / Particles / HUD)
//   - Double-buffered fenced MFC output (`mfc_put` verts + `mfc_putf` cmd + `mfc_putf` writeIdx)
//     streaming `SpuDirectVert` strips concurrently to PPU -> RSX.

#include <spu_intrinsics.h>
#include <spu_mfcio.h>
#include <sys/spu_thread.h>

#include <cstdint>
#include <cstring>

#include "spu_vif_vu1_shared.h"

using namespace ps3::spu;

namespace
{
    // =========================================================================
    // MFC DMA Tags & Local Store Buffers (total LS footprint <= 190 KiB)
    // =========================================================================
    constexpr uint32_t kTagIn0        = 0u;
    constexpr uint32_t kTagIn1        = 1u;
    constexpr uint32_t kTagSliceDesc0 = 2u;
    constexpr uint32_t kTagCtrl       = 3u;
    constexpr uint32_t kTagOut0       = 4u; // Double-buffered output batch tag 0
    constexpr uint32_t kTagOut1       = 5u; // Double-buffered output batch tag 1
    constexpr uint32_t kTagSliceDesc1 = 6u;

    constexpr uint32_t kOutBatchMaxCmds  = 24u;
    constexpr uint32_t kOutBatchMaxVerts = 504u; // 504 * 32 = 16,128 B <= 16,384 B (168 tris/chunk)

    constexpr uint32_t kMaxChunkBytes    = 16352u; // (15 + 16352 + 15) & ~15 = 16368 <= 16384
    constexpr uint32_t kMaxBatchDmaBytes = 16384u;
    static_assert(kMaxChunkBytes + 15u <= kMaxBatchDmaBytes && kMaxBatchDmaBytes % 16u == 0u);
    constexpr uint32_t kMaxBatchEntries  = 128u;
    constexpr uint32_t kSliceWinShift    = 7u;
    constexpr uint32_t kSliceWinCap      = 1u << kSliceWinShift; // 128 descriptors (2 KiB per bank)
    constexpr uint32_t kSliceWinMask     = kSliceWinCap - 1u;
    constexpr uint32_t kSliceWinBanks    = 4u;                   // 4 banks * 2 KiB = 8 KiB (retains W-1 for fallback)
    constexpr uint32_t kSliceWinBankMask = kSliceWinBanks - 1u;
    constexpr uint32_t kPs2RamSize       = 32u * 1024u * 1024u;
    constexpr uint32_t kPs2SprSize       = 16u * 1024u;
    constexpr uint32_t kVu1Qwords        = 0x400u;

    constexpr uint32_t kVuCodeLowCap     = 4608u; // Covers P04 (1328), P08 (1800), P17 (4584)
    constexpr uint32_t kVuCodeHighCap    = 1024u; // Covers P14 (904)

    struct alignas(16) BatchEntry
    {
        uint32_t sliceIdx;
        uint32_t sliceOff;
        const uint8_t *ptr; // In the input buffer or inline data. Null for a skipped DIRECT.
        uint32_t len;       // Logical byte length, including skipped DIRECT.
    };
    static_assert(sizeof(BatchEntry) == 16u, "BatchEntry must fit in one LS quadword");

    struct alignas(128) BatchSourceBuf
    {
        uint64_t data[kMaxBatchEntries]; // Inline bytes, or XDR EA of the first byte of this entry.
        uint8_t  tailPad[32]; // Guard for loadUnaligned16Ls at the end of the buffer.
    };

    alignas(128) uint8_t            g_lsVuData[kSpuVu1DataSize];
    alignas(128) uint8_t            g_lsVuCodeLow[kVuCodeLowCap];
    alignas(128) uint8_t            g_lsVuCodeHigh[kVuCodeHighCap];
    alignas(128) uint8_t            g_lsInBuf[2][kMaxBatchDmaBytes + 32u];
    alignas(128) uint8_t            g_lsSplitBuf[4096u + 32u];
    alignas(128) mfc_list_element_t g_lsDmaList[2][kMaxBatchEntries];
    alignas(128) BatchEntry         g_batchEntries[2][kMaxBatchEntries];
    alignas(128) BatchSourceBuf     g_batchSource[2];
    alignas(128) SpuDirectVert      g_lsVtxBuf[200u]; // Spill buffer ONLY when P17 emits a mid-strip clipped fan
    alignas(128) SpuDirectVert      g_lsFanBuf[16u];
    constexpr uint32_t kDmaCacheSets      = 32u;
    constexpr uint32_t kDmaCacheLineBytes = 256u;
    constexpr uint32_t kDmaCacheLines     = kDmaCacheSets * 2u + 1u; // Two ways per set and one prefetch buffer.
    constexpr uint32_t kDmaCacheSlotBits  = 7u;
    constexpr uint32_t kDmaCacheSlotMask  = (1u << kDmaCacheSlotBits) - 1u;
    constexpr uint32_t kDmaCacheEmptyKey  = ~uint32_t{0} >> kDmaCacheSlotBits;
    constexpr uint32_t kTagDmaPf          = 7u; // Non-blocking tag-cache line prefetch tag
    static_assert(kDmaCacheLines <= kDmaCacheSlotMask + 1u);
    static_assert(kPs2RamSize % kDmaCacheLineBytes == 0u && kPs2SprSize % kDmaCacheLineBytes == 0u);
    static_assert((kPs2RamSize + kPs2SprSize) / kDmaCacheLineBytes <= kDmaCacheEmptyKey);
    static_assert(kSliceWinCap >= kMaxBatchEntries);

    alignas(128) SpuDirectVert      g_lsVtxBatch[2][kOutBatchMaxVerts + 3u]; // +3 guard verts for branchless TRISTRIP emit
    alignas(128) SpuOutCmd          g_lsCmdBatch[2][kOutBatchMaxCmds];
    alignas(128) SpuDirectVert      g_lsTailBatch[2][kOutBatchMaxCmds][2];
    alignas(128) SpuProducerState   g_lsProdBatch[2];
    alignas(128) SpuSliceDesc       g_lsSlices[kSliceWinBanks][kSliceWinCap];
    alignas(128) uint8_t            g_lsDmaTagCache[kDmaCacheLines][kDmaCacheLineBytes];
    alignas(16)  vec_uint4          g_dmaCacheSets[kDmaCacheSets]; // Two packed keys and buffer indices, MRU first.
    alignas(16)  uint8_t            g_lsDmaTagTail[32u];
    uint32_t                        g_dmaPfKey = kDmaCacheEmptyKey;
    uint32_t                        g_dmaPfSlot = kDmaCacheLines - 1u;
    uint32_t                        g_dmaPfPending = 0u;
    alignas(128) SpuChainRequest    g_lsReq;
    alignas(128) SpuSyncOut         g_lsSyncOut;
    alignas(128) SpuProducerState   g_lsProd;
    alignas(128) SpuConsumerState   g_lsCons;

    constexpr uint32_t kBatchCmdLimitSteady = 20u; // Pass 67: larger steady batch cap for DirectRsxTris coalescing & fewer EIB flushes
    uint32_t g_chainBatchesFlushed          = 0u;

    static inline __attribute__((always_inline)) uint32_t activeBatchCmdLimit() noexcept
    {
        if (__builtin_expect(g_chainBatchesFlushed >= 4u, 1))
            return kBatchCmdLimitSteady;
        return (g_chainBatchesFlushed < 2u) ? 2u : 4u;
    }

    uint64_t g_ctrlEa             = 0ull;
    uint32_t g_idleSpinTicks      = 2880000u; // ~36 ms @ 79.8 MHz SPU decrementer (0 = block immediately)
    uint32_t g_outBufSlot         = 0u;
    uint32_t g_outBatchCmdCount   = 0u;
    uint32_t g_outBatchCmdStart   = 0u;
    uint32_t g_outBatchVtxCount   = 0u;
    uint32_t g_outBatchVtxStart   = 0u;
    uint32_t g_outBatchTailMask   = 0u;
    uint32_t g_vtxRingTail        = 0u; // Monotonic vertex slot index in XDR vtxRing
    uint32_t g_vtxRingCap         = kSpuVtxRingCapacity;
    uint32_t g_vtxRingMask        = kSpuVtxRingMask;
    uint32_t g_mpgSeq             = 0u; // Monotonic MPG sequence within lifetime
    uint32_t g_lastDirectPrimVal  = 0xFFFFFFFFu;
    bool     g_lsVuDataModified   = false;
    bool     g_vuCodeLowDirty     = false;
    bool     g_vuCodeHighDirty    = false;

    int32_t  g_lowOvrSlot  = -1;
    uint32_t g_lowLen      = 0u;
    int32_t  g_highOvrSlot = -1;
    uint32_t g_highLen     = 0u;

    uint64_t g_slotCalls[4] = {0u, 0u, 0u, 0u};
    uint64_t g_slotTicks[4] = {0u, 0u, 0u, 0u};
    uint32_t g_totalOvrKicks = 0u;

    uint32_t g_profSegStartDec  = 0u;
    uint32_t g_profDmaWalkTicks = 0u;
    uint32_t g_profInWaitTicks  = 0u;
    uint32_t g_profOutWaitTicks = 0u;
    uint32_t g_profUnpackTicks  = 0u;
    uint32_t g_profUnpackSample = 0u;
    uint32_t g_profDmaTagMisses = 0u;
    uint32_t g_profSeekCount    = 0u;
    uint32_t g_profDirectCount  = 0u;

    vec_uint4  g_p17LastC2s0        = {0u, 0u, 0u, 0u};
    vec_uint4  g_p17LastC2s1        = {0u, 0u, 0u, 0u};
    vec_uint4  g_p17LastC2s3        = {0u, 0u, 0u, 0u};
    vec_float4 g_p17CachedClipScale = {1.0f, 1.0f, 1.0f, 1.0f};
    vec_float4 g_p17CachedInvC2sX   = {1.0f, 1.0f, 1.0f, 1.0f};
    vec_float4 g_p17CachedInvC2sY   = {1.0f, 1.0f, 1.0f, 1.0f};
    bool       g_p17GuardCacheValid = false;

    uint32_t g_dmaOutTagAddr    = 0u;
    uint32_t g_dmaOutChcr       = 0u;
    uint32_t g_dmaOutAsr0       = 0u;
    uint32_t g_dmaOutAsr1       = 0u;
    uint32_t g_dmaOutSpillCount = 0u;

    // =========================================================================
    // Low-Level MFC Wait & 1-Instruction SIMD Endian Helpers (ZERO __bswap calls!)
    // =========================================================================
    using u16_a2_t = uint16_t __attribute__((__may_alias__, __aligned__(2)));
    using u32_a4_t = uint32_t __attribute__((__may_alias__, __aligned__(4)));
    using u64_a8_t = uint64_t __attribute__((__may_alias__, __aligned__(8)));

    static constexpr vec_uchar16 kSwap32 = {
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12
    };
    static constexpr vec_uchar16 kSwap64 = {
        7, 6, 5, 4,  3, 2, 1, 0,  15, 14, 13, 12,  11, 10, 9, 8
    };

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

    static inline __attribute__((always_inline)) uint32_t readDec() noexcept
    {
        return spu_read_decrementer();
    }

    // Local LS signal1 poll for up to g_idleSpinTicks decrementer ticks (ZERO EIB traffic, ZERO PPU CPU)
    // before falling back to blocking LV2 spu_read_signal1() (eliminates ~465 us/chain wakeup stall).
    static inline uint32_t waitSignal1() noexcept
    {
        if (__builtin_expect(spu_stat_signal1() != 0u, 1))
            return spu_read_signal1();
        const uint32_t maxTicks = g_idleSpinTicks;
        if (maxTicks != 0u)
        {
            const uint32_t startDec = spu_read_decrementer();
            do
            {
                if (spu_stat_signal1() != 0u)
                    return spu_read_signal1();
            } while (static_cast<uint32_t>(startDec - spu_read_decrementer()) < maxTicks);
        }
        return spu_read_signal1();
    }

    static inline __attribute__((always_inline)) uint16_t bswap16(uint16_t v) noexcept
    {
        return static_cast<uint16_t>((v >> 8u) | (v << 8u));
    }

    static inline __attribute__((always_inline)) uint32_t bswap32(uint32_t v) noexcept
    {
        const vec_uchar16 vv = (vec_uchar16)spu_promote(v, 0);
        return spu_extract((vec_uint4)spu_shuffle(vv, vv, kSwap32), 0);
    }

    static inline __attribute__((always_inline)) uint64_t bswap64(uint64_t v) noexcept
    {
        const vec_uchar16 vv = (vec_uchar16)spu_promote(v, 0);
        return spu_extract((vec_ullong2)spu_shuffle(vv, vv, kSwap64), 0);
    }

    static inline __attribute__((always_inline)) uint16_t leLoadU16(const uint8_t *p) noexcept
    {
        return bswap16(*reinterpret_cast<const u16_a2_t *>(p));
    }

    static inline __attribute__((always_inline)) uint32_t leLoadU32(const uint8_t *p) noexcept
    {
        return bswap32(*reinterpret_cast<const u32_a4_t *>(p));
    }

    static inline __attribute__((always_inline)) uint32_t loadRawU32(const uint8_t *p) noexcept
    {
        return *reinterpret_cast<const u32_a4_t *>(p);
    }

    // Each little-endian VIF opcode is in the low byte of its raw big-endian word.
    static inline bool looksLikeDirectTte(uint64_t raw) noexcept
    {
        const uint32_t op0 = static_cast<uint32_t>(raw >> 32u) & 0x7Fu;
        const uint32_t op1 = static_cast<uint32_t>(raw) & 0x7Eu;
        constexpr uint32_t kNoPayloadOps = 0xFFu | (1u << 0x10u) | (1u << 0x11u) |
            (1u << 0x13u) | (1u << 0x14u) | (1u << 0x15u) | (1u << 0x17u);
        return op1 == 0x50u && op0 < 32u && ((kNoPayloadOps >> op0) & 1u) != 0u;
    }

    static inline __attribute__((always_inline)) uint64_t leLoadU64(const uint8_t *p) noexcept
    {
        return bswap64(*reinterpret_cast<const u64_a8_t *>(p));
    }

    static inline __attribute__((always_inline)) void leStoreU32(uint8_t *p, uint32_t v) noexcept
    {
        *reinterpret_cast<u32_a4_t *>(p) = bswap32(v);
    }

    static inline __attribute__((always_inline)) float bitsToFloat(uint32_t bits) noexcept
    {
        return spu_extract((vec_float4)spu_promote(bits, 0), 0);
    }

    static inline __attribute__((always_inline)) uint32_t floatToBits(float f) noexcept
    {
        return spu_extract((vec_uint4)spu_promote(f, 0), 0);
    }

    // =========================================================================
    // SPU SIMD Constants & Primitives
    // =========================================================================
    static constexpr vec_uchar16 kPermYXZW = {
        4, 5, 6, 7,  0, 1, 2, 3,  8, 9, 10, 11,  12, 13, 14, 15
    };
    // Big-Endian pack of [s, t, (r<<24)|(g<<16)|(b<<8)|a, 0] from (vStq, vColOut).
    static constexpr vec_uchar16 kPermStRgba = {
        0, 1, 2, 3,  4, 5, 6, 7,  19, 23, 27, 31,  0x80, 0x80, 0x80, 0x80
    };

    alignas(16) static constexpr vec_uchar16 kSplatWPerm[4] = {
        { 0,  1,  2,  3,   0,  1,  2,  3,   0,  1,  2,  3,   0,  1,  2,  3},
        { 4,  5,  6,  7,   4,  5,  6,  7,   4,  5,  6,  7,   4,  5,  6,  7},
        { 8,  9, 10, 11,   8,  9, 10, 11,   8,  9, 10, 11,   8,  9, 10, 11},
        {12, 13, 14, 15,  12, 13, 14, 15,  12, 13, 14, 15,  12, 13, 14, 15},
    };

    alignas(16) static constexpr vec_uchar16 kAlignPerm[16] = {
        { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15},
        { 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16},
        { 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17},
        { 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18},
        { 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19},
        { 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20},
        { 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21},
        { 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22},
        { 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23},
        { 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24},
        {10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25},
        {11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26},
        {12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27},
        {13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28},
        {14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29},
        {15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30},
    };

    // Callers provide guard bytes beyond the logical data for the second aligned load.
    static inline __attribute__((always_inline)) vec_uchar16 loadUnaligned16Ls(const uint8_t *ptr) noexcept
    {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        const uint32_t off = static_cast<uint32_t>(addr & 15u);
        const vec_uchar16 *base = reinterpret_cast<const vec_uchar16 *>(addr & ~uintptr_t(15u));
        return spu_shuffle(base[0], base[1], kAlignPerm[off]);
    }

    static constexpr vec_uint4 kMaskXYZ    = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u};
    static constexpr vec_uint4 kMaskZW     = {0x00000000u, 0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFFu};
    static constexpr vec_uint4 kMaskW      = {0x00000000u, 0x00000000u, 0x00000000u, 0xFFFFFFFFu};
    static constexpr vec_uint4 kMaskDirect = {0x0000FFFFu, 0x0000FFFFu, 0x00FFFFFFu, 0x000000FFu};
    static constexpr vec_uint4 kSignBit    = {0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};
    static constexpr vec_uint4 kAbsMask    = {0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu};
    static constexpr vec_uint4 kExpMask    = {0x7F800000u, 0x7F800000u, 0x7F800000u, 0x7F800000u};
    static constexpr vec_uint4 kDenormLim  = {0x007FFFFFu, 0x007FFFFFu, 0x007FFFFFu, 0x007FFFFFu};
    static constexpr vec_uint4 kFltMinU    = {0x00800000u, 0x00800000u, 0x00800000u, 0x00800000u};
    static constexpr vec_uint4 kFltMaxU    = {0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu};

    static constexpr vec_float4 kOne       = {1.0f, 1.0f, 1.0f, 1.0f};
    static constexpr vec_float4 kNegOne    = {-1.0f, -1.0f, -1.0f, -1.0f};
    static constexpr vec_float4 kOneZ      = {0.0f, 0.0f, 1.0f, 0.0f};
    static constexpr vec_float4 kHalf      = {0.5f, 0.5f, 0.5f, 0.5f};
    static constexpr vec_float4 k255       = {255.0f, 255.0f, 255.0f, 255.0f};
    static constexpr vec_float4 kEpsQ      = {1.0e-8f, 1.0e-8f, 1.0e-8f, 1.0e-8f};
    static constexpr vec_uint4  kScale001U = {0x3C23D70Au, 0x3C23D70Au, 0x3C23D70Au, 0x3C23D70Au};
    static constexpr vec_uint4  kInv127U   = {0x3C010204u, 0x3C010204u, 0x3C010204u, 0x3C010204u};

    constexpr uint32_t kWeight100Raw = 0x64000000u; // LE 100 read as BE raw word

    template <unsigned Lane>
    static inline __attribute__((always_inline)) vec_float4 splatF(vec_float4 v) noexcept
    {
        return spu_shuffle(v, v, kSplatWPerm[Lane & 3u]);
    }

    static inline __attribute__((always_inline)) vec_float4 spuMaxF(vec_float4 a, vec_float4 b) noexcept
    {
        return spu_sel(b, a, spu_cmpgt(a, b));
    }

    static inline __attribute__((always_inline)) vec_float4 spuMinF(vec_float4 a, vec_float4 b) noexcept
    {
        return spu_sel(a, b, spu_cmpgt(a, b));
    }

    static inline __attribute__((always_inline)) vec_float4 spuAbsF(vec_float4 v) noexcept
    {
        return (vec_float4)spu_andc((vec_uint4)v, kSignBit);
    }

    // Load/Store 16-byte aligned Little-Endian qword in g_lsVuData (byte-swapped to host BE).
    static inline __attribute__((always_inline)) vec_float4 ldqF(const uint8_t *ptr) noexcept
    {
        const vec_uchar16 raw = *reinterpret_cast<const vec_uchar16 *>(ptr);
        return (vec_float4)spu_shuffle(raw, raw, kSwap32);
    }

    static inline __attribute__((always_inline)) vec_int4 ldqS(const uint8_t *ptr) noexcept
    {
        const vec_uchar16 raw = *reinterpret_cast<const vec_uchar16 *>(ptr);
        return (vec_int4)spu_shuffle(raw, raw, kSwap32);
    }

    static inline __attribute__((always_inline)) void stqF(uint8_t *ptr, vec_float4 v) noexcept
    {
        const vec_uchar16 raw = (vec_uchar16)v;
        *reinterpret_cast<vec_uchar16 *>(ptr) = spu_shuffle(raw, raw, kSwap32);
    }

    static inline __attribute__((always_inline)) void stqXYZ(uint8_t *ptr, vec_float4 v) noexcept
    {
        const vec_uchar16 cur = *reinterpret_cast<const vec_uchar16 *>(ptr);
        const vec_uchar16 swp = spu_shuffle((vec_uchar16)v, (vec_uchar16)v, kSwap32);
        *reinterpret_cast<vec_uchar16 *>(ptr) = spu_sel(cur, swp, (vec_uchar16)kMaskXYZ);
    }

    static inline __attribute__((always_inline)) void copyQwordRaw(uint8_t *dst, const uint8_t *src) noexcept
    {
        *reinterpret_cast<vec_uchar16 *>(dst) = *reinterpret_cast<const vec_uchar16 *>(src);
    }

    static inline __attribute__((always_inline)) vec_float4 loadVf(const SpuVu1Regs &st, uint32_t idx) noexcept
    {
        return *reinterpret_cast<const vec_float4 *>(st.vf[idx]);
    }

    static inline __attribute__((always_inline)) void storeVf(SpuVu1Regs &st, uint32_t idx, vec_float4 v) noexcept
    {
        *reinterpret_cast<vec_float4 *>(st.vf[idx]) = v;
    }

    // 100% branchless, full-23-bit SPU reciprocal matching vmxRcpExact + vmxRcpSlow bit-for-bit!
    // Handles zero/subnormal -> +/-FLT_MAX and inf/NaN -> +/-0.0f without relying on IEEE NaN
    // (Cell SPU single-precision FPU has no NaN/Inf).
    static inline __attribute__((always_inline)) vec_float4 spuRcpExact(vec_float4 vW) noexcept
    {
        const vec_uint4 uW         = (vec_uint4)vW;
        const vec_uint4 absW       = spu_and(uW, kAbsMask);
        const vec_uint4 isZero     = spu_cmpgt(kFltMinU, absW);
        const vec_uint4 isInfOrNan = spu_cmpgt(absW, kFltMaxU);
        const vec_uint4 bad        = spu_or(isZero, isInfOrNan);
        const vec_float4 safeW     = spu_sel(vW, kOne, bad);
        const vec_float4 y0        = spu_re(safeW);
        const vec_float4 y1        = spu_madd(spu_nmsub(safeW, y0, kOne), y0, y0);
        // Clamp extended-exponent SPU result (> FLT_MAX) to +/-FLT_MAX.
        const vec_uint4 uY1        = (vec_uint4)y1;
        const vec_uint4 overMax    = spu_cmpgt(spu_and(uY1, kAbsMask), kFltMaxU);
        const vec_uint4 clamped    = spu_sel(uY1, spu_or(spu_and(uY1, kSignBit), kFltMaxU), overMax);
        const vec_uint4 zeroFb     = spu_or(spu_and(uW, kSignBit), kFltMaxU);
        const vec_uint4 infFb      = spu_and(uW, kSignBit);
        const vec_uint4 res        = spu_sel(clamped, zeroFb, isZero);
        return (vec_float4)spu_sel(res, infFb, isInfOrNan);
    }

    // Pure branchless SPU backface cross-Z sign-bit test (returns 0 or 1; bit-exact match to VU1 OPMULA+OPMSUB).
    static inline __attribute__((always_inline)) uint32_t spuCrossZNegativeBit(
        vec_float4 eA, vec_float4 eB, bool flip) noexcept
    {
        const vec_float4 eB_yx    = spu_shuffle(eB, eB, kPermYXZW);
        const vec_float4 prod     = spu_mul(eA, eB_yx);
        const vec_float4 p0       = splatF<0u>(prod);
        const vec_float4 p1       = splatF<1u>(prod);
        const vec_uint4  flipMask = spu_splats(0u - static_cast<uint32_t>(flip));
        const vec_float4 diff     = spu_sel(spu_sub(p0, p1), spu_sub(p1, p0), flipMask);
        return spu_extract((vec_uint4)diff, 0) >> 31u;
    }

    static inline __attribute__((always_inline)) bool spuCrossZNegative(vec_float4 eA, vec_float4 eB, bool flip) noexcept
    {
        return spuCrossZNegativeBit(eA, eB, flip) != 0u;
    }

    // Branchless bit-exact PS2 VU1 CLIPw.xyz 6-bit mask extractor using SPU integer compare + gb.
    // Fully branchless (ZERO conditional branch mispredicts inside P04/P17/P14 hot loops!).
    static inline __attribute__((always_inline)) uint32_t spuClip6(vec_float4 vClip) noexcept
    {
        // On Cell SPU, bit-interleaving gPos[2:0] and gNeg[2:0] via 2x shufb/rot is faster than
        // a 1-byte LUT load (which needs a+lqx+rotqby+andi) and uses ZERO LS load slots!
        // gPos = spu_gather(vGtPos) puts [x>w, y>w, z>w, w>w] in bits [3, 2, 1, 0].
        // Wanted VU1 clip6: bit0=(x>w), bit1=(x<-w), bit2=(y>w), bit3=(y<-w), bit4=(z>w), bit5=(z<-w).
        static constexpr vec_uint4 kClipPosW = {0x01u, 0x04u, 0x10u, 0x00u};
        static constexpr vec_uint4 kClipNegW = {0x02u, 0x08u, 0x20u, 0x00u};
        const vec_float4 vW       = splatF<3u>(vClip);
        const vec_uint4  vZeroU   = spu_splats(0u);
        const vec_uint4  uW       = (vec_uint4)vW;
        const vec_uint4  vExpZero = spu_cmpeq(spu_and(uW, kExpMask), vZeroU);
        const vec_int4   vLimit   = (vec_int4)spu_sel(spu_and(uW, kAbsMask), kDenormLim, vExpZero);
        const vec_int4   vPos     = (vec_int4)vClip;
        const vec_int4   vNeg     = (vec_int4)spu_xor((vec_uint4)vClip, kSignBit);
        const vec_uint4  vGtPos   = spu_cmpgt(vPos, vLimit);
        const vec_uint4  vGtNeg   = spu_cmpgt(vNeg, vLimit);
        const vec_uint4  vBits    = spu_or(spu_and(vGtPos, kClipPosW), spu_and(vGtNeg, kClipNegW));
        return spu_extract(spu_orx(vBits), 0);
    }

    // Packs 1 bit-exact SpuDirectVert / Vu1DirectVert (32 bytes = 2 qword stores, Big-Endian).
    // uAdc lane 3 must hold 0 or 1 (bits 31..1 == 0).
    static inline __attribute__((always_inline)) void storeDirectVert(
        SpuDirectVert *dst, vec_float4 vStq, vec_int4 vColOut, vec_int4 vXyzf,
        vec_uint4 uAdc, vec_float4 vZero) noexcept
    {
        vec_float4 *dstQ = reinterpret_cast<vec_float4 *>(dst);
        const vec_uint4 uXyzf   = (vec_uint4)vXyzf;
        const vec_uint4 uShr4   = spu_rlmask(uXyzf, -4);
        const vec_uint4 uMasked = spu_and(spu_sel(uXyzf, uShr4, kMaskZW), kMaskDirect);

        // Qword 0: { float(u16(x))/16.0f, float(u16(y))/16.0f, float(u24(z>>4)), (|q|<=1e-8?1:q) }
        const vec_float4 vXY      = spu_convtf(uMasked, 4);
        const vec_float4 vZ       = spu_convtf(uMasked, 0);
        const vec_float4 vXYZ     = spu_sel(vXY, vZ, kMaskZW);
        const vec_uint4  qGtEps   = spu_cmpabsgt(vStq, kEpsQ);
        const vec_float4 vStqFixQ = spu_sel(kOne, vStq, qGtEps);
        const vec_float4 vQ3      = spu_rlqwbyte(vStqFixQ, 12); // lane 2 (q) -> lane 3
        dstQ[0] = spu_sel(vXYZ, vQ3, kMaskW);
        (void)vZero;

        // Qword 1 (Big-Endian): { s, t, (r<<24)|(g<<16)|(b<<8)|a, (fog<<24)|(adc<<16) }
        const vec_float4 vStRgba      = (vec_float4)spu_shuffle((vec_uchar16)vStq, (vec_uchar16)vColOut, kPermStRgba);
        const vec_uint4  vFogAdcLow16 = spu_or(spu_sl(uMasked, 8), uAdc);
        const vec_float4 vFogAdc      = (vec_float4)spu_sl(vFogAdcLow16, 16);
        dstQ[1] = spu_sel(vStRgba, vFogAdc, kMaskW);
    }

    // Packs 1 bit-exact RSX-ready triangle vertex (adc=0) into two SIMD qwords (zero g_lsVtxBuf traffic!).
    // Requires tme == true so q sanitization matches storeDirectVert + sanitizeQ0 bit-for-bit.
    static inline __attribute__((always_inline)) void packDirectRsxVertTme(
        vec_float4 vStq, vec_int4 vColOut, vec_int4 vXyzf,
        vec_uint4 &outQ0, vec_uint4 &outQ1) noexcept
    {
        const vec_uint4 uXyzf   = (vec_uint4)vXyzf;
        const vec_uint4 uShr4   = spu_rlmask(uXyzf, -4);
        const vec_uint4 uMasked = spu_and(spu_sel(uXyzf, uShr4, kMaskZW), kMaskDirect);

        const vec_float4 vXY      = spu_convtf(uMasked, 4);
        const vec_float4 vZ       = spu_convtf(uMasked, 0);
        const vec_float4 vXYZ     = spu_sel(vXY, vZ, kMaskZW);
        const vec_uint4  qGtEps   = spu_cmpabsgt(vStq, kEpsQ);
        const vec_float4 vStqFixQ = spu_sel(kOne, vStq, qGtEps);
        const vec_float4 vQ3      = spu_rlqwbyte(vStqFixQ, 12);
        outQ0 = (vec_uint4)spu_sel(vXYZ, vQ3, kMaskW);

        const vec_uint4 vStRgba = (vec_uint4)spu_shuffle((vec_uchar16)vStq, (vec_uchar16)vColOut, kPermStRgba);
        const vec_uint4 vFogHi  = spu_sl(uMasked, 24); // lane 3: (fog << 24), adc = 0
        outQ1 = spu_sel(vStRgba, vFogHi, kMaskW);
    }

    // Packs 2 bit-exact RSX-ready triangle vertices (adc=0) into SIMD qwords simultaneously,
    // hiding SPU 6-cycle FPU/conversion latencies across vertex A and vertex B!
    static inline __attribute__((always_inline)) void packDirectRsxVertTme2(
        vec_float4 vStqA, vec_int4 vColOutA, vec_int4 vXyzfA,
        vec_float4 vStqB, vec_int4 vColOutB, vec_int4 vXyzfB,
        vec_uint4 &outQ0A, vec_uint4 &outQ1A,
        vec_uint4 &outQ0B, vec_uint4 &outQ1B) noexcept
    {
        const vec_uint4 uXyzfA   = (vec_uint4)vXyzfA;
        const vec_uint4 uXyzfB   = (vec_uint4)vXyzfB;
        const vec_uint4 uShr4A   = spu_rlmask(uXyzfA, -4);
        const vec_uint4 uShr4B   = spu_rlmask(uXyzfB, -4);
        const vec_uint4 uMaskedA = spu_and(spu_sel(uXyzfA, uShr4A, kMaskZW), kMaskDirect);
        const vec_uint4 uMaskedB = spu_and(spu_sel(uXyzfB, uShr4B, kMaskZW), kMaskDirect);

        const vec_float4 vXYA      = spu_convtf(uMaskedA, 4);
        const vec_float4 vXYB      = spu_convtf(uMaskedB, 4);
        const vec_float4 vZA       = spu_convtf(uMaskedA, 0);
        const vec_float4 vZB       = spu_convtf(uMaskedB, 0);
        const vec_uint4  qGtEpsA   = spu_cmpabsgt(vStqA, kEpsQ);
        const vec_uint4  qGtEpsB   = spu_cmpabsgt(vStqB, kEpsQ);
        const vec_float4 vXYZA     = spu_sel(vXYA, vZA, kMaskZW);
        const vec_float4 vXYZB     = spu_sel(vXYB, vZB, kMaskZW);
        const vec_float4 vStqFixQA = spu_sel(kOne, vStqA, qGtEpsA);
        const vec_float4 vStqFixQB = spu_sel(kOne, vStqB, qGtEpsB);
        const vec_float4 vQ3A      = spu_rlqwbyte(vStqFixQA, 12);
        const vec_float4 vQ3B      = spu_rlqwbyte(vStqFixQB, 12);
        outQ0A = (vec_uint4)spu_sel(vXYZA, vQ3A, kMaskW);
        outQ0B = (vec_uint4)spu_sel(vXYZB, vQ3B, kMaskW);

        const vec_uint4 vStRgbaA = (vec_uint4)spu_shuffle((vec_uchar16)vStqA, (vec_uchar16)vColOutA, kPermStRgba);
        const vec_uint4 vStRgbaB = (vec_uint4)spu_shuffle((vec_uchar16)vStqB, (vec_uchar16)vColOutB, kPermStRgba);
        const vec_uint4 vFogHiA  = spu_sl(uMaskedA, 24);
        const vec_uint4 vFogHiB  = spu_sl(uMaskedB, 24);
        outQ1A = spu_sel(vStRgbaA, vFogHiA, kMaskW);
        outQ1B = spu_sel(vStRgbaB, vFogHiB, kMaskW);
    }

    // Matches canTryDirectInline() in ps3_vu1_overrides.cpp bit-for-bit.
    static inline __attribute__((always_inline)) bool canTryDirectInline(
        uint64_t tagLo, uint64_t tagHi, uint32_t vertCount) noexcept
    {
        if (__builtin_expect(vertCount == 0u, 0))
            return false;
        constexpr uint64_t kTagMask = (0xFull << 60u) | (0x3ull << 58u) | (1ull << 15u) | 0x7FFFull;
        const uint64_t kTagExpect   = (3ull << 60u) | (1ull << 15u) | static_cast<uint64_t>(vertCount);
        if (__builtin_expect((tagLo & kTagMask) != kTagExpect || (tagHi & 0xFFFull) != 0x412ull, 0))
            return false;
        if (__builtin_expect(((tagLo >> 46u) & 1ull) != 0ull, 1))
        {
            const uint32_t primType = static_cast<uint32_t>((tagLo >> 47u) & 7ull);
            const bool fst = ((tagLo >> 55u) & 1ull) != 0ull;
            return !fst && (primType - 3u <= 2u);
        }
        return true;
    }

    // =========================================================================
    // Fast Inline LS Byte Copy / Compare (avoids brsl memcpy / memcmp)
    // =========================================================================
    [[gnu::noinline]]
    static void lsCopyBytes(uint8_t *__restrict__ dst, const uint8_t *__restrict__ src, uint32_t n) noexcept
    {
        uint32_t i = 0u;
        if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u)
        {
            while (i + 16u <= n)
            {
                *reinterpret_cast<vec_uchar16 *>(dst + i) = *reinterpret_cast<const vec_uchar16 *>(src + i);
                i += 16u;
            }
        }
        else if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3u) == 0u)
        {
            while (i + 4u <= n)
            {
                *reinterpret_cast<u32_a4_t *>(dst + i) = *reinterpret_cast<const u32_a4_t *>(src + i);
                i += 4u;
            }
        }
        while (i < n)
        {
            dst[i] = src[i];
            ++i;
        }
    }

    [[gnu::noinline]]
    static bool lsBytesEqual(const uint8_t *a, const uint8_t *b, uint32_t n) noexcept
    {
        uint32_t i = 0u;
        if (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 15u) == 0u)
        {
            vec_uint4 diff = spu_splats(0u);
            while (i + 16u <= n)
            {
                const vec_uint4 qa = *reinterpret_cast<const vec_uint4 *>(a + i);
                const vec_uint4 qb = *reinterpret_cast<const vec_uint4 *>(b + i);
                diff = spu_or(diff, spu_xor(qa, qb));
                i += 16u;
            }
            if (spu_extract(spu_orx(diff), 0) != 0u)
                return false;
        }
        else if (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 3u) == 0u)
        {
            uint32_t diff = 0u;
            while (i + 4u <= n)
            {
                diff |= (*reinterpret_cast<const u32_a4_t *>(a + i) ^ *reinterpret_cast<const u32_a4_t *>(b + i));
                i += 4u;
            }
            if (diff != 0u)
                return false;
        }
        while (i < n)
        {
            if (a[i] != b[i])
                return false;
            ++i;
        }
        return true;
    }

    // =========================================================================
    // Output Ring Producer (Adaptive Double-Buffered Fenced MFC DMA -> XDR)
    // =========================================================================
    static inline void refreshConsumerState() noexcept
    {
        mfc_get(&g_lsCons, g_ctrlEa + offsetof(SpuControlBlock, consumer), sizeof(SpuConsumerState), kTagCtrl, 0, 0);
        dmaWaitTag(kTagCtrl);
    }

    static inline void waitCmdRingSpace(uint32_t needed = 1u) noexcept
    {
        while ((g_lsProd.cmdWriteIdx + needed - g_lsCons.cmdReadIdx) > (kSpuCmdRingCapacity - 1u))
            refreshConsumerState();
    }

    [[gnu::noinline]]
    static void flushOutBatch(bool waitAll) noexcept
    {
        if (g_outBatchCmdCount == 0u)
        {
            if (waitAll)
                dmaWaitMask((1u << kTagOut0) | (1u << kTagOut1));
            return;
        }

        const uint32_t slot     = g_outBufSlot;
        const uint32_t tag      = kTagOut0 + slot;
        const uint32_t otherTag = kTagOut0 + (slot ^ 1u);

        const uint32_t outWait0 = readDec();
        waitCmdRingSpace(g_outBatchCmdCount);
        g_profOutWaitTicks += (outWait0 - readDec());

        if (g_outBatchVtxCount != 0u)
        {
            mfc_put(g_lsVtxBatch[slot],
                    g_lsReq.vtxRingEa + static_cast<uint64_t>(g_outBatchVtxStart) * sizeof(SpuDirectVert),
                    g_outBatchVtxCount * sizeof(SpuDirectVert), tag, 0, 0);
        }
        if (__builtin_expect(g_outBatchTailMask != 0u, 0))
        {
            uint32_t m = g_outBatchTailMask;
            uint32_t idx = 0u;
            while (m != 0u)
            {
                if ((m & 1u) != 0u)
                {
                    const uint32_t cmdSlot = g_outBatchCmdStart + idx;
                    mfc_put(g_lsTailBatch[slot][idx],
                            g_lsReq.tailRingEa + static_cast<uint64_t>(cmdSlot) * (2u * sizeof(SpuDirectVert)),
                            2u * sizeof(SpuDirectVert), tag, 0, 0);
                }
                m >>= 1u;
                ++idx;
            }
            g_outBatchTailMask = 0u;
        }

        mfc_putf(g_lsCmdBatch[slot],
                 g_lsReq.cmdRingEa + static_cast<uint64_t>(g_outBatchCmdStart) * sizeof(SpuOutCmd),
                 g_outBatchCmdCount * sizeof(SpuOutCmd), tag, 0, 0);

        // Wait for the PREVIOUS batch (slot ^ 1) to finish before publishing our producer index:
        // guarantees strict monotonic cmdWriteIdx ordering and immediately frees (slot ^ 1) for reuse!
        const uint32_t outWait1 = readDec();
        dmaWaitTag(otherTag);
        g_profOutWaitTicks += (outWait1 - readDec());

        g_lsProd.cmdWriteIdx += g_outBatchCmdCount;
        g_lsProdBatch[slot] = g_lsProd;
        mfc_putf(&g_lsProdBatch[slot],
                 g_ctrlEa + offsetof(SpuControlBlock, producer),
                 sizeof(SpuProducerState), tag, 0, 0);

        g_outBufSlot       = slot ^ 1u;
        g_outBatchCmdCount = 0u;
        g_outBatchVtxCount = 0u;
        ++g_chainBatchesFlushed;

        if (waitAll)
        {
            const uint32_t outWait2 = readDec();
            dmaWaitTag(tag);
            g_profOutWaitTicks += (outWait2 - readDec());
        }
    }

    // Reserves room in the active output batch + XDR vtxRing BEFORE writing vertices directly
    // into g_lsVtxBatch[g_outBufSlot] + g_outBatchVtxCount (eliminates g_lsVtxBuf -> batch copy!).
    static inline SpuDirectVert *beginDirectBatchVerts(uint32_t vertCount) noexcept
    {
        const uint32_t vtxCap  = g_vtxRingCap;
        const uint32_t vtxMod  = g_vtxRingTail & g_vtxRingMask;
        const uint32_t padWrap = (vtxMod + vertCount > vtxCap)
                                     ? (vtxCap - vtxMod)
                                     : 0u;
        const bool ringFull =
            (g_vtxRingTail + padWrap + vertCount - g_lsCons.vtxConsumed) > vtxCap;
        const uint32_t batchLim = activeBatchCmdLimit();
        if (g_outBatchCmdCount >= batchLim ||
            (g_outBatchCmdCount != 0u && ((g_lsProd.cmdWriteIdx + g_outBatchCmdCount) & kSpuCmdRingMask) == 0u) ||
            (g_outBatchVtxCount + vertCount > kOutBatchMaxVerts) ||
            (g_outBatchVtxCount != 0u &&
             (padWrap != 0u || (g_outBatchVtxStart + g_outBatchVtxCount + vertCount > vtxCap))) ||
            ringFull)
        {
            flushOutBatch(false);
        }
        if (__builtin_expect(ringFull, 0))
        {
            while ((g_vtxRingTail + padWrap + vertCount - g_lsCons.vtxConsumed) > vtxCap)
                refreshConsumerState();
        }
        return g_lsVtxBatch[g_outBufSlot] + g_outBatchVtxCount;
    }

    // Commits `vertCount` vertices already written to beginDirectBatchVerts(vertCount).
    static inline void commitDirectBatchVerts(
        uint32_t vertCount, uint32_t outBase, uint64_t tagLo, uint64_t tagHi) noexcept
    {
        const uint32_t vtxCap = g_vtxRingCap;
        uint32_t mod = g_vtxRingTail & g_vtxRingMask;
        if (__builtin_expect(mod + vertCount > vtxCap, 0))
        {
            g_vtxRingTail += (vtxCap - mod);
            mod = 0u;
        }
        const uint32_t vtxSlot = mod;
        g_vtxRingTail += vertCount;

        if (g_outBatchCmdCount == 0u)
            g_outBatchCmdStart = g_lsProd.cmdWriteIdx & kSpuCmdRingMask;
        if (g_outBatchVtxCount == 0u)
            g_outBatchVtxStart = vtxSlot;
        g_outBatchVtxCount += vertCount;

        SpuOutCmd &c = g_lsCmdBatch[g_outBufSlot][g_outBatchCmdCount++];
        c.op    = kSpuCmdDirectStrip;
        c.arg0  = vertCount;
        c.arg1  = vtxSlot;
        c.arg2  = outBase;
        c.u64_0 = tagLo;
        c.u64_1 = tagHi;

        if (g_outBatchCmdCount >= activeBatchCmdLimit() ||
            g_outBatchVtxCount >= 456u ||
            (g_outBatchVtxStart + g_outBatchVtxCount >= vtxCap))
            flushOutBatch(false);
    }

    [[gnu::noinline]]
    static void commitDirectRsxTrisBatchNewCmd(
        uint32_t triVertCount, uint32_t vtxSlot, bool hasLowAlpha, bool hasTail, bool isLastChunk,
        uint64_t tagLo, uint64_t tagHi,
        const SpuDirectVert *tail0, const SpuDirectVert *tail1) noexcept
    {
        const uint32_t vtxCap = g_vtxRingCap;
        if (triVertCount == 0u)
        {
            if (g_outBatchCmdCount >= activeBatchCmdLimit() ||
                (g_outBatchCmdCount != 0u && ((g_lsProd.cmdWriteIdx + g_outBatchCmdCount) & kSpuCmdRingMask) == 0u))
            {
                flushOutBatch(false);
            }
            if (g_outBatchCmdCount == 0u)
                g_outBatchCmdStart = g_lsProd.cmdWriteIdx & kSpuCmdRingMask;
        }

        const uint32_t cmdIdx = g_outBatchCmdCount++;
        if (hasTail)
        {
            g_lsTailBatch[g_outBufSlot][cmdIdx][0] = *tail0;
            g_lsTailBatch[g_outBufSlot][cmdIdx][1] = *tail1;
            g_outBatchTailMask |= (1u << cmdIdx);
        }

        SpuOutCmd &c = g_lsCmdBatch[g_outBufSlot][cmdIdx];
        c.op    = kSpuCmdDirectRsxTris;
        c.arg0  = triVertCount;
        c.arg1  = vtxSlot;
        c.arg2  = (triVertCount & kRsxTriSlotsMask) |
                  (hasLowAlpha ? kRsxTriFlagHasLowAlpha : 0u) |
                  (hasTail     ? kRsxTriFlagHasTail     : 0u) |
                  (isLastChunk ? kRsxTriFlagLastChunk   : 0u);
        c.u64_0 = tagLo;
        c.u64_1 = tagHi;

        if (g_outBatchCmdCount >= activeBatchCmdLimit() ||
            g_outBatchVtxCount >= 456u ||
            (g_outBatchVtxCount != 0u && (g_outBatchVtxStart + g_outBatchVtxCount >= vtxCap)))
            flushOutBatch(false);
    }

    // Commits `triVertCount` pre-expanded RSX triangle vertices already written via beginDirectBatchVerts
    // (or 0 verts when an entire strip was culled/clipped), plus an optional 2-vert raw tail in tailRing.
    // Pass 67: Coalesces contiguous same-PRIM TRIANGLE/TRISTRIP strips directly into the open batch
    // command, collapsing ~10-15 tiny 8-tri P04/P17 strips into ONE PPU ring dispatch!
    static inline void commitDirectRsxTrisBatch(
        uint32_t triVertCount, bool hasLowAlpha, bool isLastChunk,
        uint64_t tagLo, uint64_t tagHi,
        const SpuDirectVert *tail0 = nullptr, const SpuDirectVert *tail1 = nullptr) noexcept
    {
        const uint32_t vtxCap = g_vtxRingCap;
        uint32_t vtxSlot = 0u;
        const bool hasTail = (tail0 != nullptr && tail1 != nullptr);
        if (__builtin_expect(triVertCount != 0u, 1))
        {
            uint32_t mod = g_vtxRingTail & g_vtxRingMask;
            if (__builtin_expect(mod + triVertCount > vtxCap, 0))
            {
                g_vtxRingTail += (vtxCap - mod);
                mod = 0u;
            }
            vtxSlot = mod;
            g_vtxRingTail += triVertCount;

            if (g_outBatchCmdCount == 0u)
                g_outBatchCmdStart = g_lsProd.cmdWriteIdx & kSpuCmdRingMask;
            if (g_outBatchVtxCount == 0u)
                g_outBatchVtxStart = vtxSlot;
            g_outBatchVtxCount += triVertCount;

            // Coalesce into previous command if it is a contiguous DirectRsxTris with identical PRE+PRIM
            // and primType is TRIANGLE (3) or TRISTRIP (4) (never TRIFAN, whose hub vertex is at vtxStartSlot).
            if (__builtin_expect(g_outBatchCmdCount > 0u, 1))
            {
                const uint32_t prevIdx = g_outBatchCmdCount - 1u;
                SpuOutCmd &prev = g_lsCmdBatch[g_outBufSlot][prevIdx];
                const uint32_t curPrePrim  = static_cast<uint32_t>((tagLo >> 46u) & 0xFFFull);
                const uint32_t prevPrePrim = static_cast<uint32_t>((prev.u64_0 >> 46u) & 0xFFFull);
                const uint32_t primType    = (curPrePrim >> 1u) & 7u;
                if (__builtin_expect(prev.op == kSpuCmdDirectRsxTris &&
                                     prev.arg0 != 0u &&
                                     (primType == 3u || primType == 4u) &&
                                     prevPrePrim == curPrePrim &&
                                     (prev.arg1 + prev.arg0) == vtxSlot &&
                                     (prev.arg0 + triVertCount) <= kOutBatchMaxVerts, 1))
                {
                    const uint32_t newVerts = prev.arg0 + triVertCount;
                    prev.arg0 = newVerts;
                    if (__builtin_expect(hasTail, 0))
                    {
                        g_lsTailBatch[g_outBufSlot][prevIdx][0] = *tail0;
                        g_lsTailBatch[g_outBufSlot][prevIdx][1] = *tail1;
                        g_outBatchTailMask |= (1u << prevIdx);
                    }
                    else
                    {
                        g_outBatchTailMask &= ~(1u << prevIdx);
                    }
                    const uint32_t mergedLowAlpha =
                        (prev.arg2 & kRsxTriFlagHasLowAlpha) | (hasLowAlpha ? kRsxTriFlagHasLowAlpha : 0u);
                    prev.arg2 = (newVerts & kRsxTriSlotsMask) |
                                mergedLowAlpha |
                                (hasTail     ? kRsxTriFlagHasTail   : 0u) |
                                (isLastChunk ? kRsxTriFlagLastChunk : 0u);
                    prev.u64_0 = tagLo;
                    prev.u64_1 = tagHi;

                    if (g_outBatchVtxCount >= 456u ||
                        (g_outBatchVtxStart + g_outBatchVtxCount >= vtxCap))
                        flushOutBatch(false);
                    return;
                }
            }
        }
        commitDirectRsxTrisBatchNewCmd(triVertCount, vtxSlot, hasLowAlpha, hasTail, isLastChunk, tagLo, tagHi, tail0, tail1);
    }

    // SIMD-expands a VU1 TRIANGLE/TRISTRIP/TRIFAN strip directly into RSX-ready triangles
    // inside g_lsVtxBatch -> RSX-mapped spu_vtx_mem (eliminates PPU vertex reads/writes!).
    [[gnu::noinline]]
    static bool tryPublishDirectRsxTris(
        const SpuDirectVert *verts, uint32_t vertCount,
        uint64_t tagLo, uint64_t tagHi, int32_t knownTris = -1) noexcept
    {
        if (__builtin_expect((g_lsReq.flags & kSpuReqFlagDirectRsxVtx) == 0u, 0))
            return false;
        if (__builtin_expect(vertCount < 2u, 0))
            return false;
        // Require EOP=1, PRE=1, FLG=0 (PACKED), NLOOP==vertCount, NREG=3, REGS=0x412.
        if (__builtin_expect(((tagLo >> 15u) & 1ull) == 0ull ||
                             ((tagLo >> 46u) & 1ull) == 0ull ||
                             ((tagLo >> 58u) & 3ull) != 0ull ||
                             (tagLo & 0x7FFFull) != vertCount ||
                             ((tagLo >> 60u) & 0xFull) != 3ull ||
                             (tagHi & 0xFFFull) != 0x412ull, 0))
            return false;

        const uint32_t primVal  = static_cast<uint32_t>((tagLo >> 47u) & 0x7FFull);
        const uint32_t primType = primVal & 7u;
        const bool     iip      = ((primVal >> 3u) & 1u) != 0u;
        const bool     tme      = ((primVal >> 4u) & 1u) != 0u;
        const bool     fst      = ((primVal >> 8u) & 1u) != 0u;
        if (__builtin_expect(fst || primType < 3u || primType > 5u, 0))
            return false;

        if (primType == 3u && __builtin_expect((vertCount % 3u) != 0u, 0))
            return false;

        const vec_uint4 *const srcQ = reinterpret_cast<const vec_uint4 *>(verts);
        const uint32_t step = (primType == 3u) ? 3u : 1u;
        uint32_t totalTris = 0u;
        if (knownTris >= 0 && primType != 3u)
        {
            totalTris = static_cast<uint32_t>(knownTris);
        }
        else
        {
            for (uint32_t i = 2u; i < vertCount; i += step)
                totalTris += ((spu_extract(srcQ[i * 2u + 1u], 3) & 0x00FF0000u) == 0u) ? 1u : 0u;
        }
        const SpuDirectVert *const tail0 = (primType == 5u) ? &verts[0] : &verts[vertCount - 2u];
        const SpuDirectVert *const tail1 = &verts[vertCount - 1u];
        if (__builtin_expect(totalTris == 0u, 0))
        {
            commitDirectRsxTrisBatch(0u, false, true, tagLo, tagHi, tail0, tail1);
            return true;
        }
        const bool needTail = ((spu_extract(srcQ[(vertCount - 1u) * 2u + 1u], 3) & 0x00FF0000u) != 0u) ||
                              (!iip && primType != 3u);

        static constexpr vec_uint4  kClrAdcMask  = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFF000000u};
        static constexpr vec_uint4  kMaskRgba    = {0x00000000u, 0x00000000u, 0xFFFFFFFFu, 0x00000000u};
        static constexpr vec_uint4  kAbsMask     = {0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu};
        static constexpr vec_uint4  kNotWMask    = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u};
        static constexpr vec_uint4  kMaskAdcByte = {0x00000000u, 0x00000000u, 0x00000000u, 0x00FF0000u};
        static constexpr vec_float4 kMinQ        = {1.0e-8f, 1.0e-8f, 1.0e-8f, 1.0e-8f};
        static constexpr vec_uint4  kOneWBits    = {0u, 0u, 0u, 0x3F800000u};
        constexpr uint32_t kMaxChunkTris = kOutBatchMaxVerts / 3u; // 160 tris = 480 verts

        // Match SubmitDirectStrip q sanitization bit-for-bit (branchless): q=1.0f when !tme or |q|<=1e-8f.
        const vec_uint4 tmeMask = spu_splats(0u - static_cast<uint32_t>(tme));
        auto sanitizeQ0 = [tmeMask](vec_uint4 q0) noexcept -> vec_uint4 {
            const vec_float4 absQ = (vec_float4)spu_and(q0, kAbsMask);
            const vec_uint4  okQ  = spu_and(spu_cmpgt(absQ, kMinQ), tmeMask);
            return spu_sel(kOneWBits, q0, spu_or(kNotWMask, okQ));
        };

        // Ultra-hot branchless sliding-window fast path for single-chunk Gouraud TRISTRIP (~95%+ of draws):
        // cuts vertex loads & q-sanitization 3x and removes 50/50 ADC branch mispredicts on SPU!
        if (__builtin_expect(primType == 4u && iip && totalTris <= kMaxChunkTris, 1))
        {
            const vec_uint4 vZeroU    = spu_splats(0u);
            const uint32_t chunkVerts = totalTris * 3u;
            SpuDirectVert *const dst  = beginDirectBatchVerts(chunkVerts);
            vec_uint4 *dstQ           = reinterpret_cast<vec_uint4 *>(dst);
            vec_uint4 allHighQ1       = spu_splats(0x00000080u);

            vec_uint4 p0_q0 = sanitizeQ0(srcQ[0]);
            vec_uint4 p0_q1 = spu_and(srcQ[1], kClrAdcMask);
            vec_uint4 p1_q0 = sanitizeQ0(srcQ[2]);
            vec_uint4 p1_q1 = spu_and(srcQ[3], kClrAdcMask);

            for (uint32_t i = 2u; i < vertCount; ++i)
            {
                const vec_uint4 c_q0     = sanitizeQ0(srcQ[i * 2u + 0u]);
                const vec_uint4 raw1     = srcQ[i * 2u + 1u];
                const vec_uint4 c_q1     = spu_and(raw1, kClrAdcMask);
                const vec_uint4 isLive   = spu_cmpeq(spu_and(raw1, kMaskAdcByte), vZeroU);
                const vec_uint4 liveMask = (vec_uint4)spu_shuffle(
                    (vec_uchar16)isLive, (vec_uchar16)isLive, kSplatWPerm[3]);
                const vec_uint4 triHigh  = spu_and(spu_and(p0_q1, p1_q1), c_q1);
                allHighQ1 = spu_sel(allHighQ1, spu_and(allHighQ1, triHigh), liveMask);

                // Safe +3 vert guard tail in g_lsVtxBatch[slot] allows branchless speculative store.
                dstQ[0] = p0_q0;
                dstQ[1] = p0_q1;
                dstQ[2] = p1_q0;
                dstQ[3] = p1_q1;
                dstQ[4] = c_q0;
                dstQ[5] = c_q1;
                dstQ += (spu_extract(isLive, 3) & 6u);

                p0_q0 = p1_q0;
                p0_q1 = p1_q1;
                p1_q0 = c_q0;
                p1_q1 = c_q1;
            }

            const bool hasLowAlpha = (spu_extract(allHighQ1, 2) == 0u);
            commitDirectRsxTrisBatch(
                chunkVerts, hasLowAlpha, true, tagLo, tagHi,
                needTail ? tail0 : nullptr,
                needTail ? tail1 : nullptr);
            return true;
        }

        uint32_t curI    = 2u;
        uint32_t remTris = totalTris;
        while (remTris != 0u)
        {
            const uint32_t chunkTris  = (remTris > kMaxChunkTris) ? kMaxChunkTris : remTris;
            const uint32_t chunkVerts = chunkTris * 3u;
            SpuDirectVert *const dst  = beginDirectBatchVerts(chunkVerts);
            vec_uint4 *dstQ           = reinterpret_cast<vec_uint4 *>(dst);
            vec_uint4 allHighQ1       = spu_splats(0x00000080u);

            uint32_t emitted = 0u;
            while (emitted < chunkTris)
            {
                if (verts[curI].adc == 0u)
                {
                    const uint32_t i0 = (primType == 5u) ? 0u : (curI - 2u);
                    const uint32_t i1 = curI - 1u;
                    const uint32_t i2 = curI;

                    const vec_uint4 q0_0 = sanitizeQ0(srcQ[i0 * 2u + 0u]);
                    vec_uint4       q1_0 = spu_and(srcQ[i0 * 2u + 1u], kClrAdcMask);
                    const vec_uint4 q0_1 = sanitizeQ0(srcQ[i1 * 2u + 0u]);
                    vec_uint4       q1_1 = spu_and(srcQ[i1 * 2u + 1u], kClrAdcMask);
                    const vec_uint4 q0_2 = sanitizeQ0(srcQ[i2 * 2u + 0u]);
                    const vec_uint4 q1_2 = spu_and(srcQ[i2 * 2u + 1u], kClrAdcMask);

                    if (__builtin_expect(!iip, 0))
                    {
                        q1_0 = spu_sel(q1_0, q1_2, kMaskRgba);
                        q1_1 = spu_sel(q1_1, q1_2, kMaskRgba);
                    }

                    allHighQ1 = spu_and(allHighQ1, spu_and(spu_and(q1_0, q1_1), q1_2));

                    dstQ[0] = q0_0;
                    dstQ[1] = q1_0;
                    dstQ[2] = q0_1;
                    dstQ[3] = q1_1;
                    dstQ[4] = q0_2;
                    dstQ[5] = q1_2;
                    dstQ += 6;
                    ++emitted;
                }
                curI += step;
            }

            const bool hasLowAlpha = (spu_extract(allHighQ1, 2) == 0u);
            remTris -= chunkTris;
            const bool lastChunk = (remTris == 0u);
            commitDirectRsxTrisBatch(
                chunkVerts, hasLowAlpha, lastChunk, tagLo, tagHi,
                (lastChunk && needTail) ? tail0 : nullptr,
                (lastChunk && needTail) ? tail1 : nullptr);
        }
        return true;
    }

    static inline void publishCmdOnly(const SpuOutCmd &cmd) noexcept
    {
        const uint32_t batchLim = activeBatchCmdLimit();
        if (g_outBatchCmdCount >= batchLim ||
            (g_outBatchCmdCount != 0u && ((g_lsProd.cmdWriteIdx + g_outBatchCmdCount) & kSpuCmdRingMask) == 0u))
        {
            flushOutBatch(false);
        }
        if (g_outBatchCmdCount == 0u)
            g_outBatchCmdStart = g_lsProd.cmdWriteIdx & kSpuCmdRingMask;
        // Write both aligned quadwords without six separate LS read-modify-writes.
        const vec_uint4 header = {cmd.op, cmd.arg0, cmd.arg1, cmd.arg2};
        const vec_ullong2 data = {cmd.u64_0, cmd.u64_1};
        SpuOutCmd &dst = g_lsCmdBatch[g_outBufSlot][g_outBatchCmdCount++];
        static_assert(offsetof(SpuOutCmd, u64_0) == sizeof(header));
        __builtin_memcpy(&dst, &header, sizeof(header));
        __builtin_memcpy(reinterpret_cast<uint8_t *>(&dst) + sizeof(header), &data, sizeof(data));
        if (g_outBatchCmdCount >= activeBatchCmdLimit())
            flushOutBatch(false);
    }

    // Copies `verts` into the active batch buffer and commits (or SIMD-expands into
    // RSX-ready triangles when kSpuReqFlagDirectRsxVtx is active!).
    [[gnu::noinline]]
    static void publishDirectStrip(
        const SpuDirectVert *verts, uint32_t vertCount, uint32_t outBase,
        uint64_t tagLo, uint64_t tagHi, bool /*waitBeforeReturn*/, int32_t knownTris = -1) noexcept
    {
        if (__builtin_expect(tryPublishDirectRsxTris(verts, vertCount, tagLo, tagHi, knownTris), 1))
            return;
        SpuDirectVert *const dst = beginDirectBatchVerts(vertCount);
        const vec_uint4 *srcQ = reinterpret_cast<const vec_uint4 *>(verts);
        vec_uint4 *dstQ       = reinterpret_cast<vec_uint4 *>(dst);
        for (uint32_t i = 0u; i < vertCount; ++i)
        {
            dstQ[i * 2u + 0u] = srcQ[i * 2u + 0u];
            dstQ[i * 2u + 1u] = srcQ[i * 2u + 1u];
        }
        commitDirectBatchVerts(vertCount, outBase, tagLo, tagHi);
    }

    // Fuses any remaining buffered batch + g_lsSyncOut + final cmd (kSpuCmdChainDone / Fallback)
    // onto the active output tag (eliminates double dmaWaitTag stall on chain completion!).
    [[gnu::noinline]]
    static void syncOutStateAndPublish(
        const SpuVifRegs &vif, const SpuVu1Regs &vu1,
        bool writeVuData, const SpuOutCmd &cmd, bool setChainSeqDone = false) noexcept
    {
        if (g_outBatchCmdCount >= kOutBatchMaxCmds ||
            (g_outBatchCmdCount != 0u && ((g_lsProd.cmdWriteIdx + g_outBatchCmdCount) & kSpuCmdRingMask) == 0u))
        {
            flushOutBatch(false);
        }

        const uint32_t slot      = g_outBufSlot;
        const uint32_t tag       = kTagOut0 + slot;
        const uint32_t otherTag  = kTagOut0 + (slot ^ 1u);
        const uint32_t totalCmds = g_outBatchCmdCount + 1u;

        waitCmdRingSpace(totalCmds);

        if (g_outBatchCmdCount == 0u)
            g_outBatchCmdStart = g_lsProd.cmdWriteIdx & kSpuCmdRingMask;
        g_lsCmdBatch[slot][g_outBatchCmdCount] = cmd;

        // Wait on previous output slot before writing g_lsSyncOut and publishing cmdWriteIdx.
        dmaWaitTag(otherTag);

        g_lsSyncOut.vif = vif;
        g_lsSyncOut.vu1 = vu1;
        for (uint32_t i = 0u; i < 4u; ++i)
        {
            g_lsSyncOut.slotCalls[i] = g_slotCalls[i];
            g_lsSyncOut.slotTicks[i] = g_slotTicks[i];
            g_slotCalls[i] = 0u;
            g_slotTicks[i] = 0u;
        }
        g_lsSyncOut.totalOvrKicks      = g_totalOvrKicks;
        g_lsSyncOut.vuDataWritten      = writeVuData ? 1u : 0u;
        g_lsSyncOut.dmaTagAddr         = g_dmaOutTagAddr;
        g_lsSyncOut.dmaChcr            = g_dmaOutChcr;
        g_lsSyncOut.dmaAsr0            = g_dmaOutAsr0;
        g_lsSyncOut.dmaAsr1            = g_dmaOutAsr1;
        g_lsSyncOut.fallbackSpillCount = g_dmaOutSpillCount;
        const uint32_t nowDec = readDec();
        g_lsSyncOut.profTotalTicks     = g_profSegStartDec - nowDec;
        g_lsSyncOut.profDmaWalkTicks   = g_profDmaWalkTicks;
        g_lsSyncOut.profInWaitTicks    = g_profInWaitTicks;
        g_lsSyncOut.profOutWaitTicks   = g_profOutWaitTicks;
        g_lsSyncOut.profUnpackTicks    = g_profUnpackTicks;
        g_lsSyncOut.profDmaTagMisses   = g_profDmaTagMisses;
        g_lsSyncOut.profSeekCount      = g_profSeekCount;
        g_lsSyncOut.profDirectCount    = g_profDirectCount;
        g_profSegStartDec  = nowDec;
        g_profDmaWalkTicks = 0u;
        g_profInWaitTicks  = 0u;
        g_profOutWaitTicks = 0u;
        g_profUnpackTicks  = 0u;
        g_profDmaTagMisses = 0u;
        g_profSeekCount    = 0u;
        g_profDirectCount  = 0u;
        g_totalOvrKicks = 0u;

        if (g_outBatchVtxCount != 0u)
        {
            mfc_put(g_lsVtxBatch[slot],
                    g_lsReq.vtxRingEa + static_cast<uint64_t>(g_outBatchVtxStart) * sizeof(SpuDirectVert),
                    g_outBatchVtxCount * sizeof(SpuDirectVert), tag, 0, 0);
        }
        if (__builtin_expect(g_outBatchTailMask != 0u, 0))
        {
            uint32_t m = g_outBatchTailMask;
            uint32_t idx = 0u;
            while (m != 0u)
            {
                if ((m & 1u) != 0u)
                {
                    const uint32_t cmdSlot = g_outBatchCmdStart + idx;
                    mfc_put(g_lsTailBatch[slot][idx],
                            g_lsReq.tailRingEa + static_cast<uint64_t>(cmdSlot) * (2u * sizeof(SpuDirectVert)),
                            2u * sizeof(SpuDirectVert), tag, 0, 0);
                }
                m >>= 1u;
                ++idx;
            }
            g_outBatchTailMask = 0u;
        }

        if (writeVuData)
        {
            mfc_put(g_lsVuData, g_lsReq.vuDataEa, kSpuVu1DataSize, tag, 0, 0);
            g_lsVuDataModified = false;
        }

        mfc_put(&g_lsSyncOut, g_ctrlEa + offsetof(SpuControlBlock, syncOut),
                sizeof(SpuSyncOut), tag, 0, 0);

        mfc_putf(g_lsCmdBatch[slot],
                 g_lsReq.cmdRingEa + static_cast<uint64_t>(g_outBatchCmdStart) * sizeof(SpuOutCmd),
                 totalCmds * sizeof(SpuOutCmd), tag, 0, 0);

        g_lsProd.cmdWriteIdx += totalCmds;
        if (setChainSeqDone)
            g_lsProd.chainSeqDone = g_lsReq.chainSeq;
        g_lsProdBatch[slot] = g_lsProd;
        mfc_putf(&g_lsProdBatch[slot],
                 g_ctrlEa + offsetof(SpuControlBlock, producer),
                 sizeof(SpuProducerState), tag, 0, 0);

        g_outBufSlot       = slot ^ 1u;
        g_outBatchCmdCount = 0u;
        g_outBatchVtxCount = 0u;
        ++g_chainBatchesFlushed;

        if (writeVuData)
            dmaWaitTag(tag);
    }

    // =========================================================================
    // Double-Buffered Hardware MFC DMA-List (`mfc_getl`) Slice Streamer
    //   - Four 128-descriptor windows (8 KiB LS)
    //   - Zero-DMA inline <= 8 B TTE slices (carried inside SpuSliceDesc::ea)
    //   - Single hardware `mfc_getl` scatter-gather per up-to-128 slices / 16 KiB
    //   - Safe speculative zero-DMA VIF_DIRECT / VIF_DIRECTHL payload skip
    // =========================================================================
    struct BatchSlot
    {
        uint32_t count;
        uint32_t nextSliceIdx;
        uint32_t nextSliceOff;
        uint8_t  hasDma;
    };

    struct SliceStream
    {
        uint64_t slicesEa;
        uint32_t sliceCount;

        uint32_t winId[kSliceWinBanks];
        uint8_t  winPending[kSliceWinBanks];
        uint32_t consumerWin;

        // SPE 0 direct VIF1 DMA chain walker state (active when kSpuReqFlagWalkDmaChain is set).
        bool     dmaWalk;
        bool     dmaFinished;
        bool     dmaTieEnabled;
        bool     dmaTransferTagData;
        uint64_t rdramEa;
        uint64_t sprEa;
        uint32_t dmaTagAddr;
        uint32_t dmaChcr;
        uint32_t dmaAsr0;
        uint32_t dmaAsr1;
        uint32_t dmaAsp;
        uint32_t dmaLastTagUpper;
        uint32_t dmaTagsProcessed;
        uint32_t dmaOverflowCount;
        SpuSliceDesc dmaOverflow[4];

        BatchSlot batches[2];
        uint32_t curSlot;
        uint32_t curEntryIdx;
        uint32_t curSliceIdx;
        uint32_t curSliceOff;
        uint32_t curPos;
        const uint8_t *curPtr;
        uint32_t curLen;

        static inline bool translateDmaAddrSpu(uint32_t vaddr, uint32_t &physOut, bool &scratchOut) noexcept
        {
            if (__builtin_expect(vaddr < 0x20000000u, 1))
            {
                scratchOut = false;
                physOut = vaddr;
                return true;
            }
            if ((vaddr >= 0x70000000u && vaddr < 0x70004000u) ||
                ((vaddr & 0x80000000u) != 0u &&
                 (vaddr & 0x7FFFFFFFu) >= 0x70000000u &&
                 (vaddr & 0x7FFFFFFFu) < 0x70004000u))
            {
                scratchOut = true;
                physOut = (vaddr & 0x7FFFFFFFu) - 0x70000000u;
                return true;
            }
            scratchOut = false;
            if (vaddr >= 0x20000000u && vaddr < 0x40000000u)
            {
                physOut = vaddr & (kPs2RamSize - 1u);
                return true;
            }
            if (vaddr >= 0x80000000u && vaddr < 0xC0000000u)
            {
                physOut = vaddr & 0x1FFFFFFFu;
                return true;
            }
            if (vaddr < 0x80000000u)
            {
                physOut = vaddr;
                return true;
            }
            return false;
        }

        inline bool dmaHasMore() const noexcept
        {
            return dmaWalk && (!dmaFinished || dmaOverflowCount != 0u);
        }

        static inline void invalidateDmaCache() noexcept
        {
            if (g_dmaPfPending != 0u)
            {
                dmaWaitTag(kTagDmaPf);
                g_dmaPfPending = 0u;
            }
            g_dmaPfKey = kDmaCacheEmptyKey;
            g_dmaPfSlot = kDmaCacheLines - 1u;
            for (uint32_t s = 0u; s < kDmaCacheSets; ++s)
            {
                constexpr uint32_t empty = kDmaCacheEmptyKey << kDmaCacheSlotBits;
                g_dmaCacheSets[s] = (vec_uint4){empty | (s * 2u), empty | (s * 2u + 1u), 0u, 0u};
            }
        }

        static constexpr uint32_t dmaCacheSet(uint32_t key) noexcept
        {
            return (key ^ (key >> 6u)) & (kDmaCacheSets - 1u);
        }

        static inline uint32_t dmaCacheKey(uint32_t entry) noexcept
        {
            return entry >> kDmaCacheSlotBits;
        }

        static inline void replaceDmaTagLru(uint32_t set, vec_uint4 entries, uint32_t key, uint32_t slot) noexcept
        {
            const uint32_t entry = (key << kDmaCacheSlotBits) | slot;
            // Move the previous MRU entry to lane 1 and install the new MRU in lane 0.
            g_dmaCacheSets[set] = spu_insert(entry, spu_rlqwbyte(entries, 12), 0);
        }

        // DMA targets a spare buffer. Promote it by exchanging buffer indices with the LRU
        // entry, so no tag cache line is copied in LS or overwritten while DMA is pending.
        static inline uint32_t installDmaTagPrefetch(uint32_t set, vec_uint4 entries) noexcept
        {
            const uint32_t lru = spu_extract(entries, 1);
            const uint32_t slot = g_dmaPfSlot;
            replaceDmaTagLru(set, entries, g_dmaPfKey, slot);
            g_dmaPfSlot = lru & kDmaCacheSlotMask;
            g_dmaPfKey = dmaCacheKey(lru);
            return slot;
        }

        // Issues a non-blocking 256B prefetch for the next DMA tag line when it misses the cache,
        // overlapping MFC XDR fetch latency with tag decode / slice emit / VIF1 work!
        inline void prefetchDmaTagLine(uint32_t nextPhys) noexcept
        {
            const uint32_t baseOff = nextPhys & ~(kDmaCacheLineBytes - 1u);
            const uint32_t key = baseOff / kDmaCacheLineBytes;
            if (__builtin_expect((rdramEa & 15ull) != 0ull || key == g_dmaPfKey, 0))
                return;
            const uint32_t set = dmaCacheSet(key);
            const vec_uint4 entries = g_dmaCacheSets[set];
            if (__builtin_expect(dmaCacheKey(spu_extract(entries, 0)) == key ||
                                 dmaCacheKey(spu_extract(entries, 1)) == key, 1))
                return;
            // Only issue if the prefetch buffer is idle (never stall the current tag for a speculative prefetch).
            if (g_dmaPfPending != 0u)
            {
                mfc_write_tag_mask(1u << kTagDmaPf);
                if (mfc_read_tag_status_immediate() == 0u)
                    return;
                // Preserve the completed prefetch before issuing the next one.
                const uint32_t pset = dmaCacheSet(g_dmaPfKey);
                installDmaTagPrefetch(pset, g_dmaCacheSets[pset]);
            }
            mfc_get(g_lsDmaTagCache[g_dmaPfSlot], rdramEa + baseOff, kDmaCacheLineBytes, kTagDmaPf, 0, 0);
            g_dmaPfKey     = key;
            g_dmaPfPending = 1u;
        }

        [[gnu::noinline]]
        static uint32_t fetchDmaTagLine(uint64_t regionEa, uint32_t baseOff, uint32_t key,
                                       uint32_t set, vec_uint4 entries) noexcept
        {
            if (key == g_dmaPfKey)
            {
                if (g_dmaPfPending != 0u)
                {
                    dmaWaitTag(kTagDmaPf);
                    g_dmaPfPending = 0u;
                }
                return installDmaTagPrefetch(set, entries);
            }
            ++g_profDmaTagMisses;
            const uint32_t slot = spu_extract(entries, 1) & kDmaCacheSlotMask;
            mfc_get(g_lsDmaTagCache[slot], regionEa + baseOff, kDmaCacheLineBytes, kTagCtrl, 0, 0);
            dmaWaitTag(kTagCtrl);
            replaceDmaTagLru(set, entries, key, slot);
            return slot;
        }

        [[gnu::noinline]]
        static vec_uchar16 readUnalignedDmaTag16(uint64_t tagEa) noexcept
        {
            const uint64_t tailEa = tagEa & ~15ull;
            mfc_get(g_lsDmaTagTail, tailEa, 32u, kTagCtrl, 0, 0);
            dmaWaitTag(kTagCtrl);
            return loadUnaligned16Ls(g_lsDmaTagTail + static_cast<uint32_t>(tagEa & 15ull));
        }

        inline vec_uchar16 readDmaTag16(uint64_t regionEa, uint32_t phys, bool tagInSPR) noexcept
        {
            const uint32_t baseOff = phys & ~(kDmaCacheLineBytes - 1u);
            if (__builtin_expect(((static_cast<uint32_t>(regionEa) | phys) & 15u) != 0u, 0))
                return readUnalignedDmaTag16(regionEa + phys);

            // Both regions have whole cache lines. The caller has already bounds-checked phys.
            // Cache keys fit in 32 bits because the bases are invariant for a chain.
            const uint32_t key = (baseOff / kDmaCacheLineBytes) |
                (tagInSPR ? (kPs2RamSize / kDmaCacheLineBytes) : 0u);
            const uint32_t set = dmaCacheSet(key);
            const vec_uint4 entries = g_dmaCacheSets[set];
            const uint32_t mru = spu_extract(entries, 0);
            uint32_t slot = mru & kDmaCacheSlotMask;
            if (__builtin_expect(dmaCacheKey(mru) != key, 0))
            {
                const uint32_t lru = spu_extract(entries, 1);
                if (dmaCacheKey(lru) == key)
                {
                    g_dmaCacheSets[set] = (vec_uint4)spu_shuffle(
                        (vec_uchar16)entries, (vec_uchar16)entries, kPermYXZW);
                    slot = lru & kDmaCacheSlotMask;
                }
                else
                    slot = fetchDmaTagLine(regionEa, baseOff, key, set, entries);
            }
            return *reinterpret_cast<const vec_uchar16 *>(g_lsDmaTagCache[slot] + (phys - baseOff));
        }

        [[gnu::noinline]]
        uint32_t fillDmaSliceBatch(SpuSliceDesc *out, uint32_t maxSlices) noexcept
        {
            constexpr uint32_t kMaxChainTags = 1u << 20;
            uint32_t outCount = 0u;
            uint64_t lastSliceEa = 0ull;
            uint32_t lastSliceLen = 0u;
            bool     lastWasSpr = false;

            if (__builtin_expect(dmaOverflowCount != 0u, 0))
            {
                const uint32_t take = (dmaOverflowCount < maxSlices) ? dmaOverflowCount : maxSlices;
                for (uint32_t i = 0u; i < take; ++i)
                    out[outCount++] = dmaOverflow[i];
                for (uint32_t i = take; i < dmaOverflowCount; ++i)
                    dmaOverflow[i - take] = dmaOverflow[i];
                dmaOverflowCount -= take;
            }

            auto emitSlice = [&](uint64_t ea, uint32_t len, bool isInline, uint64_t rawInline, bool isSpr) noexcept
            {
                if (__builtin_expect(len == 0u, 0))
                    return;
                if (!isSpr && !lastWasSpr && outCount != 0u && lastSliceLen != 0u &&
                    (lastSliceEa + lastSliceLen) == ea &&
                    len <= (kSpuSliceSizeMask - lastSliceLen))
                {
                    const uint32_t newLen = lastSliceLen + len;
                    lastSliceLen = newLen;
                    out[outCount - 1u].ea   = lastSliceEa;
                    out[outCount - 1u].size = newLen;
                    return;
                }
                SpuSliceDesc d;
                if (isInline)
                {
                    d.ea   = rawInline;
                    d.size = kSpuSliceFlagInline | len;
                    d.pad  = 0u;
                }
                else
                {
                    d.ea   = ea;
                    d.size = len;
                    d.pad  = 0u;
                }
                if (__builtin_expect(outCount < maxSlices, 1))
                {
                    out[outCount++] = d;
                    lastSliceEa  = ea;
                    lastSliceLen = len;
                    lastWasSpr   = isSpr;
                }
                else if (dmaOverflowCount < 4u)
                {
                    dmaOverflow[dmaOverflowCount++] = d;
                    lastSliceLen = 0u;
                }
            };

            while (!dmaFinished && outCount < maxSlices)
            {
                if (__builtin_expect(dmaTagsProcessed >= kMaxChainTags, 0))
                {
                    dmaFinished = true;
                    break;
                }

                uint32_t physTag = dmaTagAddr;
                bool     tagInSPR = false;
                uint64_t regionEa = rdramEa;
                if (__builtin_expect(dmaTagAddr > kPs2RamSize - 16u, 0))
                {
                    if (!translateDmaAddrSpu(dmaTagAddr, physTag, tagInSPR))
                    {
                        dmaFinished = true;
                        break;
                    }
                    regionEa  = tagInSPR ? sprEa : rdramEa;
                    const uint32_t regionMax = tagInSPR ? kPs2SprSize : kPs2RamSize;
                    if (physTag > regionMax - 16u)
                    {
                        dmaFinished = true;
                        break;
                    }
                }

                const vec_uchar16 rawTag = readDmaTag16(regionEa, physTag, tagInSPR);
                const vec_uint4 tag = (vec_uint4)spu_shuffle(rawTag, rawTag, kSwap32);
                const uint32_t tagLo = spu_extract(tag, 0);
                const uint64_t tteRaw = spu_extract((vec_ullong2)rawTag, 1);
                const uint32_t tagQwc = tagLo & 0xFFFFu;
                const uint32_t id     = (tagLo >> 28u) & 0x7u;
                const bool     irq    = (tagLo >> 31u) != 0u;
                const uint32_t addr   = spu_extract(tag, 1) & 0x7FFFFFFFu;
                dmaLastTagUpper = tagLo >> 16u;
                ++dmaTagsProcessed;

                uint32_t dataAddr = 0u;
                bool hasPayload = (tagQwc != 0u);
                bool payloadFollowsTag = false;
                bool endChain = false;

                switch (id)
                {
                case 0u: // REFE
                    dataAddr = addr;
                    dmaTagAddr = dmaTagAddr + 16u;
                    endChain = true;
                    break;
                case 1u: // CNT
                    dataAddr = dmaTagAddr + 16u;
                    payloadFollowsTag = true;
                    dmaTagAddr = dataAddr + tagQwc * 16u;
                    break;
                case 2u: // NEXT
                    dataAddr = dmaTagAddr + 16u;
                    payloadFollowsTag = true;
                    dmaTagAddr = addr;
                    break;
                case 3u: // REF
                case 4u: // REFS
                    dataAddr = addr;
                    dmaTagAddr = dmaTagAddr + 16u;
                    break;
                case 5u: // CALL
                    dataAddr = dmaTagAddr + 16u;
                    payloadFollowsTag = true;
                    {
                        const uint32_t retAddr = dataAddr + tagQwc * 16u;
                        if (dmaAsp == 0u)
                        {
                            dmaAsr0 = retAddr;
                            dmaAsp = 1u;
                        }
                        else if (dmaAsp == 1u)
                        {
                            dmaAsr1 = retAddr;
                            dmaAsp = 2u;
                        }
                    }
                    dmaTagAddr = addr;
                    break;
                case 6u: // RET
                    dataAddr = dmaTagAddr + 16u;
                    payloadFollowsTag = true;
                    if (dmaAsp == 2u)
                    {
                        dmaTagAddr = dmaAsr1;
                        dmaAsp = 1u;
                    }
                    else if (dmaAsp == 1u)
                    {
                        dmaTagAddr = dmaAsr0;
                        dmaAsp = 0u;
                    }
                    else
                    {
                        endChain = true;
                    }
                    break;
                case 7u: // END
                    dataAddr = dmaTagAddr + 16u;
                    payloadFollowsTag = true;
                    endChain = true;
                    break;
                default:
                    hasPayload = false;
                    endChain = true;
                    break;
                }

                // Issue non-blocking prefetch for the next tag's 256B line BEFORE emitting slices
                // so MFC XDR latency overlaps with TTE inspection, slice emission, and loop overhead!
                if (irq && dmaTieEnabled)
                    endChain = true;
                if (!endChain && dmaTagAddr <= (kPs2RamSize - 16u) &&
                    (tagInSPR || (physTag & 15u) != 0u ||
                     (physTag ^ dmaTagAddr) >= kDmaCacheLineBytes))
                    prefetchDmaTagLine(dmaTagAddr);

                const uint32_t payloadBytes = tagQwc * 16u;
                // Keep DIRECT/DIRECTHL TTEs separate so the batch builder can skip their payload DMAs.
                const uint64_t tteEa = regionEa + physTag + 8ull;
                if (__builtin_expect(dmaTransferTagData && hasPayload && payloadFollowsTag && !tagInSPR &&
                                     dataAddr < kPs2RamSize && payloadBytes <= kPs2RamSize - dataAddr &&
                                     !looksLikeDirectTte(tteRaw), 1))
                {
                    emitSlice(tteEa, 8u + payloadBytes, false, 0ull, false);
                }
                else
                {
                    if (dmaTransferTagData)
                        emitSlice(tteEa, 8u, true, tteRaw, tagInSPR);

                    if (hasPayload)
                    {
                        uint32_t bytes = payloadBytes;
                        if (__builtin_expect(dataAddr < kPs2RamSize && bytes <= kPs2RamSize - dataAddr, 1))
                        {
                            emitSlice(rdramEa + dataAddr, bytes, false, 0ull, false);
                        }
                        else
                        {
                            uint32_t src = 0u;
                            bool scratch = false;
                            if (!translateDmaAddrSpu(dataAddr, src, scratch))
                            {
                                src = dataAddr & (kPs2RamSize - 1u);
                                scratch = false;
                            }
                            const uint64_t base2 = scratch ? sprEa : rdramEa;
                            const uint32_t maxSz2 = scratch ? kPs2SprSize : kPs2RamSize;
                            if (__builtin_expect(src < maxSz2 && bytes <= maxSz2 - src, 1))
                            {
                                emitSlice(base2 + src, bytes, false, 0ull, scratch);
                            }
                            else
                            {
                                while (bytes != 0u)
                                {
                                    if (src >= maxSz2)
                                        src = 0u;
                                    uint32_t chunk = bytes;
                                    if (src + chunk > maxSz2)
                                        chunk = maxSz2 - src;
                                    if (chunk == 0u)
                                        break;
                                    emitSlice(base2 + src, chunk, false, 0ull, scratch);
                                    bytes -= chunk;
                                    src += chunk;
                                }
                            }
                        }
                    }
                }

                if (endChain)
                {
                    dmaFinished = true;
                    break;
                }
            }

            return outCount;
        }

        [[gnu::noinline]]
        void generateDmaWindowsThrough(uint32_t targetWin) noexcept
        {
            const uint32_t d0 = readDec();
            while (dmaHasMore())
            {
                const uint32_t nextWin = sliceCount >> kSliceWinShift;
                if (nextWin > targetWin)
                    break;
                const uint32_t wslot = nextWin & kSliceWinBankMask;
                const uint32_t produced = fillDmaSliceBatch(g_lsSlices[wslot], kSliceWinCap);
                winId[wslot]      = nextWin;
                winPending[wslot] = 0u;
                sliceCount += produced;
                if (produced < kSliceWinCap)
                    break;
            }
            g_profDmaWalkTicks += (d0 - readDec());
        }

        void writeFinalDmaRegs() const noexcept
        {
            if (!dmaWalk)
                return;
            g_dmaOutTagAddr = dmaTagAddr;
            uint32_t ch = (dmaChcr & ~(0x3u << 4u)) | ((dmaAsp & 0x3u) << 4u);
            ch = (ch & 0x0000FFFFu) | (dmaLastTagUpper << 16u);
            g_dmaOutChcr = ch & ~0x100u;
            g_dmaOutAsr0 = dmaAsr0;
            g_dmaOutAsr1 = dmaAsr1;
        }

        // Spills remaining slices from [startSliceIdx .. end of DMA chain] into XDR slicesEa
        // for rare mid-chain PPU fallback in DMA-walk mode.
        [[gnu::noinline]]
        uint32_t spillRemainingToXdr(uint32_t startSliceIdx, uint64_t spillEa, uint32_t spillCap) noexcept
        {
            if (!dmaWalk || spillEa == 0ull || spillCap == 0u)
                return 0u;

            uint32_t outIdx = 0u;
            SpuSliceDesc *const stage = reinterpret_cast<SpuSliceDesc *>(g_lsSplitBuf);
            constexpr uint32_t kStageCap = 256u; // 256 * 16 = 4096 B == sizeof(g_lsSplitBuf)

            // 1) Drain already-generated slices resident in g_lsSlices[0..3].
            uint32_t cur = startSliceIdx;
            while (cur < sliceCount && outIdx < spillCap)
            {
                uint32_t n = 0u;
                while (cur < sliceCount && n < kStageCap && (outIdx + n) < spillCap)
                {
                    const uint32_t w = cur >> kSliceWinShift;
                    const uint32_t wslot = w & kSliceWinBankMask;
                    stage[n++] = g_lsSlices[wslot][cur & kSliceWinMask];
                    ++cur;
                }
                if (n != 0u)
                {
                    mfc_put(stage, spillEa + static_cast<uint64_t>(outIdx) * sizeof(SpuSliceDesc),
                            n * sizeof(SpuSliceDesc), kTagCtrl, 0, 0);
                    dmaWaitTag(kTagCtrl);
                    outIdx += n;
                }
            }

            // 2) Walk the rest of the DMA chain directly into stage -> XDR.
            while (dmaHasMore() && outIdx < spillCap)
            {
                uint32_t room = spillCap - outIdx;
                if (room > kStageCap)
                    room = kStageCap;
                const uint32_t produced = fillDmaSliceBatch(stage, room);
                if (produced == 0u)
                    break;
                mfc_put(stage, spillEa + static_cast<uint64_t>(outIdx) * sizeof(SpuSliceDesc),
                        produced * sizeof(SpuSliceDesc), kTagCtrl, 0, 0);
                dmaWaitTag(kTagCtrl);
                outIdx += produced;
            }

            return outIdx;
        }

        [[gnu::noinline]]
        void startSliceWinFetch(uint32_t targetWin) noexcept
        {
            if (dmaWalk)
            {
                generateDmaWindowsThrough(targetWin);
                return;
            }
            const uint32_t base = targetWin << kSliceWinShift;
            if (base >= sliceCount)
                return;
            const uint32_t wslot = targetWin & kSliceWinBankMask;
            if (winId[wslot] == targetWin)
                return;
            const uint32_t tag = (wslot & 1u) ? kTagSliceDesc1 : kTagSliceDesc0;
            const uint32_t aliasSlot = wslot ^ 2u;
            if ((winPending[wslot] | winPending[aliasSlot]) != 0u)
            {
                dmaWaitTag(tag);
                winPending[wslot] = 0u;
                winPending[aliasSlot] = 0u;
            }
            uint32_t count = sliceCount - base;
            if (count > kSliceWinCap)
                count = kSliceWinCap;
            mfc_get(g_lsSlices[wslot],
                    slicesEa + static_cast<uint64_t>(base) * sizeof(SpuSliceDesc),
                    count * sizeof(SpuSliceDesc), tag, 0, 0);
            winId[wslot] = targetWin;
            winPending[wslot] = 1u;
        }

        [[gnu::noinline]]
        const SpuSliceDesc &getSliceSlow(uint32_t idx) noexcept
        {
            const uint32_t w = idx >> kSliceWinShift;
            const uint32_t wslot = w & kSliceWinBankMask;
            if (winId[wslot] != w)
                startSliceWinFetch(w);
            if (winPending[wslot] != 0u)
            {
                dmaWaitTag((wslot & 1u) ? kTagSliceDesc1 : kTagSliceDesc0);
                winPending[wslot] = 0u;
            }
            return g_lsSlices[wslot][idx & kSliceWinMask];
        }

        inline const SpuSliceDesc &getSlice(uint32_t idx) noexcept
        {
            const uint32_t w = idx >> kSliceWinShift;
            const uint32_t wslot = w & kSliceWinBankMask;
            if (__builtin_expect(winId[wslot] != w || winPending[wslot] != 0u, 0))
                return getSliceSlow(idx);
            return g_lsSlices[wslot][idx & kSliceWinMask];
        }

        // Packs up to kMaxBatchEntries slices (<= 16384 B aligned DMA span) into one mfc_getl!
        [[gnu::noinline]]
        void buildAndStartBatch(uint32_t slot, uint32_t si, uint32_t so) noexcept
        {
            BatchEntry *const entries = g_batchEntries[slot];
            uint64_t *const sources = g_batchSource[slot].data;
            uint8_t *const inputBuf = g_lsInBuf[slot];
            mfc_list_element_t *const dmaList = g_lsDmaList[slot];

            uint32_t entryCount = 0u;
            uint32_t listCount  = 0u;
            uint32_t lsCursor   = 0u;
            uint32_t batchEah   = 0u;
            uint32_t expectedDirectBytes = 0u;
            uint32_t windowId = 0xFFFFFFFFu;
            const SpuSliceDesc *window = nullptr;

            while (si < sliceCount && entryCount < kMaxBatchEntries)
            {
                // No other code can replace a descriptor bank while building entries from it.
                // Check residency and wait for its descriptor DMA once per window.
                const uint32_t w = si >> kSliceWinShift;
                if (__builtin_expect(w != windowId, 0))
                {
                    if (dmaWalk && consumerWin != 0xFFFFFFFFu && w >= consumerWin + 2u)
                        break;
                    const uint32_t bank = w & kSliceWinBankMask;
                    if (__builtin_expect(winId[bank] != w || winPending[bank] != 0u, 0))
                        getSliceSlow(si);
                    window = g_lsSlices[bank];
                    windowId = w;
                }
                const SpuSliceDesc &s = window[si & kSliceWinMask];
                const bool isInline = (s.size & kSpuSliceFlagInline) != 0u;
                const uint32_t fullLen = s.size & kSpuSliceSizeMask;
                if (__builtin_expect(so >= fullLen, 0))
                {
                    ++si;
                    so = 0u;
                    expectedDirectBytes = 0u;
                    continue;
                }
                const uint32_t rem = fullLen - so;

                if (isInline)
                {
                    // Keep an 8B TTE slice + its potentially skipped DIRECT payload in the same batch!
                    if (entryCount == (kMaxBatchEntries - 1u) && so == 0u && fullLen == 8u)
                        break;

                    expectedDirectBytes = 0u;
                    sources[entryCount] = s.ea;
                    const uint8_t *const ptr = reinterpret_cast<const uint8_t *>(&sources[entryCount]) + so;
                    entries[entryCount++] = {si, so, ptr, rem};

                    // Speculatively detect [safe 1-word VIF cmd, VIF_DIRECT/DIRECTHL] in 8B TTE slices
                    // so we don't waste MFC DMA bandwidth fetching GS Path2 packets to SPE 0!
                    // Safety: only triggers if w0 is a guaranteed 0-payload 1-word VIF command, AND
                    // advanceEntry() falls back to seekTo() if this slice was actually UNPACK payload.
                    if (so == 0u && fullLen == 8u && looksLikeDirectTte(s.ea))
                    {
                        const uint32_t w1 = bswap32(static_cast<uint32_t>(s.ea));
                        const uint32_t imm1 = w1 & 0xFFFFu;
                        expectedDirectBytes = (imm1 ? imm1 : 65536u) * 16u;
                    }

                    ++si;
                    so = 0u;
                    continue;
                }

                // Zero denotes no candidate. Empty slices have already been skipped above.
                if (fullLen == expectedDirectBytes && so == 0u)
                {
                    expectedDirectBytes = 0u;
                    sources[entryCount] = s.ea;
                    entries[entryCount++] = {si, 0u, nullptr, fullLen};
                    ++si;
                    continue;
                }
                expectedDirectBytes = 0u;

                const uint64_t ea = s.ea + so;
                const uint32_t eah = static_cast<uint32_t>(ea >> 32u);
                if (__builtin_expect(listCount != 0u && eah != batchEah, 0))
                    break;

                const uint32_t lead = static_cast<uint32_t>(ea & 15ull);
                const uint32_t lsRoom = kMaxBatchDmaBytes - lsCursor;
                // Room is already a multiple of 16. Only the first entry may split a slice.
                uint32_t take = rem;
                if (__builtin_expect(rem > kMaxChunkBytes || lead + rem > lsRoom, 0))
                {
                    if (entryCount != 0u)
                        break;
                    take = kMaxChunkBytes;
                }
                const uint32_t dmaEal  = static_cast<uint32_t>(ea & ~15ull);
                const uint32_t dmaSize = (lead + take + 15u) & ~15u;

                batchEah = eah;

                mfc_list_element_t &le = dmaList[listCount++];
                le.notify   = 0u;
                le.reserved = 0u;
                le.size     = dmaSize;
                le.eal      = dmaEal;

                sources[entryCount] = ea;
                entries[entryCount++] = {si, so, inputBuf + lsCursor + lead, take};

                lsCursor += dmaSize;
                so += take;
                if (so >= fullLen)
                {
                    ++si;
                    so = 0u;
                }
                if (lsCursor >= kMaxBatchDmaBytes)
                    break;
            }

            batches[slot].count        = entryCount;
            batches[slot].nextSliceIdx = si;
            batches[slot].nextSliceOff = so;

            if (listCount != 0u)
            {
                batches[slot].hasDma = 1u;
                const uint64_t eaHi = static_cast<uint64_t>(batchEah) << 32u;
                mfc_getl(inputBuf, eaHi, dmaList,
                         listCount * sizeof(mfc_list_element_t), kTagIn0 + slot, 0, 0);
            }
            else
            {
                batches[slot].hasDma = 0u;
            }
        }

        inline void bindEntry(const BatchEntry &e) noexcept
        {
            const uint32_t w = e.sliceIdx >> kSliceWinShift;
            if (__builtin_expect(w != consumerWin, 0))
            {
                consumerWin = w;
                startSliceWinFetch(w + 1u);
            }
            curSliceIdx = e.sliceIdx;
            curSliceOff = e.sliceOff;
            curPos = 0u;
            curLen = e.len;
            curPtr = e.ptr;
        }

        [[gnu::noinline]]
        void init(uint64_t ea, uint32_t count) noexcept
        {
            dmaWalk = false;
            dmaFinished = true;
            dmaOverflowCount = 0u;
            slicesEa = ea;
            sliceCount = count;
            for (uint32_t i = 0u; i < kSliceWinBanks; ++i)
            {
                winId[i] = 0xFFFFFFFFu;
                winPending[i] = 0u;
            }
            consumerWin = 0xFFFFFFFFu;
            batches[0] = {0u, count, 0u, 0u};
            batches[1] = {0u, count, 0u, 0u};
            curSlot = 0u;
            curEntryIdx = 0u;
            curSliceIdx = 0u;
            curSliceOff = 0u;
            curPos = 0u;
            curPtr = g_lsInBuf[0];
            curLen = 0u;
            if (count == 0u)
                return;

            // Fetch window 0 synchronously & prefetch window 1 asynchronously.
            startSliceWinFetch(0u);
            dmaWaitTag(kTagSliceDesc0);
            winPending[0] = 0u;
            consumerWin = 0u;
            startSliceWinFetch(1u);

            buildAndStartBatch(0u, 0u, 0u);
            if (batches[0].hasDma != 0u)
                dmaWaitTag(kTagIn0);
            if (batches[0].count != 0u)
            {
                bindEntry(g_batchEntries[0][0]);
                buildAndStartBatch(1u, batches[0].nextSliceIdx, batches[0].nextSliceOff);
            }
        }

        [[gnu::noinline]]
        void initDmaWalk(const SpuChainRequest &req) noexcept
        {
            dmaWalk = true;
            dmaFinished = false;
            dmaTieEnabled = (req.dmaChcr & (1u << 7u)) != 0u;
            dmaTransferTagData = (req.dmaChcr & 0x40u) != 0u;
            rdramEa = req.rdramEa;
            sprEa   = req.sprEa;
            invalidateDmaCache();
            dmaTagAddr   = req.dmaTagAddr;
            dmaChcr      = req.dmaChcr;
            dmaAsr0      = req.dmaAsr0;
            dmaAsr1      = req.dmaAsr1;
            dmaAsp       = (req.dmaChcr >> 4u) & 0x3u;
            dmaLastTagUpper  = (req.dmaChcr >> 16u) & 0xFFFFu;
            dmaTagsProcessed = 0u;
            dmaOverflowCount = 0u;

            slicesEa   = req.slicesEa;
            sliceCount = 0u;
            for (uint32_t i = 0u; i < kSliceWinBanks; ++i)
            {
                winId[i] = 0xFFFFFFFFu;
                winPending[i] = 0u;
            }
            consumerWin = 0u;
            batches[0] = {0u, 0u, 0u, 0u};
            batches[1] = {0u, 0u, 0u, 0u};
            curSlot = 0u;
            curEntryIdx = 0u;
            curSliceIdx = 0u;
            curSliceOff = 0u;
            curPos = 0u;
            curPtr = g_lsInBuf[0];
            curLen = 0u;

            generateDmaWindowsThrough(0u);
            if (sliceCount == 0u)
                return;

            // The first window has at least one descriptor for each possible first-batch entry.
            // Start its payload DMA before decoding the next descriptor window.
            buildAndStartBatch(0u, 0u, 0u);
            generateDmaWindowsThrough(1u);
            if (batches[0].hasDma != 0u)
                dmaWaitTag(kTagIn0);
            if (batches[0].count != 0u)
            {
                bindEntry(g_batchEntries[0][0]);
                buildAndStartBatch(1u, batches[0].nextSliceIdx, batches[0].nextSliceOff);
            }
        }

        void finish() noexcept
        {
            dmaWaitMask((1u << kTagIn0) | (1u << kTagIn1) |
                        (1u << kTagSliceDesc0) | (1u << kTagSliceDesc1) |
                        (1u << kTagDmaPf));
            g_dmaPfPending = 0u;
            for (uint32_t i = 0u; i < kSliceWinBanks; ++i)
                winPending[i] = 0u;
        }

        [[gnu::noinline]]
        void seekTo(uint32_t sliceIdx, uint32_t sliceOffset) noexcept
        {
            ++g_profSeekCount;
            const uint32_t w0 = readDec();
            dmaWaitMask((1u << kTagIn0) | (1u << kTagIn1));
            g_profInWaitTicks += (w0 - readDec());
            curSlot = 0u;
            curEntryIdx = 0u;
            curSliceIdx = 0u;
            curSliceOff = 0u;
            curPos = 0u;
            curLen = 0u;
            curPtr = g_lsInBuf[0];
            batches[0] = {0u, sliceCount, 0u, 0u};
            batches[1] = {0u, sliceCount, 0u, 0u};
            if (dmaWalk)
            {
                const uint32_t w = sliceIdx >> kSliceWinShift;
                if (w > consumerWin || consumerWin == 0xFFFFFFFFu)
                    consumerWin = w;
                generateDmaWindowsThrough(w + 1u);
            }
            if (sliceIdx >= sliceCount)
                return;

            buildAndStartBatch(0u, sliceIdx, sliceOffset);
            if (batches[0].hasDma != 0u)
            {
                const uint32_t w1 = readDec();
                dmaWaitTag(kTagIn0);
                g_profInWaitTicks += (w1 - readDec());
            }
            if (batches[0].count != 0u)
            {
                bindEntry(g_batchEntries[0][0]);
                buildAndStartBatch(1u, batches[0].nextSliceIdx, batches[0].nextSliceOff);
            }
        }

        [[gnu::noinline]]
        bool advanceBatch() noexcept
        {
            const uint32_t oldSlot = curSlot;
            const uint32_t newSlot = oldSlot ^ 1u;
            curSlot = newSlot;
            curEntryIdx = 0u;
            if (batches[newSlot].count == 0u)
            {
                if (dmaWalk)
                {
                    const uint32_t nsi = batches[oldSlot].nextSliceIdx;
                    const uint32_t nso = batches[oldSlot].nextSliceOff;
                    if (nsi < sliceCount || dmaHasMore())
                    {
                        seekTo(nsi, nso);
                        return curLen != 0u;
                    }
                }
                curPos = 0u;
                curLen = 0u;
                return false;
            }
            if (batches[newSlot].hasDma != 0u)
            {
                const uint32_t w0 = readDec();
                dmaWaitTag(kTagIn0 + newSlot);
                g_profInWaitTicks += (w0 - readDec());
            }

            const BatchEntry &e = g_batchEntries[curSlot][0];
            if (__builtin_expect(e.ptr == nullptr, 0))
            {
                seekTo(e.sliceIdx, e.sliceOff);
                return curLen != 0u;
            }
            bindEntry(e);
            // Immediately overlap prefetch of the next batch into oldSlot!
            buildAndStartBatch(oldSlot, batches[newSlot].nextSliceIdx, batches[newSlot].nextSliceOff);
            return curLen != 0u;
        }

        inline bool advanceEntry() noexcept
        {
            if (__builtin_expect(curEntryIdx + 1u < batches[curSlot].count, 1))
            {
                ++curEntryIdx;
                const BatchEntry &e = g_batchEntries[curSlot][curEntryIdx];
                if (__builtin_expect(e.ptr == nullptr, 0))
                {
                    // Speculative VIF_DIRECT skip hit real stream data (e.g. UNPACK payload): fetch cleanly!
                    seekTo(e.sliceIdx, e.sliceOff);
                    return curLen != 0u;
                }
                bindEntry(e);
                return curLen != 0u;
            }
            return advanceBatch();
        }

        // A speculative skip is always paired with the preceding TTE in the same batch.
        // Only consume it if the decoded DIRECT agrees with the full payload length.
        inline bool consumeSkippedDirect(uint32_t directBytes, uint64_t &payloadEa) noexcept
        {
            const uint32_t next = curEntryIdx + 1u;
            if (next >= batches[curSlot].count)
                return false;
            const BatchEntry &e = g_batchEntries[curSlot][next];
            if (e.ptr != nullptr || e.len != directBytes)
                return false;
            payloadEa = g_batchSource[curSlot].data[next];
            curEntryIdx = next;
            curLen = 0u;
            return true;
        }

        // An uncached DIRECT can span entries in one descriptor, or start in the next batch.
        [[gnu::noinline]]
        void skipDirectPayload(uint32_t paySliceIdx, uint32_t paySliceOff, uint32_t directBytes) noexcept
        {
            // In-entry and matching speculative skips were handled at dispatch. A skipped
            // payload cannot start a batch because expectedDirectBytes starts at zero.
            if (curPos == curLen)
            {
                const uint32_t next = curEntryIdx + 1u;
                const bool sameBatch = next < batches[curSlot].count;
                const uint32_t slot = sameBatch ? curSlot : (curSlot ^ 1u);
                if (batches[slot].count != 0u)
                {
                    const BatchEntry &ne = g_batchEntries[slot][sameBatch ? next : 0u];
                    if (ne.ptr != nullptr && ne.sliceIdx == paySliceIdx &&
                        ne.sliceOff == paySliceOff && directBytes <= ne.len && advanceEntry())
                    {
                        curPos = directBytes;
                        return;
                    }
                }
            }
            // Large DIRECT or a mismatched speculative skip. Rebuild at the next byte.
            seekTo(paySliceIdx, paySliceOff + directBytes);
        }

        // Resolves exact logical stream position {outSliceIdx, outSliceOff} for next byte.
        [[gnu::noinline]]
        void getLogicalPos(uint32_t &outSliceIdx, uint32_t &outSliceOff) noexcept
        {
            if (curPos < curLen)
            {
                const BatchEntry &e = g_batchEntries[curSlot][curEntryIdx];
                outSliceIdx = e.sliceIdx;
                outSliceOff = e.sliceOff + curPos;
                return;
            }
            if (batches[curSlot].count != 0u && (curEntryIdx + 1u) < batches[curSlot].count)
            {
                const BatchEntry &ne = g_batchEntries[curSlot][curEntryIdx + 1u];
                outSliceIdx = ne.sliceIdx;
                outSliceOff = ne.sliceOff;
                return;
            }
            uint32_t si = batches[curSlot].nextSliceIdx;
            uint32_t so = batches[curSlot].nextSliceOff;
            if (dmaWalk && si >= sliceCount && dmaHasMore())
                generateDmaWindowsThrough((si >> kSliceWinShift) + 1u);
            while (si < sliceCount && so >= (getSlice(si).size & kSpuSliceSizeMask))
            {
                ++si;
                so = 0u;
                if (dmaWalk && si >= sliceCount && dmaHasMore())
                    generateDmaWindowsThrough((si >> kSliceWinShift) + 1u);
            }
            outSliceIdx = si;
            outSliceOff = so;
        }

        [[gnu::noinline]]
        const uint8_t *readPayloadSlow(uint32_t totalBytes) noexcept
        {
            if (curPos == curLen)
            {
                if (!advanceEntry())
                    return nullptr;
                if (__builtin_expect(totalBytes <= curLen, 1))
                {
                    const uint8_t *const p = curPtr;
                    curPos = totalBytes;
                    return p;
                }
            }
            // Split gather into g_lsSplitBuf (max 4096 bytes for UNPACK/MPG/STROW/STCOL/STMASK).
            uint32_t copied = 0u;
            while (copied < totalBytes)
            {
                if (curPos == curLen)
                {
                    if (!advanceEntry())
                        return nullptr;
                }
                const uint32_t avail = curLen - curPos;
                const uint32_t need = totalBytes - copied;
                const uint32_t take = (avail < need) ? avail : need;
                lsCopyBytes(g_lsSplitBuf + copied, curPtr + curPos, take);
                curPos += take;
                copied += take;
            }
            return g_lsSplitBuf;
        }

        // Reads `totalBytes` (<= 4096) contiguously, returning a pointer in LS (nullptr on EOF).
        // Zero-copy if inside current entry or starting at byte 0 of next entry in batch.
        // Uses g_lsSplitBuf only when genuinely spanning entries/slices.
        inline const uint8_t *readPayload(uint32_t totalBytes) noexcept
        {
            if (__builtin_expect(curPos + totalBytes <= curLen, 1))
            {
                const uint8_t *const p = curPtr + curPos;
                curPos += totalBytes;
                return p;
            }
            return readPayloadSlow(totalBytes);
        }
    };

    // =========================================================================
    // VIF1 SIMD UNPACK Engine (All Formats, Modes 0/1/2, Masking, Skipping/Filling)
    // =========================================================================
    constexpr uint8_t kUnpackBytesPerVector[16] = {
        4u, 2u, 1u, 2u,  // vn=0: S-32,  S-16,  S-8,  (invalid)
        8u, 4u, 2u, 4u,  // vn=1: V2-32, V2-16, V2-8, (invalid)
        12u, 6u, 3u, 6u, // vn=2: V3-32, V3-16, V3-8, (invalid)
        16u, 8u, 4u, 2u, // vn=3: V4-32, V4-16, V4-8, V4-5
    };

    // Direct-to-LE single-vector permute table for all 12 (vl * 4 + vn) formats.
    // Operand A = raw LE source bytes (0..15), Operand B = sign bytes (0x00 or 0xFF).
    alignas(16) static constexpr vec_uchar16 kSinglePermLe[12] = {
        // vl == 0 (32-bit)
        {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3},                   // S-32
        {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7},                   // V2-32 (XYXY)
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0x80, 0x80, 0x80, 0x80},     // V3-32
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},             // V4-32
        // vl == 1 (16-bit LE: sign bit in odd byte 2*i+1 -> B index 16+2*i+1)
        {0, 1, 17, 17, 0, 1, 17, 17, 0, 1, 17, 17, 0, 1, 17, 17},           // S-16
        {0, 1, 17, 17, 2, 3, 19, 19, 0, 1, 17, 17, 2, 3, 19, 19},           // V2-16 (XYXY)
        {0, 1, 17, 17, 2, 3, 19, 19, 4, 5, 21, 21, 0x80, 0x80, 0x80, 0x80}, // V3-16
        {0, 1, 17, 17, 2, 3, 19, 19, 4, 5, 21, 21, 6, 7, 23, 23},           // V4-16
        // vl == 2 (8-bit: sign bit in byte i -> B index 16+i)
        {0, 16, 16, 16, 0, 16, 16, 16, 0, 16, 16, 16, 0, 16, 16, 16},       // S-8
        {0, 16, 16, 16, 1, 17, 17, 17, 0, 16, 16, 16, 1, 17, 17, 17},       // V2-8 (XYXY)
        {0, 16, 16, 16, 1, 17, 17, 17, 2, 18, 18, 18, 0x80, 0x80, 0x80, 0x80}, // V3-8
        {0, 16, 16, 16, 1, 17, 17, 17, 2, 18, 18, 18, 3, 19, 19, 19},       // V4-8
    };

#define SPU_VIF_L(b) static_cast<unsigned char>((b) ? 0xFFu : 0x00u), static_cast<unsigned char>((b) ? 0xFFu : 0x00u), \
                     static_cast<unsigned char>((b) ? 0xFFu : 0x00u), static_cast<unsigned char>((b) ? 0xFFu : 0x00u)
#define SPU_VIF_M4(m) {SPU_VIF_L((m) & 1u), SPU_VIF_L((m) & 2u), SPU_VIF_L((m) & 4u), SPU_VIF_L((m) & 8u)}
    alignas(16) static constexpr vec_uchar16 kLaneMask4[16] = {
        SPU_VIF_M4(0),  SPU_VIF_M4(1),  SPU_VIF_M4(2),  SPU_VIF_M4(3),
        SPU_VIF_M4(4),  SPU_VIF_M4(5),  SPU_VIF_M4(6),  SPU_VIF_M4(7),
        SPU_VIF_M4(8),  SPU_VIF_M4(9),  SPU_VIF_M4(10), SPU_VIF_M4(11),
        SPU_VIF_M4(12), SPU_VIF_M4(13), SPU_VIF_M4(14), SPU_VIF_M4(15),
    };
#undef SPU_VIF_M4
#undef SPU_VIF_L

    // Packed multi-vector permute tables for 4x-unrolled hot UNPACK formats (LE output).
    // Operand A = raw LE source bytes (0..15), Operand B = sign bytes (0x00 or 0xFF).
    alignas(16) static constexpr vec_uchar16 kPermV4_8[4] = {
        { 0,16,16,16,  1,17,17,17,  2,18,18,18,  3,19,19,19},
        { 4,20,20,20,  5,21,21,21,  6,22,22,22,  7,23,23,23},
        { 8,24,24,24,  9,25,25,25, 10,26,26,26, 11,27,27,27},
        {12,28,28,28, 13,29,29,29, 14,30,30,30, 15,31,31,31},
    };
    alignas(16) static constexpr vec_uchar16 kPermV3_8[4] = {
        { 0,16,16,16,  1,17,17,17,  2,18,18,18, 0x80,0x80,0x80,0x80},
        { 3,19,19,19,  4,20,20,20,  5,21,21,21, 0x80,0x80,0x80,0x80},
        { 6,22,22,22,  7,23,23,23,  8,24,24,24, 0x80,0x80,0x80,0x80},
        { 9,25,25,25, 10,26,26,26, 11,27,27,27, 0x80,0x80,0x80,0x80},
    };
    alignas(16) static constexpr vec_uchar16 kPermV2_16[4] = {
        { 0, 1,17,17,  2, 3,19,19,  0, 1,17,17,  2, 3,19,19},
        { 4, 5,21,21,  6, 7,23,23,  4, 5,21,21,  6, 7,23,23},
        { 8, 9,25,25, 10,11,27,27,  8, 9,25,25, 10,11,27,27},
        {12,13,29,29, 14,15,31,31, 12,13,29,29, 14,15,31,31},
    };
    alignas(16) static constexpr vec_uchar16 kPermV4_16[2] = {
        { 0, 1,17,17,  2, 3,19,19,  4, 5,21,21,  6, 7,23,23},
        { 8, 9,25,25, 10,11,27,27, 12,13,29,29, 14,15,31,31},
    };
    alignas(16) static constexpr vec_uchar16 kPermV3_16[2] = {
        { 0, 1,17,17,  2, 3,19,19,  4, 5,21,21, 0x80,0x80,0x80,0x80},
        { 6, 7,23,23,  8, 9,25,25, 10,11,27,27, 0x80,0x80,0x80,0x80},
    };

    // Inline 4x-unrolled SIMD qword copy for V4-32 UNPACK (zero brsl memcpy / memmove!).
    // `dst` must be 16-byte aligned; `src` may have any byte alignment (+32B tail padding).
    [[gnu::optimize("no-tree-loop-distribute-patterns")]]
    static inline __attribute__((always_inline)) void copyQwordsUnpack(uint8_t *__restrict__ dst, const uint8_t *__restrict__ src, uint32_t qwords) noexcept
    {
        const uintptr_t sAddr = reinterpret_cast<uintptr_t>(src);
        const uint32_t off = static_cast<uint32_t>(sAddr & 15u);
        vec_uchar16 *dQ = reinterpret_cast<vec_uchar16 *>(dst);
        const vec_uchar16 *sQ = reinterpret_cast<const vec_uchar16 *>(sAddr & ~uintptr_t(15u));
        uint32_t n = qwords;
        if (__builtin_expect(off == 0u, 1))
        {
            while (n >= 4u)
            {
                const vec_uchar16 v0 = sQ[0], v1 = sQ[1], v2 = sQ[2], v3 = sQ[3];
                dQ[0] = v0; dQ[1] = v1; dQ[2] = v2; dQ[3] = v3;
                sQ += 4; dQ += 4; n -= 4u;
            }
            if (n & 2u)
            {
                const vec_uchar16 v0 = sQ[0], v1 = sQ[1];
                dQ[0] = v0; dQ[1] = v1;
                sQ += 2; dQ += 2;
            }
            if (n & 1u)
                dQ[0] = sQ[0];
        }
        else
        {
            const vec_uchar16 perm = kAlignPerm[off];
            vec_uchar16 cur = sQ[0];
            while (n >= 4u)
            {
                const vec_uchar16 q1 = sQ[1], q2 = sQ[2], q3 = sQ[3], q4 = sQ[4];
                dQ[0] = spu_shuffle(cur, q1, perm);
                dQ[1] = spu_shuffle(q1,  q2, perm);
                dQ[2] = spu_shuffle(q2,  q3, perm);
                dQ[3] = spu_shuffle(q3,  q4, perm);
                cur = q4;
                sQ += 4; dQ += 4; n -= 4u;
            }
            if (n & 2u)
            {
                const vec_uchar16 q1 = sQ[1], q2 = sQ[2];
                dQ[0] = spu_shuffle(cur, q1, perm);
                dQ[1] = spu_shuffle(q1,  q2, perm);
                cur = q2;
                sQ += 2; dQ += 2;
            }
            if (n & 1u)
                dQ[0] = spu_shuffle(cur, sQ[1], perm);
        }
    }

    [[gnu::noinline, gnu::cold, gnu::optimize("Os,no-tree-loop-distribute-patterns")]]
    static void copyQwordsUnpackWrapped(uint8_t *__restrict__ vuData, uint32_t vuAddr, const uint8_t *__restrict__ src, uint32_t qwords) noexcept
    {
        const uint32_t first = kVu1Qwords - vuAddr;
        copyQwordsUnpack(vuData + (vuAddr << 4u), src, first);
        copyQwordsUnpack(vuData, src + (first << 4u), qwords - first);
    }

    // Inline 4x-unrolled strided V4-32 UNPACK (wl == 1, cl > 1, e.g. P04 vertex positions).
    [[gnu::optimize("no-tree-loop-distribute-patterns")]]
    static inline __attribute__((always_inline)) void copyQwordsUnpackStrided(
        uint8_t *__restrict__ dst, const uint8_t *__restrict__ src, uint32_t qwords, uint32_t stepBytes) noexcept
    {
        const uintptr_t sAddr = reinterpret_cast<uintptr_t>(src);
        const uint32_t off = static_cast<uint32_t>(sAddr & 15u);
        const vec_uchar16 *sQ = reinterpret_cast<const vec_uchar16 *>(sAddr & ~uintptr_t(15u));
        const uint32_t step2 = stepBytes * 2u;
        const uint32_t step3 = stepBytes * 3u;
        const uint32_t step4 = stepBytes * 4u;
        uint32_t n = qwords;
        if (__builtin_expect(off == 0u, 1))
        {
            while (n >= 4u)
            {
                const vec_uchar16 v0 = sQ[0], v1 = sQ[1], v2 = sQ[2], v3 = sQ[3];
                *reinterpret_cast<vec_uchar16 *>(dst)             = v0;
                *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = v1;
                *reinterpret_cast<vec_uchar16 *>(dst + step2)     = v2;
                *reinterpret_cast<vec_uchar16 *>(dst + step3)     = v3;
                sQ += 4; dst += step4; n -= 4u;
            }
            if (n & 2u)
            {
                const vec_uchar16 v0 = sQ[0], v1 = sQ[1];
                *reinterpret_cast<vec_uchar16 *>(dst)             = v0;
                *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = v1;
                sQ += 2; dst += step2;
            }
            if (n & 1u)
                *reinterpret_cast<vec_uchar16 *>(dst) = sQ[0];
        }
        else
        {
            const vec_uchar16 perm = kAlignPerm[off];
            vec_uchar16 cur = sQ[0];
            while (n >= 4u)
            {
                const vec_uchar16 q1 = sQ[1], q2 = sQ[2], q3 = sQ[3], q4 = sQ[4];
                *reinterpret_cast<vec_uchar16 *>(dst)             = spu_shuffle(cur, q1, perm);
                *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_shuffle(q1,  q2, perm);
                *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_shuffle(q2,  q3, perm);
                *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_shuffle(q3,  q4, perm);
                cur = q4;
                sQ += 4; dst += step4; n -= 4u;
            }
            if (n & 2u)
            {
                const vec_uchar16 q1 = sQ[1], q2 = sQ[2];
                *reinterpret_cast<vec_uchar16 *>(dst)             = spu_shuffle(cur, q1, perm);
                *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_shuffle(q1,  q2, perm);
                cur = q2;
                sQ += 2; dst += step2;
            }
            if (n & 1u)
                *reinterpret_cast<vec_uchar16 *>(dst) = spu_shuffle(cur, sQ[1], perm);
        }
    }

    static inline __attribute__((always_inline)) uint32_t compactMaskBits(uint32_t x) noexcept
    {
        return (x & 1u) | ((x >> 1u) & 2u) | ((x >> 2u) & 4u) | ((x >> 3u) & 8u);
    }

    struct SpuMaskCycle
    {
        vec_uchar16 fillLe;
        vec_uchar16 dataMask;
        vec_uchar16 keepMask;
        uint8_t     needsDst;
    };

    struct SpuMaskCache
    {
        vec_uchar16 fillLe;
        vec_uchar16 dataMask[2]; // [0]: non-V3, [1]: V3
        vec_uchar16 keepMask[2]; // [0]: non-V3, [1]: V3
        uint8_t     needsDst[2];
        uint8_t     maxUniformWl;
        uint8_t     valid;
    };

    SpuMaskCache g_maskCache{};

    static inline void buildMaskCycle(
        SpuMaskCycle &out, uint32_t c, bool maskEnable, uint32_t maskReg,
        uint32_t components, bool isFillOnly, vec_uchar16 vRowBe, vec_uchar16 vColsBe) noexcept
    {
        const uint32_t mc = maskEnable ? ((maskReg >> (c * 8u)) & 0xFFu) : 0u;
        const uint32_t lo = mc & 0x55u;
        const uint32_t hi = (mc >> 1u) & 0x55u;
        uint32_t dBits = compactMaskBits((~lo & ~hi) & 0x55u);
        uint32_t rBits = compactMaskBits(( lo & ~hi) & 0x55u);
        const uint32_t cBits = compactMaskBits((~lo &  hi) & 0x55u);
        uint32_t kBits = compactMaskBits(( lo &  hi) & 0x55u);
        if (isFillOnly)
        {
            rBits |= dBits;
            dBits = 0u;
        }
        else if (components == 3u)
        {
            kBits |= (dBits & 8u);
            dBits &= 7u;
        }
        const vec_uchar16 vColBe  = spu_shuffle(vColsBe, vColsBe, kSplatWPerm[c]);
        const vec_uchar16 vFillBe = spu_or(spu_and(vRowBe, kLaneMask4[rBits]),
                                           spu_and(vColBe, kLaneMask4[cBits]));
        out.fillLe   = spu_shuffle(vFillBe, vFillBe, kSwap32);
        out.dataMask = kLaneMask4[dBits];
        out.keepMask = kLaneMask4[kBits];
        out.needsDst = (kBits != 0u) ? 1u : 0u;
    }

    static inline void rebuildMaskCache(const SpuVifRegs &regs) noexcept
    {
        const uint32_t m0 = regs.mask & 0xFFu;
        const uint32_t lo = m0 & 0x55u;
        const uint32_t hi = (m0 >> 1u) & 0x55u;
        const uint32_t dBits0 = compactMaskBits((~lo & ~hi) & 0x55u);
        const uint32_t rBits0 = compactMaskBits(( lo & ~hi) & 0x55u);
        const uint32_t cBits0 = compactMaskBits((~lo &  hi) & 0x55u);
        const uint32_t kBits0 = compactMaskBits(( lo &  hi) & 0x55u);
        const uint32_t dBits1 = dBits0 & 7u;
        const uint32_t kBits1 = kBits0 | (dBits0 & 8u);

        const vec_uchar16 vRowBe  = *reinterpret_cast<const vec_uchar16 *>(regs.row);
        const vec_uchar16 vColsBe = *reinterpret_cast<const vec_uchar16 *>(regs.col);
        const vec_uchar16 vCol0Be = spu_shuffle(vColsBe, vColsBe, kSplatWPerm[0]);
        const vec_uchar16 vFillBe = spu_or(spu_and(vRowBe, kLaneMask4[rBits0]),
                                           spu_and(vCol0Be, kLaneMask4[cBits0]));

        g_maskCache.fillLe      = spu_shuffle(vFillBe, vFillBe, kSwap32);
        g_maskCache.dataMask[0] = kLaneMask4[dBits0];
        g_maskCache.dataMask[1] = kLaneMask4[dBits1];
        g_maskCache.keepMask[0] = kLaneMask4[kBits0];
        g_maskCache.keepMask[1] = kLaneMask4[kBits1];
        g_maskCache.needsDst[0] = (kBits0 != 0u) ? 1u : 0u;
        g_maskCache.needsDst[1] = (kBits1 != 0u) ? 1u : 0u;

        const bool usesCol = ((~lo & hi) & 0x55u) != 0u;
        const uint32_t col0 = regs.col[0];
        uint8_t maxU = 255u;
        for (uint32_t c = 1u; c < 4u; ++c)
        {
            const uint32_t mc = (regs.mask >> (c * 8u)) & 0xFFu;
            if (mc != m0 || (usesCol && regs.col[c] != col0))
            {
                maxU = static_cast<uint8_t>(c);
                break;
            }
        }
        g_maskCache.maxUniformWl = maxU;
        g_maskCache.valid = 1u;
    }

    // Cold scalar fallback for V4-5 (vl==3, vn==3), invalid formats, and Mode 1/2 filling writes.
    [[gnu::noinline]]
    static void unpackScalarFallback(
        uint8_t *vuData, uint32_t vuAddr, const uint8_t *srcBase,
        uint8_t opcode, uint16_t imm,
        uint32_t writeVectorCount, uint32_t sourceVectorCount,
        uint32_t cl, uint32_t wl, SpuVifRegs &regs) noexcept
    {
        const uint32_t vn = (opcode >> 2u) & 3u;
        const uint32_t vl = opcode & 3u;
        const bool maskEnable = (opcode & 0x10u) != 0u;
        const uint32_t components = vn + 1u;
        const uint32_t bytesPerVector = kUnpackBytesPerVector[opcode & 0x0Fu];
        const bool zeroExtend = (imm & 0x4000u) != 0u;
        const bool canAdd = (vl != 3u || vn != 3u);
        const uint32_t mode = regs.mode & 3u;
        const bool skippingWrite = (cl >= wl);
        const uint32_t strideSkip = skippingWrite ? (cl - wl) : 0u;

        uint32_t srcIndex = 0u;
        uint32_t destVecIter = vuAddr;
        uint32_t cyclePosIter = 0u;

        for (uint32_t writeIndex = 0u; writeIndex < writeVectorCount; ++writeIndex)
        {
            const uint32_t cyclePos = cyclePosIter;
            const uint32_t destVec = destVecIter & 0x3FFu;
            ++destVecIter;
            if (++cyclePosIter == wl)
            {
                cyclePosIter = 0u;
                destVecIter += strideSkip;
            }
            const bool sourceAvailable = skippingWrite || (cyclePos < cl);
            uint8_t *dstPtr = vuData + (destVec << 4u);

            uint32_t lanes[4] = {
                leLoadU32(dstPtr + 0u), leLoadU32(dstPtr + 4u),
                leLoadU32(dstPtr + 8u), leLoadU32(dstPtr + 12u),
            };
            uint32_t dec[4] = {lanes[0], lanes[1], lanes[2], lanes[3]};
            bool decoded = false;
            const uint8_t *srcVec = nullptr;
            if (sourceAvailable && srcIndex < sourceVectorCount)
            {
                srcVec = srcBase + srcIndex * bytesPerVector;
                ++srcIndex;
                decoded = true;
            }

            bool handledFormat = true;
            if (!decoded)
            {
                handledFormat = false;
            }
            else if (vl == 0u)
            {
                if (components == 1u)
                {
                    const uint32_t s = leLoadU32(srcVec);
                    dec[0] = dec[1] = dec[2] = dec[3] = s;
                }
                else
                {
                    for (uint32_t c = 0u; c < components; ++c)
                        dec[c] = leLoadU32(srcVec + c * 4u);
                }
            }
            else if (vl == 1u)
            {
                for (uint32_t c = 0u; c < components; ++c)
                {
                    const uint16_t r = leLoadU16(srcVec + c * 2u);
                    dec[c] = zeroExtend ? static_cast<uint32_t>(r)
                                        : static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(r)));
                }
                if (components == 1u)
                    dec[1] = dec[2] = dec[3] = dec[0];
            }
            else if (vl == 2u)
            {
                for (uint32_t c = 0u; c < components; ++c)
                {
                    const uint8_t r = srcVec[c];
                    dec[c] = zeroExtend ? static_cast<uint32_t>(r)
                                        : static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(r)));
                }
                if (components == 1u)
                    dec[1] = dec[2] = dec[3] = dec[0];
            }
            else if (vl == 3u && vn == 3u)
            {
                const uint16_t packed = leLoadU16(srcVec);
                dec[0] = (packed & 0x001Fu) << 3u;
                dec[1] = (packed & 0x03E0u) >> 2u;
                dec[2] = (packed & 0x7C00u) >> 7u;
                dec[3] = (packed & 0x8000u) >> 8u;
            }
            else
            {
                handledFormat = false;
            }

            if (handledFormat && components == 2u)
            {
                dec[2] = dec[0];
                dec[3] = dec[1];
            }

            if (!handledFormat && decoded && !maskEnable && (regs.mode == 0u || regs.mode == 3u))
            {
                const uint32_t copyBytes = (bytesPerVector < 16u) ? bytesPerVector : 16u;
                std::memcpy(dstPtr, srcVec, copyBytes);
                continue;
            }

            const uint32_t mc = (cyclePos > 3u) ? 3u : cyclePos;
            for (uint32_t f = 0u; f < 4u; ++f)
            {
                uint32_t ms = maskEnable ? ((regs.mask >> (((mc * 4u) + f) * 2u)) & 3u) : 0u;
                if (!decoded && ms == 0u)
                    ms = 1u;
                uint32_t val = lanes[f];
                if (ms == 0u)
                {
                    if (handledFormat)
                    {
                        val = dec[f];
                        if (canAdd && (mode == 1u || mode == 2u))
                        {
                            val += regs.row[f];
                            if (mode == 2u)
                            {
                                regs.row[f] = val;
                                g_maskCache.valid = 0u;
                            }
                        }
                    }
                }
                else if (ms == 1u)
                {
                    val = regs.row[f];
                }
                else if (ms == 2u)
                {
                    val = regs.col[mc];
                }
                else
                {
                    continue;
                }
                lanes[f] = val;
            }
            leStoreU32(dstPtr + 0u,  lanes[0]);
            leStoreU32(dstPtr + 4u,  lanes[1]);
            leStoreU32(dstPtr + 8u,  lanes[2]);
            leStoreU32(dstPtr + 12u, lanes[3]);
        }
    }

        // Fast-path inline V4-8 / V2-16 unmasked Mode-0 constant-stride UNPACK (1 load per 4 vectors!)
        // directly in processChain() so 100k+ vertex-color/UV/normal/weight UNPACKs skip the brsl call
        // overhead and dispatch chain in executeVif1UnpackSpu().
        [[gnu::optimize("no-tree-loop-distribute-patterns")]]
        static inline __attribute__((always_inline)) void unpackV4_8_or_V2_16_Fast(
            uint8_t *__restrict__ dst, const uint8_t *__restrict__ src, uint32_t writeCount,
            uint32_t stepBytes, bool isV4_8, bool zeroExtend) noexcept
        {
            const vec_char16  vZeroS8     = spu_splats(static_cast<signed char>(0));
            const vec_uchar16 vSignEnable = zeroExtend
                                                ? spu_splats(static_cast<unsigned char>(0u))
                                                : spu_splats(static_cast<unsigned char>(0xFFu));
            const vec_uchar16 *const pTab = isV4_8 ? kPermV4_8 : kPermV2_16;
            const vec_uchar16 p0 = pTab[0], p1 = pTab[1], p2 = pTab[2], p3 = pTab[3];
            const uint32_t step2 = stepBytes * 2u;
            const uint32_t step3 = stepBytes * 3u;
            const uint32_t step4 = stepBytes * 4u;
            const uintptr_t sAddr = reinterpret_cast<uintptr_t>(src);
            const uint32_t sOff   = static_cast<uint32_t>(sAddr & 15u);
            uint32_t i = 0u;
            const uint8_t *s = src;
            if (__builtin_expect(sOff == 0u, 1))
            {
                const vec_uchar16 *sQ = reinterpret_cast<const vec_uchar16 *>(sAddr);
                for (; i + 4u <= writeCount; i += 4u, ++sQ, s += 16u, dst += step4)
                {
                    const vec_uchar16 raw = sQ[0];
                    const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                    *reinterpret_cast<vec_uchar16 *>(dst)             = spu_shuffle(raw, ext, p0);
                    *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_shuffle(raw, ext, p1);
                    *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_shuffle(raw, ext, p2);
                    *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_shuffle(raw, ext, p3);
                }
            }
            else
            {
                const vec_uchar16 aPerm = kAlignPerm[sOff];
                const vec_uchar16 *sQ = reinterpret_cast<const vec_uchar16 *>(sAddr & ~uintptr_t(15u));
                vec_uchar16 cur = sQ[0];
                for (; i + 4u <= writeCount; i += 4u, ++sQ, s += 16u, dst += step4)
                {
                    const vec_uchar16 nxt = sQ[1];
                    const vec_uchar16 raw = spu_shuffle(cur, nxt, aPerm);
                    cur = nxt;
                    const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                    *reinterpret_cast<vec_uchar16 *>(dst)             = spu_shuffle(raw, ext, p0);
                    *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_shuffle(raw, ext, p1);
                    *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_shuffle(raw, ext, p2);
                    *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_shuffle(raw, ext, p3);
                }
            }
            if (i < writeCount)
            {
                const vec_uchar16 raw = loadUnaligned16Ls(s);
                const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                const uint32_t rem = writeCount - i;
                *reinterpret_cast<vec_uchar16 *>(dst) = spu_shuffle(raw, ext, p0);
                if (rem >= 2u)
                    *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_shuffle(raw, ext, p1);
                if (rem >= 3u)
                    *reinterpret_cast<vec_uchar16 *>(dst + step2) = spu_shuffle(raw, ext, p2);
            }
        }

        // Fast-path inline V4-16 unmasked Mode-0 constant-stride UNPACK (2 loads per 4 vectors!)
        [[gnu::optimize("no-tree-loop-distribute-patterns")]]
        static inline __attribute__((always_inline)) void unpackV4_16_Fast(
            uint8_t *__restrict__ dst, const uint8_t *__restrict__ src, uint32_t writeCount,
            uint32_t stepBytes, bool zeroExtend) noexcept
        {
            const vec_char16  vZeroS8     = spu_splats(static_cast<signed char>(0));
            const vec_uchar16 vSignEnable = zeroExtend
                                                ? spu_splats(static_cast<unsigned char>(0u))
                                                : spu_splats(static_cast<unsigned char>(0xFFu));
            const vec_uchar16 p0 = kPermV4_16[0], p1 = kPermV4_16[1];
            const uint32_t step2 = stepBytes * 2u;
            const uint32_t step3 = stepBytes * 3u;
            const uint32_t step4 = stepBytes * 4u;
            const uintptr_t sAddr = reinterpret_cast<uintptr_t>(src);
            const uint32_t sOff   = static_cast<uint32_t>(sAddr & 15u);
            uint32_t i = 0u;
            const uint8_t *s = src;
            if (__builtin_expect(sOff == 0u, 1))
            {
                const vec_uchar16 *sQ = reinterpret_cast<const vec_uchar16 *>(sAddr);
                for (; i + 4u <= writeCount; i += 4u, sQ += 2, s += 32u, dst += step4)
                {
                    const vec_uchar16 r0 = sQ[0], r1 = sQ[1];
                    const vec_uchar16 e0 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r0), vSignEnable);
                    const vec_uchar16 e1 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r1), vSignEnable);
                    *reinterpret_cast<vec_uchar16 *>(dst)             = spu_shuffle(r0, e0, p0);
                    *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_shuffle(r0, e0, p1);
                    *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_shuffle(r1, e1, p0);
                    *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_shuffle(r1, e1, p1);
                }
            }
            else
            {
                const vec_uchar16 aPerm = kAlignPerm[sOff];
                const vec_uchar16 *sQ = reinterpret_cast<const vec_uchar16 *>(sAddr & ~uintptr_t(15u));
                vec_uchar16 cur = sQ[0];
                for (; i + 4u <= writeCount; i += 4u, sQ += 2, s += 32u, dst += step4)
                {
                    const vec_uchar16 q1 = sQ[1], q2 = sQ[2];
                    const vec_uchar16 r0 = spu_shuffle(cur, q1, aPerm);
                    const vec_uchar16 r1 = spu_shuffle(q1, q2, aPerm);
                    cur = q2;
                    const vec_uchar16 e0 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r0), vSignEnable);
                    const vec_uchar16 e1 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r1), vSignEnable);
                    *reinterpret_cast<vec_uchar16 *>(dst)             = spu_shuffle(r0, e0, p0);
                    *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_shuffle(r0, e0, p1);
                    *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_shuffle(r1, e1, p0);
                    *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_shuffle(r1, e1, p1);
                }
            }
            for (; i + 2u <= writeCount; i += 2u, s += 16u, dst += step2)
            {
                const vec_uchar16 raw = loadUnaligned16Ls(s);
                const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                *reinterpret_cast<vec_uchar16 *>(dst)             = spu_shuffle(raw, ext, p0);
                *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_shuffle(raw, ext, p1);
            }
            if (i < writeCount)
            {
                const vec_uchar16 raw = loadUnaligned16Ls(s);
                const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                *reinterpret_cast<vec_uchar16 *>(dst) = spu_shuffle(raw, ext, p0);
            }
        }

    // Fast SPU SIMD UNPACK covering all vl != 3 formats (Mode 0, Mode 1/2 skipping, masked/unmasked).
    [[gnu::noinline, gnu::optimize("no-tree-loop-distribute-patterns")]]
    static void executeVif1UnpackSpu(
        uint8_t *__restrict__ vuData, uint32_t vuAddr, const uint8_t *__restrict__ src,
        uint8_t opcode, uint16_t imm, uint32_t writeCount, uint32_t sourceCount,
        uint32_t cl, uint32_t wl, SpuVifRegs &regs) noexcept
    {
        g_lsVuDataModified = true;

        const uint32_t vl = opcode & 3u;
        const uint32_t vn = (opcode >> 2u) & 3u;
        const uint32_t mode = regs.mode & 3u;
        const bool addMode = (mode == 1u || mode == 2u);
        if (__builtin_expect(vl == 3u || (addMode && cl < wl), 0))
        {
            unpackScalarFallback(vuData, vuAddr, src, opcode, imm, writeCount, sourceCount, cl, wl, regs);
            return;
        }

        const uint32_t components  = vn + 1u;
        const uint32_t fmtIndex    = (vl << 2u) | vn;
        const uint32_t bytesPerVec = kUnpackBytesPerVector[opcode & 0x0Fu];
        const bool maskEnable      = (opcode & 0x10u) != 0u;
        const bool zeroExtend      = (imm & 0x4000u) != 0u;

        const vec_uchar16 singlePerm  = kSinglePermLe[fmtIndex];
        const vec_char16  vZeroS8     = spu_splats(static_cast<signed char>(0));
        const vec_uchar16 vSignEnable = (vl == 0u || zeroExtend)
                                            ? spu_splats(static_cast<unsigned char>(0u))
                                            : spu_splats(static_cast<unsigned char>(0xFFu));

        // Mode 0 hottest path: constant stride (cl == wl || wl == 1) & cl >= wl.
        if (__builtin_expect(!addMode && (cl == wl || wl == 1u) && cl >= wl, 1))
        {
            const uint32_t stepVec = (cl == wl) ? 1u : cl;
            const uint32_t startVec = vuAddr & 0x3FFu;

            if (!maskEnable)
            {
                // Ultra-hot V4-32 contiguous inline SIMD qword copy (matrices, GIFtags, bones).
                if (vl == 0u && components == 4u && stepVec == 1u)
                {
                    const uint32_t first = (writeCount <= (kVu1Qwords - startVec)) ? writeCount : (kVu1Qwords - startVec);
                    copyQwordsUnpack(vuData + (startVec << 4u), src, first);
                    if (__builtin_expect(first < writeCount, 0))
                        copyQwordsUnpack(vuData, src + (first << 4u), writeCount - first);
                    return;
                }

                // Strided / packed unmasked SIMD unpack (4x unrolled specialized hot paths).
                const bool keepW = (components == 3u);
                const uint8_t *s = src;
                uint32_t dVec = startVec;
                if (__builtin_expect(startVec + (writeCount - 1u) * stepVec < kVu1Qwords, 1))
                {
                    uint8_t *dst = vuData + (startVec << 4u);
                    const uint32_t stepBytes = stepVec << 4u;
                    const uint32_t step2 = stepBytes * 2u;
                    const uint32_t step3 = stepBytes * 3u;
                    const uint32_t step4 = stepBytes * 4u;
                    uint32_t i = 0u;

                    if (__builtin_expect(fmtIndex == 11u, 1)) // V4-8 (4 B/vec -> 1 load for 4 vecs!)
                    {
                        unpackV4_8_or_V2_16_Fast(dst, s, writeCount, stepBytes, true, zeroExtend);
                        return;
                    }
                    else if (fmtIndex == 5u) // V2-16 (4 B/vec -> 1 load for 4 vecs!)
                    {
                        unpackV4_8_or_V2_16_Fast(dst, s, writeCount, stepBytes, false, zeroExtend);
                        return;
                    }
                    else if (fmtIndex == 7u) // V4-16 (8 B/vec -> 2 loads for 4 vecs!)
                    {
                        unpackV4_16_Fast(dst, s, writeCount, stepBytes, zeroExtend);
                        return;
                    }
                    else if (fmtIndex == 10u) // V3-8 (3 B/vec -> 1 load for 4 vecs!)
                    {
                        const vec_uchar16 p0 = kPermV3_8[0], p1 = kPermV3_8[1], p2 = kPermV3_8[2], p3 = kPermV3_8[3];
                        const vec_uchar16 mxyz = (vec_uchar16)kMaskXYZ;
                        for (; i + 4u <= writeCount; i += 4u, s += 12u, dst += step4)
                        {
                            const vec_uchar16 raw = loadUnaligned16Ls(s);
                            const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                            const vec_uchar16 c0 = *reinterpret_cast<const vec_uchar16 *>(dst);
                            const vec_uchar16 c1 = *reinterpret_cast<const vec_uchar16 *>(dst + stepBytes);
                            const vec_uchar16 c2 = *reinterpret_cast<const vec_uchar16 *>(dst + step2);
                            const vec_uchar16 c3 = *reinterpret_cast<const vec_uchar16 *>(dst + step3);
                            *reinterpret_cast<vec_uchar16 *>(dst)         = spu_sel(c0, spu_shuffle(raw, ext, p0), mxyz);
                            *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_sel(c1, spu_shuffle(raw, ext, p1), mxyz);
                            *reinterpret_cast<vec_uchar16 *>(dst + step2) = spu_sel(c2, spu_shuffle(raw, ext, p2), mxyz);
                            *reinterpret_cast<vec_uchar16 *>(dst + step3) = spu_sel(c3, spu_shuffle(raw, ext, p3), mxyz);
                        }
                    }
                    else if (fmtIndex == 6u) // V3-16 (6 B/vec -> 2 loads for 4 vecs!)
                    {
                        const vec_uchar16 p0 = kPermV3_16[0], p1 = kPermV3_16[1];
                        const vec_uchar16 mxyz = (vec_uchar16)kMaskXYZ;
                        for (; i + 4u <= writeCount; i += 4u, s += 24u, dst += step4)
                        {
                            const vec_uchar16 r0 = loadUnaligned16Ls(s);
                            const vec_uchar16 r1 = loadUnaligned16Ls(s + 12u);
                            const vec_uchar16 e0 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r0), vSignEnable);
                            const vec_uchar16 e1 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r1), vSignEnable);
                            const vec_uchar16 c0 = *reinterpret_cast<const vec_uchar16 *>(dst);
                            const vec_uchar16 c1 = *reinterpret_cast<const vec_uchar16 *>(dst + stepBytes);
                            const vec_uchar16 c2 = *reinterpret_cast<const vec_uchar16 *>(dst + step2);
                            const vec_uchar16 c3 = *reinterpret_cast<const vec_uchar16 *>(dst + step3);
                            *reinterpret_cast<vec_uchar16 *>(dst)         = spu_sel(c0, spu_shuffle(r0, e0, p0), mxyz);
                            *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_sel(c1, spu_shuffle(r0, e0, p1), mxyz);
                            *reinterpret_cast<vec_uchar16 *>(dst + step2) = spu_sel(c2, spu_shuffle(r1, e1, p0), mxyz);
                            *reinterpret_cast<vec_uchar16 *>(dst + step3) = spu_sel(c3, spu_shuffle(r1, e1, p1), mxyz);
                        }
                    }
                    else if (fmtIndex == 2u) // V3-32 (12 B/vec -> 4x unrolled, zero sign-ext!)
                    {
                        const vec_uchar16 mxyz = (vec_uchar16)kMaskXYZ;
                        for (; i + 4u <= writeCount; i += 4u, s += 48u, dst += step4)
                        {
                            const vec_uchar16 r0 = loadUnaligned16Ls(s);
                            const vec_uchar16 r1 = loadUnaligned16Ls(s + 12u);
                            const vec_uchar16 r2 = loadUnaligned16Ls(s + 24u);
                            const vec_uchar16 r3 = loadUnaligned16Ls(s + 36u);
                            const vec_uchar16 c0 = *reinterpret_cast<const vec_uchar16 *>(dst);
                            const vec_uchar16 c1 = *reinterpret_cast<const vec_uchar16 *>(dst + stepBytes);
                            const vec_uchar16 c2 = *reinterpret_cast<const vec_uchar16 *>(dst + step2);
                            const vec_uchar16 c3 = *reinterpret_cast<const vec_uchar16 *>(dst + step3);
                            *reinterpret_cast<vec_uchar16 *>(dst)         = spu_sel(c0, r0, mxyz);
                            *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_sel(c1, r1, mxyz);
                            *reinterpret_cast<vec_uchar16 *>(dst + step2) = spu_sel(c2, r2, mxyz);
                            *reinterpret_cast<vec_uchar16 *>(dst + step3) = spu_sel(c3, r3, mxyz);
                        }
                    }
                    else if (!keepW)
                    {
                        const uint32_t sb2 = bytesPerVec * 2u;
                        const uint32_t sb3 = bytesPerVec * 3u;
                        const uint32_t sb4 = bytesPerVec * 4u;
                        for (; i + 4u <= writeCount; i += 4u, s += sb4, dst += step4)
                        {
                            const vec_uchar16 r0 = loadUnaligned16Ls(s);
                            const vec_uchar16 r1 = loadUnaligned16Ls(s + bytesPerVec);
                            const vec_uchar16 r2 = loadUnaligned16Ls(s + sb2);
                            const vec_uchar16 r3 = loadUnaligned16Ls(s + sb3);
                            const vec_uchar16 e0 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r0), vSignEnable);
                            const vec_uchar16 e1 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r1), vSignEnable);
                            const vec_uchar16 e2 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r2), vSignEnable);
                            const vec_uchar16 e3 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r3), vSignEnable);
                            *reinterpret_cast<vec_uchar16 *>(dst)         = spu_shuffle(r0, e0, singlePerm);
                            *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_shuffle(r1, e1, singlePerm);
                            *reinterpret_cast<vec_uchar16 *>(dst + step2) = spu_shuffle(r2, e2, singlePerm);
                            *reinterpret_cast<vec_uchar16 *>(dst + step3) = spu_shuffle(r3, e3, singlePerm);
                        }
                    }

                    // Scalar-vector tail (0..3 remaining vectors).
                    if (!keepW)
                    {
                        for (; i < writeCount; ++i, s += bytesPerVec, dst += stepBytes)
                        {
                            const vec_uchar16 raw = loadUnaligned16Ls(s);
                            const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                            *reinterpret_cast<vec_uchar16 *>(dst) = spu_shuffle(raw, ext, singlePerm);
                        }
                    }
                    else
                    {
                        for (; i < writeCount; ++i, s += bytesPerVec, dst += stepBytes)
                        {
                            const vec_uchar16 raw = loadUnaligned16Ls(s);
                            const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                            const vec_uchar16 v = spu_shuffle(raw, ext, singlePerm);
                            const vec_uchar16 cur = *reinterpret_cast<const vec_uchar16 *>(dst);
                            *reinterpret_cast<vec_uchar16 *>(dst) = spu_sel(cur, v, (vec_uchar16)kMaskXYZ);
                        }
                    }
                }
                else
                {
                    for (uint32_t i = 0u; i < writeCount; ++i, s += bytesPerVec, dVec += stepVec)
                    {
                        uint8_t *dst = vuData + ((dVec & 0x3FFu) << 4u);
                        const vec_uchar16 raw = loadUnaligned16Ls(s);
                        const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                        const vec_uchar16 v = spu_shuffle(raw, ext, singlePerm);
                        if (!keepW)
                            *reinterpret_cast<vec_uchar16 *>(dst) = v;
                        else
                            *reinterpret_cast<vec_uchar16 *>(dst) = spu_sel(*reinterpret_cast<const vec_uchar16 *>(dst), v, (vec_uchar16)kMaskXYZ);
                    }
                }
                return;
            }
            else
            {
                if (__builtin_expect(!g_maskCache.valid, 0))
                    rebuildMaskCache(regs);
                if (__builtin_expect(wl <= g_maskCache.maxUniformWl, 1))
                {
                    const uint32_t v3Idx = (vn == 2u) ? 1u : 0u;
                    const vec_uchar16 fillLe   = g_maskCache.fillLe;
                    const vec_uchar16 dataMask = g_maskCache.dataMask[v3Idx];
                    const vec_uchar16 keepMask = g_maskCache.keepMask[v3Idx];
                    const bool needsDst        = g_maskCache.needsDst[v3Idx] != 0u;

                    const uint8_t *s = src;
                    if (__builtin_expect(startVec + (writeCount - 1u) * stepVec < kVu1Qwords, 1))
                    {
                        uint8_t *dst = vuData + (startVec << 4u);
                        const uint32_t stepBytes = stepVec << 4u;
                        const uint32_t step2 = stepBytes * 2u;
                        const uint32_t step3 = stepBytes * 3u;
                        const uint32_t step4 = stepBytes * 4u;
                        const uint32_t sb2 = bytesPerVec * 2u;
                        const uint32_t sb3 = bytesPerVec * 3u;
                        const uint32_t sb4 = bytesPerVec * 4u;
                        uint32_t i = 0u;
                        if (!needsDst)
                        {
                            if (fmtIndex == 11u) // Masked V4-8 (4 B/vec -> 1 load for 4 vecs!)
                            {
                                const vec_uchar16 p0 = kPermV4_8[0], p1 = kPermV4_8[1], p2 = kPermV4_8[2], p3 = kPermV4_8[3];
                                const uintptr_t sAddr = reinterpret_cast<uintptr_t>(s);
                                const uint32_t sOff = static_cast<uint32_t>(sAddr & 15u);
                                if (__builtin_expect(sOff == 0u, 1))
                                {
                                    const vec_uchar16 *sQ = reinterpret_cast<const vec_uchar16 *>(sAddr);
                                    for (; i + 4u <= writeCount; i += 4u, ++sQ, s += 16u, dst += step4)
                                    {
                                        const vec_uchar16 raw = sQ[0];
                                        const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                                        *reinterpret_cast<vec_uchar16 *>(dst)             = spu_sel(fillLe, spu_shuffle(raw, ext, p0), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_sel(fillLe, spu_shuffle(raw, ext, p1), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_sel(fillLe, spu_shuffle(raw, ext, p2), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_sel(fillLe, spu_shuffle(raw, ext, p3), dataMask);
                                    }
                                }
                                else
                                {
                                    const vec_uchar16 aPerm = kAlignPerm[sOff];
                                    const vec_uchar16 *sQ = reinterpret_cast<const vec_uchar16 *>(sAddr & ~uintptr_t(15u));
                                    vec_uchar16 cur = sQ[0];
                                    for (; i + 4u <= writeCount; i += 4u, ++sQ, s += 16u, dst += step4)
                                    {
                                        const vec_uchar16 nxt = sQ[1];
                                        const vec_uchar16 raw = spu_shuffle(cur, nxt, aPerm);
                                        cur = nxt;
                                        const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                                        *reinterpret_cast<vec_uchar16 *>(dst)             = spu_sel(fillLe, spu_shuffle(raw, ext, p0), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_sel(fillLe, spu_shuffle(raw, ext, p1), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_sel(fillLe, spu_shuffle(raw, ext, p2), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_sel(fillLe, spu_shuffle(raw, ext, p3), dataMask);
                                    }
                                }
                            }
                            else if (fmtIndex == 5u) // Masked V2-16 (4 B/vec -> 1 load for 4 vecs!)
                            {
                                const vec_uchar16 p0 = kPermV2_16[0], p1 = kPermV2_16[1], p2 = kPermV2_16[2], p3 = kPermV2_16[3];
                                const uintptr_t sAddr = reinterpret_cast<uintptr_t>(s);
                                const uint32_t sOff = static_cast<uint32_t>(sAddr & 15u);
                                if (__builtin_expect(sOff == 0u, 1))
                                {
                                    const vec_uchar16 *sQ = reinterpret_cast<const vec_uchar16 *>(sAddr);
                                    for (; i + 4u <= writeCount; i += 4u, ++sQ, s += 16u, dst += step4)
                                    {
                                        const vec_uchar16 raw = sQ[0];
                                        const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                                        *reinterpret_cast<vec_uchar16 *>(dst)             = spu_sel(fillLe, spu_shuffle(raw, ext, p0), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_sel(fillLe, spu_shuffle(raw, ext, p1), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_sel(fillLe, spu_shuffle(raw, ext, p2), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_sel(fillLe, spu_shuffle(raw, ext, p3), dataMask);
                                    }
                                }
                                else
                                {
                                    const vec_uchar16 aPerm = kAlignPerm[sOff];
                                    const vec_uchar16 *sQ = reinterpret_cast<const vec_uchar16 *>(sAddr & ~uintptr_t(15u));
                                    vec_uchar16 cur = sQ[0];
                                    for (; i + 4u <= writeCount; i += 4u, ++sQ, s += 16u, dst += step4)
                                    {
                                        const vec_uchar16 nxt = sQ[1];
                                        const vec_uchar16 raw = spu_shuffle(cur, nxt, aPerm);
                                        cur = nxt;
                                        const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                                        *reinterpret_cast<vec_uchar16 *>(dst)             = spu_sel(fillLe, spu_shuffle(raw, ext, p0), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_sel(fillLe, spu_shuffle(raw, ext, p1), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_sel(fillLe, spu_shuffle(raw, ext, p2), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_sel(fillLe, spu_shuffle(raw, ext, p3), dataMask);
                                    }
                                }
                            }
                            else if (fmtIndex == 7u) // Masked V4-16 (8 B/vec -> 2 loads for 4 vecs!)
                            {
                                const vec_uchar16 p0 = kPermV4_16[0], p1 = kPermV4_16[1];
                                const uintptr_t sAddr = reinterpret_cast<uintptr_t>(s);
                                const uint32_t sOff = static_cast<uint32_t>(sAddr & 15u);
                                if (__builtin_expect(sOff == 0u, 1))
                                {
                                    const vec_uchar16 *sQ = reinterpret_cast<const vec_uchar16 *>(sAddr);
                                    for (; i + 4u <= writeCount; i += 4u, sQ += 2, s += 32u, dst += step4)
                                    {
                                        const vec_uchar16 r0 = sQ[0];
                                        const vec_uchar16 r1 = sQ[1];
                                        const vec_uchar16 e0 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r0), vSignEnable);
                                        const vec_uchar16 e1 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r1), vSignEnable);
                                        *reinterpret_cast<vec_uchar16 *>(dst)             = spu_sel(fillLe, spu_shuffle(r0, e0, p0), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_sel(fillLe, spu_shuffle(r0, e0, p1), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_sel(fillLe, spu_shuffle(r1, e1, p0), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_sel(fillLe, spu_shuffle(r1, e1, p1), dataMask);
                                    }
                                }
                                else
                                {
                                    const vec_uchar16 aPerm = kAlignPerm[sOff];
                                    const vec_uchar16 *sQ = reinterpret_cast<const vec_uchar16 *>(sAddr & ~uintptr_t(15u));
                                    vec_uchar16 cur = sQ[0];
                                    for (; i + 4u <= writeCount; i += 4u, sQ += 2, s += 32u, dst += step4)
                                    {
                                        const vec_uchar16 q1 = sQ[1];
                                        const vec_uchar16 q2 = sQ[2];
                                        const vec_uchar16 r0 = spu_shuffle(cur, q1, aPerm);
                                        const vec_uchar16 r1 = spu_shuffle(q1, q2, aPerm);
                                        cur = q2;
                                        const vec_uchar16 e0 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r0), vSignEnable);
                                        const vec_uchar16 e1 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r1), vSignEnable);
                                        *reinterpret_cast<vec_uchar16 *>(dst)             = spu_sel(fillLe, spu_shuffle(r0, e0, p0), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_sel(fillLe, spu_shuffle(r0, e0, p1), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_sel(fillLe, spu_shuffle(r1, e1, p0), dataMask);
                                        *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_sel(fillLe, spu_shuffle(r1, e1, p1), dataMask);
                                    }
                                }
                            }
                            else
                            {
                                for (; i + 4u <= writeCount; i += 4u, s += sb4, dst += step4)
                                {
                                    const vec_uchar16 r0 = loadUnaligned16Ls(s);
                                    const vec_uchar16 r1 = loadUnaligned16Ls(s + bytesPerVec);
                                    const vec_uchar16 r2 = loadUnaligned16Ls(s + sb2);
                                    const vec_uchar16 r3 = loadUnaligned16Ls(s + sb3);
                                    const vec_uchar16 e0 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r0), vSignEnable);
                                    const vec_uchar16 e1 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r1), vSignEnable);
                                    const vec_uchar16 e2 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r2), vSignEnable);
                                    const vec_uchar16 e3 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r3), vSignEnable);
                                    *reinterpret_cast<vec_uchar16 *>(dst)             = spu_sel(fillLe, spu_shuffle(r0, e0, singlePerm), dataMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_sel(fillLe, spu_shuffle(r1, e1, singlePerm), dataMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_sel(fillLe, spu_shuffle(r2, e2, singlePerm), dataMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_sel(fillLe, spu_shuffle(r3, e3, singlePerm), dataMask);
                                }
                            }
                            for (; i < writeCount; ++i, s += bytesPerVec, dst += stepBytes)
                            {
                                const vec_uchar16 raw = loadUnaligned16Ls(s);
                                const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                                const vec_uchar16 v   = spu_shuffle(raw, ext, singlePerm);
                                *reinterpret_cast<vec_uchar16 *>(dst) = spu_sel(fillLe, v, dataMask);
                            }
                        }
                        else
                        {
                            if (fmtIndex == 11u) // Masked+keep V4-8 (1 load for 4 vecs)
                            {
                                const vec_uchar16 p0 = kPermV4_8[0], p1 = kPermV4_8[1], p2 = kPermV4_8[2], p3 = kPermV4_8[3];
                                const uintptr_t sAddr = reinterpret_cast<uintptr_t>(s);
                                const uint32_t sOff = static_cast<uint32_t>(sAddr & 15u);
                                const vec_uchar16 aPerm = kAlignPerm[sOff];
                                const vec_uchar16 *sQ = reinterpret_cast<const vec_uchar16 *>(sAddr & ~uintptr_t(15u));
                                vec_uchar16 cur = sQ[0];
                                for (; i + 4u <= writeCount; i += 4u, ++sQ, s += 16u, dst += step4)
                                {
                                    const vec_uchar16 nxt = sQ[1];
                                    const vec_uchar16 raw = spu_shuffle(cur, nxt, aPerm);
                                    cur = nxt;
                                    const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                                    const vec_uchar16 m0 = spu_sel(fillLe, spu_shuffle(raw, ext, p0), dataMask);
                                    const vec_uchar16 m1 = spu_sel(fillLe, spu_shuffle(raw, ext, p1), dataMask);
                                    const vec_uchar16 m2 = spu_sel(fillLe, spu_shuffle(raw, ext, p2), dataMask);
                                    const vec_uchar16 m3 = spu_sel(fillLe, spu_shuffle(raw, ext, p3), dataMask);
                                    const vec_uchar16 c0 = *reinterpret_cast<const vec_uchar16 *>(dst);
                                    const vec_uchar16 c1 = *reinterpret_cast<const vec_uchar16 *>(dst + stepBytes);
                                    const vec_uchar16 c2 = *reinterpret_cast<const vec_uchar16 *>(dst + step2);
                                    const vec_uchar16 c3 = *reinterpret_cast<const vec_uchar16 *>(dst + step3);
                                    *reinterpret_cast<vec_uchar16 *>(dst)             = spu_sel(m0, c0, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_sel(m1, c1, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_sel(m2, c2, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_sel(m3, c3, keepMask);
                                }
                            }
                            else if (fmtIndex == 5u) // Masked+keep V2-16 (1 load for 4 vecs)
                            {
                                const vec_uchar16 p0 = kPermV2_16[0], p1 = kPermV2_16[1], p2 = kPermV2_16[2], p3 = kPermV2_16[3];
                                const uintptr_t sAddr = reinterpret_cast<uintptr_t>(s);
                                const uint32_t sOff = static_cast<uint32_t>(sAddr & 15u);
                                const vec_uchar16 aPerm = kAlignPerm[sOff];
                                const vec_uchar16 *sQ = reinterpret_cast<const vec_uchar16 *>(sAddr & ~uintptr_t(15u));
                                vec_uchar16 cur = sQ[0];
                                for (; i + 4u <= writeCount; i += 4u, ++sQ, s += 16u, dst += step4)
                                {
                                    const vec_uchar16 nxt = sQ[1];
                                    const vec_uchar16 raw = spu_shuffle(cur, nxt, aPerm);
                                    cur = nxt;
                                    const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                                    const vec_uchar16 m0 = spu_sel(fillLe, spu_shuffle(raw, ext, p0), dataMask);
                                    const vec_uchar16 m1 = spu_sel(fillLe, spu_shuffle(raw, ext, p1), dataMask);
                                    const vec_uchar16 m2 = spu_sel(fillLe, spu_shuffle(raw, ext, p2), dataMask);
                                    const vec_uchar16 m3 = spu_sel(fillLe, spu_shuffle(raw, ext, p3), dataMask);
                                    const vec_uchar16 c0 = *reinterpret_cast<const vec_uchar16 *>(dst);
                                    const vec_uchar16 c1 = *reinterpret_cast<const vec_uchar16 *>(dst + stepBytes);
                                    const vec_uchar16 c2 = *reinterpret_cast<const vec_uchar16 *>(dst + step2);
                                    const vec_uchar16 c3 = *reinterpret_cast<const vec_uchar16 *>(dst + step3);
                                    *reinterpret_cast<vec_uchar16 *>(dst)             = spu_sel(m0, c0, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_sel(m1, c1, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_sel(m2, c2, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_sel(m3, c3, keepMask);
                                }
                            }
                            else if (fmtIndex == 10u) // Masked+keep V3-8 (1 load for 4 vecs)
                            {
                                const vec_uchar16 p0 = kPermV3_8[0], p1 = kPermV3_8[1], p2 = kPermV3_8[2], p3 = kPermV3_8[3];
                                for (; i + 4u <= writeCount; i += 4u, s += 12u, dst += step4)
                                {
                                    const vec_uchar16 raw = loadUnaligned16Ls(s);
                                    const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                                    const vec_uchar16 m0 = spu_sel(fillLe, spu_shuffle(raw, ext, p0), dataMask);
                                    const vec_uchar16 m1 = spu_sel(fillLe, spu_shuffle(raw, ext, p1), dataMask);
                                    const vec_uchar16 m2 = spu_sel(fillLe, spu_shuffle(raw, ext, p2), dataMask);
                                    const vec_uchar16 m3 = spu_sel(fillLe, spu_shuffle(raw, ext, p3), dataMask);
                                    const vec_uchar16 c0 = *reinterpret_cast<const vec_uchar16 *>(dst);
                                    const vec_uchar16 c1 = *reinterpret_cast<const vec_uchar16 *>(dst + stepBytes);
                                    const vec_uchar16 c2 = *reinterpret_cast<const vec_uchar16 *>(dst + step2);
                                    const vec_uchar16 c3 = *reinterpret_cast<const vec_uchar16 *>(dst + step3);
                                    *reinterpret_cast<vec_uchar16 *>(dst)             = spu_sel(m0, c0, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_sel(m1, c1, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_sel(m2, c2, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_sel(m3, c3, keepMask);
                                }
                            }
                            else if (fmtIndex == 6u) // Masked+keep V3-16 (2 loads for 4 vecs)
                            {
                                const vec_uchar16 p0 = kPermV3_16[0], p1 = kPermV3_16[1];
                                for (; i + 4u <= writeCount; i += 4u, s += 24u, dst += step4)
                                {
                                    const vec_uchar16 r0 = loadUnaligned16Ls(s);
                                    const vec_uchar16 r1 = loadUnaligned16Ls(s + 12u);
                                    const vec_uchar16 e0 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r0), vSignEnable);
                                    const vec_uchar16 e1 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r1), vSignEnable);
                                    const vec_uchar16 m0 = spu_sel(fillLe, spu_shuffle(r0, e0, p0), dataMask);
                                    const vec_uchar16 m1 = spu_sel(fillLe, spu_shuffle(r0, e0, p1), dataMask);
                                    const vec_uchar16 m2 = spu_sel(fillLe, spu_shuffle(r1, e1, p0), dataMask);
                                    const vec_uchar16 m3 = spu_sel(fillLe, spu_shuffle(r1, e1, p1), dataMask);
                                    const vec_uchar16 c0 = *reinterpret_cast<const vec_uchar16 *>(dst);
                                    const vec_uchar16 c1 = *reinterpret_cast<const vec_uchar16 *>(dst + stepBytes);
                                    const vec_uchar16 c2 = *reinterpret_cast<const vec_uchar16 *>(dst + step2);
                                    const vec_uchar16 c3 = *reinterpret_cast<const vec_uchar16 *>(dst + step3);
                                    *reinterpret_cast<vec_uchar16 *>(dst)             = spu_sel(m0, c0, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_sel(m1, c1, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_sel(m2, c2, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_sel(m3, c3, keepMask);
                                }
                            }
                            else if (fmtIndex == 7u) // Masked+keep V4-16 (2 loads for 4 vecs)
                            {
                                const vec_uchar16 p0 = kPermV4_16[0], p1 = kPermV4_16[1];
                                const uintptr_t sAddr = reinterpret_cast<uintptr_t>(s);
                                const uint32_t sOff = static_cast<uint32_t>(sAddr & 15u);
                                const vec_uchar16 aPerm = kAlignPerm[sOff];
                                const vec_uchar16 *sQ = reinterpret_cast<const vec_uchar16 *>(sAddr & ~uintptr_t(15u));
                                vec_uchar16 cur = sQ[0];
                                for (; i + 4u <= writeCount; i += 4u, sQ += 2, s += 32u, dst += step4)
                                {
                                    const vec_uchar16 q1 = sQ[1];
                                    const vec_uchar16 q2 = sQ[2];
                                    const vec_uchar16 r0 = spu_shuffle(cur, q1, aPerm);
                                    const vec_uchar16 r1 = spu_shuffle(q1, q2, aPerm);
                                    cur = q2;
                                    const vec_uchar16 e0 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r0), vSignEnable);
                                    const vec_uchar16 e1 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r1), vSignEnable);
                                    const vec_uchar16 m0 = spu_sel(fillLe, spu_shuffle(r0, e0, p0), dataMask);
                                    const vec_uchar16 m1 = spu_sel(fillLe, spu_shuffle(r0, e0, p1), dataMask);
                                    const vec_uchar16 m2 = spu_sel(fillLe, spu_shuffle(r1, e1, p0), dataMask);
                                    const vec_uchar16 m3 = spu_sel(fillLe, spu_shuffle(r1, e1, p1), dataMask);
                                    const vec_uchar16 c0 = *reinterpret_cast<const vec_uchar16 *>(dst);
                                    const vec_uchar16 c1 = *reinterpret_cast<const vec_uchar16 *>(dst + stepBytes);
                                    const vec_uchar16 c2 = *reinterpret_cast<const vec_uchar16 *>(dst + step2);
                                    const vec_uchar16 c3 = *reinterpret_cast<const vec_uchar16 *>(dst + step3);
                                    *reinterpret_cast<vec_uchar16 *>(dst)             = spu_sel(m0, c0, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_sel(m1, c1, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_sel(m2, c2, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_sel(m3, c3, keepMask);
                                }
                            }
                            else
                            {
                                for (; i + 4u <= writeCount; i += 4u, s += sb4, dst += step4)
                                {
                                    const vec_uchar16 r0 = loadUnaligned16Ls(s);
                                    const vec_uchar16 r1 = loadUnaligned16Ls(s + bytesPerVec);
                                    const vec_uchar16 r2 = loadUnaligned16Ls(s + sb2);
                                    const vec_uchar16 r3 = loadUnaligned16Ls(s + sb3);
                                    const vec_uchar16 e0 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r0), vSignEnable);
                                    const vec_uchar16 e1 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r1), vSignEnable);
                                    const vec_uchar16 e2 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r2), vSignEnable);
                                    const vec_uchar16 e3 = spu_and(spu_cmpgt(vZeroS8, (vec_char16)r3), vSignEnable);
                                    const vec_uchar16 m0 = spu_sel(fillLe, spu_shuffle(r0, e0, singlePerm), dataMask);
                                    const vec_uchar16 m1 = spu_sel(fillLe, spu_shuffle(r1, e1, singlePerm), dataMask);
                                    const vec_uchar16 m2 = spu_sel(fillLe, spu_shuffle(r2, e2, singlePerm), dataMask);
                                    const vec_uchar16 m3 = spu_sel(fillLe, spu_shuffle(r3, e3, singlePerm), dataMask);
                                    const vec_uchar16 c0 = *reinterpret_cast<const vec_uchar16 *>(dst);
                                    const vec_uchar16 c1 = *reinterpret_cast<const vec_uchar16 *>(dst + stepBytes);
                                    const vec_uchar16 c2 = *reinterpret_cast<const vec_uchar16 *>(dst + step2);
                                    const vec_uchar16 c3 = *reinterpret_cast<const vec_uchar16 *>(dst + step3);
                                    *reinterpret_cast<vec_uchar16 *>(dst)             = spu_sel(m0, c0, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + stepBytes) = spu_sel(m1, c1, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + step2)     = spu_sel(m2, c2, keepMask);
                                    *reinterpret_cast<vec_uchar16 *>(dst + step3)     = spu_sel(m3, c3, keepMask);
                                }
                            }
                            for (; i < writeCount; ++i, s += bytesPerVec, dst += stepBytes)
                            {
                                const vec_uchar16 raw = loadUnaligned16Ls(s);
                                const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                                const vec_uchar16 v   = spu_shuffle(raw, ext, singlePerm);
                                const vec_uchar16 m   = spu_sel(fillLe, v, dataMask);
                                *reinterpret_cast<vec_uchar16 *>(dst) = spu_sel(m, *reinterpret_cast<const vec_uchar16 *>(dst), keepMask);
                            }
                        }
                    }
                    else
                    {
                        uint32_t dVec = startVec;
                        if (!needsDst)
                        {
                            for (uint32_t i = 0u; i < writeCount; ++i, s += bytesPerVec, dVec += stepVec)
                            {
                                uint8_t *dst = vuData + ((dVec & 0x3FFu) << 4u);
                                const vec_uchar16 raw = loadUnaligned16Ls(s);
                                const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                                const vec_uchar16 v   = spu_shuffle(raw, ext, singlePerm);
                                *reinterpret_cast<vec_uchar16 *>(dst) = spu_sel(fillLe, v, dataMask);
                            }
                        }
                        else
                        {
                            for (uint32_t i = 0u; i < writeCount; ++i, s += bytesPerVec, dVec += stepVec)
                            {
                                uint8_t *dst = vuData + ((dVec & 0x3FFu) << 4u);
                                const vec_uchar16 raw = loadUnaligned16Ls(s);
                                const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                                const vec_uchar16 v   = spu_shuffle(raw, ext, singlePerm);
                                const vec_uchar16 m   = spu_sel(fillLe, v, dataMask);
                                *reinterpret_cast<vec_uchar16 *>(dst) = spu_sel(m, *reinterpret_cast<const vec_uchar16 *>(dst), keepMask);
                            }
                        }
                    }
                    return;
                }
            }
        }

        // General Mode-0 SIMD unpack (multi-cycle masks, filling writes cl < wl, wl > 1).
        if (!addMode)
        {
            const vec_uchar16 vRowBe  = *reinterpret_cast<const vec_uchar16 *>(regs.row);
            const vec_uchar16 vColsBe = *reinterpret_cast<const vec_uchar16 *>(regs.col);
            const uint32_t usedCycles = (wl < 4u) ? wl : 4u;
            const bool skippingWrite = (cl >= wl);
            SpuMaskCycle srcCycles[4];
            SpuMaskCycle fillCycles[4];
            for (uint32_t c = 0u; c < usedCycles; ++c)
            {
                buildMaskCycle(srcCycles[c], c, maskEnable, regs.mask, components, false, vRowBe, vColsBe);
                if (!skippingWrite)
                    buildMaskCycle(fillCycles[c], c, maskEnable, regs.mask, components, true, vRowBe, vColsBe);
            }
            const uint32_t strideSkip = skippingWrite ? (cl - wl) : 0u;
            uint32_t destVec = vuAddr;
            uint32_t cyclePos = 0u;
            const uint8_t *s = src;
            for (uint32_t i = 0u; i < writeCount; ++i)
            {
                const uint32_t curCycle = cyclePos;
                uint8_t *dst = vuData + ((destVec & 0x3FFu) << 4u);
                ++destVec;
                if (++cyclePos == wl)
                {
                    cyclePos = 0u;
                    destVec += strideSkip;
                }
                const uint32_t mc = (curCycle < 3u) ? curCycle : 3u;
                if (skippingWrite || curCycle < cl)
                {
                    const vec_uchar16 raw = loadUnaligned16Ls(s);
                    s += bytesPerVec;
                    const vec_uchar16 ext = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                    const vec_uchar16 v   = spu_shuffle(raw, ext, singlePerm);
                    const SpuMaskCycle &cyc = srcCycles[mc];
                    vec_uchar16 merged = spu_sel(cyc.fillLe, v, cyc.dataMask);
                    if (cyc.needsDst)
                        merged = spu_sel(merged, *reinterpret_cast<const vec_uchar16 *>(dst), cyc.keepMask);
                    *reinterpret_cast<vec_uchar16 *>(dst) = merged;
                }
                else
                {
                    const SpuMaskCycle &cyc = fillCycles[mc];
                    vec_uchar16 merged = cyc.fillLe;
                    if (cyc.needsDst)
                        merged = spu_sel(merged, *reinterpret_cast<const vec_uchar16 *>(dst), cyc.keepMask);
                    *reinterpret_cast<vec_uchar16 *>(dst) = merged;
                }
            }
            return;
        }

        // Mode 1 / Mode 2 (STMOD offset/difference add, cl >= wl).
        vec_uint4 vRowBe = *reinterpret_cast<const vec_uint4 *>(regs.row);
        const uint32_t strideSkip = cl - wl;
        uint32_t destVec = vuAddr;
        uint32_t cyclePos = 0u;
        const uint8_t *s = src;

        if (!maskEnable)
        {
            for (uint32_t i = 0u; i < writeCount; ++i)
            {
                uint8_t *dst = vuData + ((destVec & 0x3FFu) << 4u);
                const vec_uchar16 raw = loadUnaligned16Ls(s);
                s += bytesPerVec;
                const vec_uchar16 ext   = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                const vec_uchar16 outLe = spu_shuffle(raw, ext, singlePerm);
                vec_uint4 vBe = (vec_uint4)spu_shuffle(outLe, outLe, kSwap32);
                if (components == 3u)
                {
                    const vec_uchar16 oldLe = *reinterpret_cast<const vec_uchar16 *>(dst);
                    const vec_uint4 oldBe = (vec_uint4)spu_shuffle(oldLe, oldLe, kSwap32);
                    vBe = spu_sel(oldBe, vBe, kMaskXYZ);
                }
                vBe = spu_add(vBe, vRowBe);
                if (mode == 2u)
                    vRowBe = vBe;
                *reinterpret_cast<vec_uchar16 *>(dst) = spu_shuffle((vec_uchar16)vBe, (vec_uchar16)vBe, kSwap32);
                ++destVec;
                if (++cyclePos == wl)
                {
                    cyclePos = 0u;
                    destVec += strideSkip;
                }
            }
        }
        else
        {
            vec_uint4 dataMasks[4], rowMasks[4], colMasks[4], vColBe[4];
            const vec_uchar16 vColsBe = *reinterpret_cast<const vec_uchar16 *>(regs.col);
            const uint32_t usedCycles = (wl < 4u) ? wl : 4u;
            for (uint32_t c = 0u; c < usedCycles; ++c)
            {
                const uint32_t mc = (regs.mask >> (c * 8u)) & 0xFFu;
                const uint32_t lo = mc & 0x55u;
                const uint32_t hi = (mc >> 1u) & 0x55u;
                dataMasks[c] = (vec_uint4)kLaneMask4[compactMaskBits((~lo & ~hi) & 0x55u)];
                rowMasks[c]  = (vec_uint4)kLaneMask4[compactMaskBits(( lo & ~hi) & 0x55u)];
                colMasks[c]  = (vec_uint4)kLaneMask4[compactMaskBits((~lo &  hi) & 0x55u)];
                vColBe[c]    = (vec_uint4)spu_shuffle(vColsBe, vColsBe, kSplatWPerm[c]);
            }
            for (uint32_t i = 0u; i < writeCount; ++i)
            {
                const uint32_t mc = (cyclePos < 3u) ? cyclePos : 3u;
                uint8_t *dst = vuData + ((destVec & 0x3FFu) << 4u);
                const vec_uchar16 raw = loadUnaligned16Ls(s);
                s += bytesPerVec;
                const vec_uchar16 ext   = spu_and(spu_cmpgt(vZeroS8, (vec_char16)raw), vSignEnable);
                const vec_uchar16 outLe = spu_shuffle(raw, ext, singlePerm);
                vec_uint4 vBe = (vec_uint4)spu_shuffle(outLe, outLe, kSwap32);
                const vec_uchar16 oldLe = *reinterpret_cast<const vec_uchar16 *>(dst);
                const vec_uint4 oldBe = (vec_uint4)spu_shuffle(oldLe, oldLe, kSwap32);
                if (components == 3u)
                    vBe = spu_sel(oldBe, vBe, kMaskXYZ);
                const vec_uint4 vAddedBe = spu_add(vBe, vRowBe);
                const vec_uint4 dm = dataMasks[mc];
                if (mode == 2u)
                    vRowBe = spu_sel(vRowBe, vAddedBe, dm);
                vec_uint4 resBe = spu_sel(oldBe, vColBe[mc], colMasks[mc]);
                resBe = spu_sel(resBe, vRowBe, rowMasks[mc]);
                resBe = spu_sel(resBe, vAddedBe, dm);
                *reinterpret_cast<vec_uchar16 *>(dst) = spu_shuffle((vec_uchar16)resBe, (vec_uchar16)resBe, kSwap32);
                ++destVec;
                if (++cyclePos == wl)
                {
                    cyclePos = 0u;
                    destVec += strideSkip;
                }
            }
        }

        if (mode == 2u)
        {
            *reinterpret_cast<vec_uint4 *>(regs.row) = vRowBe;
            g_maskCache.valid = 0u;
        }
    }

    // =========================================================================
    // VU1 Override 0 & 1: P04 (0xA67BA849) & P04-Rim (0xAD10AB6A)
    //   Character 3-Bone Skinning + 3-Light Diffuse (+ Optional Rim Alpha)
    // =========================================================================
    template <bool HasRimAlpha>
    [[gnu::noinline]]
    static bool runP04Init(SpuVu1Regs &st, const uint8_t *vuData) noexcept
    {
        storeVf(st,  1u, ldqF(vuData + (192u << 4u)));
        storeVf(st,  2u, ldqF(vuData + (193u << 4u)));
        storeVf(st,  3u, ldqF(vuData + (194u << 4u)));
        storeVf(st,  4u, ldqF(vuData + (195u << 4u)));
        storeVf(st,  9u, ldqF(vuData + (196u << 4u)));
        storeVf(st, 10u, ldqF(vuData + (197u << 4u)));
        storeVf(st, 11u, ldqF(vuData + (198u << 4u)));
        storeVf(st, 12u, ldqF(vuData + (199u << 4u)));
        storeVf(st, 25u, ldqF(vuData + (207u << 4u)));

        if constexpr (HasRimAlpha)
            st.vi[1] = 208;
        else
            st.vi[10] = 208;
        st.vi[9]  = static_cast<int16_t>(leLoadU32(vuData + (4u << 4u)) & 0xFFFFu);
        st.vi[3]  = static_cast<int16_t>(0x8000);
        st.vi[8]  = 32767;
        st.pc     = 0x00B8u;
        st.cycles += 64u;
        return true;
    }

    static inline __attribute__((always_inline)) float computeP04NormPFromSkin(vec_float4 nSkin0) noexcept
    {
        const vec_float4 vZero    = spu_splats(0.0f);
        const vec_float4 nSq      = spu_mul(nSkin0, nSkin0);
        const vec_float4 len2     = spu_add(spu_add(splatF<0u>(nSq), splatF<1u>(nSq)), splatF<2u>(nSq));
        const vec_uint4  isPos    = spu_cmpgt(len2, vZero);
        const vec_float4 safeLen2 = spu_sel(kOne, len2, isPos);
        const vec_float4 r0       = spu_rsqrte(safeLen2);
        const vec_float4 r1       = spu_madd(spu_mul(r0, kHalf), spu_nmsub(spu_mul(safeLen2, r0), r0, kOne), r0);
        const vec_float4 pVec     = spu_sel(vZero, r1, isPos);
        return spu_extract(pVec, 0);
    }

    static inline __attribute__((always_inline)) void loadP04BoneMatrixMulti(
        const uint8_t *vuData, const uint8_t *inP, vec_float4 kScale001,
        uint32_t b0, uint32_t w2Raw,
        vec_float4 &m0, vec_float4 &m1, vec_float4 &m2, vec_float4 &m3) noexcept
    {
        const vec_float4 vW = spu_mul(spu_convtf(ldqS(inP + 64u), 0), kScale001);
        const vec_float4 w0 = splatF<0u>(vW);
        const vec_float4 w1 = splatF<1u>(vW);
        const uint32_t b1 = leLoadU32(inP + 56u) & 0x3FFu;
        vec_float4 a0, a1, a2, a3;
        vec_float4 c0, c1, c2, c3;
        if (__builtin_expect((b0 | b1) <= 0x3FCu, 1))
        {
            const uint8_t *p0 = vuData + (b0 << 4u);
            const uint8_t *p1 = vuData + (b1 << 4u);
            a0 = ldqF(p0 + 0u);  a1 = ldqF(p0 + 16u); a2 = ldqF(p0 + 32u); a3 = ldqF(p0 + 48u);
            c0 = ldqF(p1 + 0u);  c1 = ldqF(p1 + 16u); c2 = ldqF(p1 + 32u); c3 = ldqF(p1 + 48u);
        }
        else
        {
            a0 = ldqF(vuData + (((b0 + 0u) & 0x3FFu) << 4u));
            a1 = ldqF(vuData + (((b0 + 1u) & 0x3FFu) << 4u));
            a2 = ldqF(vuData + (((b0 + 2u) & 0x3FFu) << 4u));
            a3 = ldqF(vuData + (((b0 + 3u) & 0x3FFu) << 4u));
            c0 = ldqF(vuData + (((b1 + 0u) & 0x3FFu) << 4u));
            c1 = ldqF(vuData + (((b1 + 1u) & 0x3FFu) << 4u));
            c2 = ldqF(vuData + (((b1 + 2u) & 0x3FFu) << 4u));
            c3 = ldqF(vuData + (((b1 + 3u) & 0x3FFu) << 4u));
        }
        m0 = spu_madd(c0, w1, spu_mul(a0, w0));
        m1 = spu_madd(c1, w1, spu_mul(a1, w0));
        m2 = spu_madd(c2, w1, spu_mul(a2, w0));
        m3 = spu_madd(c3, w1, spu_mul(a3, w0));
        if (__builtin_expect(w2Raw != 0u, 0))
        {
            const vec_float4 w2 = splatF<2u>(vW);
            const uint32_t b2 = leLoadU32(inP + 60u) & 0x3FFu;
            vec_float4 d0, d1, d2, d3;
            if (__builtin_expect(b2 <= 0x3FCu, 1))
            {
                const uint8_t *p2 = vuData + (b2 << 4u);
                d0 = ldqF(p2 + 0u); d1 = ldqF(p2 + 16u); d2 = ldqF(p2 + 32u); d3 = ldqF(p2 + 48u);
            }
            else
            {
                d0 = ldqF(vuData + (((b2 + 0u) & 0x3FFu) << 4u));
                d1 = ldqF(vuData + (((b2 + 1u) & 0x3FFu) << 4u));
                d2 = ldqF(vuData + (((b2 + 2u) & 0x3FFu) << 4u));
                d3 = ldqF(vuData + (((b2 + 3u) & 0x3FFu) << 4u));
            }
            m0 = spu_madd(d0, w2, m0);
            m1 = spu_madd(d1, w2, m1);
            m2 = spu_madd(d2, w2, m2);
            m3 = spu_madd(d3, w2, m3);
        }
    }

    static inline __attribute__((always_inline)) void loadP04BoneMatrixCached(
        const uint8_t *vuData, const uint8_t *inP, vec_float4 kScale001,
        uint32_t &cachedB0, vec_float4 &cM0, vec_float4 &cM1, vec_float4 &cM2, vec_float4 &cM3,
        vec_float4 &m0, vec_float4 &m1, vec_float4 &m2, vec_float4 &m3) noexcept
    {
        // Load bone-index qword (inP+48) and weight qword (inP+64) once via aligned 16B lqd!
        const vec_uint4 rawB = *reinterpret_cast<const vec_uint4 *>(inP + 48u);
        const vec_uint4 rawW = *reinterpret_cast<const vec_uint4 *>(inP + 64u);
        const uint32_t b0    = bswap32(spu_extract(rawB, 1)) & 0x3FFu;
        const uint32_t w0Raw = spu_extract(rawW, 0);
        const uint32_t w1Raw = spu_extract(rawW, 1);
        const uint32_t w2Raw = spu_extract(rawW, 2);

        if (__builtin_expect((w1Raw | w2Raw) == 0u, 1))
        {
            if (__builtin_expect(b0 != cachedB0, 0))
            {
                if (__builtin_expect(b0 <= 0x3FCu, 1))
                {
                    const uint8_t *bm = vuData + (b0 << 4u);
                    cM0 = ldqF(bm + 0u);
                    cM1 = ldqF(bm + 16u);
                    cM2 = ldqF(bm + 32u);
                    cM3 = ldqF(bm + 48u);
                }
                else
                {
                    cM0 = ldqF(vuData + (((b0 + 0u) & 0x3FFu) << 4u));
                    cM1 = ldqF(vuData + (((b0 + 1u) & 0x3FFu) << 4u));
                    cM2 = ldqF(vuData + (((b0 + 2u) & 0x3FFu) << 4u));
                    cM3 = ldqF(vuData + (((b0 + 3u) & 0x3FFu) << 4u));
                }
                cachedB0 = b0;
            }
            m0 = cM0; m1 = cM1; m2 = cM2; m3 = cM3;
            if (__builtin_expect(w0Raw != kWeight100Raw, 0))
            {
                const vec_int4  swW = (vec_int4)spu_shuffle((vec_uchar16)rawW, (vec_uchar16)rawW, kSwap32);
                const vec_float4 vW = spu_mul(spu_convtf(swW, 0), kScale001);
                const vec_float4 w0 = splatF<0u>(vW);
                m0 = spu_mul(m0, w0);
                m1 = spu_mul(m1, w0);
                m2 = spu_mul(m2, w0);
                m3 = spu_mul(m3, w0);
            }
        }
        else
        {
            loadP04BoneMatrixMulti(vuData, inP, kScale001, b0, w2Raw, m0, m1, m2, m3);
        }
    }

    // Cold non-fused P04 fallback (untextured/flat/non-RSX-direct strips) kept non-templated & out-of-line
    // so runP04Draw<HasRimAlpha> stays compact with a zero-call, leaf 2-vertex SIMD loop.
    [[gnu::noinline, gnu::cold, gnu::optimize("Os")]]
    static bool runP04DrawUnfused(
        bool hasRimAlpha, int16_t rimExp, SpuVu1Regs &st, uint8_t *vuData,
        uint32_t outBase, uint32_t inStart, int32_t vertCount,
        int16_t mask7F, int16_t adcVi, uint64_t tagLo, uint64_t tagHi) noexcept
    {
        const bool directRsxMode = (g_lsReq.flags & kSpuReqFlagDirectRsxVtx) != 0u;
        SpuDirectVert *const vtxBase = directRsxMode
                                           ? g_lsVtxBuf
                                           : beginDirectBatchVerts(static_cast<uint32_t>(vertCount));
        SpuDirectVert *directP = vtxBase;

        const vec_float4 kScale001 = (vec_float4)kScale001U;
        const vec_float4 kInv127   = (vec_float4)kInv127U;
        const vec_float4 mS0 = loadVf(st, 1u), mS1 = loadVf(st, 2u), mS2 = loadVf(st, 3u), mS3 = loadVf(st, 4u);
        const vec_float4 mC0 = loadVf(st, 9u), mC1 = loadVf(st, 10u), mC2 = loadVf(st, 11u), mC3 = loadVf(st, 12u);
        const vec_float4 vAmb    = loadVf(st, 25u);
        const vec_float4 vLdir0  = ldqF(vuData + (200u << 4u));
        const vec_float4 vLdir1  = ldqF(vuData + (201u << 4u));
        const vec_float4 vLdir2  = ldqF(vuData + (202u << 4u));
        const vec_float4 vMatCol = ldqF(vuData + (203u << 4u));
        const vec_float4 vLcol0  = ldqF(vuData + (204u << 4u));
        const vec_float4 vLcol1  = ldqF(vuData + (205u << 4u));
        const vec_float4 vLcol2  = ldqF(vuData + (206u << 4u));
        const vec_float4 vUvOff  = ldqF(vuData + (211u << 4u));
        const vec_float4 vRimDir = hasRimAlpha ? ldqF(vuData + (208u << 4u)) : kOneZ;

        vec_float4 vPrev1 = ldqF(vuData + (215u << 4u));
        vec_float4 vPrev2 = ldqF(vuData + (216u << 4u));
        vec_float4 vOneW6 = spu_sel(kOneZ, loadVf(st, 6u), kMaskW);
        const vec_float4 vZero = spu_splats(0.0f);
        const uint16_t adcMaskU16 = static_cast<uint16_t>(adcVi);
        const uint16_t mask7FU16  = static_cast<uint16_t>(mask7F);
        uint32_t clipReg = st.clip & 0xFFFFFFu;
        uint32_t liveTris = 0u;
        vec_float4 nSkinFirst = vZero;
        uint32_t cachedB0 = 0xFFFFFFFFu;
        vec_float4 cachedM0 = vZero, cachedM1 = vZero, cachedM2 = vZero, cachedM3 = vZero;
        const uint8_t *inP = vuData + (inStart << 4u);

        for (int32_t k = 0; k < vertCount; ++k, inP += 96u)
        {
            vec_float4 m0, m1, m2, m3;
            loadP04BoneMatrixCached(vuData, inP, kScale001, cachedB0, cachedM0, cachedM1, cachedM2, cachedM3, m0, m1, m2, m3);
            const vec_float4 vPos = ldqF(inP + 0u);
            const uint16_t flags  = static_cast<uint16_t>(spu_extract((vec_uint4)vPos, 3));
            const vec_float4 vNrm = spu_mul(spu_convtf(ldqS(inP + 80u), 0), kInv127);

            const vec_float4 pSkin = spu_add(
                spu_madd(m2, splatF<2u>(vPos),
                         spu_madd(m1, splatF<1u>(vPos), spu_mul(m0, splatF<0u>(vPos)))),
                m3);
            const vec_float4 nSkin = spu_madd(m2, splatF<2u>(vNrm),
                                              spu_madd(m1, splatF<1u>(vNrm), spu_mul(m0, splatF<0u>(vNrm))));
            if (!hasRimAlpha && k == 0)
                nSkinFirst = nSkin;

            const vec_float4 vScr = spu_add(
                spu_madd(mS2, splatF<2u>(pSkin),
                         spu_madd(mS1, splatF<1u>(pSkin), spu_mul(mS0, splatF<0u>(pSkin)))),
                mS3);
            const vec_float4 vClip = spu_add(
                spu_madd(mC2, splatF<2u>(pSkin),
                         spu_madd(mC1, splatF<1u>(pSkin), spu_mul(mC0, splatF<0u>(pSkin)))),
                mC3);
            const vec_float4 vQ      = spuRcpExact(splatF<3u>(vScr));
            const vec_float4 vOutPos = spu_mul(vScr, vQ);

            const vec_float4 vNdotL = spuMaxF(
                spu_madd(vLdir2, splatF<2u>(nSkin),
                         spu_madd(vLdir1, splatF<1u>(nSkin), spu_mul(vLdir0, splatF<0u>(nSkin)))),
                vZero);
            const vec_float4 vLightRgb = spu_add(
                spu_madd(vLcol2, splatF<2u>(vNdotL),
                         spu_madd(vLcol1, splatF<1u>(vNdotL), spu_mul(vLcol0, splatF<0u>(vNdotL)))),
                vAmb);
            const vec_float4 vLightRgba = spu_sel(vLightRgb, vAmb, kMaskW);
            vec_float4 vColFinal = spu_mul(spu_mul(spu_convtf(ldqS(inP + 16u), 0), vMatCol), vLightRgba);
            if (hasRimAlpha)
            {
                const vec_float4 vRimProd = spu_mul(nSkin, vRimDir);
                vec_float4 vRim = spu_add(spu_add(splatF<0u>(vRimProd), splatF<1u>(vRimProd)), splatF<2u>(vRimProd));
                vRim = spuMinF(spuMaxF(vRim, vZero), kOne);
                for (int32_t e = 0; e < rimExp; ++e)
                    vRim = spu_mul(vRim, vRim);
                vColFinal = spu_sel(vColFinal, spu_mul(vColFinal, vRim), kMaskW);
            }

            const vec_int4   vColOut = spu_convts(spuMinF(vColFinal, k255), 0);
            const vec_float4 vUvIn   = spu_convtf(ldqS(inP + 32u), 12);
            const vec_int4   vXyzf   = spu_convts(spu_sel(vOutPos, vLdir1, kMaskW), 4);
            clipReg = ((clipReg << 6u) | spuClip6(vClip)) & 0xFFFFFFu;
            const bool clipped = (clipReg & 0x03FFFFu) != 0u;
            const bool adcFlag = (flags & adcMaskU16) != 0u;
            const vec_float4 vUv      = spu_sel(vUvIn, vOneW6, kMaskZW);
            const vec_float4 vUvAdded = spu_sel(spu_add(vUvOff, vUv), vUv, kMaskW);
            const vec_float4 vStq     = spu_mul(vUvAdded, vQ);
            vOneW6 = spu_sel(vOneW6, vStq, kMaskW);
            const vec_float4 e2 = spu_sub(vPrev2, vPrev1);
            const vec_float4 e1 = spu_sub(vOutPos, vPrev1);
            const bool flip     = (flags & mask7FU16) != 0u;
            const uint32_t adcBit =
                static_cast<uint32_t>(clipped) |
                static_cast<uint32_t>(adcFlag) |
                spuCrossZNegativeBit(e2, e1, flip);
            liveTris += (adcBit ^ 1u) & static_cast<uint32_t>(k >= 2);
            vPrev2 = vPrev1;
            vPrev1 = vOutPos;
            storeDirectVert(directP++, vStq, vColOut, vXyzf, spu_splats(adcBit), vZero);
        }

        stqXYZ(vuData + (215u << 4u), vPrev1);
        stqXYZ(vuData + (216u << 4u), vPrev2);
        g_lsVuDataModified = true;
        st.vf[6][2]  = 1.0f;
        st.vf[6][3]  = spu_extract(vOneW6, 3);
        st.vf[14][3] = 255.0f;
        st.clip      = clipReg;
        if (hasRimAlpha)
        {
            st.i      = bitsToFloat(0x3C010204u);
            st.vi[10] = 0;
            st.pc     = 0x06F8u;
        }
        else
        {
            st.i  = bitsToFloat(0x3C23D70Au);
            st.p  = computeP04NormPFromSkin(nSkinFirst);
            st.pc = 0x0520u;
        }
        st.vi[4] = static_cast<int16_t>(inStart + static_cast<uint32_t>(vertCount) * 6u);
        st.vi[5] = static_cast<int16_t>(outBase);
        st.vi[6] = static_cast<int16_t>(outBase + 1u + static_cast<uint32_t>(vertCount) * 3u);
        st.vi[7] = 0;
        st.cycles += 64u + static_cast<uint64_t>(vertCount) * 8u;

        const bool hasPre = ((tagLo >> 46u) & 1ull) != 0ull;
        const uint32_t primVal = static_cast<uint32_t>((tagLo >> 47u) & 0x7FFull);
        if (__builtin_expect(liveTris == 0u && hasPre && primVal == g_lastDirectPrimVal, 0))
            return true;
        if (hasPre)
            g_lastDirectPrimVal = primVal;
        if (directRsxMode)
            publishDirectStrip(g_lsVtxBuf, static_cast<uint32_t>(vertCount), outBase, tagLo, tagHi, false, static_cast<int32_t>(liveTris));
        else
            commitDirectBatchVerts(static_cast<uint32_t>(vertCount), outBase, tagLo, tagHi);
        return true;
    }

    template <bool HasRimAlpha>
    static bool runP04Draw(SpuVu1Regs &st, uint8_t *vuData, uint32_t &outFailReason) noexcept
    {
        const uint32_t top     = st.top & 0x3FFu;
        const uint32_t outBase = (top + 256u) & 0x3FFu;
        const int16_t  mask7F  = static_cast<int16_t>(st.vi[8]);
        const int16_t  adcVi   = static_cast<int16_t>(st.vi[3]);
        const uint64_t tagLo   = leLoadU64(vuData + (top << 4u));
        const uint64_t tagHi   = leLoadU64(vuData + (top << 4u) + 8u);
        const int16_t  rawCnt  = static_cast<int16_t>(tagLo & 0xFFFFu);
        const int32_t  vertCount = static_cast<int16_t>(mask7F & rawCnt);

        if (__builtin_expect(vertCount <= 0 || vertCount > 128, 0))
        {
            outFailReason = kFallbackVertCountBounds;
            return false;
        }

        int16_t rimExp = 0;
        if constexpr (HasRimAlpha)
        {
            rimExp = static_cast<int16_t>(leLoadU32(vuData + (210u << 4u)) & 0xFFFFu);
            if (__builtin_expect(rimExp <= 0 || rimExp > 16, 0))
            {
                outFailReason = kFallbackVertCountBounds;
                return false;
            }
        }

        const uint32_t inStart = top + 2u;
        const uint32_t inEnd   = inStart + static_cast<uint32_t>(vertCount) * 6u;
        const uint32_t outEnd  = outBase + 1u + static_cast<uint32_t>(vertCount) * 3u;
        if (__builtin_expect(inEnd > kVu1Qwords || outEnd > kVu1Qwords ||
                             outBase < 217u || (outBase < inEnd && outEnd > inStart), 0))
        {
            outFailReason = kFallbackVertCountBounds;
            return false;
        }

        // Exact integer bit check for 0.0f <= fogW < 2048.0f (immune to -ffast-math / no-NaN).
        const uint32_t fogBits = leLoadU32(vuData + (201u << 4u) + 12u);
        const bool fogOk = (fogBits == 0x80000000u) || (fogBits < 0x45000000u);
        if (__builtin_expect(adcVi != static_cast<int16_t>(0x8000) || !fogOk ||
                             !canTryDirectInline(tagLo, tagHi, static_cast<uint32_t>(vertCount)), 0))
        {
            outFailReason = kFallbackNonDirect;
            return false;
        }

        const bool directRsxMode = (g_lsReq.flags & kSpuReqFlagDirectRsxVtx) != 0u;
        const bool hasPre        = ((tagLo >> 46u) & 1ull) != 0ull;
        const uint32_t primVal   = static_cast<uint32_t>((tagLo >> 47u) & 0x7FFull);
        const uint32_t primType  = primVal & 7u;
        const bool     primIip   = ((primVal >> 3u) & 1u) != 0u;
        const bool     primTme   = ((primVal >> 4u) & 1u) != 0u;
        const bool     primFst   = ((primVal >> 8u) & 1u) != 0u;
        const bool fusedRsxTriStrip =
            directRsxMode && hasPre && primType == 4u && primIip && primTme && !primFst &&
            vertCount >= 3 &&
            static_cast<uint32_t>(vertCount - 2) <= (kOutBatchMaxVerts / 3u) &&
            ((tagLo >> 15u) & 1ull) != 0ull &&
            ((tagLo >> 58u) & 3ull) == 0ull &&
            (tagLo & 0x7FFFull) == static_cast<uint64_t>(vertCount) &&
            ((tagLo >> 60u) & 0xFull) == 3ull &&
            (tagHi & 0xFFFull) == 0x412ull;

        if (__builtin_expect(!fusedRsxTriStrip, 0))
            return runP04DrawUnfused(HasRimAlpha, rimExp, st, vuData, outBase, inStart, vertCount, mask7F, adcVi, tagLo, tagHi);

        // Reserve batch space BEFORE loading the 20 matrix/light vectors so none
        // of them stay live across flushOutBatch(), keeping SPU caller-saved $2..$79 spill-free.
        SpuDirectVert *const vtxBase = beginDirectBatchVerts(static_cast<uint32_t>(vertCount - 2) * 3u);
        vec_uint4 *triDstQ           = reinterpret_cast<vec_uint4 *>(vtxBase);

        const vec_float4 kScale001 = (vec_float4)kScale001U;
        const vec_float4 kInv127   = (vec_float4)kInv127U;
        const vec_float4 mS0 = loadVf(st, 1u), mS1 = loadVf(st, 2u), mS2 = loadVf(st, 3u), mS3 = loadVf(st, 4u);
        const vec_float4 mC0 = loadVf(st, 9u), mC1 = loadVf(st, 10u), mC2 = loadVf(st, 11u), mC3 = loadVf(st, 12u);
        const vec_float4 vAmb    = loadVf(st, 25u);
        const vec_float4 vLdir0  = ldqF(vuData + (200u << 4u));
        const vec_float4 vLdir1  = ldqF(vuData + (201u << 4u)); // lane W = fogW
        const vec_float4 vLdir2  = ldqF(vuData + (202u << 4u));
        const vec_float4 vMatCol = ldqF(vuData + (203u << 4u));
        const vec_float4 vLcol0  = ldqF(vuData + (204u << 4u));
        const vec_float4 vLcol1  = ldqF(vuData + (205u << 4u));
        const vec_float4 vLcol2  = ldqF(vuData + (206u << 4u));
        const vec_float4 vUvOff  = ldqF(vuData + (211u << 4u));
        const vec_float4 vRimDir = HasRimAlpha ? ldqF(vuData + (208u << 4u)) : kOneZ;

        vec_float4 vPrev1 = ldqF(vuData + (215u << 4u));
        vec_float4 vPrev2 = ldqF(vuData + (216u << 4u));
        vec_float4 vOneW6 = spu_sel(kOneZ, loadVf(st, 6u), kMaskW);

        const vec_float4 vZero = spu_splats(0.0f);
        const uint16_t adcMaskU16 = static_cast<uint16_t>(adcVi);
        const uint16_t mask7FU16  = static_cast<uint16_t>(mask7F);
        uint32_t clipReg = st.clip & 0xFFFFFFu;

        vec_uint4 p0_q0        = spu_splats(0u);
        vec_uint4 p0_q1        = spu_splats(0u);
        vec_uint4 p1_q0        = spu_splats(0u);
        vec_uint4 p1_q1        = spu_splats(0u);
        vec_uint4 allHighQ1    = spu_splats(0x00000080u);
        uint32_t  lastAdcBit   = 0u;
        uint32_t  liveTris     = 0u;
        vec_float4 nSkinFirst  = vZero;
        uint32_t  cachedB0     = 0xFFFFFFFFu;
        vec_float4 cachedM0 = vZero, cachedM1 = vZero, cachedM2 = vZero, cachedM3 = vZero;

        const uint8_t *inP = vuData + (inStart << 4u);

        auto finishP04Vert = [&](int32_t vi, uint16_t flags, uint32_t clip6,
                                 vec_float4 vQ, vec_float4 vOutPos, vec_float4 vUvIn,
                                 vec_int4 vColOut, vec_int4 vXyzf) noexcept
        {
            clipReg = ((clipReg << 6u) | clip6) & 0xFFFFFFu;
            const bool clipped = (clipReg & 0x03FFFFu) != 0u;
            const bool adcFlag = (flags & adcMaskU16) != 0u;

            const vec_float4 vUv      = spu_sel(vUvIn, vOneW6, kMaskZW);
            const vec_float4 vUvAdded = spu_sel(spu_add(vUvOff, vUv), vUv, kMaskW);
            const vec_float4 vStq     = spu_mul(vUvAdded, vQ);
            vOneW6 = spu_sel(vOneW6, vStq, kMaskW);

            const vec_float4 e2 = spu_sub(vPrev2, vPrev1);
            const vec_float4 e1 = spu_sub(vOutPos, vPrev1);
            const bool flip     = (flags & mask7FU16) != 0u;
            const uint32_t adcBit =
                static_cast<uint32_t>(clipped) |
                static_cast<uint32_t>(adcFlag) |
                spuCrossZNegativeBit(e2, e1, flip);
            const uint32_t liveBit = (adcBit ^ 1u) & static_cast<uint32_t>(vi >= 2);
            liveTris += liveBit;
            lastAdcBit = adcBit;

            vPrev2 = vPrev1;
            vPrev1 = vOutPos;
            vec_uint4 c_q0, c_q1;
            packDirectRsxVertTme(vStq, vColOut, vXyzf, c_q0, c_q1);
            const vec_uint4 liveMask = spu_splats(0u - liveBit);
            const vec_uint4 triHigh  = spu_and(spu_and(p0_q1, p1_q1), c_q1);
            allHighQ1 = spu_sel(allHighQ1, spu_and(allHighQ1, triHigh), liveMask);
            triDstQ[0] = p0_q0;
            triDstQ[1] = p0_q1;
            triDstQ[2] = p1_q0;
            triDstQ[3] = p1_q1;
            triDstQ[4] = c_q0;
            triDstQ[5] = c_q1;
            triDstQ += (0u - liveBit) & 6u;
            p0_q0 = p1_q0;
            p0_q1 = p1_q1;
            p1_q0 = c_q0;
            p1_q1 = c_q1;
        };

        // 2-vertex unrolled/pipelined hot loop: hides SPU 6-cycle FPU & 22-cycle spuRcpExact latencies!
        int32_t k = 0;
        for (; k + 1 < vertCount; k += 2, inP += 192u)
        {
            const uint8_t *const inA = inP;
            const uint8_t *const inB = inP + 96u;

            vec_float4 m0A, m1A, m2A, m3A;
            vec_float4 m0B, m1B, m2B, m3B;
            loadP04BoneMatrixCached(vuData, inA, kScale001, cachedB0, cachedM0, cachedM1, cachedM2, cachedM3, m0A, m1A, m2A, m3A);
            loadP04BoneMatrixCached(vuData, inB, kScale001, cachedB0, cachedM0, cachedM1, cachedM2, cachedM3, m0B, m1B, m2B, m3B);

            const vec_float4 vPosA = ldqF(inA + 0u);
            const vec_float4 vPosB = ldqF(inB + 0u);
            const uint16_t flagsA  = static_cast<uint16_t>(spu_extract((vec_uint4)vPosA, 3));
            const uint16_t flagsB  = static_cast<uint16_t>(spu_extract((vec_uint4)vPosB, 3));
            const vec_int4 vNrmSA  = ldqS(inA + 80u);
            const vec_int4 vNrmSB  = ldqS(inB + 80u);
            const vec_int4 vColSA  = ldqS(inA + 16u);
            const vec_int4 vColSB  = ldqS(inB + 16u);
            const vec_int4 vUvSA   = ldqS(inA + 32u);
            const vec_int4 vUvSB   = ldqS(inB + 32u);

            const vec_float4 vNrmA = spu_mul(spu_convtf(vNrmSA, 0), kInv127);
            const vec_float4 vNrmB = spu_mul(spu_convtf(vNrmSB, 0), kInv127);

            const vec_float4 pSkinA = spu_add(
                spu_madd(m2A, splatF<2u>(vPosA),
                         spu_madd(m1A, splatF<1u>(vPosA), spu_mul(m0A, splatF<0u>(vPosA)))),
                m3A);
            const vec_float4 pSkinB = spu_add(
                spu_madd(m2B, splatF<2u>(vPosB),
                         spu_madd(m1B, splatF<1u>(vPosB), spu_mul(m0B, splatF<0u>(vPosB)))),
                m3B);

            const vec_float4 nSkinA = spu_madd(m2A, splatF<2u>(vNrmA),
                                               spu_madd(m1A, splatF<1u>(vNrmA), spu_mul(m0A, splatF<0u>(vNrmA))));
            const vec_float4 nSkinB = spu_madd(m2B, splatF<2u>(vNrmB),
                                               spu_madd(m1B, splatF<1u>(vNrmB), spu_mul(m0B, splatF<0u>(vNrmB))));
            if constexpr (!HasRimAlpha)
            {
                const vec_uint4 firstMask = spu_splats(0u - static_cast<uint32_t>(k == 0));
                nSkinFirst = spu_sel(nSkinFirst, nSkinA, firstMask);
            }

            const vec_float4 vScrA = spu_add(
                spu_madd(mS2, splatF<2u>(pSkinA),
                         spu_madd(mS1, splatF<1u>(pSkinA), spu_mul(mS0, splatF<0u>(pSkinA)))),
                mS3);
            const vec_float4 vScrB = spu_add(
                spu_madd(mS2, splatF<2u>(pSkinB),
                         spu_madd(mS1, splatF<1u>(pSkinB), spu_mul(mS0, splatF<0u>(pSkinB)))),
                mS3);

            const vec_float4 vClipA = spu_add(
                spu_madd(mC2, splatF<2u>(pSkinA),
                         spu_madd(mC1, splatF<1u>(pSkinA), spu_mul(mC0, splatF<0u>(pSkinA)))),
                mC3);
            const vec_float4 vClipB = spu_add(
                spu_madd(mC2, splatF<2u>(pSkinB),
                         spu_madd(mC1, splatF<1u>(pSkinB), spu_mul(mC0, splatF<0u>(pSkinB)))),
                mC3);

            const vec_float4 vQA = spuRcpExact(splatF<3u>(vScrA));
            const vec_float4 vQB = spuRcpExact(splatF<3u>(vScrB));
            const vec_float4 vOutPosA = spu_mul(vScrA, vQA);
            const vec_float4 vOutPosB = spu_mul(vScrB, vQB);

            const vec_float4 vNdotLA = spuMaxF(
                spu_madd(vLdir2, splatF<2u>(nSkinA),
                         spu_madd(vLdir1, splatF<1u>(nSkinA), spu_mul(vLdir0, splatF<0u>(nSkinA)))),
                vZero);
            const vec_float4 vNdotLB = spuMaxF(
                spu_madd(vLdir2, splatF<2u>(nSkinB),
                         spu_madd(vLdir1, splatF<1u>(nSkinB), spu_mul(vLdir0, splatF<0u>(nSkinB)))),
                vZero);

            const vec_float4 vLightRgbA = spu_add(
                spu_madd(vLcol2, splatF<2u>(vNdotLA),
                         spu_madd(vLcol1, splatF<1u>(vNdotLA), spu_mul(vLcol0, splatF<0u>(vNdotLA)))),
                vAmb);
            const vec_float4 vLightRgbB = spu_add(
                spu_madd(vLcol2, splatF<2u>(vNdotLB),
                         spu_madd(vLcol1, splatF<1u>(vNdotLB), spu_mul(vLcol0, splatF<0u>(vNdotLB)))),
                vAmb);

            const vec_float4 vLightRgbaA = spu_sel(vLightRgbA, vAmb, kMaskW);
            const vec_float4 vLightRgbaB = spu_sel(vLightRgbB, vAmb, kMaskW);
            const vec_float4 vColBaseA   = spu_mul(spu_convtf(vColSA, 0), vMatCol);
            const vec_float4 vColBaseB   = spu_mul(spu_convtf(vColSB, 0), vMatCol);
            vec_float4 vColFinalA        = spu_mul(vColBaseA, vLightRgbaA);
            vec_float4 vColFinalB        = spu_mul(vColBaseB, vLightRgbaB);

            if constexpr (HasRimAlpha)
            {
                const vec_float4 vRimProdA = spu_mul(nSkinA, vRimDir);
                const vec_float4 vRimProdB = spu_mul(nSkinB, vRimDir);
                vec_float4 vRimA = spu_add(spu_add(splatF<0u>(vRimProdA), splatF<1u>(vRimProdA)), splatF<2u>(vRimProdA));
                vec_float4 vRimB = spu_add(spu_add(splatF<0u>(vRimProdB), splatF<1u>(vRimProdB)), splatF<2u>(vRimProdB));
                vRimA = spuMinF(spuMaxF(vRimA, vZero), kOne);
                vRimB = spuMinF(spuMaxF(vRimB, vZero), kOne);
                for (int32_t e = 0; e < rimExp; ++e)
                {
                    vRimA = spu_mul(vRimA, vRimA);
                    vRimB = spu_mul(vRimB, vRimB);
                }
                vColFinalA = spu_sel(vColFinalA, spu_mul(vColFinalA, vRimA), kMaskW);
                vColFinalB = spu_sel(vColFinalB, spu_mul(vColFinalB, vRimB), kMaskW);
            }

            const vec_int4   vColOutA = spu_convts(spuMinF(vColFinalA, k255), 0);
            const vec_int4   vColOutB = spu_convts(spuMinF(vColFinalB, k255), 0);
            const vec_float4 vUvInA   = spu_convtf(vUvSA, 12);
            const vec_float4 vUvInB   = spu_convtf(vUvSB, 12);
            const vec_int4   vXyzfA   = spu_convts(spu_sel(vOutPosA, vLdir1, kMaskW), 4);
            const vec_int4   vXyzfB   = spu_convts(spu_sel(vOutPosB, vLdir1, kMaskW), 4);

            const uint32_t clip6A = spuClip6(vClipA);
            const uint32_t clip6B = spuClip6(vClipB);

            // Compute vStqA/vStqB + interleaved packDirectRsxVertTme2(A, B) before sequential strip emit!
            const vec_float4 vUvA      = spu_sel(vUvInA, vOneW6, kMaskZW);
            const vec_float4 vUvAddedA = spu_sel(spu_add(vUvOff, vUvA), vUvA, kMaskW);
            const vec_float4 vStqA     = spu_mul(vUvAddedA, vQA);
            vOneW6 = spu_sel(vOneW6, vStqA, kMaskW);
            const vec_float4 vUvB      = spu_sel(vUvInB, vOneW6, kMaskZW);
            const vec_float4 vUvAddedB = spu_sel(spu_add(vUvOff, vUvB), vUvB, kMaskW);
            const vec_float4 vStqB     = spu_mul(vUvAddedB, vQB);
            vOneW6 = spu_sel(vOneW6, vStqB, kMaskW);

            vec_uint4 cA_q0, cA_q1, cB_q0, cB_q1;
            packDirectRsxVertTme2(vStqA, vColOutA, vXyzfA, vStqB, vColOutB, vXyzfB, cA_q0, cA_q1, cB_q0, cB_q1);

            auto emitP04Packed = [&](int32_t vi, uint16_t flags, uint32_t clip6,
                                     vec_float4 vOutPos, vec_uint4 c_q0, vec_uint4 c_q1) noexcept
            {
                clipReg = ((clipReg << 6u) | clip6) & 0xFFFFFFu;
                const bool clipped = (clipReg & 0x03FFFFu) != 0u;
                const bool adcFlag = (flags & adcMaskU16) != 0u;

                const vec_float4 e2 = spu_sub(vPrev2, vPrev1);
                const vec_float4 e1 = spu_sub(vOutPos, vPrev1);
                const bool flip     = (flags & mask7FU16) != 0u;
                const uint32_t adcBit =
                    static_cast<uint32_t>(clipped) |
                    static_cast<uint32_t>(adcFlag) |
                    spuCrossZNegativeBit(e2, e1, flip);
                const uint32_t liveBit = (adcBit ^ 1u) & static_cast<uint32_t>(vi >= 2);
                liveTris += liveBit;
                lastAdcBit = adcBit;

                vPrev2 = vPrev1;
                vPrev1 = vOutPos;
                const vec_uint4 liveMask = spu_splats(0u - liveBit);
                const vec_uint4 triHigh  = spu_and(spu_and(p0_q1, p1_q1), c_q1);
                allHighQ1 = spu_sel(allHighQ1, spu_and(allHighQ1, triHigh), liveMask);
                triDstQ[0] = p0_q0;
                triDstQ[1] = p0_q1;
                triDstQ[2] = p1_q0;
                triDstQ[3] = p1_q1;
                triDstQ[4] = c_q0;
                triDstQ[5] = c_q1;
                triDstQ += (0u - liveBit) & 6u;
                p0_q0 = p1_q0;
                p0_q1 = p1_q1;
                p1_q0 = c_q0;
                p1_q1 = c_q1;
            };

            emitP04Packed(k,     flagsA, clip6A, vOutPosA, cA_q0, cA_q1);
            emitP04Packed(k + 1, flagsB, clip6B, vOutPosB, cB_q0, cB_q1);
        }

        if (k < vertCount)
        {
            vec_float4 m0, m1, m2, m3;
            loadP04BoneMatrixCached(vuData, inP, kScale001, cachedB0, cachedM0, cachedM1, cachedM2, cachedM3, m0, m1, m2, m3);

            const vec_float4 vPos = ldqF(inP + 0u);
            const uint16_t flags  = static_cast<uint16_t>(spu_extract((vec_uint4)vPos, 3));
            const vec_float4 vNrm = spu_mul(spu_convtf(ldqS(inP + 80u), 0), kInv127);

            const vec_float4 pSkin = spu_add(
                spu_madd(m2, splatF<2u>(vPos),
                         spu_madd(m1, splatF<1u>(vPos), spu_mul(m0, splatF<0u>(vPos)))),
                m3);
            const vec_float4 nSkin = spu_madd(m2, splatF<2u>(vNrm),
                                              spu_madd(m1, splatF<1u>(vNrm), spu_mul(m0, splatF<0u>(vNrm))));
            if constexpr (!HasRimAlpha)
            {
                if (k == 0)
                    nSkinFirst = nSkin;
            }
            const vec_float4 vScr = spu_add(
                spu_madd(mS2, splatF<2u>(pSkin),
                         spu_madd(mS1, splatF<1u>(pSkin), spu_mul(mS0, splatF<0u>(pSkin)))),
                mS3);
            const vec_float4 vClip = spu_add(
                spu_madd(mC2, splatF<2u>(pSkin),
                         spu_madd(mC1, splatF<1u>(pSkin), spu_mul(mC0, splatF<0u>(pSkin)))),
                mC3);

            const vec_float4 vQ      = spuRcpExact(splatF<3u>(vScr));
            const vec_float4 vOutPos = spu_mul(vScr, vQ);

            const vec_float4 vNdotL = spuMaxF(
                spu_madd(vLdir2, splatF<2u>(nSkin),
                         spu_madd(vLdir1, splatF<1u>(nSkin), spu_mul(vLdir0, splatF<0u>(nSkin)))),
                vZero);
            const vec_float4 vLightRgb = spu_add(
                spu_madd(vLcol2, splatF<2u>(vNdotL),
                         spu_madd(vLcol1, splatF<1u>(vNdotL), spu_mul(vLcol0, splatF<0u>(vNdotL)))),
                vAmb);
            const vec_float4 vLightRgba = spu_sel(vLightRgb, vAmb, kMaskW);
            const vec_float4 vColBase   = spu_mul(spu_convtf(ldqS(inP + 16u), 0), vMatCol);
            vec_float4 vColFinal = spu_mul(vColBase, vLightRgba);

            if constexpr (HasRimAlpha)
            {
                const vec_float4 vRimProd = spu_mul(nSkin, vRimDir);
                vec_float4 vRim = spu_add(spu_add(splatF<0u>(vRimProd), splatF<1u>(vRimProd)), splatF<2u>(vRimProd));
                vRim = spuMinF(spuMaxF(vRim, vZero), kOne);
                for (int32_t e = 0; e < rimExp; ++e)
                    vRim = spu_mul(vRim, vRim);
                vColFinal = spu_sel(vColFinal, spu_mul(vColFinal, vRim), kMaskW);
            }

            const vec_int4   vColOut = spu_convts(spuMinF(vColFinal, k255), 0);
            const vec_float4 vUvIn   = spu_convtf(ldqS(inP + 32u), 12);
            const vec_int4   vXyzf   = spu_convts(spu_sel(vOutPos, vLdir1, kMaskW), 4);
            finishP04Vert(k, flags, spuClip6(vClip), vQ, vOutPos, vUvIn, vColOut, vXyzf);
        }

        // Write screen-position history & persistent VU1 state.
        stqXYZ(vuData + (215u << 4u), vPrev1);
        stqXYZ(vuData + (216u << 4u), vPrev2);
        g_lsVuDataModified = true;

        st.vf[6][2]  = 1.0f;
        st.vf[6][3]  = spu_extract(vOneW6, 3);
        st.vf[14][3] = 255.0f;
        st.clip      = clipReg;

        if constexpr (HasRimAlpha)
        {
            st.i      = bitsToFloat(0x3C010204u);
            st.vi[10] = 0;
            st.pc     = 0x06F8u;
        }
        else
        {
            st.i  = bitsToFloat(0x3C23D70Au);
            st.p  = computeP04NormPFromSkin(nSkinFirst);
            st.pc = 0x0520u;
        }

        st.vi[4] = static_cast<int16_t>(inStart + static_cast<uint32_t>(vertCount) * 6u);
        st.vi[5] = static_cast<int16_t>(outBase);
        st.vi[6] = static_cast<int16_t>(outBase + 1u + static_cast<uint32_t>(vertCount) * 3u);
        st.vi[7] = 0;
        st.cycles += 64u + static_cast<uint64_t>(vertCount) * 8u;

        if (__builtin_expect(liveTris == 0u && primVal == g_lastDirectPrimVal, 0))
            return true;
        g_lastDirectPrimVal = primVal;

        const bool needTail = (liveTris == 0u || lastAdcBit != 0u);
        alignas(16) SpuDirectVert tail[2];
        if (__builtin_expect(needTail, 0))
        {
            vec_uint4 *tQ = reinterpret_cast<vec_uint4 *>(tail);
            tQ[0] = p0_q0; tQ[1] = p0_q1; tQ[2] = p1_q0; tQ[3] = p1_q1;
        }
        const bool hasLowAlpha = (liveTris != 0u) && (spu_extract(allHighQ1, 2) == 0u);
        commitDirectRsxTrisBatch(
            liveTris * 3u, hasLowAlpha, true, tagLo, tagHi,
            needTail ? &tail[0] : nullptr,
            needTail ? &tail[1] : nullptr);
        return true;
    }

    // =========================================================================
    // VU1 Override 3: P14 (0xE5DECB792CCB3FCD) — High-Bank 0x2000 Effects/HUD
    // =========================================================================
    [[gnu::noinline]]
    static bool runP14Init(SpuVu1Regs &st, const uint8_t *vuData) noexcept
    {
        storeVf(st,  1u, ldqF(vuData + (0u << 4u)));
        storeVf(st,  2u, ldqF(vuData + (1u << 4u)));
        storeVf(st,  3u, ldqF(vuData + (2u << 4u)));
        storeVf(st,  4u, ldqF(vuData + (3u << 4u)));
        storeVf(st,  9u, ldqF(vuData + (4u << 4u)));
        storeVf(st, 10u, ldqF(vuData + (5u << 4u)));
        storeVf(st, 11u, ldqF(vuData + (6u << 4u)));
        storeVf(st, 12u, ldqF(vuData + (7u << 4u)));
        storeVf(st, 15u, ldqF(vuData + (8u << 4u)));
        storeVf(st, 16u, ldqF(vuData + (9u << 4u)));
        storeVf(st, 17u, ldqF(vuData + (10u << 4u)));
        storeVf(st, 26u, ldqF(vuData + (14u << 4u)));
        storeVf(st, 21u, ldqF(vuData + (15u << 4u)));

        const float scale001 = bitsToFloat(0x3C23D70Au);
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

    // Fast 1-instruction SIMD byte-swap + bit-exact RSX-ready triangle vertex pack (adc=0) for P14/P17/P04.
    // Fused single-pass RSX triangle emission for P14 (0xE5DECB79) — eliminates g_lsVtxBuf round-trip
    // + tryPublishDirectRsxTris second pass on effects/particles/HUD (~40k calls/2s in r100!).
    [[gnu::noinline, gnu::cold, gnu::optimize("Os")]]
    static bool runP14DrawUnfused(
        SpuVu1Regs &st, uint8_t *vuData, uint32_t outBase, uint32_t inStart,
        int32_t vertCount, int16_t mask7F, int16_t adcVi, uint64_t tagLo, uint64_t tagHi) noexcept
    {
        const vec_float4 mS0 = loadVf(st, 1u), mS1 = loadVf(st, 2u), mS2 = loadVf(st, 3u), mS3 = loadVf(st, 4u);
        const vec_float4 mC0 = loadVf(st, 9u), mC1 = loadVf(st, 10u), mC2 = loadVf(st, 11u), mC3 = loadVf(st, 12u);
        const vec_float4 vColScale = loadVf(st, 21u);
        const vec_float4 vPosScale = loadVf(st, 23u);
        const vec_float4 vUvOff    = loadVf(st, 26u);
        const vec_float4 vFogOff   = ldqF(vuData + (8u << 4u));
        const vec_float4 vFogScale = ldqF(vuData + (9u << 4u));
        const vec_float4 vMaxI     = spu_splats(st.i);
        const vec_float4 vZero     = spu_splats(0.0f);

        vec_float4 vPrev1 = ldqF(vuData + (20u << 4u));
        vec_float4 vPrev2 = ldqF(vuData + (21u << 4u));

        const uint16_t adcMaskU16 = static_cast<uint16_t>(adcVi);
        const uint16_t mask7FU16  = static_cast<uint16_t>(mask7F);
        uint32_t clipReg = st.clip & 0xFFFFFFu;
        bool lastSetAdc = false;

        const bool directRsxMode = (g_lsReq.flags & kSpuReqFlagDirectRsxVtx) != 0u;
        SpuDirectVert *const vtxBase = directRsxMode
                                           ? g_lsVtxBuf
                                           : beginDirectBatchVerts(static_cast<uint32_t>(vertCount));
        SpuDirectVert *directP = vtxBase;
        uint32_t liveTris = 0u;
        const uint8_t *inP = vuData + (inStart << 4u);

        for (int32_t k = 0; k < vertCount; ++k, inP += 48u)
        {
            const vec_int4 vPosS  = ldqS(inP + 0u);
            const vec_float4 vPos = spu_mul(spu_convtf(vPosS, 0), vPosScale);
            const uint16_t flags  = static_cast<uint16_t>(spu_extract((vec_uint4)vPosS, 3));

            const vec_float4 vScr = spu_add(
                spu_madd(mS2, splatF<2u>(vPos),
                         spu_madd(mS1, splatF<1u>(vPos), spu_mul(mS0, splatF<0u>(vPos)))),
                mS3);
            const vec_float4 vClip = spu_add(
                spu_madd(mC2, splatF<2u>(vPos),
                         spu_madd(mC1, splatF<1u>(vPos), spu_mul(mC0, splatF<0u>(vPos)))),
                mC3);

            const vec_float4 vQ      = spuRcpExact(splatF<3u>(vScr));
            const vec_float4 vOutPos = spu_mul(vScr, vQ);
            const vec_float4 vFog    = spuMaxF(spuMinF(spu_madd(vFogScale, vScr, vFogOff), vMaxI), vZero);
            const vec_int4   vXyzf   = spu_convts(spu_sel(vOutPos, vFog, kMaskW), 4);
            const vec_int4   vColOut = spu_convts(spuMinF(spu_mul(spu_convtf(ldqS(inP + 16u), 0), vColScale), vMaxI), 0);
            const vec_float4 vUv     = spu_sel(spu_convtf(ldqS(inP + 32u), 12), kOneZ, kMaskZW);
            const vec_float4 vStq    = spu_mul(spu_add(vUv, vUvOff), vQ);

            clipReg = ((clipReg << 6u) | spuClip6(vClip)) & 0xFFFFFFu;
            const bool clipped = (clipReg & 0x03FFFFu) != 0u;
            const bool adcFlag = (flags & adcMaskU16) != 0u;
            const vec_float4 e1 = spu_sub(vOutPos, vPrev1);
            const vec_float4 e2 = spu_sub(vPrev2, vPrev1);
            const bool flip     = (flags & mask7FU16) != 0u;
            const uint32_t adcBit =
                static_cast<uint32_t>(adcFlag) |
                static_cast<uint32_t>(clipped) |
                spuCrossZNegativeBit(e2, e1, flip);
            lastSetAdc = (adcBit != 0u);
            liveTris += (adcBit ^ 1u) & static_cast<uint32_t>(k >= 2);
            vPrev2 = vPrev1;
            vPrev1 = vOutPos;
            storeDirectVert(directP++, vStq, vColOut, vXyzf, spu_splats(adcBit), vZero);
        }

        const vec_float4 vVf18W = loadVf(st, 18u);
        stqXYZ(vuData + (20u << 4u), vPrev1);
        stqF(vuData + (21u << 4u), spu_sel(vPrev2, vVf18W, kMaskW));

        st.clip     = clipReg;
        st.vf[6][2] = 1.0f;
        st.vi[3]    = static_cast<int16_t>(outBase + 1u + static_cast<uint32_t>(vertCount) * 3u);
        st.vi[4]    = static_cast<int16_t>(inStart + static_cast<uint32_t>(vertCount) * 3u);
        st.vi[5]    = static_cast<int16_t>(outBase);
        st.vi[7]    = 0;
        st.pc       = lastSetAdc ? 0x2378u : 0x2338u;
        st.cycles  += 64u + static_cast<uint64_t>(vertCount) * 8u;

        const bool hasPre = ((tagLo >> 46u) & 1ull) != 0ull;
        const uint32_t primVal = static_cast<uint32_t>((tagLo >> 47u) & 0x7FFull);
        if (__builtin_expect(liveTris == 0u && hasPre && primVal == g_lastDirectPrimVal, 0))
            return true;
        if (hasPre)
            g_lastDirectPrimVal = primVal;

        if (directRsxMode)
            publishDirectStrip(g_lsVtxBuf, static_cast<uint32_t>(vertCount), outBase, tagLo, tagHi, false, static_cast<int32_t>(liveTris));
        else
            commitDirectBatchVerts(static_cast<uint32_t>(vertCount), outBase, tagLo, tagHi);
        return true;
    }

    [[gnu::noinline]]
    static bool runP14Draw(SpuVu1Regs &st, uint8_t *vuData, uint32_t &outFailReason) noexcept
    {
        const uint32_t top     = st.top & 0x3FFu;
        const uint32_t outBase = (top + 208u) & 0x3FFu;
        const int16_t  mask7F  = static_cast<int16_t>(st.vi[8]);
        const int16_t  adcVi   = static_cast<int16_t>(st.vi[6]);
        const uint64_t tagLo   = leLoadU64(vuData + (top << 4u));
        const uint64_t tagHi   = leLoadU64(vuData + (top << 4u) + 8u);
        const int16_t  rawCnt  = static_cast<int16_t>(tagLo & 0xFFFFu);
        const int32_t  vertCount = static_cast<int16_t>(mask7F & rawCnt);

        if (__builtin_expect(vertCount <= 0 || vertCount > 200, 0))
        {
            outFailReason = kFallbackVertCountBounds;
            return false;
        }

        const uint32_t inStart = top + 2u;
        const uint32_t inEnd   = inStart + static_cast<uint32_t>(vertCount) * 3u;
        const uint32_t outEnd  = outBase + 1u + static_cast<uint32_t>(vertCount) * 3u;
        if (__builtin_expect(inEnd > kVu1Qwords || outBase < 31u || outEnd > kVu1Qwords ||
                             (outBase < inEnd && outEnd > inStart), 0))
        {
            outFailReason = kFallbackVertCountBounds;
            return false;
        }

        const uint32_t iBits = floatToBits(st.i);
        const bool iOk = ((iBits & 0x7FFFFFFFu) <= 0x7F7FFFFFu) && (st.i <= 255.0f);
        if (__builtin_expect(adcVi != static_cast<int16_t>(0x8000) || !iOk ||
                             !canTryDirectInline(tagLo, tagHi, static_cast<uint32_t>(vertCount)), 0))
        {
            outFailReason = kFallbackNonDirect;
            return false;
        }

        copyQwordRaw(vuData + (30u << 4u), vuData + (((top + 1u) & 0x3FFu) << 4u));
        g_lsVuDataModified = true;

        const bool directRsxMode = (g_lsReq.flags & kSpuReqFlagDirectRsxVtx) != 0u;
        const bool hasPre        = ((tagLo >> 46u) & 1ull) != 0ull;
        const uint32_t primVal   = static_cast<uint32_t>((tagLo >> 47u) & 0x7FFull);
        const uint32_t primType  = primVal & 7u;
        const bool     primIip   = ((primVal >> 3u) & 1u) != 0u;
        const bool     primTme   = ((primVal >> 4u) & 1u) != 0u;
        const bool     primFst   = ((primVal >> 8u) & 1u) != 0u;
        const bool fusedRsxTriStrip =
            directRsxMode && hasPre && primType == 4u && primIip && primTme && !primFst &&
            vertCount >= 3 &&
            static_cast<uint32_t>(vertCount - 2) <= (kOutBatchMaxVerts / 3u) &&
            ((tagLo >> 15u) & 1ull) != 0ull &&
            ((tagLo >> 58u) & 3ull) == 0ull &&
            (tagLo & 0x7FFFull) == static_cast<uint64_t>(vertCount) &&
            ((tagLo >> 60u) & 0xFull) == 3ull &&
            (tagHi & 0xFFFull) == 0x412ull;

        if (__builtin_expect(!fusedRsxTriStrip, 0))
            return runP14DrawUnfused(st, vuData, outBase, inStart, vertCount, mask7F, adcVi, tagLo, tagHi);

        // Reserve batch space BEFORE loading transform/fog/UV constants so $2..$79 stay spill-free.
        SpuDirectVert *const vtxBase = beginDirectBatchVerts(static_cast<uint32_t>(vertCount - 2) * 3u);
        vec_uint4 *triDstQ           = reinterpret_cast<vec_uint4 *>(vtxBase);

        const vec_float4 mS0 = loadVf(st, 1u), mS1 = loadVf(st, 2u), mS2 = loadVf(st, 3u), mS3 = loadVf(st, 4u);
        const vec_float4 mC0 = loadVf(st, 9u), mC1 = loadVf(st, 10u), mC2 = loadVf(st, 11u), mC3 = loadVf(st, 12u);
        const vec_float4 vColScale = loadVf(st, 21u);
        const vec_float4 vPosScale = loadVf(st, 23u);
        const vec_float4 vUvOff    = loadVf(st, 26u);
        const vec_float4 vFogOff   = ldqF(vuData + (8u << 4u));
        const vec_float4 vFogScale = ldqF(vuData + (9u << 4u));
        const vec_float4 vMaxI     = spu_splats(st.i);
        const vec_float4 vZero     = spu_splats(0.0f);

        vec_float4 vPrev1 = ldqF(vuData + (20u << 4u));
        vec_float4 vPrev2 = ldqF(vuData + (21u << 4u));

        const uint16_t adcMaskU16 = static_cast<uint16_t>(adcVi);
        const uint16_t mask7FU16  = static_cast<uint16_t>(mask7F);
        uint32_t clipReg = st.clip & 0xFFFFFFu;

        vec_uint4 p0_q0     = spu_splats(0u);
        vec_uint4 p0_q1     = spu_splats(0u);
        vec_uint4 p1_q0     = spu_splats(0u);
        vec_uint4 p1_q1     = spu_splats(0u);
        vec_uint4 allHighQ1 = spu_splats(0x00000080u);
        uint32_t  lastAdcBit = 0u;
        uint32_t  liveTris   = 0u;
        const uint8_t *inP   = vuData + (inStart << 4u);

        auto finishP14Vert = [&](int32_t vi, uint16_t flags, uint32_t clip6,
                                 vec_float4 vOutPos, vec_float4 vStq,
                                 vec_int4 vColOut, vec_int4 vXyzf) noexcept
        {
            clipReg = ((clipReg << 6u) | clip6) & 0xFFFFFFu;
            const bool clipped = (clipReg & 0x03FFFFu) != 0u;
            const bool adcFlag = (flags & adcMaskU16) != 0u;

            const vec_float4 e1 = spu_sub(vOutPos, vPrev1);
            const vec_float4 e2 = spu_sub(vPrev2, vPrev1);
            const bool flip     = (flags & mask7FU16) != 0u;
            const uint32_t adcBit =
                static_cast<uint32_t>(adcFlag) |
                static_cast<uint32_t>(clipped) |
                spuCrossZNegativeBit(e2, e1, flip);
            const uint32_t liveBit = (adcBit ^ 1u) & static_cast<uint32_t>(vi >= 2);
            liveTris += liveBit;
            lastAdcBit = adcBit;

            vPrev2 = vPrev1;
            vPrev1 = vOutPos;
            vec_uint4 c_q0, c_q1;
            packDirectRsxVertTme(vStq, vColOut, vXyzf, c_q0, c_q1);
            const vec_uint4 liveMask = spu_splats(0u - liveBit);
            const vec_uint4 triHigh  = spu_and(spu_and(p0_q1, p1_q1), c_q1);
            allHighQ1 = spu_sel(allHighQ1, spu_and(allHighQ1, triHigh), liveMask);
            triDstQ[0] = p0_q0;
            triDstQ[1] = p0_q1;
            triDstQ[2] = p1_q0;
            triDstQ[3] = p1_q1;
            triDstQ[4] = c_q0;
            triDstQ[5] = c_q1;
            triDstQ += (0u - liveBit) & 6u;
            p0_q0 = p1_q0;
            p0_q1 = p1_q1;
            p1_q0 = c_q0;
            p1_q1 = c_q1;
        };

        // 2-vertex pipelined P14 loop: hides SPU 6-cycle FPU & 22-cycle spuRcpExact latencies!
        int32_t k = 0;
        for (; k + 1 < vertCount; k += 2, inP += 96u)
        {
            const uint8_t *const inA = inP;
            const uint8_t *const inB = inP + 48u;

            const vec_int4 vPosSA = ldqS(inA + 0u);
            const vec_int4 vPosSB = ldqS(inB + 0u);
            const uint16_t flagsA = static_cast<uint16_t>(spu_extract((vec_uint4)vPosSA, 3));
            const uint16_t flagsB = static_cast<uint16_t>(spu_extract((vec_uint4)vPosSB, 3));
            const vec_int4 vColSA = ldqS(inA + 16u);
            const vec_int4 vColSB = ldqS(inB + 16u);
            const vec_int4 vUvSA  = ldqS(inA + 32u);
            const vec_int4 vUvSB  = ldqS(inB + 32u);

            const vec_float4 vPosA = spu_mul(spu_convtf(vPosSA, 0), vPosScale);
            const vec_float4 vPosB = spu_mul(spu_convtf(vPosSB, 0), vPosScale);

            const vec_float4 vScrA = spu_add(
                spu_madd(mS2, splatF<2u>(vPosA),
                         spu_madd(mS1, splatF<1u>(vPosA), spu_mul(mS0, splatF<0u>(vPosA)))),
                mS3);
            const vec_float4 vScrB = spu_add(
                spu_madd(mS2, splatF<2u>(vPosB),
                         spu_madd(mS1, splatF<1u>(vPosB), spu_mul(mS0, splatF<0u>(vPosB)))),
                mS3);

            const vec_float4 vClipA = spu_add(
                spu_madd(mC2, splatF<2u>(vPosA),
                         spu_madd(mC1, splatF<1u>(vPosA), spu_mul(mC0, splatF<0u>(vPosA)))),
                mC3);
            const vec_float4 vClipB = spu_add(
                spu_madd(mC2, splatF<2u>(vPosB),
                         spu_madd(mC1, splatF<1u>(vPosB), spu_mul(mC0, splatF<0u>(vPosB)))),
                mC3);

            const vec_float4 vQA      = spuRcpExact(splatF<3u>(vScrA));
            const vec_float4 vQB      = spuRcpExact(splatF<3u>(vScrB));
            const vec_float4 vOutPosA = spu_mul(vScrA, vQA);
            const vec_float4 vOutPosB = spu_mul(vScrB, vQB);

            const vec_float4 vFogA    = spuMaxF(spuMinF(spu_madd(vFogScale, vScrA, vFogOff), vMaxI), vZero);
            const vec_float4 vFogB    = spuMaxF(spuMinF(spu_madd(vFogScale, vScrB, vFogOff), vMaxI), vZero);
            const vec_int4   vXyzfA   = spu_convts(spu_sel(vOutPosA, vFogA, kMaskW), 4);
            const vec_int4   vXyzfB   = spu_convts(spu_sel(vOutPosB, vFogB, kMaskW), 4);
            const vec_int4   vColOutA = spu_convts(spuMinF(spu_mul(spu_convtf(vColSA, 0), vColScale), vMaxI), 0);
            const vec_int4   vColOutB = spu_convts(spuMinF(spu_mul(spu_convtf(vColSB, 0), vColScale), vMaxI), 0);
            const vec_float4 vUvA     = spu_sel(spu_convtf(vUvSA, 12), kOneZ, kMaskZW);
            const vec_float4 vUvB     = spu_sel(spu_convtf(vUvSB, 12), kOneZ, kMaskZW);
            const vec_float4 vStqA    = spu_mul(spu_add(vUvA, vUvOff), vQA);
            const vec_float4 vStqB    = spu_mul(spu_add(vUvB, vUvOff), vQB);

            const uint32_t clip6A = spuClip6(vClipA);
            const uint32_t clip6B = spuClip6(vClipB);

            finishP14Vert(k,     flagsA, clip6A, vOutPosA, vStqA, vColOutA, vXyzfA);
            finishP14Vert(k + 1, flagsB, clip6B, vOutPosB, vStqB, vColOutB, vXyzfB);
        }

        if (k < vertCount)
        {
            const vec_int4 vPosS  = ldqS(inP + 0u);
            const vec_float4 vPos = spu_mul(spu_convtf(vPosS, 0), vPosScale);
            const uint16_t flags  = static_cast<uint16_t>(spu_extract((vec_uint4)vPosS, 3));

            const vec_float4 vScr = spu_add(
                spu_madd(mS2, splatF<2u>(vPos),
                         spu_madd(mS1, splatF<1u>(vPos), spu_mul(mS0, splatF<0u>(vPos)))),
                mS3);
            const vec_float4 vClip = spu_add(
                spu_madd(mC2, splatF<2u>(vPos),
                         spu_madd(mC1, splatF<1u>(vPos), spu_mul(mC0, splatF<0u>(vPos)))),
                mC3);

            const vec_float4 vQ      = spuRcpExact(splatF<3u>(vScr));
            const vec_float4 vOutPos = spu_mul(vScr, vQ);
            const vec_float4 vFog    = spuMaxF(spuMinF(spu_madd(vFogScale, vScr, vFogOff), vMaxI), vZero);
            const vec_int4   vXyzf   = spu_convts(spu_sel(vOutPos, vFog, kMaskW), 4);
            const vec_int4   vColOut = spu_convts(spuMinF(spu_mul(spu_convtf(ldqS(inP + 16u), 0), vColScale), vMaxI), 0);
            const vec_float4 vUv     = spu_sel(spu_convtf(ldqS(inP + 32u), 12), kOneZ, kMaskZW);
            const vec_float4 vStq    = spu_mul(spu_add(vUv, vUvOff), vQ);

            finishP14Vert(k, flags, spuClip6(vClip), vOutPos, vStq, vColOut, vXyzf);
        }

        const vec_float4 vVf18W = loadVf(st, 18u);
        stqXYZ(vuData + (20u << 4u), vPrev1);
        stqF(vuData + (21u << 4u), spu_sel(vPrev2, vVf18W, kMaskW));

        st.clip     = clipReg;
        st.vf[6][2] = 1.0f;
        st.vi[3]    = static_cast<int16_t>(outBase + 1u + static_cast<uint32_t>(vertCount) * 3u);
        st.vi[4]    = static_cast<int16_t>(inStart + static_cast<uint32_t>(vertCount) * 3u);
        st.vi[5]    = static_cast<int16_t>(outBase);
        st.vi[7]    = 0;
        st.pc       = (lastAdcBit != 0u) ? 0x2378u : 0x2338u;
        st.cycles  += 64u + static_cast<uint64_t>(vertCount) * 8u;

        if (__builtin_expect(liveTris == 0u && primVal == g_lastDirectPrimVal, 0))
            return true;
        g_lastDirectPrimVal = primVal;

        const bool needTail = (liveTris == 0u || lastAdcBit != 0u);
        alignas(16) SpuDirectVert tail[2];
        if (__builtin_expect(needTail, 0))
        {
            vec_uint4 *tQ = reinterpret_cast<vec_uint4 *>(tail);
            tQ[0] = p0_q0; tQ[1] = p0_q1; tQ[2] = p1_q0; tQ[3] = p1_q1;
        }
        const bool hasLowAlpha = (liveTris != 0u) && (spu_extract(allHighQ1, 2) == 0u);
        commitDirectRsxTrisBatch(
            liveTris * 3u, hasLowAlpha, true, tagLo, tagHi,
            needTail ? &tail[0] : nullptr,
            needTail ? &tail[1] : nullptr);
        return true;
    }

    // =========================================================================
    // VU1 Override 2: P17 (0x5DCE334B68799D95) — Stage Geometry + 6-Plane Clipper
    // =========================================================================
    [[gnu::noinline]]
    static bool runP17Init(SpuVu1Regs &st, const uint8_t *vuData) noexcept
    {
        storeVf(st,  1u, ldqF(vuData + (0u << 4u)));
        storeVf(st,  2u, ldqF(vuData + (1u << 4u)));
        storeVf(st,  3u, ldqF(vuData + (2u << 4u)));
        storeVf(st,  4u, ldqF(vuData + (3u << 4u)));
        storeVf(st,  9u, ldqF(vuData + (4u << 4u)));
        storeVf(st, 10u, ldqF(vuData + (5u << 4u)));
        storeVf(st, 11u, ldqF(vuData + (6u << 4u)));
        storeVf(st, 12u, ldqF(vuData + (7u << 4u)));
        storeVf(st, 15u, ldqF(vuData + (8u << 4u)));
        storeVf(st, 16u, ldqF(vuData + (9u << 4u)));
        storeVf(st, 17u, ldqF(vuData + (10u << 4u)));
        storeVf(st, 26u, ldqF(vuData + (14u << 4u)));
        storeVf(st, 21u, ldqF(vuData + (15u << 4u)));

        storeVf(st, 31u, spu_splats(0.0f));
        st.vi[10] = 16;
        st.vi[9]  = static_cast<int16_t>(leLoadU32(vuData + (20u << 4u)) & 0xFFFFu);
        st.vi[6]  = static_cast<int16_t>(0x8000);
        st.vi[8]  = 32767;
        st.vi[14] = 1024;
        st.pc     = 0x00C8u;
        st.cycles += 64u;
        return true;
    }

    // Pass 68: Clamp P17 clip-to-screen half-band safely inside PS2 12.4 unsigned XY [0, 4095.9375].
    // cModel_Tag_set_rate (0x14C7E8) & cModel_Tag_set_scr (0x14D0E8) rebuild mC & c2s straight from
    // FOV and 160.0f without aspect compensation (bypassing cCamera+0xC0 / ScopedViewportGuardBand),
    // leaving 32:9 split-screen with halfY=3760px ([-1712, +5808]) so close-up wall triangles wrap
    // u16(y*16) modulo 4096 along their diagonal instead of entering p17ClipWindowFromInput().
    [[gnu::noinline, gnu::cold, gnu::optimize("Os")]]
    static void computeP17GuardBandScaleSlow(vec_float4 c2s0, vec_float4 c2s1, vec_float4 c2s3) noexcept
    {
        const float halfX = spu_extract(spuAbsF(c2s0), 0);
        const float halfY = spu_extract(spuAbsF(c2s1), 1);
        const float offX  = spu_extract(c2s3, 0);
        const float offY  = spu_extract(c2s3, 1);
        float scaleX = 1.0f, invScaleX = 1.0f;
        float scaleY = 1.0f, invScaleY = 1.0f;
        if (offX >= 1024.0f && offX <= 3072.0f && spu_extract(c2s0, 3) == 0.0f)
        {
            const float maxLo = offX - 64.0f;
            const float maxHi = 4032.0f - offX;
            float limX = (maxLo < maxHi) ? maxLo : maxHi;
            if (limX > 1920.0f)
                limX = 1920.0f;
            if (halfX > limX && halfX < 65536.0f)
            {
                invScaleX = limX / halfX;
                scaleX    = halfX / limX;
            }
        }
        if (offY >= 1024.0f && offY <= 3072.0f && spu_extract(c2s1, 3) == 0.0f)
        {
            const float maxLo = offY - 64.0f;
            const float maxHi = 4032.0f - offY;
            float limY = (maxLo < maxHi) ? maxLo : maxHi;
            if (limY > 1920.0f)
                limY = 1920.0f;
            if (halfY > limY && halfY < 65536.0f)
            {
                invScaleY = limY / halfY;
                scaleY    = halfY / limY;
            }
        }
        g_p17LastC2s0        = (vec_uint4)c2s0;
        g_p17LastC2s1        = (vec_uint4)c2s1;
        g_p17LastC2s3        = (vec_uint4)c2s3;
        g_p17CachedClipScale = (vec_float4){scaleX, scaleY, 1.0f, 1.0f};
        g_p17CachedInvC2sX   = spu_splats(invScaleX);
        g_p17CachedInvC2sY   = spu_splats(invScaleY);
        g_p17GuardCacheValid = true;
    }

    static inline __attribute__((always_inline)) void computeP17GuardBandScale(
        const uint8_t *vuData, vec_float4 &outClipScale,
        vec_float4 &outInvC2sX, vec_float4 &outInvC2sY) noexcept
    {
        const vec_float4 c2s0 = ldqF(vuData + (16u << 4u));
        const vec_float4 c2s1 = ldqF(vuData + (17u << 4u));
        const vec_float4 c2s3 = ldqF(vuData + (19u << 4u));
        const vec_uint4 eq = spu_and(
            spu_and(spu_cmpeq((vec_uint4)c2s0, g_p17LastC2s0),
                    spu_cmpeq((vec_uint4)c2s1, g_p17LastC2s1)),
            spu_cmpeq((vec_uint4)c2s3, g_p17LastC2s3));
        if (__builtin_expect(!g_p17GuardCacheValid || spu_extract(spu_gather(eq), 0) != 0xFu, 0))
            computeP17GuardBandScaleSlow(c2s0, c2s1, c2s3);
        outClipScale = g_p17CachedClipScale;
        outInvC2sX   = g_p17CachedInvC2sX;
        outInvC2sY   = g_p17CachedInvC2sY;
    }

    // 6-plane Sutherland-Hodgman frustum clipper (matches ps3_vu1_overrides.cpp with guard-band scaling).
    [[gnu::noinline]]
    static void p17ClipWindowFromInput(
        const SpuVu1Regs &st, uint8_t *vuData, const uint8_t *inP, bool flip,
        vec_float4 vClipScale, vec_float4 vInvC2sX, vec_float4 vInvC2sY) noexcept
    {
        const vec_float4 kScale001 = (vec_float4)kScale001U;
        const vec_float4 mC0 = spu_mul(loadVf(st,  9u), vClipScale);
        const vec_float4 mC1 = spu_mul(loadVf(st, 10u), vClipScale);
        const vec_float4 mC2 = spu_mul(loadVf(st, 11u), vClipScale);
        const vec_float4 mC3 = spu_mul(loadVf(st, 12u), vClipScale);
        const vec_float4 vColScale = loadVf(st, 21u);
        const vec_float4 vUvOff    = loadVf(st, 26u);
        const vec_float4 vFogOff   = ldqF(vuData + (8u << 4u));
        const vec_float4 vFogScale = ldqF(vuData + (9u << 4u));

        auto evalVert = [&](const uint8_t *vp, vec_float4 &outClip, vec_float4 &outColF, vec_float4 &outUv) noexcept
        {
            const vec_float4 vPos = spu_mul(spu_convtf(ldqS(vp + 0u), 0), kScale001);
            outClip = spu_add(
                spu_madd(mC2, splatF<2u>(vPos),
                         spu_madd(mC1, splatF<1u>(vPos),
                                  spu_mul(mC0, splatF<0u>(vPos)))),
                mC3);
            const vec_int4 colI = spu_convts(spuMinF(spu_mul(spu_convtf(ldqS(vp + 16u), 0), vColScale), k255), 0);
            outColF = spu_convtf(colI, 0);
            const vec_float4 vUv = spu_sel(spu_convtf(ldqS(vp + 32u), 12), kOneZ, kMaskZW);
            outUv = spu_add(vUv, vUvOff);
        };

        vec_float4 clip0, col0, uv0, clip1, col1, uv1, clip2, col2, uv2;
        evalVert(inP - 96u, clip0, col0, uv0);
        evalVert(inP - 48u, clip1, col1, uv1);
        evalVert(inP,       clip2, col2, uv2);

        struct ClipPoly
        {
            vec_float4 pos[16];
            vec_float4 col[16];
            vec_float4 uv[16];
        };

        alignas(16) ClipPoly bufs[2];
        int src = 0;

        if (!flip)
        {
            bufs[0].pos[0] = clip1; bufs[0].col[0] = col1; bufs[0].uv[0] = uv1;
            bufs[0].pos[1] = clip0; bufs[0].col[1] = col0; bufs[0].uv[1] = uv0;
            bufs[0].pos[2] = clip2; bufs[0].col[2] = col2; bufs[0].uv[2] = uv2;
        }
        else
        {
            bufs[0].pos[0] = clip0; bufs[0].col[0] = col0; bufs[0].uv[0] = uv0;
            bufs[0].pos[1] = clip1; bufs[0].col[1] = col1; bufs[0].uv[1] = uv1;
            bufs[0].pos[2] = clip2; bufs[0].col[2] = col2; bufs[0].uv[2] = uv2;
        }
        bufs[0].pos[3] = bufs[0].pos[0];
        bufs[0].col[3] = bufs[0].col[0];
        bufs[0].uv[3]  = bufs[0].uv[0];

        int count = 3;

        static constexpr struct PlaneSpec
        {
            uint32_t bit;
            uint8_t  axis;
            int8_t   sign;
        } kPlanes[6] = {
            {0x20u, 2u, -1}, // -Z
            {0x10u, 2u, +1}, // +Z
            {0x02u, 0u, -1}, // -X
            {0x01u, 0u, +1}, // +X
            {0x08u, 1u, -1}, // -Y
            {0x04u, 1u, +1}, // +Y
        };

        for (int p = 0; p < 6; ++p)
        {
            const uint32_t bit = kPlanes[p].bit;
            const uint8_t axis = kPlanes[p].axis;
            const vec_float4 vPlaneSign = (kPlanes[p].sign < 0) ? kNegOne : kOne;

            const ClipPoly &in = bufs[src];
            ClipPoly &out = bufs[src ^ 1];
            int outCount = 0;

            uint32_t clipA = spuClip6(in.pos[0]);
            for (int i = 0; i < count; ++i)
            {
                const uint32_t clipB = spuClip6(in.pos[i + 1]);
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
                    const vec_float4 posA = in.pos[i];
                    const vec_float4 posB = in.pos[i + 1];
                    const vec_float4 aCoord = (axis == 0u) ? splatF<0u>(posA) : (axis == 1u) ? splatF<1u>(posA) : splatF<2u>(posA);
                    const vec_float4 bCoord = (axis == 0u) ? splatF<0u>(posB) : (axis == 1u) ? splatF<1u>(posB) : splatF<2u>(posB);
                    const vec_float4 dA = spu_sub(aCoord, spu_mul(splatF<3u>(posA), vPlaneSign));
                    const vec_float4 dB = spu_sub(bCoord, spu_mul(splatF<3u>(posB), vPlaneSign));
                    const vec_float4 vT = spuAbsF(spu_mul(dA, spuRcpExact(spu_sub(dB, dA))));

                    const vec_float4 iPos = spu_madd(spu_sub(posB, posA), vT, posA);
                    const vec_float4 iCol = spu_madd(spu_sub(in.col[i + 1], in.col[i]), vT, in.col[i]);
                    const vec_float4 iUv  = spu_madd(spu_sub(in.uv[i + 1],  in.uv[i]),  vT, in.uv[i]);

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

            out.pos[outCount] = out.pos[0];
            out.col[outCount] = out.col[0];
            out.uv[outCount]  = out.uv[0];
            count = outCount;
            src ^= 1;
        }

        if (count < 3)
            return;
        if (count > 10)
            count = 10;

        const ClipPoly &poly = bufs[src];

        const vec_float4 c2s0 = spu_mul(ldqF(vuData + (16u << 4u)), vInvC2sX);
        const vec_float4 c2s1 = spu_mul(ldqF(vuData + (17u << 4u)), vInvC2sY);
        const vec_float4 c2s2 = ldqF(vuData + (18u << 4u));
        const vec_float4 c2s3 = ldqF(vuData + (19u << 4u));

        auto xformClipToScr = [&](vec_float4 p) noexcept -> vec_float4
        {
            return spu_madd(c2s3, splatF<3u>(p),
                            spu_madd(c2s2, splatF<2u>(p),
                                     spu_madd(c2s1, splatF<1u>(p),
                                              spu_mul(c2s0, splatF<0u>(p)))));
        };

        // Pass 68: Sum full clipped convex fan signed double-area instead of testing only (s0, s1, s2),
        // so a near-degenerate grazed frustum-corner vertex cannot flip winding via FP noise and drop a wall.
        vec_float4 scrArr[10];
        vec_float4 qArr[10];
        vec_float4 sArr[10];
        for (int i = 0; i < count; ++i)
        {
            const vec_float4 scr = xformClipToScr(poly.pos[i]);
            const vec_float4 vQ  = spuRcpExact(splatF<3u>(scr));
            scrArr[i] = scr;
            qArr[i]   = vQ;
            sArr[i]   = spu_mul(scr, vQ);
        }

        const vec_float4 s0 = sArr[0];
        float area2 = 0.0f;
        for (int i = 1; i + 1 < count; ++i)
        {
            const vec_float4 eA = spu_sub(s0, sArr[i]);
            const vec_float4 eB = spu_sub(sArr[i + 1], sArr[i]);
            area2 += spu_extract(eB, 0) * spu_extract(eA, 1) -
                     spu_extract(eB, 1) * spu_extract(eA, 0);
        }
        if (area2 < 0.0f)
            return;

        // Patch clipped fan GIFtag NLOOP = count | 0x8000 (EOP = 1) into mem[30].x.
        const uint32_t fanTagWord0 = static_cast<uint32_t>(static_cast<uint16_t>((count + 0x8000) & 0xFFFF));
        leStoreU32(vuData + (30u << 4u), fanTagWord0);
        g_lsVuDataModified = true;
        const uint64_t fanTagLo = leLoadU64(vuData + (30u << 4u));
        const uint64_t fanTagHi = leLoadU64(vuData + (30u << 4u) + 8u);

        const vec_float4 vZero  = spu_splats(0.0f);
        const vec_uint4  vZeroU = spu_splats(0u);

        // Wait before overwriting g_lsFanBuf (waitBeforeReturn=true below guarantees it's free too).
        for (int i = 0; i < count; ++i)
        {
            const vec_float4 scr     = scrArr[i];
            const vec_float4 vQ      = qArr[i];
            const vec_float4 vOutPos = sArr[i];

            const vec_float4 vStq    = spu_mul(spu_sel(poly.uv[i], kOneZ, kMaskZW), vQ);
            const vec_int4   vColOut = spu_convts(poly.col[i], 0);
            const vec_float4 vFog    = spuMaxF(spuMinF(spu_madd(vFogScale, scr, vFogOff), k255), vZero);
            const vec_int4   vXyzf   = spu_convts(spu_sel(vOutPos, vFog, kMaskW), 4);
            storeDirectVert(&g_lsFanBuf[i], vStq, vColOut, vXyzf, vZeroU, vZero);
        }

        // Emit clipped fan immediately BEFORE main strip (preserves exact GS draw order).
        const bool fanHasPre = ((fanTagLo >> 46u) & 1ull) != 0ull;
        g_lastDirectPrimVal = fanHasPre ? static_cast<uint32_t>((fanTagLo >> 47u) & 0x7FFull) : 0xFFFFFFFFu;
        publishDirectStrip(g_lsFanBuf, static_cast<uint32_t>(count), 30u, fanTagLo, fanTagHi, true);
    }

    // Preserves exact GS draw order (clipped fans strictly before main strip) for fused runP17Draw
    // without placing any brsl call inside runP17Draw's hot 2-vertex loop.
    [[gnu::noinline, gnu::cold, gnu::optimize("Os")]]
    static void emitP17PendingClipsAndStrip(
        const SpuVu1Regs &st, uint8_t *vuData, const uint8_t *inBase,
        const uint8_t *pendingClips, uint32_t pendingClipCount,
        vec_float4 vClipScale, vec_float4 vInvC2sX, vec_float4 vInvC2sY,
        const SpuDirectVert *vtxBase, uint32_t liveTris, bool hasLowAlpha,
        uint64_t tagLo, uint64_t tagHi,
        const SpuDirectVert *tail0, const SpuDirectVert *tail1) noexcept
    {
        const uint32_t triVerts = liveTris * 3u;
        const uint32_t triQwords = triVerts * 2u;
        if (triQwords != 0u)
        {
            const vec_uint4 *srcQ = reinterpret_cast<const vec_uint4 *>(vtxBase);
            vec_uint4 *dstQ       = reinterpret_cast<vec_uint4 *>(g_lsVtxBuf);
            for (uint32_t qi = 0u; qi < triQwords; qi += 2u)
            {
                dstQ[qi + 0u] = srcQ[qi + 0u];
                dstQ[qi + 1u] = srcQ[qi + 1u];
            }
        }
        for (uint32_t ci = 0u; ci < pendingClipCount; ++ci)
        {
            const uint32_t entry = pendingClips[ci];
            const uint32_t vi    = entry & 0x7Fu;
            const bool     flip  = (entry & 0x80u) != 0u;
            p17ClipWindowFromInput(st, vuData, inBase + vi * 48u, flip, vClipScale, vInvC2sX, vInvC2sY);
        }
        const uint32_t primVal = static_cast<uint32_t>((tagLo >> 47u) & 0x7FFull);
        if (liveTris == 0u && primVal == g_lastDirectPrimVal)
            return;
        g_lastDirectPrimVal = primVal;
        if (triVerts != 0u)
        {
            SpuDirectVert *const dst = beginDirectBatchVerts(triVerts);
            const vec_uint4 *srcQ = reinterpret_cast<const vec_uint4 *>(g_lsVtxBuf);
            vec_uint4 *dstQ       = reinterpret_cast<vec_uint4 *>(dst);
            for (uint32_t qi = 0u; qi < triQwords; qi += 2u)
            {
                dstQ[qi + 0u] = srcQ[qi + 0u];
                dstQ[qi + 1u] = srcQ[qi + 1u];
            }
        }
        commitDirectRsxTrisBatch(triVerts, hasLowAlpha, true, tagLo, tagHi, tail0, tail1);
    }

    // Cold non-fused P17 fallback (vertCount > 68, untextured, flat, or non-RSX-direct mode).
    [[gnu::noinline, gnu::cold, gnu::optimize("Os")]]
    static bool runP17DrawUnfused(
        SpuVu1Regs &st, uint8_t *vuData, uint32_t outBase, uint32_t inStart,
        int32_t vertCount, int16_t mask7F, int16_t adcVi, uint64_t tagLo, uint64_t tagHi,
        vec_float4 vClipScale, vec_float4 vInvC2sX, vec_float4 vInvC2sY) noexcept
    {
        const vec_float4 kScale001 = (vec_float4)kScale001U;
        const vec_float4 mS0 = loadVf(st, 1u), mS1 = loadVf(st, 2u), mS2 = loadVf(st, 3u), mS3 = loadVf(st, 4u);
        const vec_float4 mC0 = spu_mul(loadVf(st,  9u), vClipScale);
        const vec_float4 mC1 = spu_mul(loadVf(st, 10u), vClipScale);
        const vec_float4 mC2 = spu_mul(loadVf(st, 11u), vClipScale);
        const vec_float4 mC3 = spu_mul(loadVf(st, 12u), vClipScale);
        const vec_float4 vColScale = loadVf(st, 21u);
        const vec_float4 vUvOff    = loadVf(st, 26u);
        const vec_float4 vFogOff   = ldqF(vuData + (8u << 4u));
        const vec_float4 vFogScale = ldqF(vuData + (9u << 4u));
        const vec_float4 vZero     = spu_splats(0.0f);
        vec_float4 vPrev1 = ldqF(vuData + (20u << 4u));
        vec_float4 vPrev2 = ldqF(vuData + (21u << 4u));
        uint32_t clip6Prev2 = 0u, clip6Prev1 = 0u, triOk = 0u, liveTris = 0u;
        const uint16_t adcMaskU16 = static_cast<uint16_t>(adcVi);
        const uint16_t mask7FU16  = static_cast<uint16_t>(mask7F);
        uint32_t clipReg = st.clip & 0xFFFFFFu;
        const bool directRsxMode = (g_lsReq.flags & kSpuReqFlagDirectRsxVtx) != 0u;
        SpuDirectVert *directP = g_lsVtxBuf;
        const uint8_t *inP = vuData + (inStart << 4u);

        for (int32_t k = 0; k < vertCount; ++k, inP += 48u)
        {
            const vec_int4 vPosS  = ldqS(inP + 0u);
            const vec_float4 vPos = spu_mul(spu_convtf(vPosS, 0), kScale001);
            const uint16_t flags  = static_cast<uint16_t>(spu_extract((vec_uint4)vPosS, 3));
            const vec_float4 vScr = spu_add(
                spu_madd(mS2, splatF<2u>(vPos),
                         spu_madd(mS1, splatF<1u>(vPos), spu_mul(mS0, splatF<0u>(vPos)))),
                mS3);
            const vec_float4 vClip = spu_add(
                spu_madd(mC2, splatF<2u>(vPos),
                         spu_madd(mC1, splatF<1u>(vPos), spu_mul(mC0, splatF<0u>(vPos)))),
                mC3);
            const vec_float4 vQ      = spuRcpExact(splatF<3u>(vScr));
            const vec_float4 vOutPos = spu_mul(vScr, vQ);
            const vec_float4 vFog    = spuMaxF(spuMinF(spu_madd(vFogScale, vScr, vFogOff), k255), vZero);
            const vec_int4   vXyzf   = spu_convts(spu_sel(vOutPos, vFog, kMaskW), 4);
            const vec_int4   vColI   = spu_convts(spuMinF(spu_mul(spu_convtf(ldqS(inP + 16u), 0), vColScale), k255), 0);
            const vec_float4 vUv     = spu_sel(spu_convtf(ldqS(inP + 32u), 12), kOneZ, kMaskZW);
            const vec_float4 vStq    = spu_mul(spu_add(vUv, vUvOff), vQ);
            const uint32_t clip6Curr = spuClip6(vClip);
            const uint32_t anyOut    = clip6Prev2 | clip6Prev1 | clip6Curr;
            clipReg = ((clip6Curr << 18u) | (clip6Prev2 << 12u) | (clip6Prev1 << 6u) | clip6Curr) & 0xFFFFFFu;
            triOk = (triOk << 1u) | 1u;
            const uint32_t adcFlagBit    = static_cast<uint32_t>((flags & adcMaskU16) != 0u);
            const uint32_t clipRejectBit = static_cast<uint32_t>(anyOut != 0u) & ((triOk >> 2u) & 1u);
            const uint32_t allOut        = clip6Prev2 & clip6Prev1 & clip6Curr;
            const uint32_t needClipFanU  = (adcFlagBit ^ 1u) & clipRejectBit &
                                           static_cast<uint32_t>((allOut & 0x2Fu) == 0u) &
                                           static_cast<uint32_t>((anyOut & 0x10u) == 0u);
            const vec_float4 e1 = spu_sub(vOutPos, vPrev1);
            const vec_float4 e2 = spu_sub(vPrev2, vPrev1);
            const bool flip     = (flags & mask7FU16) != 0u;
            const uint32_t adcBit = adcFlagBit | clipRejectBit | spuCrossZNegativeBit(e2, e1, flip);
            liveTris += (adcBit ^ 1u) & static_cast<uint32_t>(k >= 2);
            vPrev2 = vPrev1;
            vPrev1 = vOutPos;
            storeDirectVert(directP++, vStq, vColI, vXyzf, spu_splats(adcBit), vZero);
            clip6Prev2 = clip6Prev1;
            clip6Prev1 = clip6Curr;
            if (__builtin_expect(needClipFanU != 0u, 0))
                p17ClipWindowFromInput(st, vuData, inP, flip, vClipScale, vInvC2sX, vInvC2sY);
        }

        stqF(vuData + (20u << 4u), vPrev1);
        stqF(vuData + (21u << 4u), vPrev2);
        const int32_t cPrev2 = (vertCount >= 2) ? ((clip6Prev2 != 0u) ? 1 : 0) : -2;
        const int32_t cPrev1 = (clip6Prev1 != 0u) ? 1 : 0;
        st.clip      = clipReg;
        st.vf[14][2] = 1.0f;
        storeVf(st, 31u, vZero);
        st.i      = 255.0f;
        st.vi[3]  = static_cast<int16_t>(outBase + 1u + static_cast<uint32_t>(vertCount) * 3u);
        st.vi[4]  = static_cast<int16_t>(inStart + static_cast<uint32_t>(vertCount) * 3u);
        st.vi[5]  = static_cast<int16_t>(outBase);
        st.vi[7]  = 0;
        st.vi[11] = static_cast<int16_t>(cPrev2 + cPrev1);
        st.vi[12] = static_cast<int16_t>(cPrev2);
        st.vi[13] = static_cast<int16_t>(cPrev1);
        st.vi[14] = 1024;
        st.pc     = 0x0358u;
        st.cycles += 64u + static_cast<uint64_t>(vertCount) * 8u;

        const bool hasPre = ((tagLo >> 46u) & 1ull) != 0ull;
        const uint32_t primVal = static_cast<uint32_t>((tagLo >> 47u) & 0x7FFull);
        if (__builtin_expect(liveTris == 0u && hasPre && primVal == g_lastDirectPrimVal, 0))
            return true;
        if (hasPre)
            g_lastDirectPrimVal = primVal;
        (void)directRsxMode;
        publishDirectStrip(g_lsVtxBuf, static_cast<uint32_t>(vertCount), outBase, tagLo, tagHi, false, static_cast<int32_t>(liveTris));
        return true;
    }

    [[gnu::noinline]]
    static bool runP17Draw(SpuVu1Regs &st, uint8_t *vuData, uint32_t &outFailReason) noexcept
    {
        const uint32_t top     = st.top & 0x3FFu;
        const uint32_t outBase = (top + 208u) & 0x3FFu;
        const int16_t  mask7F  = static_cast<int16_t>(st.vi[8]);
        const int16_t  adcVi   = static_cast<int16_t>(st.vi[6]);
        const uint64_t tagLo   = leLoadU64(vuData + (top << 4u));
        const uint64_t tagHi   = leLoadU64(vuData + (top << 4u) + 8u);
        const int16_t  rawCnt  = static_cast<int16_t>(tagLo & 0xFFFFu);
        const int32_t  vertCount = static_cast<int16_t>(mask7F & rawCnt);

        if (__builtin_expect(vertCount <= 0 || vertCount > 200, 0))
        {
            outFailReason = kFallbackVertCountBounds;
            return false;
        }

        const uint32_t inStart = top + 2u;
        const uint32_t inEnd   = inStart + static_cast<uint32_t>(vertCount) * 3u;
        const uint32_t outEnd  = outBase + 1u + static_cast<uint32_t>(vertCount) * 3u;
        if (__builtin_expect(inStart < 61u || inEnd > kVu1Qwords || outBase < 61u || outEnd > kVu1Qwords ||
                             (outBase < inEnd && outEnd > inStart), 0))
        {
            outFailReason = kFallbackVertCountBounds;
            return false;
        }

        if (__builtin_expect(adcVi != static_cast<int16_t>(0x8000) ||
                             !canTryDirectInline(tagLo, tagHi, static_cast<uint32_t>(vertCount)), 0))
        {
            outFailReason = kFallbackNonDirect;
            return false;
        }

        copyQwordRaw(vuData + (30u << 4u), vuData + (((top + 1u) & 0x3FFu) << 4u));
        g_lsVuDataModified = true;

        vec_float4 vClipScale, vInvC2sX, vInvC2sY;
        computeP17GuardBandScale(vuData, vClipScale, vInvC2sX, vInvC2sY);

        const bool directRsxMode = (g_lsReq.flags & kSpuReqFlagDirectRsxVtx) != 0u;
        const bool hasPre        = ((tagLo >> 46u) & 1ull) != 0ull;
        const uint32_t primVal   = static_cast<uint32_t>((tagLo >> 47u) & 0x7FFull);
        const uint32_t primType  = primVal & 7u;
        const bool     primIip   = ((primVal >> 3u) & 1u) != 0u;
        const bool     primTme   = ((primVal >> 4u) & 1u) != 0u;
        const bool     primFst   = ((primVal >> 8u) & 1u) != 0u;
        // Pass 71: Fused single-pass RSX triangle emission directly into g_lsVtxBatch for stage strips
        // (vertCount <= 68 guarantees max (68 - 2) * 3 = 198 tri verts <= g_lsVtxBuf[200] if clipping fires).
        const bool fusedRsxTriStrip =
            directRsxMode && hasPre && primType == 4u && primIip && primTme && !primFst &&
            vertCount >= 3 && vertCount <= 68 &&
            ((tagLo >> 15u) & 1ull) != 0ull &&
            ((tagLo >> 58u) & 3ull) == 0ull &&
            (tagLo & 0x7FFFull) == static_cast<uint64_t>(vertCount) &&
            ((tagLo >> 60u) & 0xFull) == 3ull &&
            (tagHi & 0xFFFull) == 0x412ull;

        if (__builtin_expect(!fusedRsxTriStrip, 0))
        {
            return runP17DrawUnfused(st, vuData, outBase, inStart, vertCount, mask7F, adcVi,
                                     tagLo, tagHi, vClipScale, vInvC2sX, vInvC2sY);
        }

        // Reserve batch space BEFORE loading transform/fog/UV constants so $2..$79 stay spill-free.
        SpuDirectVert *const vtxBase = beginDirectBatchVerts(static_cast<uint32_t>(vertCount - 2) * 3u);
        vec_uint4 *triDstQ           = reinterpret_cast<vec_uint4 *>(vtxBase);

        const vec_float4 kScale001 = (vec_float4)kScale001U;
        const vec_float4 mS0 = loadVf(st, 1u), mS1 = loadVf(st, 2u), mS2 = loadVf(st, 3u), mS3 = loadVf(st, 4u);
        const vec_float4 mC0 = spu_mul(loadVf(st,  9u), vClipScale);
        const vec_float4 mC1 = spu_mul(loadVf(st, 10u), vClipScale);
        const vec_float4 mC2 = spu_mul(loadVf(st, 11u), vClipScale);
        const vec_float4 mC3 = spu_mul(loadVf(st, 12u), vClipScale);
        const vec_float4 vColScale = loadVf(st, 21u);
        const vec_float4 vUvOff    = loadVf(st, 26u);
        const vec_float4 vFogOff   = ldqF(vuData + (8u << 4u));
        const vec_float4 vFogScale = ldqF(vuData + (9u << 4u));
        const vec_float4 vZero     = spu_splats(0.0f);

        vec_float4 vPrev1 = ldqF(vuData + (20u << 4u));
        vec_float4 vPrev2 = ldqF(vuData + (21u << 4u));

        uint32_t clip6Prev2 = 0u;
        uint32_t clip6Prev1 = 0u;
        uint32_t triOk = 0u;
        const uint16_t adcMaskU16 = static_cast<uint16_t>(adcVi);
        const uint16_t mask7FU16  = static_cast<uint16_t>(mask7F);
        uint32_t clipReg = st.clip & 0xFFFFFFu;

        vec_uint4 p0_q0     = spu_splats(0u);
        vec_uint4 p0_q1     = spu_splats(0u);
        vec_uint4 p1_q0     = spu_splats(0u);
        vec_uint4 p1_q1     = spu_splats(0u);
        vec_uint4 allHighQ1 = spu_splats(0x00000080u);
        uint32_t  lastAdcBit = 0u;
        uint32_t  liveTris   = 0u;
        uint8_t   pendingClips[69];
        uint32_t  pendingClipCount = 0u;
        const uint8_t *const inBase = vuData + (inStart << 4u);
        const uint8_t *inP = inBase;

        auto finishP17Vert = [&](int32_t vi, const uint8_t * /*vp*/, uint16_t flags,
                                 uint32_t clip6Curr, vec_float4 vOutPos,
                                 vec_float4 vStq, vec_int4 vColI, vec_int4 vXyzf) noexcept
        {
            const uint32_t anyOut = clip6Prev2 | clip6Prev1 | clip6Curr;
            clipReg = ((clip6Curr << 18u) | (clip6Prev2 << 12u) | (clip6Prev1 << 6u) | clip6Curr) & 0xFFFFFFu;

            triOk = (triOk << 1u) | 1u;
            const uint32_t adcFlagBit    = static_cast<uint32_t>((flags & adcMaskU16) != 0u);
            const uint32_t clipRejectBit = static_cast<uint32_t>(anyOut != 0u) & ((triOk >> 2u) & 1u);
            const uint32_t allOut        = clip6Prev2 & clip6Prev1 & clip6Curr;
            const uint32_t needClipFanU  = (adcFlagBit ^ 1u) & clipRejectBit &
                                           static_cast<uint32_t>((allOut & 0x2Fu) == 0u) &
                                           static_cast<uint32_t>((anyOut & 0x10u) == 0u);

            const vec_float4 e1   = spu_sub(vOutPos, vPrev1);
            const vec_float4 e2   = spu_sub(vPrev2, vPrev1);
            const bool flip       = (flags & mask7FU16) != 0u;
            const uint32_t adcBit =
                adcFlagBit |
                clipRejectBit |
                spuCrossZNegativeBit(e2, e1, flip);
            const uint32_t liveBit = (adcBit ^ 1u) & static_cast<uint32_t>(vi >= 2);
            liveTris += liveBit;
            lastAdcBit = adcBit;

            vPrev2 = vPrev1;
            vPrev1 = vOutPos;
            vec_uint4 c_q0, c_q1;
            packDirectRsxVertTme(vStq, vColI, vXyzf, c_q0, c_q1);
            const vec_uint4 liveMask = spu_splats(0u - liveBit);
            const vec_uint4 triHigh  = spu_and(spu_and(p0_q1, p1_q1), c_q1);
            allHighQ1 = spu_sel(allHighQ1, spu_and(allHighQ1, triHigh), liveMask);
            triDstQ[0] = p0_q0;
            triDstQ[1] = p0_q1;
            triDstQ[2] = p1_q0;
            triDstQ[3] = p1_q1;
            triDstQ[4] = c_q0;
            triDstQ[5] = c_q1;
            triDstQ += (0u - liveBit) & 6u;
            p0_q0 = p1_q0;
            p0_q1 = p1_q1;
            p1_q0 = c_q0;
            p1_q1 = c_q1;

            clip6Prev2 = clip6Prev1;
            clip6Prev1 = clip6Curr;

            // Branchlessly queue clipped triangle indices (zero brsl / mispredict inside hot loop).
            pendingClips[pendingClipCount] = static_cast<uint8_t>(static_cast<uint32_t>(vi) | (flip ? 0x80u : 0u));
            pendingClipCount += needClipFanU;
        };

        // 2-vertex pipelined P17 loop: interleaves ldqS/transform/spuRcpExact to eliminate FPU stalls!
        int32_t k = 0;
        for (; k + 1 < vertCount; k += 2, inP += 96u)
        {
            const uint8_t *const inA = inP;
            const uint8_t *const inB = inP + 48u;

            const vec_int4 vPosSA = ldqS(inA + 0u);
            const vec_int4 vPosSB = ldqS(inB + 0u);
            const uint16_t flagsA = static_cast<uint16_t>(spu_extract((vec_uint4)vPosSA, 3));
            const uint16_t flagsB = static_cast<uint16_t>(spu_extract((vec_uint4)vPosSB, 3));
            const vec_int4 vColSA = ldqS(inA + 16u);
            const vec_int4 vColSB = ldqS(inB + 16u);
            const vec_int4 vUvSA  = ldqS(inA + 32u);
            const vec_int4 vUvSB  = ldqS(inB + 32u);

            const vec_float4 vPosA = spu_mul(spu_convtf(vPosSA, 0), kScale001);
            const vec_float4 vPosB = spu_mul(spu_convtf(vPosSB, 0), kScale001);

            const vec_float4 vScrA = spu_add(
                spu_madd(mS2, splatF<2u>(vPosA),
                         spu_madd(mS1, splatF<1u>(vPosA), spu_mul(mS0, splatF<0u>(vPosA)))),
                mS3);
            const vec_float4 vScrB = spu_add(
                spu_madd(mS2, splatF<2u>(vPosB),
                         spu_madd(mS1, splatF<1u>(vPosB), spu_mul(mS0, splatF<0u>(vPosB)))),
                mS3);

            const vec_float4 vClipA = spu_add(
                spu_madd(mC2, splatF<2u>(vPosA),
                         spu_madd(mC1, splatF<1u>(vPosA), spu_mul(mC0, splatF<0u>(vPosA)))),
                mC3);
            const vec_float4 vClipB = spu_add(
                spu_madd(mC2, splatF<2u>(vPosB),
                         spu_madd(mC1, splatF<1u>(vPosB), spu_mul(mC0, splatF<0u>(vPosB)))),
                mC3);

            const vec_float4 vQA      = spuRcpExact(splatF<3u>(vScrA));
            const vec_float4 vQB      = spuRcpExact(splatF<3u>(vScrB));
            const vec_float4 vOutPosA = spu_mul(vScrA, vQA);
            const vec_float4 vOutPosB = spu_mul(vScrB, vQB);

            const vec_float4 vFogA  = spuMaxF(spuMinF(spu_madd(vFogScale, vScrA, vFogOff), k255), vZero);
            const vec_float4 vFogB  = spuMaxF(spuMinF(spu_madd(vFogScale, vScrB, vFogOff), k255), vZero);
            const vec_int4   vXyzfA = spu_convts(spu_sel(vOutPosA, vFogA, kMaskW), 4);
            const vec_int4   vXyzfB = spu_convts(spu_sel(vOutPosB, vFogB, kMaskW), 4);
            const vec_int4   vColIA = spu_convts(spuMinF(spu_mul(spu_convtf(vColSA, 0), vColScale), k255), 0);
            const vec_int4   vColIB = spu_convts(spuMinF(spu_mul(spu_convtf(vColSB, 0), vColScale), k255), 0);
            const vec_float4 vUvA   = spu_sel(spu_convtf(vUvSA, 12), kOneZ, kMaskZW);
            const vec_float4 vUvB   = spu_sel(spu_convtf(vUvSB, 12), kOneZ, kMaskZW);
            const vec_float4 vStqA  = spu_mul(spu_add(vUvA, vUvOff), vQA);
            const vec_float4 vStqB  = spu_mul(spu_add(vUvB, vUvOff), vQB);

            const uint32_t clip6A = spuClip6(vClipA);
            const uint32_t clip6B = spuClip6(vClipB);

            // Interleave packDirectRsxVertTme2(A, B) before sequential tri-strip emit to hide FPU latencies!
            vec_uint4 cA_q0, cA_q1, cB_q0, cB_q1;
            packDirectRsxVertTme2(vStqA, vColIA, vXyzfA, vStqB, vColIB, vXyzfB, cA_q0, cA_q1, cB_q0, cB_q1);

            auto emitP17Packed = [&](int32_t vi, uint16_t flags, uint32_t clip6Curr,
                                     vec_float4 vOutPos, vec_uint4 c_q0, vec_uint4 c_q1) noexcept
            {
                const uint32_t anyOut = clip6Prev2 | clip6Prev1 | clip6Curr;
                clipReg = ((clip6Curr << 18u) | (clip6Prev2 << 12u) | (clip6Prev1 << 6u) | clip6Curr) & 0xFFFFFFu;

                triOk = (triOk << 1u) | 1u;
                const uint32_t adcFlagBit    = static_cast<uint32_t>((flags & adcMaskU16) != 0u);
                const uint32_t clipRejectBit = static_cast<uint32_t>(anyOut != 0u) & ((triOk >> 2u) & 1u);
                const uint32_t allOut        = clip6Prev2 & clip6Prev1 & clip6Curr;
                const uint32_t needClipFanU  = (adcFlagBit ^ 1u) & clipRejectBit &
                                               static_cast<uint32_t>((allOut & 0x2Fu) == 0u) &
                                               static_cast<uint32_t>((anyOut & 0x10u) == 0u);

                const vec_float4 e1   = spu_sub(vOutPos, vPrev1);
                const vec_float4 e2   = spu_sub(vPrev2, vPrev1);
                const bool flip       = (flags & mask7FU16) != 0u;
                const uint32_t adcBit =
                    adcFlagBit |
                    clipRejectBit |
                    spuCrossZNegativeBit(e2, e1, flip);
                const uint32_t liveBit = (adcBit ^ 1u) & static_cast<uint32_t>(vi >= 2);
                liveTris += liveBit;
                lastAdcBit = adcBit;

                vPrev2 = vPrev1;
                vPrev1 = vOutPos;
                const vec_uint4 liveMask = spu_splats(0u - liveBit);
                const vec_uint4 triHigh  = spu_and(spu_and(p0_q1, p1_q1), c_q1);
                allHighQ1 = spu_sel(allHighQ1, spu_and(allHighQ1, triHigh), liveMask);
                triDstQ[0] = p0_q0;
                triDstQ[1] = p0_q1;
                triDstQ[2] = p1_q0;
                triDstQ[3] = p1_q1;
                triDstQ[4] = c_q0;
                triDstQ[5] = c_q1;
                triDstQ += (0u - liveBit) & 6u;
                p0_q0 = p1_q0;
                p0_q1 = p1_q1;
                p1_q0 = c_q0;
                p1_q1 = c_q1;

                clip6Prev2 = clip6Prev1;
                clip6Prev1 = clip6Curr;

                pendingClips[pendingClipCount] = static_cast<uint8_t>(static_cast<uint32_t>(vi) | (flip ? 0x80u : 0u));
                pendingClipCount += needClipFanU;
            };

            emitP17Packed(k,     flagsA, clip6A, vOutPosA, cA_q0, cA_q1);
            emitP17Packed(k + 1, flagsB, clip6B, vOutPosB, cB_q0, cB_q1);
        }

        if (k < vertCount)
        {
            const vec_int4 vPosS  = ldqS(inP + 0u);
            const vec_float4 vPos = spu_mul(spu_convtf(vPosS, 0), kScale001);
            const uint16_t flags  = static_cast<uint16_t>(spu_extract((vec_uint4)vPosS, 3));

            const vec_float4 vScr = spu_add(
                spu_madd(mS2, splatF<2u>(vPos),
                         spu_madd(mS1, splatF<1u>(vPos), spu_mul(mS0, splatF<0u>(vPos)))),
                mS3);
            const vec_float4 vClip = spu_add(
                spu_madd(mC2, splatF<2u>(vPos),
                         spu_madd(mC1, splatF<1u>(vPos), spu_mul(mC0, splatF<0u>(vPos)))),
                mC3);

            const vec_float4 vQ      = spuRcpExact(splatF<3u>(vScr));
            const vec_float4 vOutPos = spu_mul(vScr, vQ);
            const vec_float4 vFog    = spuMaxF(spuMinF(spu_madd(vFogScale, vScr, vFogOff), k255), vZero);
            const vec_int4   vXyzf   = spu_convts(spu_sel(vOutPos, vFog, kMaskW), 4);
            const vec_int4   vColI   = spu_convts(spuMinF(spu_mul(spu_convtf(ldqS(inP + 16u), 0), vColScale), k255), 0);
            const vec_float4 vUv     = spu_sel(spu_convtf(ldqS(inP + 32u), 12), kOneZ, kMaskZW);
            const vec_float4 vStq    = spu_mul(spu_add(vUv, vUvOff), vQ);

            finishP17Vert(k, inP, flags, spuClip6(vClip), vOutPos, vStq, vColI, vXyzf);
        }

        stqF(vuData + (20u << 4u), vPrev1);
        stqF(vuData + (21u << 4u), vPrev2);

        const int32_t cPrev2 = (vertCount >= 2) ? ((clip6Prev2 != 0u) ? 1 : 0) : -2;
        const int32_t cPrev1 = (clip6Prev1 != 0u) ? 1 : 0;

        st.clip      = clipReg;
        st.vf[14][2] = 1.0f;
        storeVf(st, 31u, vZero);
        st.i      = 255.0f;
        st.vi[3]  = static_cast<int16_t>(outBase + 1u + static_cast<uint32_t>(vertCount) * 3u);
        st.vi[4]  = static_cast<int16_t>(inStart + static_cast<uint32_t>(vertCount) * 3u);
        st.vi[5]  = static_cast<int16_t>(outBase);
        st.vi[7]  = 0;
        st.vi[11] = static_cast<int16_t>(cPrev2 + cPrev1);
        st.vi[12] = static_cast<int16_t>(cPrev2);
        st.vi[13] = static_cast<int16_t>(cPrev1);
        st.vi[14] = 1024;
        st.pc     = 0x0358u;
        st.cycles += 64u + static_cast<uint64_t>(vertCount) * 8u;

        const bool needTail = (liveTris == 0u || lastAdcBit != 0u);
        alignas(16) SpuDirectVert tail[2];
        if (__builtin_expect(needTail, 0))
        {
            vec_uint4 *tQ = reinterpret_cast<vec_uint4 *>(tail);
            tQ[0] = p0_q0; tQ[1] = p0_q1; tQ[2] = p1_q0; tQ[3] = p1_q1;
        }
        const bool hasLowAlpha = (liveTris != 0u) && (spu_extract(allHighQ1, 2) == 0u);
        if (__builtin_expect(pendingClipCount != 0u, 0))
        {
            emitP17PendingClipsAndStrip(
                st, vuData, inBase, pendingClips, pendingClipCount,
                vClipScale, vInvC2sX, vInvC2sY, vtxBase, liveTris, hasLowAlpha,
                tagLo, tagHi, needTail ? &tail[0] : nullptr, needTail ? &tail[1] : nullptr);
            return true;
        }
        if (__builtin_expect(liveTris == 0u && primVal == g_lastDirectPrimVal, 0))
            return true;
        g_lastDirectPrimVal = primVal;
        commitDirectRsxTrisBatch(
            liveTris * 3u, hasLowAlpha, true, tagLo, tagHi,
            needTail ? &tail[0] : nullptr,
            needTail ? &tail[1] : nullptr);
        return true;
    }

    static bool tryRunVu1OverrideOnSpu(int32_t slot, SpuVu1Regs &st, uint8_t *vuData, uint32_t &outFailReason) noexcept
    {
        const uint32_t pc = st.pc;
        switch (slot)
        {
        case 0: // kHashP04CharSkin
            if (__builtin_expect(pc == 0x00B8u || pc == 0x0520u, 1))
                return runP04Draw<false>(st, vuData, outFailReason);
            if (pc == 0x0000u)
                return runP04Init<false>(st, vuData);
            outFailReason = kFallbackUnknownPc;
            return false;

        case 1: // kHashP04RimAlpha
            if (__builtin_expect(pc == 0x00B8u || pc == 0x06F8u, 1))
                return runP04Draw<true>(st, vuData, outFailReason);
            if (pc == 0x0000u)
                return runP04Init<true>(st, vuData);
            outFailReason = kFallbackUnknownPc;
            return false;

        case 2: // kHashP17Stage
            if (__builtin_expect(pc == 0x00C8u || pc == 0x0358u, 1))
                return runP17Draw(st, vuData, outFailReason);
            if (pc == 0x0000u)
                return runP17Init(st, vuData);
            outFailReason = kFallbackUnknownPc;
            return false;

        case 3: // kHashP14Effects
            if (__builtin_expect(pc == 0x20C0u || pc == 0x2338u || pc == 0x2378u, 1))
                return runP14Draw(st, vuData, outFailReason);
            if (pc == 0x2000u)
                return runP14Init(st, vuData);
            outFailReason = kFallbackUnknownPc;
            return false;

        default:
            outFailReason = kFallbackNoOvrSlot;
            return false;
        }
    }

    // =========================================================================
    // VIF1 Chain Execution Loop on SPU
    // =========================================================================
    enum VifOpcode : uint8_t
    {
        VIF_NOP      = 0x00,
        VIF_STCYCL   = 0x01,
        VIF_OFFSET   = 0x02,
        VIF_BASE     = 0x03,
        VIF_ITOP     = 0x04,
        VIF_STMOD    = 0x05,
        VIF_MSKPATH3 = 0x06,
        VIF_MARK     = 0x07,
        VIF_FLUSHE   = 0x10,
        VIF_FLUSH    = 0x11,
        VIF_FLUSHA   = 0x13,
        VIF_MSCAL    = 0x14,
        VIF_MSCALF   = 0x15,
        VIF_MSCNT    = 0x17,
        VIF_STMASK   = 0x20,
        VIF_STROW    = 0x30,
        VIF_STCOL    = 0x31,
        VIF_MPG      = 0x4A,
        VIF_DIRECT   = 0x50,
        VIF_DIRECTHL = 0x51,
    };

    // =========================================================================
    // Zero-Stall Local VU1 Microprogram Override Matcher (SPE 0)
    //   Exact bank lengths & FNV-1a-64 active hashes matching generated/vu1/vu1_programs.cpp:
    //     Slot 0: P04     @ 0x0000, len=1328, bankHash=0x7C1DBE058F05F31E
    //     Slot 1: P08/Rim @ 0x0000, len=1800, bankHash=0x474C5DB2334648B0
    //     Slot 2: P17     @ 0x0000, len=4584, bankHash=0x51722A19F8C62FB5
    //     Slot 3: P14     @ 0x2000, len= 904, bankHash=0xCEEF66A63F6DF16D
    //   First sighting of each program verifies exact FNV-1a-64 and learns a 256-bit SIMD
    //   digest so subsequent VIF_MPG switches resolve in ~0.2-0.5 us with ZERO PPU stalls!
    // =========================================================================
    constexpr uint32_t kOvrLowLen[3]  = {1328u, 1800u, 4584u};
    constexpr uint64_t kOvrLowHash[3] = {
        0x7C1DBE058F05F31Eull,
        0x474C5DB2334648B0ull,
        0x51722A19F8C62FB5ull,
    };
    constexpr uint32_t kOvrHighLen  = 904u;
    constexpr uint64_t kOvrHighHash = 0xCEEF66A63F6DF16Dull;

    static constexpr vec_uint4 kMaskHi64 = {0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u, 0x00000000u};

    struct alignas(16) OvrFastSig
    {
        vec_uint4 headQ;
        vec_uint4 h0;
        vec_uint4 h1;
        uint64_t  tailW;
        uint32_t  valid;
        uint32_t  pad;
    };

    struct alignas(16) NegFastSig
    {
        vec_uint4 h0;
        vec_uint4 h1;
        uint32_t  valid;
        uint32_t  pad[3];
    };

    constexpr uint32_t kNegLowCap  = 16u;
    constexpr uint32_t kNegHighCap = 4u;

    OvrFastSig g_ovrFastSig[4]{};
    NegFastSig g_negLowSig[kNegLowCap]{};
    NegFastSig g_negHighSig[kNegHighCap]{};
    uint32_t   g_negLowCursor  = 0u;
    uint32_t   g_negHighCursor = 0u;

    static inline __attribute__((always_inline)) bool vecEq128(vec_uint4 a, vec_uint4 b) noexcept
    {
        return spu_extract(spu_orx(spu_xor(a, b)), 0) == 0u;
    }

    static inline void simdDigest256(const uint8_t *base, uint32_t byteLen,
                                     vec_uint4 &outH0, vec_uint4 &outH1) noexcept
    {
        const vec_uint4 kC0 = {0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu};
        const vec_uint4 kC1 = {0x165667B1u, 0x9E3779F9u, 0x85EBCA6Bu, 0xC2B2AE35u};
        vec_uint4 h0 = {0x243F6A88u, 0x85A308D3u, 0x13198A2Eu, 0x03707344u};
        vec_uint4 h1 = {0xA4093822u, 0x299F31D0u, 0x082EFA98u, 0xEC4E6C89u};
        const vec_uint4 *p = reinterpret_cast<const vec_uint4 *>(base);
        const uint32_t nQ = byteLen >> 4u;
        for (uint32_t i = 0u; i < nQ; ++i)
        {
            const vec_uint4 q = p[i];
            h0 = spu_rl(spu_add(spu_xor(h0, q), kC0), 13);
            h1 = spu_rlqwbyte(spu_rl(spu_add(spu_xor(h1, h0), kC1), 7), 4);
        }
        if ((byteLen & 8u) != 0u)
        {
            const vec_uint4 q = spu_and(p[nQ], kMaskHi64);
            h0 = spu_rl(spu_add(spu_xor(h0, q), kC0), 13);
            h1 = spu_rlqwbyte(spu_rl(spu_add(spu_xor(h1, h0), kC1), 7), 4);
        }
        outH0 = h0;
        outH1 = h1;
    }

    [[gnu::noinline]]
    static uint64_t fnv1a64Step(uint64_t h, const uint8_t *data, uint32_t from, uint32_t to) noexcept
    {
        for (uint32_t i = from; i < to; ++i)
        {
            h ^= data[i];
            h *= 0x100000001B3ull;
        }
        return h;
    }

    [[gnu::noinline]]
    static void refreshVuCodeLowOnSpu() noexcept
    {
        g_vuCodeLowDirty = false;
        const vec_uint4 headQ = *reinterpret_cast<const vec_uint4 *>(g_lsVuCodeLow);

        // Fast path: check already-learned low-bank overrides longest-first (P17 -> P08 -> P04).
        for (int32_t s = 2; s >= 0; --s)
        {
            const OvrFastSig &sig = g_ovrFastSig[s];
            if (!sig.valid)
                continue;
            if (!vecEq128(headQ, sig.headQ))
                continue;
            const uint32_t len = kOvrLowLen[s];
            const uint64_t tailW = *reinterpret_cast<const u64_a8_t *>(g_lsVuCodeLow + len - 8u);
            if (tailW != sig.tailW)
                continue;
            vec_uint4 h0, h1;
            simdDigest256(g_lsVuCodeLow, len, h0, h1);
            if (vecEq128(h0, sig.h0) && vecEq128(h1, sig.h1))
            {
                g_lowOvrSlot = s;
                g_lowLen     = len;
                return;
            }
        }

        // Check negative non-override cache (4584-byte SIMD digest) so non-override programs never re-run FNV-1a.
        vec_uint4 fullH0, fullH1;
        simdDigest256(g_lsVuCodeLow, kOvrLowLen[2], fullH0, fullH1);
        for (uint32_t i = 0u; i < kNegLowCap; ++i)
        {
            if (g_negLowSig[i].valid &&
                vecEq128(fullH0, g_negLowSig[i].h0) &&
                vecEq128(fullH1, g_negLowSig[i].h1))
            {
                g_lowOvrSlot = -1;
                g_lowLen     = 0u;
                return;
            }
        }

        // Cold first-time sighting: single incremental exact FNV-1a-64 pass over 1328 -> 1800 -> 4584.
        uint64_t h = 0xCBF29CE484222325ull;
        uint32_t pos = 0u;
        int32_t matched = -1;
        for (int32_t s = 0; s < 3; ++s)
        {
            h = fnv1a64Step(h, g_lsVuCodeLow, pos, kOvrLowLen[s]);
            pos = kOvrLowLen[s];
            if (h == kOvrLowHash[s])
                matched = s;
        }
        if (matched >= 0)
        {
            const uint32_t len = kOvrLowLen[matched];
            OvrFastSig &sig = g_ovrFastSig[matched];
            sig.headQ = headQ;
            sig.tailW = *reinterpret_cast<const u64_a8_t *>(g_lsVuCodeLow + len - 8u);
            if (matched == 2)
            {
                sig.h0 = fullH0;
                sig.h1 = fullH1;
            }
            else
            {
                simdDigest256(g_lsVuCodeLow, len, sig.h0, sig.h1);
            }
            sig.valid    = 1u;
            g_lowOvrSlot = matched;
            g_lowLen     = len;
            return;
        }

        NegFastSig &ns = g_negLowSig[g_negLowCursor & (kNegLowCap - 1u)];
        ++g_negLowCursor;
        ns.h0    = fullH0;
        ns.h1    = fullH1;
        ns.valid = 1u;
        g_lowOvrSlot = -1;
        g_lowLen     = 0u;
    }

    [[gnu::noinline]]
    static void refreshVuCodeHighOnSpu() noexcept
    {
        g_vuCodeHighDirty = false;
        const vec_uint4 headQ = *reinterpret_cast<const vec_uint4 *>(g_lsVuCodeHigh);
        const OvrFastSig &sig = g_ovrFastSig[3];
        if (sig.valid && vecEq128(headQ, sig.headQ))
        {
            const uint64_t tailW = *reinterpret_cast<const u64_a8_t *>(g_lsVuCodeHigh + kOvrHighLen - 8u);
            if (tailW == sig.tailW)
            {
                vec_uint4 h0, h1;
                simdDigest256(g_lsVuCodeHigh, kOvrHighLen, h0, h1);
                if (vecEq128(h0, sig.h0) && vecEq128(h1, sig.h1))
                {
                    g_highOvrSlot = 3;
                    g_highLen     = kOvrHighLen;
                    return;
                }
            }
        }

        vec_uint4 fullH0, fullH1;
        simdDigest256(g_lsVuCodeHigh, kOvrHighLen, fullH0, fullH1);
        for (uint32_t i = 0u; i < kNegHighCap; ++i)
        {
            if (g_negHighSig[i].valid &&
                vecEq128(fullH0, g_negHighSig[i].h0) &&
                vecEq128(fullH1, g_negHighSig[i].h1))
            {
                g_highOvrSlot = -1;
                g_highLen     = 0u;
                return;
            }
        }

        const uint64_t h = fnv1a64Step(0xCBF29CE484222325ull, g_lsVuCodeHigh, 0u, kOvrHighLen);
        if (h == kOvrHighHash)
        {
            OvrFastSig &dst = g_ovrFastSig[3];
            dst.headQ = headQ;
            dst.tailW = *reinterpret_cast<const u64_a8_t *>(g_lsVuCodeHigh + kOvrHighLen - 8u);
            dst.h0    = fullH0;
            dst.h1    = fullH1;
            dst.valid = 1u;
            g_highOvrSlot = 3;
            g_highLen     = kOvrHighLen;
            return;
        }

        NegFastSig &ns = g_negHighSig[g_negHighCursor & (kNegHighCap - 1u)];
        ++g_negHighCursor;
        ns.h0    = fullH0;
        ns.h1    = fullH1;
        ns.valid = 1u;
        g_highOvrSlot = -1;
        g_highLen     = 0u;
    }

    [[gnu::noinline, gnu::cold, gnu::optimize("Os")]]
    static bool abortChainToPpu(
        SliceStream &stream, const SpuVifRegs &vif, const SpuVu1Regs &vu1,
        uint32_t sliceIdx, uint32_t sliceOff, uint32_t reason) noexcept
    {
        uint32_t outSliceIdx = sliceIdx;
        if (stream.dmaWalk)
        {
            g_dmaOutSpillCount = stream.spillRemainingToXdr(sliceIdx, g_lsReq.slicesEa, g_lsReq.sliceCount);
            stream.writeFinalDmaRegs();
            outSliceIdx = 0u;
        }
        // A capped spill can issue one last tag prefetch. Drain it before the PPU owns the chain.
        stream.finish();
        SpuOutCmd fb{};
        fb.op    = kSpuCmdFallbackRest;
        fb.arg0  = outSliceIdx;
        fb.arg1  = sliceOff;
        fb.arg2  = reason;
        fb.u64_0 = 0ull;
        fb.u64_1 = 0ull;
        syncOutStateAndPublish(vif, vu1, g_lsVuDataModified, fb);

        const uint32_t sig = waitSignal1();
        return sig != kSpuSigShutdown;
    }

    // Returns: 1 = resume processChain loop, 0 = return true (chain finished/aborted), -1 = return false (shutdown).
    [[gnu::noinline, gnu::cold, gnu::optimize("Os")]]
    static int32_t handleVu1FallbackOnPpu(
        SliceStream &stream, const SpuVifRegs &vif, SpuVu1Regs &vu1,
        bool isMscnt, uint16_t imm, uint32_t runTop, uint32_t runItop, uint32_t failReason) noexcept
    {
        uint32_t nextSliceIdx = 0u, nextSliceOff = 0u;
        stream.getLogicalPos(nextSliceIdx, nextSliceOff);

        SpuOutCmd fb{};
        fb.op    = kSpuCmdFallbackVu1;
        fb.arg0  = isMscnt ? 0u : (static_cast<uint32_t>(imm) * 8u);
        fb.arg1  = isMscnt ? 1u : 0u;
        fb.arg2  = (runTop & 0xFFFFu) | ((runItop & 0xFFFFu) << 16u);
        fb.u64_0 = failReason;
        fb.u64_1 = (static_cast<uint64_t>(nextSliceIdx) << 32u) | static_cast<uint64_t>(nextSliceOff);

        syncOutStateAndPublish(vif, vu1, g_lsVuDataModified, fb);

        const uint32_t sig = waitSignal1();
        if (sig == kSpuSigShutdown)
        {
            stream.finish();
            return -1;
        }
        if (sig == kSpuSigSpillAndAbort)
        {
            return abortChainToPpu(stream, vif, vu1, nextSliceIdx, nextSliceOff, failReason) ? 0 : -1;
        }
        if (sig == kSpuSigAbortChain)
        {
            stream.finish();
            return 0;
        }

        const uint64_t savedVuDataEa = g_lsReq.vuDataEa;
        const SpuVifRegs savedVif    = vif;
        mfc_get(&g_lsReq,   g_ctrlEa + offsetof(SpuControlBlock, request),  sizeof(SpuChainRequest),  kTagCtrl, 0, 0);
        mfc_get(&g_lsCons,  g_ctrlEa + offsetof(SpuControlBlock, consumer), sizeof(SpuConsumerState), kTagCtrl, 0, 0);
        mfc_get(g_lsVuData, savedVuDataEa, kSpuVu1DataSize, kTagCtrl, 0, 0);
        dmaWaitTag(kTagCtrl);
        g_lsReq.vif   = savedVif;
        if (&vu1 != &g_lsReq.vu1)
            vu1 = g_lsReq.vu1;
        g_lowOvrSlot  = g_lsReq.lowOvrSlot;
        g_lowLen      = g_lsReq.lowLen;
        g_highOvrSlot = g_lsReq.highOvrSlot;
        g_highLen     = g_lsReq.highLen;
        g_lsVuDataModified    = false;
        g_lastDirectPrimVal   = 0xFFFFFFFFu;
        g_chainBatchesFlushed = 0u;
        if (stream.dmaWalk)
            stream.invalidateDmaCache();
        g_profSegStartDec = readDec();
        return 1;
    }

    [[gnu::noinline, gnu::cold]]
    static bool handleVifMpgSpu(SliceStream &stream, uint8_t num, uint16_t imm) noexcept
    {
        const uint32_t instructionCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);
        const uint32_t mpgBytes = instructionCount * 8u;
        const uint32_t destAddr = static_cast<uint32_t>(imm) * 8u;
        uint32_t paySliceIdx = 0u, paySliceOff = 0u;
        stream.getLogicalPos(paySliceIdx, paySliceOff);

        bool canZeroCopyEa = false;
        uint64_t payloadEa = 0ull;
        if (paySliceIdx < stream.sliceCount)
        {
            const SpuSliceDesc &ps = stream.getSlice(paySliceIdx);
            const bool psInline = (ps.size & kSpuSliceFlagInline) != 0u;
            const uint32_t psLen = ps.size & kSpuSliceSizeMask;
            if (!psInline && paySliceOff + mpgBytes <= psLen)
            {
                canZeroCopyEa = true;
                payloadEa = ps.ea + paySliceOff;
            }
        }

        const uint8_t *const payload = stream.readPayload(mpgBytes);
        if (__builtin_expect(payload == nullptr, 0))
            return false;

        if (destAddr + mpgBytes <= kVuCodeLowCap)
        {
            if (lsBytesEqual(g_lsVuCodeLow + destAddr, payload, mpgBytes))
                return true;
            lsCopyBytes(g_lsVuCodeLow + destAddr, payload, mpgBytes);
            g_vuCodeLowDirty = true;
        }
        else if (destAddr >= 0x2000u && (destAddr - 0x2000u) + mpgBytes <= kVuCodeHighCap)
        {
            const uint32_t off = destAddr - 0x2000u;
            if (lsBytesEqual(g_lsVuCodeHigh + off, payload, mpgBytes))
                return true;
            lsCopyBytes(g_lsVuCodeHigh + off, payload, mpgBytes);
            g_vuCodeHighDirty = true;
        }
        else
        {
            if (destAddr < kVuCodeLowCap)
            {
                const uint32_t n = kVuCodeLowCap - destAddr;
                if (!lsBytesEqual(g_lsVuCodeLow + destAddr, payload, n))
                {
                    lsCopyBytes(g_lsVuCodeLow + destAddr, payload, n);
                    g_vuCodeLowDirty = true;
                }
            }
            if (destAddr >= 0x2000u && destAddr < (0x2000u + kVuCodeHighCap))
            {
                const uint32_t off = destAddr - 0x2000u;
                const uint32_t n = kVuCodeHighCap - off;
                if (!lsBytesEqual(g_lsVuCodeHigh + off, payload, n))
                {
                    lsCopyBytes(g_lsVuCodeHigh + off, payload, n);
                    g_vuCodeHighDirty = true;
                }
            }
            else if (destAddr < 0x2000u && (destAddr + mpgBytes) > 0x2000u)
            {
                const uint32_t skip = 0x2000u - destAddr;
                uint32_t n = mpgBytes - skip;
                if (n > kVuCodeHighCap)
                    n = kVuCodeHighCap;
                if (!lsBytesEqual(g_lsVuCodeHigh, payload + skip, n))
                {
                    lsCopyBytes(g_lsVuCodeHigh, payload + skip, n);
                    g_vuCodeHighDirty = true;
                }
            }
        }

        uint64_t isFromRing = 0ull;
        if (!canZeroCopyEa)
        {
            if (payload != g_lsSplitBuf)
                lsCopyBytes(g_lsSplitBuf, payload, mpgBytes);
            while ((g_mpgSeq - g_lsCons.ackedMpgSeq) >= kSpuMpgRingSlots)
                refreshConsumerState();
            const uint32_t ringSlot = g_mpgSeq & kSpuMpgRingMask;
            payloadEa = g_lsReq.mpgRingEa + static_cast<uint64_t>(ringSlot) * kSpuMpgSlotBytes;
            isFromRing = 1ull;
            const uint32_t dmaSize = (mpgBytes + 15u) & ~15u;
            mfc_put(g_lsSplitBuf, payloadEa, dmaSize, kTagCtrl, 0, 0);
            dmaWaitTag(kTagCtrl);
        }

        ++g_mpgSeq;
        SpuOutCmd mc{};
        mc.op    = kSpuCmdMpg;
        mc.arg0  = (static_cast<uint32_t>(num) << 16u) | static_cast<uint32_t>(imm);
        mc.arg1  = mpgBytes;
        mc.arg2  = g_mpgSeq;
        mc.u64_0 = payloadEa;
        mc.u64_1 = isFromRing;
        publishCmdOnly(mc);
        return true;
    }

    static bool processChain() noexcept
    {
        g_profSegStartDec  = readDec();
        g_profDmaWalkTicks = 0u;
        g_profInWaitTicks  = 0u;
        g_profOutWaitTicks = 0u;
        g_profUnpackTicks  = 0u;
        g_profDmaTagMisses = 0u;
        g_profSeekCount    = 0u;
        g_profDirectCount  = 0u;

        // Fetch SpuChainRequest and SpuConsumerState from XDR.
        mfc_get(&g_lsReq,  g_ctrlEa + offsetof(SpuControlBlock, request),  sizeof(SpuChainRequest),  kTagCtrl, 0, 0);
        mfc_get(&g_lsCons, g_ctrlEa + offsetof(SpuControlBlock, consumer), sizeof(SpuConsumerState), kTagCtrl, 0, 0);
        dmaWaitTag(kTagCtrl);

        // Fetch 16 KiB vuData and/or 5.6 KiB vuCode mirror ONLY when PPU dirtied them outside SPU.
        bool waitedSync = false;
        if ((g_lsReq.flags & kSpuReqFlagVuDataDirtyFromPpu) != 0u)
        {
            mfc_get(g_lsVuData, g_lsReq.vuDataEa, kSpuVu1DataSize, kTagCtrl, 0, 0);
            waitedSync = true;
        }
        if ((g_lsReq.flags & kSpuReqFlagVuCodeDirtyFromPpu) != 0u)
        {
            mfc_get(g_lsVuCodeLow,  g_lsReq.vuCodeEa,           kVuCodeLowCap,  kTagCtrl, 0, 0);
            mfc_get(g_lsVuCodeHigh, g_lsReq.vuCodeEa + 0x2000u, kVuCodeHighCap, kTagCtrl, 0, 0);
            waitedSync = true;
        }
        if (waitedSync)
            dmaWaitTag(kTagCtrl);

        if ((g_lsReq.flags & kSpuReqFlagVuDataDirtyFromPpu) != 0u)
            g_lsVuDataModified = false;
        g_vuCodeLowDirty      = false;
        g_vuCodeHighDirty     = false;
        g_lastDirectPrimVal   = 0xFFFFFFFFu;
        g_chainBatchesFlushed = 0u;

        g_lowOvrSlot  = g_lsReq.lowOvrSlot;
        g_lowLen      = g_lsReq.lowLen;
        g_highOvrSlot = g_lsReq.highOvrSlot;
        g_highLen     = g_lsReq.highLen;

        g_slotCalls[0] = g_slotCalls[1] = g_slotCalls[2] = g_slotCalls[3] = 0u;
        g_slotTicks[0] = g_slotTicks[1] = g_slotTicks[2] = g_slotTicks[3] = 0u;
        g_totalOvrKicks = 0u;

        // Pass 72: Reference g_lsReq.vif and g_lsReq.vu1 in-place instead of copying 736 bytes
        // onto the stack (eliminates 640B memcpy + 736B stack frame bloat on every chain!).
        // g_lsReq is only overwritten on rare handleVu1FallbackOnPpu, which reloads vu1 cleanly.
        SpuVifRegs &vif = g_lsReq.vif;
        SpuVu1Regs &vu1 = g_lsReq.vu1;
        g_maskCache.valid = 0u;

        uint32_t regCl    = vif.cycle & 0xFFu;
        uint32_t regWl    = (vif.cycle >> 8u) & 0xFFu;
        if (regCl == 0u) regCl = 1u;
        if (regWl == 0u) regWl = 1u;
        uint32_t regTops  = vif.tops & 0x3FFu;
        uint32_t regBase  = vif.base & 0x3FFu;
        uint32_t regOfst  = vif.ofst & 0x3FFu;
        uint32_t regItops = vif.itops & 0x3FFu;
        uint32_t regMode  = vif.mode & 3u;
        uint32_t regCycle = vif.cycle;
        uint32_t regStat  = vif.stat;
        uint32_t regCode  = vif.code;
        uint32_t regNum   = vif.num;
        // Pass frequently changed words by value so the dispatch loop can keep them in registers.
        auto syncVifToMem = [&](uint32_t code, uint32_t num, uint32_t stat) noexcept
        {
            vif.tops  = regTops;
            vif.base  = regBase;
            vif.ofst  = regOfst;
            vif.itops = regItops;
            vif.mode  = regMode;
            vif.cycle = regCycle;
            vif.stat  = stat;
            vif.code  = code;
            vif.num   = num;
        };

        const uint32_t nextVtxCap = (g_lsReq.vtxRingCap != 0u) ? g_lsReq.vtxRingCap : kSpuVtxRingCapacity;
        if (__builtin_expect(nextVtxCap != g_vtxRingCap, 0))
        {
            g_vtxRingCap  = nextVtxCap;
            g_vtxRingMask = nextVtxCap - 1u;
            g_vtxRingTail = g_lsCons.vtxConsumed;
        }

        g_dmaOutTagAddr    = 0u;
        g_dmaOutChcr       = 0u;
        g_dmaOutAsr0       = 0u;
        g_dmaOutAsr1       = 0u;
        g_dmaOutSpillCount = 0u;

        SliceStream stream;
        if ((g_lsReq.flags & kSpuReqFlagWalkDmaChain) != 0u)
            stream.initDmaWalk(g_lsReq);
        else
            stream.init(g_lsReq.slicesEa, g_lsReq.sliceCount);

        // Only the byte offset changes inside an entry. Synchronize it at stream calls.
        uint32_t cPos = stream.curPos;
        auto readPayloadLocal = [&](uint32_t totalBytes) noexcept __attribute__((always_inline)) -> const uint8_t *
        {
            if (__builtin_expect(totalBytes <= stream.curLen - cPos, 1))
            {
                const uint8_t *const p = stream.curPtr + cPos;
                cPos += totalBytes;
                return p;
            }
            stream.curPos = cPos;
            const uint8_t *const p = stream.readPayloadSlow(totalBytes);
            cPos = stream.curPos;
            return p;
        };

        // Pass 72: Keep VU1 override dispatch inside processChain() via inline fast-path so
        // 190k+ P04/P17/P14 calls/2s avoid an extra wrapper frame and run with minimal call latency.
        auto dispatchVu1OverrideFast = [&](int32_t slot, uint32_t &outFailReason) noexcept -> bool
        {
            const uint32_t pc = vu1.pc;
            if (__builtin_expect(slot == 0, 1))
            {
                if (__builtin_expect(pc == 0x00B8u || pc == 0x0520u, 1))
                    return runP04Draw<false>(vu1, g_lsVuData, outFailReason);
                if (pc == 0x0000u)
                    return runP04Init<false>(vu1, g_lsVuData);
                outFailReason = kFallbackUnknownPc;
                return false;
            }
            if (__builtin_expect(slot == 2, 1))
            {
                if (__builtin_expect(pc == 0x00C8u || pc == 0x0358u, 1))
                    return runP17Draw(vu1, g_lsVuData, outFailReason);
                if (pc == 0x0000u)
                    return runP17Init(vu1, g_lsVuData);
                outFailReason = kFallbackUnknownPc;
                return false;
            }
            return tryRunVu1OverrideOnSpu(slot, vu1, g_lsVuData, outFailReason);
        };

        while (true)
        {
            if (__builtin_expect(stream.curLen - cPos < 4u, 0))
            {
                if (cPos != stream.curLen || !stream.advanceEntry() || stream.curLen < 4u)
                    break;
                cPos = 0u;
            }
            const uint32_t cmdSliceIdx = stream.curSliceIdx;
            const uint32_t cmdSliceOff = stream.curSliceOff + cPos;
            const uint32_t cmd = leLoadU32(stream.curPtr + cPos);
            cPos += 4u;

            // Fast 4-word SIMD skip for consecutive 0x00000000 NOP runs inside the current entry.
            if (cmd == 0u)
            {
                regCode = 0u;
                regNum  = 0u;
                const uint8_t *p = stream.curPtr + cPos;
                uint32_t rem = stream.curLen - cPos;
                while (rem >= 16u)
                {
                    const vec_uint4 q = (vec_uint4)loadUnaligned16Ls(p);
                    if (spu_extract(spu_orx(q), 0) != 0u)
                        break;
                    p += 16u;
                    rem -= 16u;
                }
                while (rem >= 4u && loadRawU32(p) == 0u)
                {
                    p += 4u;
                    rem -= 4u;
                }
                cPos = stream.curLen - rem;
                continue;
            }

            const uint32_t opcode = (cmd >> 24u) & 0x7Fu;
            const uint16_t imm    = static_cast<uint16_t>(cmd & 0xFFFFu);
            const uint8_t  num    = static_cast<uint8_t>((cmd >> 16u) & 0xFFu);

            // A rejected command is replayed by the PPU with its original register state.
            auto abortCommand = [&, regCode, regNum, regStat, cmdSliceIdx, cmdSliceOff](uint32_t reason) noexcept
                __attribute__((always_inline))
            {
                syncVifToMem(regCode, regNum, regStat);
                return abortChainToPpu(stream, vif, vu1, cmdSliceIdx, cmdSliceOff, reason);
            };

            regCode = cmd;
            regNum  = num;
            regStat |= (cmd >> 20u) & (1u << 11u);

            // Contiguous, unmasked V4-32 has exactly 16 source bytes per vector.
            // Skip the general UNPACK format lookup, size calculation and dispatch here.
            if (__builtin_expect(opcode == 0x6Cu && regMode == 0u && regCl == regWl, 1))
            {
                const uint32_t count = num != 0u ? static_cast<uint32_t>(num) : 256u;
                const uint8_t *const payload = readPayloadLocal(count << 4u);
                if (__builtin_expect(payload == nullptr, 0))
                    return abortCommand(kFallbackTruncatedStream);
                const uint32_t flgMask = 0u - (static_cast<uint32_t>(imm) >> 15u);
                const uint32_t vuAddr = (static_cast<uint32_t>(imm) + (regTops & flgMask)) & 0x3FFu;
                g_lsVuDataModified = true;
                if (__builtin_expect(vuAddr + count <= kVu1Qwords, 1))
                    copyQwordsUnpack(g_lsVuData + (vuAddr << 4u), payload, count);
                else
                    copyQwordsUnpackWrapped(g_lsVuData, vuAddr, payload, count);
                continue;
            }

            if (opcode >= 0x60u)
            {
                const uint32_t writeVectorCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);
                uint32_t sourceVectorCount = writeVectorCount;
                if (__builtin_expect(regCl < regWl, 0))
                {
                    const uint32_t fullBlocks = writeVectorCount / regWl;
                    uint32_t rem = writeVectorCount % regWl;
                    if (rem > regCl)
                        rem = regCl;
                    sourceVectorCount = fullBlocks * regCl + rem;
                }
                const uint32_t bpv = kUnpackBytesPerVector[opcode & 0x0Fu];
                const uint32_t rawBytes = si_to_uint(si_mpyu(si_from_uint(sourceVectorCount), si_from_uint(bpv)));
                const uint32_t totalBytes = (rawBytes + 3u) & ~3u;
                const uint8_t *const payload = readPayloadLocal(totalBytes);
                if (__builtin_expect(payload == nullptr, 0))
                    return abortCommand(kFallbackTruncatedStream);
                const uint32_t flgMask = 0u - (static_cast<uint32_t>(imm) >> 15u);
                const uint32_t vuAddr  = (static_cast<uint32_t>(imm) + (regTops & flgMask)) & 0x3FFu;
                if (regMode == 0u && (regCl == regWl || regWl == 1u) && regCl >= regWl &&
                    (opcode == 0x6Cu || opcode == 0x6Eu || opcode == 0x65u || opcode == 0x6Du))
                {
                    const uint32_t stepVec = (regCl == regWl) ? 1u : regCl;
                    if (__builtin_expect(vuAddr + si_to_uint(si_mpyu(si_from_uint(writeVectorCount - 1u), si_from_uint(stepVec))) < kVu1Qwords, 1))
                    {
                        g_lsVuDataModified = true;
                        uint8_t *const dst = g_lsVuData + (vuAddr << 4u);
                        const uint32_t stepBytes = stepVec << 4u;
                        const bool zeroExt = (imm & 0x4000u) != 0u;
                        if (opcode == 0x6Cu)
                            copyQwordsUnpackStrided(dst, payload, writeVectorCount, stepBytes);
                        else if (opcode == 0x6Du)
                            unpackV4_16_Fast(dst, payload, writeVectorCount, stepBytes, zeroExt);
                        else
                            unpackV4_8_or_V2_16_Fast(dst, payload, writeVectorCount, stepBytes, opcode == 0x6Eu, zeroExt);
                    }
                    else
                    {
                        const bool sampleUnp = ((g_profUnpackSample++ & 15u) == 0u);
                        const uint32_t u0 = sampleUnp ? readDec() : 0u;
                        executeVif1UnpackSpu(g_lsVuData, vuAddr, payload, opcode, imm,
                                             writeVectorCount, sourceVectorCount, regCl, regWl, vif);
                        if (__builtin_expect(sampleUnp, 0))
                            g_profUnpackTicks += (u0 - readDec()) * 16u;
                    }
                }
                else
                {
                    const bool sampleUnp = ((g_profUnpackSample++ & 15u) == 0u);
                    const uint32_t u0 = sampleUnp ? readDec() : 0u;
                    executeVif1UnpackSpu(g_lsVuData, vuAddr, payload, opcode, imm,
                                         writeVectorCount, sourceVectorCount, regCl, regWl, vif);
                    if (__builtin_expect(sampleUnp, 0))
                        g_profUnpackTicks += (u0 - readDec()) * 16u;
                }
                continue;
            }

            if (opcode == VIF_NOP)
                continue;

            switch (opcode)
            {
            case VIF_STCYCL:
                regCycle = imm;
                regCl = imm & 0xFFu;
                regWl = (imm >> 8u) & 0xFFu;
                regCl += (regCl == 0u);
                regWl += (regWl == 0u);
                break;

            case VIF_OFFSET:
                regOfst = imm & 0x3FFu;
                regTops = regBase;
                regStat &= ~(1u << 7u); // clear DBF
                break;

            case VIF_BASE:
                regBase = imm & 0x3FFu;
                break;

            case VIF_ITOP:
                regItops = imm & 0x3FFu;
                break;

            case VIF_STMOD:
                regMode  = imm & 3u;
                vif.mode = regMode;
                break;

            case VIF_MSKPATH3:
            {
                SpuOutCmd c{};
                c.op   = kSpuCmdMskPath3;
                c.arg0 = imm;
                publishCmdOnly(c);
                break;
            }

            case VIF_MARK:
                vif.mark = imm;
                regStat |= (1u << 6u);
                break;

            case VIF_FLUSHE:
            case VIF_FLUSH:
            case VIF_FLUSHA:
                break;

            case VIF_MSCAL:
            case VIF_MSCALF:
            case VIF_MSCNT:
            {
                const bool isMscnt     = (opcode == VIF_MSCNT);
                const uint32_t runTop  = regTops;
                const uint32_t runItop = regItops;
                vif.top  = runTop;
                vif.itop = runItop;

                const uint32_t dbfMask = 0u - ((regStat >> 7u) & 1u);
                regTops = (regBase + (regOfst & ~dbfMask)) & 0x3FFu;
                regStat ^= (1u << 7u);

                const uint32_t startPC = isMscnt ? vu1.pc : ((static_cast<uint32_t>(imm) * 8u) & 0x3FF8u);
                if (startPC < 0x2000u)
                {
                    if (__builtin_expect(g_vuCodeLowDirty, 0))
                        refreshVuCodeLowOnSpu();
                }
                else
                {
                    if (__builtin_expect(g_vuCodeHighDirty, 0))
                        refreshVuCodeHighOnSpu();
                }

                const int32_t ovrSlot =
                    (startPC < 0x2000u)
                        ? ((startPC < g_lowLen) ? g_lowOvrSlot : -1)
                        : (((startPC - 0x2000u) < g_highLen) ? g_highOvrSlot : -1);

                uint32_t failReason = kFallbackNoOvrSlot;
                bool handled = false;
                if (__builtin_expect(ovrSlot >= 0, 1))
                {
                    const uint32_t prevPc     = vu1.pc;
                    const uint32_t prevTop    = vu1.top;
                    const uint32_t prevItop   = vu1.itop;
                    const uint64_t prevCycles = vu1.cycles;

                    vu1.pc   = startPC;
                    vu1.top  = runTop;
                    vu1.itop = runItop;
                    if (!isMscnt)
                        vu1.cycles += 64u; // kVu0LeanCycleGap

                    const bool sampleDec = ((g_slotCalls[ovrSlot] & 15u) == 0u);
                    const uint32_t dec0 = sampleDec ? readDec() : 0u;
                    handled = dispatchVu1OverrideFast(ovrSlot, failReason);
                    if (__builtin_expect(handled, 1))
                    {
                        if (__builtin_expect(sampleDec, 0))
                        {
                            const uint32_t dec1 = readDec();
                            g_slotTicks[ovrSlot] += static_cast<uint64_t>(dec0 - dec1) * 16u;
                        }
                        g_slotCalls[ovrSlot] += 1u;
                        g_totalOvrKicks += 1u;
                    }
                    else
                    {
                        vu1.pc     = prevPc;
                        vu1.top    = prevTop;
                        vu1.itop   = prevItop;
                        vu1.cycles = prevCycles;
                    }
                }

                if (__builtin_expect(!handled, 0))
                {
                    stream.curPos = cPos;
                    syncVifToMem(regCode, regNum, regStat);
                    const int32_t rc = handleVu1FallbackOnPpu(stream, vif, vu1, isMscnt, imm, runTop, runItop, failReason);
                    if (rc <= 0)
                        return rc == 0;
                }
                break;
            }

            case VIF_STMASK:
            {
                const uint8_t *const payload = readPayloadLocal(4u);
                if (__builtin_expect(payload == nullptr, 0))
                    return abortCommand(kFallbackTruncatedStream);
                const uint32_t newMask = leLoadU32(payload);
                if (newMask != vif.mask)
                {
                    vif.mask = newMask;
                    g_maskCache.valid = 0u;
                }
                break;
            }

            case VIF_STROW:
            case VIF_STCOL:
            {
                const uint8_t *const payload = readPayloadLocal(16u);
                if (__builtin_expect(payload == nullptr, 0))
                    return abortCommand(kFallbackTruncatedStream);
                const vec_uchar16 raw = loadUnaligned16Ls(payload);
                const vec_uint4 value = (vec_uint4)spu_shuffle(raw, raw, kSwap32);
                static_assert((offsetof(SpuVifRegs, row) | offsetof(SpuVifRegs, col)) % 16u == 0u);
                void *const dst = __builtin_assume_aligned(opcode == VIF_STROW ? vif.row : vif.col, 16);
                vec_uint4 previous;
                __builtin_memcpy(&previous, dst, sizeof(previous));
                if (!vecEq128(value, previous))
                {
                    __builtin_memcpy(dst, &value, sizeof(value));
                    g_maskCache.valid = 0u;
                }
                break;
            }

            case VIF_MPG:
            {
                stream.curPos = cPos;
                const bool ok = handleVifMpgSpu(stream, num, imm);
                cPos = stream.curPos;
                if (__builtin_expect(!ok, 0))
                    return abortCommand(kFallbackTruncatedStream);
                break;
            }

            case VIF_DIRECT:
            case VIF_DIRECTHL:
            {
                ++g_profDirectCount;
                const uint32_t qwCount = imm ? static_cast<uint32_t>(imm) : 65536u;
                const uint32_t directBytes = qwCount * 16u;
                uint64_t payloadEa;
                uint32_t paySliceIdx, paySliceOff;
                bool needsSkip = false;
                // DIRECT is at least 16 bytes, so a fitting payload cannot be inline (<= 8 bytes).
                if (directBytes <= stream.curLen - cPos)
                {
                    payloadEa = g_batchSource[stream.curSlot].data[stream.curEntryIdx] + cPos;
                    cPos += directBytes;
                }
                else if (cPos == stream.curLen && stream.consumeSkippedDirect(directBytes, payloadEa))
                {
                    cPos = 0u;
                }
                else
                {
                    stream.curPos = cPos;
                    stream.getLogicalPos(paySliceIdx, paySliceOff);
                    if (paySliceIdx >= stream.sliceCount)
                        return abortCommand(kFallbackSplitDirect);
                    const SpuSliceDesc &ps = stream.getSlice(paySliceIdx);
                    if ((ps.size & kSpuSliceFlagInline) != 0u || paySliceOff + directBytes > (ps.size & kSpuSliceSizeMask))
                        return abortCommand(kFallbackSplitDirect);
                    payloadEa = ps.ea + paySliceOff;
                    needsSkip = true;
                }

                g_lastDirectPrimVal = 0xFFFFFFFFu;
                publishCmdOnly({kSpuCmdDirectGifEa, directBytes, opcode & 1u, 0u, payloadEa, 0ull});
                // Keep small GS register writes batched with adjacent DirectRsxTris.
                if (g_outBatchVtxCount != 0u && directBytes >= 256u)
                    flushOutBatch(false);
                if (__builtin_expect(needsSkip, 0))
                {
                    stream.skipDirectPayload(paySliceIdx, paySliceOff, directBytes);
                    cPos = stream.curPos;
                }
                break;
            }

            default:
                break;
            }
        }

        syncVifToMem(regCode, regNum, regStat);
        stream.finish();
        if (stream.dmaWalk)
            stream.writeFinalDmaRegs();

        const bool writeVuBack = g_lsVuDataModified && ((g_lsReq.flags & kSpuReqFlagSyncVuDataOnDone) != 0u);

        SpuOutCmd done{};
        done.op    = kSpuCmdChainDone;
        done.arg0  = g_lsReq.chainSeq;
        done.arg1  = g_totalOvrKicks;
        done.arg2  = writeVuBack ? 1u : (g_lsVuDataModified ? 2u : 0u);
        done.u64_0 = 0ull;
        done.u64_1 = 0ull;
        syncOutStateAndPublish(vif, vu1, writeVuBack, done, /*setChainSeqDone=*/true);
        return true;
    }

} // namespace

// Note: Cell SPU crt1.o passes sysSpuThreadArgument {arg0, arg1, arg2} in $3, $4, $5!
int main(uint64_t arg0, uint64_t arg1, uint64_t /*arg2*/)
{
    g_ctrlEa = arg0;
    g_idleSpinTicks = static_cast<uint32_t>(arg1);

    // Start free-running decrementer (no interrupt event enabled) for per-slot profiling ticks & idle spin.
    spu_write_decrementer(0xFFFFFFFFu);

    std::memset(&g_lsProd, 0, sizeof(g_lsProd));
    g_lsProd.readyMagic = 0x53505531u; // 'SPU1'
    mfc_put(&g_lsProd, g_ctrlEa + offsetof(SpuControlBlock, producer), sizeof(SpuProducerState), kTagOut0, 0, 0);
    dmaWaitTag(kTagOut0);

    for (;;)
    {
        const uint32_t sig = waitSignal1();
        if (__builtin_expect(sig == kSpuSigStartChain, 1))
        {
            if (!processChain())
                break;
        }
        else if (sig == kSpuSigSyncVuData)
        {
            dmaWaitMask((1u << kTagOut0) | (1u << kTagOut1));
            mfc_get(&g_lsReq, g_ctrlEa + offsetof(SpuControlBlock, request), sizeof(SpuChainRequest), kTagCtrl, 0, 0);
            dmaWaitTag(kTagCtrl);
            if (g_lsVuDataModified && g_lsReq.vuDataEa != 0ull)
            {
                mfc_put(g_lsVuData, g_lsReq.vuDataEa, kSpuVu1DataSize, kTagOut0, 0, 0);
                g_lsVuDataModified = false;
            }
            ++g_lsProd.syncSeqAck;
            mfc_putf(&g_lsProd, g_ctrlEa + offsetof(SpuControlBlock, producer), sizeof(SpuProducerState), kTagOut0, 0, 0);
            dmaWaitTag(kTagOut0);
        }
        else if (sig == kSpuSigShutdown)
        {
            break;
        }
    }

    spu_thread_exit(0);
    return 0;
}
