// Shared PPU <-> SPU (Cell SPE 0) Streaming VIF1 + 4-VU1-Override Offload ABI.
//
// Compiled on BOTH:
//   - Cell PPU (powerpc64-ps3-elf, LP64, Big-Endian)
//   - Cell SPU (spu-elf, ILP32, Big-Endian)
//
// STRICT ABI RULES:
//   - ZERO pointers, size_t, or bool in shared structs (only fixed-width types).
//   - Every DMA-transferred struct is 128-byte aligned and a multiple of 16 bytes
//     (<= 16384 bytes per MFC transfer).
//   - Producer-owned and consumer-owned control lines live on SEPARATE 128-byte
//     cache lines to avoid PPU/SPU false sharing on the Cell EIB.

#ifndef PS3_SPU_VIF_VU1_SHARED_H
#define PS3_SPU_VIF_VU1_SHARED_H

#include <cstddef>
#include <cstdint>

namespace ps3::spu
{
    constexpr uint32_t kSpuAbiVersion = 1u;

    // Output ring sizing (in 128-byte aligned XDR memory):
    //   - Command ring: 4096 * 32 B = 128 KiB
    //   - Vertex ring : 16384 * 32 B = 512 KiB (fits PPU 512 KiB L2; strips never split across wrap!)
    //   - Split MPG staging ring: 8 * 2048 B = 16 KiB (only for cross-slice / inline MPG)
    constexpr uint32_t kSpuCmdRingCapacity = 4096u;
    constexpr uint32_t kSpuCmdRingMask = kSpuCmdRingCapacity - 1u;

    constexpr uint32_t kSpuVtxRingCapacity = 16384u;
    constexpr uint32_t kSpuVtxRingMask = kSpuVtxRingCapacity - 1u;

    constexpr uint32_t kSpuMpgRingSlots = 8u;
    constexpr uint32_t kSpuMpgRingMask = kSpuMpgRingSlots - 1u;
    constexpr uint32_t kSpuMpgSlotBytes = 2048u;

    constexpr uint32_t kSpuVu1DataSize = 16384u; // 16 KiB VU1 data memory

    // Signal values written to SPU Signal Notification Register 1 (overwrite mode).
    enum SpuSignalCmd : uint32_t
    {
        kSpuSigStartChain = 1u,
        kSpuSigResumeAfterFallback = 2u,
        kSpuSigAbortChain = 3u,
        kSpuSigSyncVuData = 4u,
        kSpuSigSpillAndAbort = 5u,
        kSpuSigShutdown = 0xDEAD0001u,
    };

    // Request flags in SpuChainRequest::flags.
    constexpr uint32_t kSpuReqFlagVuDataDirtyFromPpu = 1u << 0;
    constexpr uint32_t kSpuReqFlagSyncVuDataOnDone   = 1u << 1;
    constexpr uint32_t kSpuReqFlagVuCodeDirtyFromPpu = 1u << 2;
    constexpr uint32_t kSpuReqFlagWalkDmaChain       = 1u << 3; // SPE 0 walks VIF1 DMA chain directly from RDRAM
    constexpr uint32_t kSpuReqFlagDirectRsxVtx       = 1u << 4; // SPE 0 expands TRI/TRISTRIP/TRIFAN into RSX-ready tris

    // Packed flag bits in kSpuCmdDirectRsxTris::arg2 (low 16 bits = total vtx ring slots consumed).
    constexpr uint32_t kRsxTriSlotsMask       = 0x0000FFFFu;
    constexpr uint32_t kRsxTriFlagHasLowAlpha = 1u << 16;
    constexpr uint32_t kRsxTriFlagHasTail     = 1u << 17; // 2 raw tail SpuDirectVerts stored in tailRing[cmdSlot][0..1]
    constexpr uint32_t kRsxTriFlagLastChunk   = 1u << 18; // Final chunk of the VU1 strip/fan kick

    // Flag bit in SpuSliceDesc::size indicating 0..8 raw bytes are inlined directly in SpuSliceDesc::ea.
    // ENDIANNESS NOTE: Both Cell PPU (powerpc64-ps3-elf) and Cell SPU (spu-elf) are Big-Endian.
    // Copying raw bytes via `memcpy(&desc.ea, ptr, size)` on BE PPU places byte 0 at offset 0 of
    // `desc.ea` in XDR, and reading `reinterpret_cast<const uint8_t*>(&desc.ea)` on BE SPU sees
    // the exact same bytes [0..size-1] in identical byte order (zero endian swap!).
    constexpr uint32_t kSpuSliceFlagInline = 0x80000000u;
    constexpr uint32_t kSpuSliceSizeMask   = 0x00FFFFFFu;

    // Bit-exact match to Vu1DirectVert in gs_frontend.h (32 bytes, 16-byte aligned, host Big-Endian).
    struct alignas(16) SpuDirectVert
    {
        float x;
        float y;
        float z;
        float q;
        float s;
        float t;
        uint8_t r;
        uint8_t g;
        uint8_t b;
        uint8_t a;
        uint8_t fog;
        uint8_t adc;
        uint8_t pad0;
        uint8_t pad1;
    };
    static_assert(sizeof(SpuDirectVert) == 32u, "SpuDirectVert must be 32 bytes");
    static_assert(alignof(SpuDirectVert) == 16u, "SpuDirectVert must be 16-byte aligned");
    static_assert(offsetof(SpuDirectVert, x) == 0u);
    static_assert(offsetof(SpuDirectVert, y) == 4u);
    static_assert(offsetof(SpuDirectVert, z) == 8u);
    static_assert(offsetof(SpuDirectVert, q) == 12u);
    static_assert(offsetof(SpuDirectVert, s) == 16u);
    static_assert(offsetof(SpuDirectVert, t) == 20u);
    static_assert(offsetof(SpuDirectVert, r) == 24u);
    static_assert(offsetof(SpuDirectVert, g) == 25u);
    static_assert(offsetof(SpuDirectVert, b) == 26u);
    static_assert(offsetof(SpuDirectVert, a) == 27u);
    static_assert(offsetof(SpuDirectVert, fog) == 28u);
    static_assert(offsetof(SpuDirectVert, adc) == 29u);
    static_assert(offsetof(SpuDirectVert, pad0) == 30u);
    static_assert(offsetof(SpuDirectVert, pad1) == 31u);

    // One DMA slice descriptor passed from PPU to SPU.
    struct alignas(16) SpuSliceDesc
    {
        uint64_t ea;   // XDR EA of slice data, OR raw 1..8 bytes when (size & kSpuSliceFlagInline) != 0
        uint32_t size; // Low 24 bits = byte length; bit 31 = kSpuSliceFlagInline
        uint32_t pad;
    };
    static_assert(sizeof(SpuSliceDesc) == 16u, "SpuSliceDesc must be 16 bytes");
    static_assert(offsetof(SpuSliceDesc, ea) == 0u, "SpuSliceDesc::ea must be at offset 0");

    // Flat POD copy of VIFRegisters (matches ps2_memory.h VIFRegisters field-for-field, 96 bytes).
    struct alignas(16) SpuVifRegs
    {
        uint32_t stat;
        uint32_t fbrst;
        uint32_t err;
        uint32_t mark;
        uint32_t cycle;
        uint32_t mode;
        uint32_t num;
        uint32_t mask;
        uint32_t code;
        uint32_t itops;
        uint32_t base;
        uint32_t ofst;
        uint32_t tops;
        uint32_t itop;
        uint32_t top;
        uint32_t pad0;
        uint32_t row[4];
        uint32_t col[4];
    };
    static_assert(sizeof(SpuVifRegs) == 96u, "SpuVifRegs must be 96 bytes");

    // Flat POD copy of the VU1 architectural registers needed by the 4 overrides & fallback sync.
    // 16-byte aligned throughout so SPU can load/store vf[0..31] in single aligned qword ops.
    struct alignas(16) SpuVu1Regs
    {
        float vf[32][4];  // 512 B (offset 0)
        int32_t vi[16];   //  64 B (offset 512)
        float acc[4];     //  16 B (offset 576)
        float q;          //   4 B (offset 592)
        float p;          //   4 B (offset 596)
        float i;          //   4 B (offset 600)
        uint32_t r;       //   4 B (offset 604)
        uint32_t pc;      //   4 B (offset 608)
        uint32_t mac;     //   4 B (offset 612)
        uint32_t clip;    //   4 B (offset 616)
        uint32_t status;  //   4 B (offset 620)
        uint32_t top;     //   4 B (offset 624)
        uint32_t itop;    //   4 B (offset 628)
        uint64_t cycles;  //   8 B (offset 632)
    };
    static_assert(sizeof(SpuVu1Regs) == 640u, "SpuVu1Regs must be 640 bytes");

    // Output ring command opcodes (SPU -> PPU).
    enum SpuOutCmdOp : uint32_t
    {
        kSpuCmdNop          = 0u,
        // Direct Vu1DirectVert strip/fan written contiguously in vtxRing[arg1 .. arg1+arg0-1].
        //   arg0 = vertCount, arg1 = vtxStartSlot, arg2 = outBase (for cold PACKED fallback)
        //   u64_0 = tagLo, u64_1 = tagHi
        kSpuCmdDirectStrip  = 1u,
        // Contiguous Path2 DIRECT / DIRECTHL packet residing directly in original RDRAM slice.
        //   arg0 = byteLen (qwCount * 16), arg1 = isDirectHl (0 or 1), arg2 = 0
        //   u64_0 = payloadEa, u64_1 = 0
        kSpuCmdDirectGifEa  = 2u,
        // VIF_MSKPATH3 command in exact stream order.
        //   arg0 = imm (bit 15 = mask enable)
        kSpuCmdMskPath3     = 3u,
        // VIF_MPG microcode upload handled asynchronously by PPU; SPU syncs before next MSCAL/MSCNT.
        //   arg0 = (uint32_t(num) << 16) | uint32_t(imm), arg1 = mpgBytes, arg2 = mpgSeq
        //   u64_0 = payloadEa (direct RDRAM EA if contiguous, or mpgRing slot EA if split)
        //   u64_1 = isFromMpgRing (0 or 1)
        kSpuCmdMpg          = 4u,
        // Single non-override or non-direct MSCAL/MSCALF/MSCNT fallback (SPU synced vuData + regs & paused).
        //   arg0 = startPC, arg1 = isMscnt (0 or 1), arg2 = runTop | (runItop << 16)
        //   u64_0 = fallbackReason, u64_1 = 0
        kSpuCmdFallbackVu1  = 5u,
        // Remaining stream fallback from {sliceIdx, byteOffset} (e.g. split DIRECT across slices).
        // SPU synced vuData + regs BEFORE this command and paused awaiting kSpuSigAbortChain.
        //   arg0 = sliceIdx, arg1 = byteOffsetInSlice, arg2 = fallbackReason
        kSpuCmdFallbackRest = 6u,
        // Entire VIF1 chain finished cleanly on SPU (SPU synced regs + stats + vuData if modified).
        //   arg0 = chainSeq, arg1 = vu1OvrKicksExecuted, arg2 = vuDataSyncedBack (0 or 1)
        kSpuCmdChainDone    = 7u,
        // Pre-expanded RSX triangles written directly into RSX-mapped vtxRing[arg1 .. arg1+arg0-1].
        //   arg0 = triVertCount (multiple of 3), arg1 = vtxStartSlot,
        //   arg2 = ringSlotsUsed | kRsxTriFlag* (optional 2 raw tail SpuDirectVerts at arg1+arg0)
        //   u64_0 = tagLo, u64_1 = tagHi
        kSpuCmdDirectRsxTris = 8u,
    };

    enum SpuFallbackReason : uint32_t
    {
        kFallbackNone            = 0u,
        kFallbackNoOvrSlot       = 1u,
        kFallbackUnknownPc       = 2u,
        kFallbackVertCountBounds = 3u,
        kFallbackNonDirect       = 4u,
        kFallbackSplitDirect     = 5u,
        kFallbackTruncatedStream = 6u,
        kFallbackMpgOverflow     = 7u,
    };

    struct alignas(16) SpuOutCmd
    {
        uint32_t op;
        uint32_t arg0;
        uint32_t arg1;
        uint32_t arg2;
        uint64_t u64_0;
        uint64_t u64_1;
    };
    static_assert(sizeof(SpuOutCmd) == 32u, "SpuOutCmd must be 32 bytes");

    // Cache line 0 (128 B): written ONLY by SPU (via fenced mfc_putf), read by PPU.
    struct alignas(128) SpuProducerState
    {
        uint32_t cmdWriteIdx;   // Monotonic command write index (ring slot = idx & kSpuCmdRingMask)
        uint32_t chainSeqDone;  // Last completed chain sequence number
        uint32_t readyMagic;    // Set to 0x53505531 ('SPU1') once worker loop enters wait
        uint32_t lastError;     // 0 on normal operation
        uint32_t syncSeqAck;    // Ack for kSpuSigSyncVuData
        uint32_t pad[27];
    };
    static_assert(sizeof(SpuProducerState) == 128u, "SpuProducerState must be 128 bytes");

    // Cache line 1 (128 B): written ONLY by PPU, read by SPU when freeing ring space / syncing MPG.
    struct alignas(128) SpuConsumerState
    {
        uint32_t cmdReadIdx;    // Monotonic command read index consumed by PPU
        uint32_t vtxConsumed;   // Monotonic vertex slot index consumed by PPU
        uint32_t ackedMpgSeq;   // Highest kSpuCmdMpg sequence processed by PPU
        int32_t  lowOvrSlot;    // Refreshed low-bank override slot (-1..3) after ackedMpgSeq
        uint32_t lowLen;        // Refreshed low-bank program byte length
        int32_t  highOvrSlot;   // Refreshed high-bank override slot (-1..3) after ackedMpgSeq
        uint32_t highLen;       // Refreshed high-bank program byte length
        uint32_t pad[25];
    };
    static_assert(sizeof(SpuConsumerState) == 128u, "SpuConsumerState must be 128 bytes");

    // PPU -> SPU chain request & resume state block (896 bytes, 128-byte aligned).
    // Written by PPU BEFORE signaling kSpuSigStartChain or kSpuSigResumeAfterFallback.
    struct alignas(128) SpuChainRequest
    {
        uint64_t slicesEa;       // XDR EA of SpuSliceDesc array
        uint64_t vuDataEa;       // XDR EA of PS2Memory::m_vu1Data (16 KiB, 16B aligned)
        uint64_t cmdRingEa;      // XDR EA of SpuOutCmd[kSpuCmdRingCapacity]
        uint64_t vtxRingEa;      // XDR EA of SpuDirectVert[kSpuVtxRingCapacity]
        uint64_t mpgRingEa;      // XDR EA of uint8_t[kSpuMpgRingSlots * kSpuMpgSlotBytes]
        uint32_t sliceCount;     // Number of slices in this chain
        uint32_t chainSeq;       // Monotonic chain sequence number
        uint32_t flags;          // kSpuReqFlag*
        int32_t  lowOvrSlot;     // Initial low-bank override slot (-1..3)
        uint32_t lowLen;         // Initial low-bank program byte length
        int32_t  highOvrSlot;    // Initial high-bank override slot (-1..3)
        uint32_t highLen;        // Initial high-bank program byte length
        uint32_t vtxRingCap;     // Power-of-2 capacity of vtxRingEa (0 -> kSpuVtxRingCapacity)
        uint64_t padAlign;       // Explicit 16-byte alignment before SpuVifRegs (offset 80)
        SpuVifRegs vif;          // 96 B (offset 80)
        SpuVu1Regs vu1;          // 640 B (offset 176)
        uint64_t vuCodeEa;       // XDR EA of PS2Memory::m_vu1Code (16 KiB, 16B aligned, offset 816)
        uint64_t rdramEa;        // XDR EA of PS2Memory::m_rdram (32 MiB, 16B aligned, offset 824)
        uint64_t sprEa;          // XDR EA of PS2Memory::m_scratchpad (16 KiB, offset 832)
        uint32_t dmaTagAddr;     // Initial VIF1 D1_TADR (when kSpuReqFlagWalkDmaChain is set)
        uint32_t dmaChcr;        // Initial VIF1 D1_CHCR
        uint32_t dmaAsr0;        // Initial VIF1 D1_ASR0
        uint32_t dmaAsr1;        // Initial VIF1 D1_ASR1
        uint64_t tailRingEa;     // XDR EA of SpuDirectVert[kSpuCmdRingCapacity * 2] (offset 856)
        uint8_t  padTail[32];    // Pad to 896 bytes (7 * 128 B)
    };
    static_assert(offsetof(SpuChainRequest, vif) == 80u, "SpuChainRequest::vif offset");
    static_assert(offsetof(SpuChainRequest, vu1) == 176u, "SpuChainRequest::vu1 offset");
    static_assert(offsetof(SpuChainRequest, vuCodeEa) == 816u, "SpuChainRequest::vuCodeEa offset");
    static_assert(offsetof(SpuChainRequest, rdramEa) == 824u, "SpuChainRequest::rdramEa offset");
    static_assert(offsetof(SpuChainRequest, tailRingEa) == 856u, "SpuChainRequest::tailRingEa offset");
    static_assert(sizeof(SpuChainRequest) == 896u, "SpuChainRequest must be 896 bytes");

    // SPU -> PPU state sync & profiling block (896 bytes, 128-byte aligned).
    // Written by SPU BEFORE publishing kSpuCmdFallbackVu1 / kSpuCmdFallbackRest / kSpuCmdChainDone.
    struct alignas(128) SpuSyncOut
    {
        SpuVifRegs vif;          // 96 B
        SpuVu1Regs vu1;          // 640 B
        uint64_t slotCalls[4];   // 32 B (per-override call count in this segment)
        uint64_t slotTicks[4];   // 32 B (per-override SPU decrementer ticks in this segment)
        uint32_t totalOvrKicks;  //  4 B
        uint32_t vuDataWritten;  //  4 B (1 if SPU wrote ls_vuData -> XDR before this sync)
        uint32_t dmaTagAddr;     //  4 B (final VIF1 D1_TADR after DMA walk)
        uint32_t dmaChcr;        //  4 B (final VIF1 D1_CHCR after DMA walk)
        uint32_t dmaAsr0;        //  4 B (final VIF1 D1_ASR0 after DMA walk)
        uint32_t dmaAsr1;        //  4 B (final VIF1 D1_ASR1 after DMA walk)
        uint32_t fallbackSpillCount; // 4 B (spilled SpuSliceDescs in slicesEa on DMA-walk fallback)
        uint32_t profTotalTicks;     // 4 B (SPE 0 active decrementer ticks in this segment)
        uint32_t profDmaWalkTicks;   // 4 B (ticks spent in generateDmaWindowsThrough)
        uint32_t profInWaitTicks;    // 4 B (ticks waiting on input MFC batch DMAs)
        uint32_t profOutWaitTicks;   // 4 B (ticks waiting on output MFC DMAs / cmd ring)
        uint32_t profUnpackTicks;    // 4 B (1-in-16 sampled ticks in executeVif1UnpackSpu)
        uint32_t profDmaTagMisses;   // 4 B (readDmaTag16 cache misses)
        uint32_t profSeekCount;      // 4 B (SliceStream::seekTo calls)
        uint32_t profDirectCount;    // 4 B (VIF_DIRECT / VIF_DIRECTHL packets)
        uint32_t pad[9];             // 36 B -> total 896 B
    };
    static_assert(sizeof(SpuSyncOut) == 896u, "SpuSyncOut must be 896 bytes");

    // Top-level shared control block in 128-byte aligned XDR (2048 bytes total).
    // Its EA is passed to the SPU thread in sysSpuThreadArgument::arg0!
    struct alignas(128) SpuControlBlock
    {
        SpuProducerState producer; // offset    0 (128 B)
        SpuConsumerState consumer; // offset  128 (128 B)
        SpuChainRequest  request;  // offset  256 (896 B)
        SpuSyncOut       syncOut;  // offset 1152 (896 B)
    };
    static_assert(sizeof(SpuControlBlock) == 2048u, "SpuControlBlock must be 2048 bytes");
    static_assert(offsetof(SpuControlBlock, producer) == 0u);
    static_assert(offsetof(SpuControlBlock, consumer) == 128u);
    static_assert(offsetof(SpuControlBlock, request)  == 256u);
    static_assert(offsetof(SpuControlBlock, syncOut)  == 1152u);

} // namespace ps3::spu

#endif // PS3_SPU_VIF_VU1_SHARED_H
