// Shared PPU <-> SPU (Cell SPE 2) IOP MIPS-I R3000A Offload Engine ABI.
//
// Compiled on BOTH:
//   - Cell PPU (powerpc64-ps3-elf, LP64, Big-Endian)
//   - Cell SPU (spu-elf, ILP32, Big-Endian)
//
// STRICT ABI RULES:
//   - ZERO pointers, size_t, or bool in shared structs (only fixed-width types).
//   - Every DMA-transferred struct is 128-byte aligned and a multiple of 128 bytes.
//   - PPU-written (req) and SPU-written (reply) live on SEPARATE 128-byte cache lines.

#ifndef PS3_SPU_IOP_SHARED_H
#define PS3_SPU_IOP_SHARED_H

#include <cstddef>
#include <cstdint>

namespace ps3::spu
{
    constexpr uint32_t kIopSpuAbiVersion     = 1u;
    constexpr uint32_t kIopSpuReadyMagic     = 0x494F5032u; // 'IOP2'

    constexpr uint32_t kIopSpuRamSize        = 2u * 1024u * 1024u; // 2 MiB IOP RAM
    constexpr uint32_t kIopSpuScratchBase    = 0x1F800000u;
    constexpr uint32_t kIopSpuScratchSize    = 0x400u;             // 1 KiB IOP scratchpad
    constexpr uint32_t kIopSpuSpu2Base       = 0x1F900000u;
    constexpr uint32_t kIopSpuSpu2End        = 0x1F900800u;

    constexpr uint32_t kIopSpuThreadSentinel = 0x1FFFFF00u;
    constexpr uint32_t kIopSpuCallSentinel   = 0x1FFFFF04u;

    constexpr uint32_t kIopSpuFastImportCap  = 256u;
    constexpr uint32_t kIopSpuMmioBufCap     = 64u;
    constexpr uint8_t  kIopSpuEventPort      = 2u; // SPU event port 0..63 (avoids port 1 printf)

    // SPU Signal Notification Register 1 commands (SPU_SIGNAL1_OVERWRITE).
    enum SpuIopSignalCmd : uint32_t
    {
        kIopSpuSigCmd      = 1u,
        kIopSpuSigShutdown = 0xDEAD0003u,
    };

    // Event data0 codes sent from SPE 2 -> PPU via spu_thread_send_event.
    enum SpuIopEventType : uint32_t
    {
        kIopSpuEvtReady = 1u,
        kIopSpuEvtDone  = 2u,
    };

    // Request command opcodes (PPU -> SPE 2).
    enum SpuIopCmd : uint32_t
    {
        kIopSpuCmdExecSlice          = 1u,
        kIopSpuCmdFlushDirty         = 2u,
        kIopSpuCmdInvalidateDcache   = 3u,
        kIopSpuCmdFlushAndInvalidate = 4u,
        kIopSpuCmdUpdateRamEa        = 5u,
    };

    // Bitmask flags in SpuIopRequest::flags.
    constexpr uint32_t kIopSpuFlagCheckIntrEnableBreak = 1u << 0;
    constexpr uint32_t kIopSpuFlagCriHleEnabled        = 1u << 1;
    constexpr uint32_t kIopSpuFlagSyncScratchIn        = 1u << 2;
    constexpr uint32_t kIopSpuFlagSyncFastImports      = 1u << 3;
    constexpr uint32_t kIopSpuFlagSpu2DmaProgressOn    = 1u << 4;
    constexpr uint32_t kIopSpuFlagInvalidateIcache     = 1u << 5;

    // Stop reasons returned in SpuIopReply::stopReason.
    enum SpuIopStopReason : uint32_t
    {
        kIopSpuStopBudgetReached     = 0u,
        kIopSpuStopImportCandidate   = 1u,
        kIopSpuStopSentinel          = 2u,
        kIopSpuStopOutOfRam          = 3u,
        kIopSpuStopHardwareInterrupt = 4u,
        kIopSpuStopIntrEnabled       = 5u,
        kIopSpuStopTrapInstruction   = 6u,
        kIopSpuStopMmioBufFull       = 7u,
    };

    // Diagnostic / coherency hint returned in SpuIopReply::trapCode for kIopSpuStopTrapInstruction.
    enum SpuIopTrapCode : uint32_t
    {
        kIopSpuTrapGeneric  = 0u, // COP0 / SYSCALL / BREAK / exception / non-SPU2 MMIO
        kIopSpuTrapSpu2Read = 1u, // SPU2 MMIO read (does not modify IOP RAM -> no D-cache invalidation needed)
    };

    // Inline fast import kinds (must match IopFastImportKind 1:1).
    enum SpuIopFastImportKind : uint8_t
    {
        kIopFastImpNone           = 0u,
        kIopFastImpCpuDisableIntr = 1u,
        kIopFastImpCpuEnableIntr  = 2u,
        kIopFastImpCpuSuspendIntr = 3u,
        kIopFastImpCpuResumeIntr  = 4u,
        kIopFastImpMemcpy         = 5u,
        kIopFastImpMemmove        = 6u,
        kIopFastImpMemset         = 7u,
        kIopFastImpBcopy          = 8u,
        kIopFastImpBzero          = 9u,
        kIopFastImpWmemcopy       = 10u,
        kIopFastImpWmemset        = 11u,
        kIopFastImpJumpToGuest    = 12u,
        kIopFastImpStrlen         = 13u,
        kIopFastImpStrcmp         = 14u,
        kIopFastImpStrncmp        = 15u,
        kIopFastImpStrcpy         = 16u,
        kIopFastImpStrncpy        = 17u,
        kIopFastImpGetThreadId    = 18u,
        kIopFastImpGetSystemTime  = 19u,
    };

    struct alignas(16) SpuIopFastImportSlot
    {
        uint32_t physPc;
        uint32_t delayWord;
        uint32_t guestTarget;
        uint8_t  kind;
        uint8_t  pad[3];
    };
    static_assert(sizeof(SpuIopFastImportSlot) == 16u, "SpuIopFastImportSlot must be 16 bytes");

    struct alignas(16) SpuIopMmioWrite
    {
        uint32_t phys;        // 0x1F900000..0x1F9007FF
        uint32_t val;         // 16-bit or 32-bit value
        uint32_t width;       // 2 or 4 bytes
        uint32_t cycleOffset; // ranCycles at the moment of the write
    };
    static_assert(sizeof(SpuIopMmioWrite) == 16u, "SpuIopMmioWrite must be 16 bytes");

    struct alignas(8) SpuIopDmaProgress
    {
        uint64_t startCycle;
        uint64_t endCycle;
        uint32_t madr;
        uint32_t blockWords;
        uint32_t blocks;
        uint32_t active;     // 0 or 1
        uint32_t storedMadr;
        uint32_t storedBcr;
        uint32_t storedChcr;
        uint32_t pad0;
    };
    static_assert(sizeof(SpuIopDmaProgress) == 48u, "SpuIopDmaProgress must be 48 bytes");

    // Cache line 0 (128 B): immutable init configuration written by PPU before thread start.
    struct alignas(128) SpuIopInitConfig
    {
        uint64_t ramEa;         // 128B-aligned XDR EA of IopMemory::m_ram (2 MiB, LE bytes)
        uint64_t fastImportsEa; // 128B-aligned XDR EA of SpuIopFastImportSlot[256] (4096 B)
        uint64_t scratchEa;     // 128B-aligned XDR EA of uint8_t[1024] (1 KiB scratchpad)
        uint64_t mmioBufEa;     // 128B-aligned XDR EA of SpuIopMmioWrite[64] (1024 B)
        uint32_t abiVersion;    // kIopSpuAbiVersion
        uint32_t spup;          // kIopSpuEventPort
        uint32_t pad[22];
    };
    static_assert(sizeof(SpuIopInitConfig) == 128u, "SpuIopInitConfig must be 128 bytes");

    // Cache lines 1..4 (512 B): written ONLY by PPU, read by SPE 2.
    struct alignas(128) SpuIopRequest
    {
        uint32_t          cmd;             // offset 0
        uint32_t          seq;             // offset 4
        uint32_t          flags;           // offset 8
        uint32_t          maxSteps;        // offset 12
        uint64_t          baseTotalCycles; // offset 16
        uint64_t          newRamEa;        // offset 24 (for kIopSpuCmdUpdateRamEa)
        uint32_t          icacheEpoch;     // offset 32
        uint32_t          dcacheEpoch;     // offset 36
        uint32_t          criBase;         // offset 40 (0xFFFFFFFFu if not resident/disabled)
        uint32_t          currentThreadId; // offset 44
        uint32_t          gpr[32];         // offset 48..175
        uint32_t          hi;              // offset 176
        uint32_t          lo;              // offset 180
        uint32_t          pc;              // offset 184
        uint32_t          cop0Status;      // offset 188
        uint32_t          branchPending;   // offset 192
        uint32_t          branchTarget;    // offset 196
        uint32_t          pendingLoadReg;  // offset 200
        uint32_t          pendingLoadVal;  // offset 204
        uint32_t          iStat;           // offset 208
        uint32_t          iMask;           // offset 212
        uint32_t          iCtrl;           // offset 216
        uint32_t          reserved0;       // offset 220
        SpuIopDmaProgress spu2Dma[2];      // offset 224..319 (96 B)
        uint32_t          pad[48];         // offset 320..511 (192 B)
    };
    static_assert(sizeof(SpuIopRequest) == 512u, "SpuIopRequest must be 512 bytes");
    static_assert(offsetof(SpuIopRequest, spu2Dma) == 224u);

    // Cache lines 5..6 (256 B): written ONLY by SPE 2 (fenced mfc_putf), read by PPU.
    struct alignas(128) SpuIopReply
    {
        uint32_t readyMagic;     // offset 0
        uint32_t seqAck;         // offset 4
        uint32_t stopReason;     // offset 8
        uint32_t ranCycles;      // offset 12
        uint32_t gpr[32];        // offset 16..143
        uint32_t hi;             // offset 144
        uint32_t lo;             // offset 148
        uint32_t pc;             // offset 152
        uint32_t sampledPc;      // offset 156 (0 if not sampled this slice)
        uint32_t branchPending;  // offset 160
        uint32_t branchTarget;   // offset 164
        uint32_t pendingLoadReg; // offset 168
        uint32_t pendingLoadVal; // offset 172
        uint32_t iStat;          // offset 176
        uint32_t iMask;          // offset 180
        uint32_t iCtrl;          // offset 184
        uint32_t mmioWriteCount; // offset 188
        uint32_t scratchDirty;   // offset 192
        uint32_t dcacheDirty;    // offset 196 (1 if any dirty line remains in SPE 2 D-cache)
        uint32_t trapPhys;       // offset 200
        uint32_t trapCode;       // offset 204
        uint32_t pad[12];        // offset 208..255
    };
    static_assert(sizeof(SpuIopReply) == 256u, "SpuIopReply must be 256 bytes");

    // Top-level shared control block in 128-byte aligned XDR (896 bytes).
    // Its EA is passed to SPE 2 in sysSpuThreadArgument::arg0.
    struct alignas(128) SpuIopControlBlock
    {
        SpuIopInitConfig initCfg; // offset   0 (128 B)
        SpuIopRequest    req;     // offset 128 (512 B)
        SpuIopReply      reply;   // offset 640 (256 B)
    };
    static_assert(sizeof(SpuIopControlBlock) == 896u, "SpuIopControlBlock must be 896 bytes");
    static_assert(offsetof(SpuIopControlBlock, initCfg) == 0u);
    static_assert(offsetof(SpuIopControlBlock, req)     == 128u);
    static_assert(offsetof(SpuIopControlBlock, reply)   == 640u);

} // namespace ps3::spu

#endif // PS3_SPU_IOP_SHARED_H
