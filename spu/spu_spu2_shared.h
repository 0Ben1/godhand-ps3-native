// Shared PPU <-> SPU (Cell SPE 1) Asynchronous SPU2 Audio Synthesizer ABI.
//
// Compiled on BOTH:
//   - Cell PPU (powerpc64-ps3-elf, LP64, Big-Endian)
//   - Cell SPU (spu-elf, ILP32, Big-Endian)
//
// STRICT ABI RULES:
//   - ZERO pointers, size_t, or bool in shared structs (only fixed-width types).
//   - Every DMA-transferred struct is 128-byte aligned and a multiple of 16 bytes
//     (<= 16384 bytes per MFC transfer).
//   - SPU-written (producer) and PPU-written (consumer) lines live on SEPARATE
//     128-byte cache lines to eliminate PPU/SPU false sharing on the Cell EIB.

#ifndef PS3_SPU_SPU2_SHARED_H
#define PS3_SPU_SPU2_SHARED_H

#include <cstddef>
#include <cstdint>

namespace ps3::spu2
{
    constexpr uint32_t kSpu2AbiVersion   = 1u;
    constexpr uint32_t kSpu2ReadyMagic   = 0x53505532u; // 'SPU2'

    constexpr uint32_t kSpu2Cores        = 2u;
    constexpr uint32_t kSpu2Voices       = 24u;
    constexpr uint32_t kSpu2RamHalfwords = 0x100000u;   // 1M halfwords = 2 MiB
    constexpr uint32_t kSpu2RegHalfwords = 0x400u;      // 1024 halfwords = 2 KiB

    // Lock-free ring capacities in 128-byte aligned XDR memory:
    //   - Command ring (PPU -> SPE 1): 2048 * 16 B = 32 KiB
    //   - Output PCM ring (SPE 1 -> PPU): 16384 * 4 B = 64 KiB (~341 ms at 48 kHz stereo)
    //   - ADMA block ring (PPU -> SPE 1): 128 * 1024 B = 128 KiB (~682 ms of stereo ADMA)
    constexpr uint32_t kSpu2CmdRingCap     = 2048u;
    constexpr uint32_t kSpu2CmdRingMask    = kSpu2CmdRingCap - 1u;

    constexpr uint32_t kSpu2PcmRingFrames  = 16384u;
    constexpr uint32_t kSpu2PcmRingMask    = kSpu2PcmRingFrames - 1u;

    constexpr uint32_t kSpu2AdmaRingSlots  = 128u;
    constexpr uint32_t kSpu2AdmaRingMask   = kSpu2AdmaRingSlots - 1u;
    constexpr uint32_t kSpu2AdmaBlockBytes = 0x400u;    // 256 L + 256 R s16le

    // SPU Signal Notification Register 1 commands (SPU_SIGNAL1_OVERWRITE mode).
    enum Spu2SignalCmd : uint32_t
    {
        kSpu2SigWake     = 1u,
        kSpu2SigShutdown = 0xDEAD0002u,
    };

    // Runtime feature/config bits in Spu2InitConfig::configFlags & kSpu2CmdSetConfig.
    constexpr uint32_t kSpu2CfgReverbEnable   = 1u << 0;
    constexpr uint32_t kSpu2CfgHonourAttrMute = 1u << 1;
    constexpr uint32_t kSpu2CfgAdmaHold       = 1u << 2;

    // Flags for kSpu2CmdSync (arg1).
    constexpr uint32_t kSpu2SyncFlagFlushRam      = 1u << 0; // Write back dirty LS cache lines -> XDR m_ram
    constexpr uint32_t kSpu2SyncFlagInvalidateRam = 1u << 1; // Invalidate LS cache tags (e.g. before PPU dmaWrite)
    constexpr uint32_t kSpu2SyncFlagDumpFullState = 1u << 2; // Write Spu2FullState -> fullStateEa (savestate save)
    constexpr uint32_t kSpu2SyncFlagLoadFullState = 1u << 3; // Load Spu2FullState <- fullStateEa (savestate load)

    // PPU -> SPE 1 command opcodes.
    enum Spu2CmdOp : uint32_t
    {
        kSpu2CmdNop             = 0u,
        // arg0 = offset (0..0x7FE), arg1 = uint16_t value, arg2 = 0
        kSpu2CmdWrite16         = 1u,
        // arg0 = stereo sample count (1..65535), arg1 = 0, arg2 = 0
        kSpu2CmdAdvance         = 2u,
        // arg0 = core (0..1), arg1 = admaRing slot (0..127), arg2 = 0
        // Loads 1024-byte LE16 block from admaRing[slot], byte-swaps into core ADMA buffer, sets index = 0.
        kSpu2CmdAdmaBlock       = 3u,
        // arg0 = core (0..1), arg1 = active (0 or 1), arg2 = 0
        // Mirrors whether PPU adma.source != nullptr (controls admaIdle & hold-last-sample).
        kSpu2CmdAdmaActive      = 4u,
        // arg0 = core (0..1), arg1 = new 20-bit halfword transferAddress, arg2 = 0
        kSpu2CmdSetTransferAddr = 5u,
        // arg0 = 0, arg1 = 0, arg2 = 0 (clears all SPU2 registers/voices/reverb/adma & invalidates cache)
        kSpu2CmdReset           = 6u,
        // arg0 = monotonic syncSeq, arg1 = kSpu2SyncFlag*, arg2 = 0
        kSpu2CmdSync            = 7u,
        // arg0 = configFlags (kSpu2Cfg*), arg1 = 0, arg2 = 0
        kSpu2CmdSetConfig       = 8u,
        // arg0 = low 32 bits of new ramEa, arg1 = high 32 bits of new ramEa, arg2 = 0
        kSpu2CmdSetRamEa        = 9u,
    };

    struct alignas(16) Spu2Cmd
    {
        uint32_t op;
        uint32_t arg0;
        uint32_t arg1;
        uint32_t arg2;
    };
    static_assert(sizeof(Spu2Cmd) == 16u, "Spu2Cmd must be 16 bytes");

    // Cache line 0 (128 B): written ONLY by SPE 1 (fenced mfc_putf), read by PPU.
    struct alignas(128) Spu2ProducerState
    {
        uint32_t readyMagic;   // Set to kSpu2ReadyMagic ('SPU2') when worker enters main loop
        uint32_t cmdReadIdx;   // Monotonic command count consumed by SPE 1
        uint32_t pcmWriteIdx;  // Monotonic stereo frames published to pcmRing (always multiple of 4)
        uint32_t admaReadIdx;  // Monotonic ADMA blocks consumed by SPE 1
        uint32_t syncSeqAck;   // Highest completed kSpu2CmdSync sequence number
        uint32_t lastError;    // 0 on normal operation
        uint32_t sleeping;     // 1 while SPE 1 is about to block/blocked in spu_read_signal1 (Dekker wakeup)
        uint32_t pad[25];
    };
    static_assert(sizeof(Spu2ProducerState) == 128u, "Spu2ProducerState must be 128 bytes");

    // Cache line 1 (128 B): written ONLY by PPU, read by SPE 1.
    struct alignas(128) Spu2ConsumerState
    {
        uint32_t cmdWriteIdx;  // Monotonic command count published by PPU
        uint32_t pcmReadIdx;   // Monotonic stereo frames consumed by PPU
        uint32_t shutdownReq;  // Non-zero when PPU requests clean SPE 1 exit
        uint32_t pad[29];
    };
    static_assert(sizeof(Spu2ConsumerState) == 128u, "Spu2ConsumerState must be 128 bytes");

    // Cache lines 2..3 (256 B): immutable init configuration written by PPU before thread start.
    struct alignas(128) Spu2InitConfig
    {
        uint64_t ramEa;         // 128B-aligned XDR EA of IopSpu2::m_ram (2 MiB, host BE uint16_t[0x100000])
        uint64_t cmdRingEa;     // 128B-aligned XDR EA of Spu2Cmd[kSpu2CmdRingCap]
        uint64_t pcmRingEa;     // 128B-aligned XDR EA of uint32_t[kSpu2PcmRingFrames] (packed BE {L16, R16})
        uint64_t admaRingEa;    // 128B-aligned XDR EA of uint8_t[kSpu2AdmaRingSlots * kSpu2AdmaBlockBytes]
        uint64_t fullStateEa;   // 128B-aligned XDR EA of Spu2FullState (savestate save/load)
        uint64_t interpTableEa; // 128B-aligned XDR EA of int16_t[256][4] (2048 B)
        uint32_t configFlags;   // Initial kSpu2Cfg* flags
        uint32_t abiVersion;    // kSpu2AbiVersion
        uint32_t pad[50];
    };
    static_assert(sizeof(Spu2InitConfig) == 256u, "Spu2InitConfig must be 256 bytes");

    // Cache lines 4..8 (640 B): dynamic voice/endx snapshot written by SPE 1 on kSpu2CmdSync.
    struct alignas(128) Spu2StatusSnapshot
    {
        uint32_t endx[kSpu2Cores];                      //   8 B (offset 0)
        uint32_t transferAddress[kSpu2Cores];           //   8 B (offset 8)
        int32_t  envelope[kSpu2Cores][kSpu2Voices];     // 192 B (offset 16)
        uint32_t nextA[kSpu2Cores][kSpu2Voices];        // 192 B (offset 208)
        uint32_t loopStartA[kSpu2Cores][kSpu2Voices];   // 192 B (offset 400)
        uint32_t pad[12];                               //  48 B -> total 640 B
    };
    static_assert(sizeof(Spu2StatusSnapshot) == 640u, "Spu2StatusSnapshot must be 640 bytes");

    // Top-level shared control block in 128-byte aligned XDR (1152 bytes).
    // Its EA is passed to SPE 1 in sysSpuThreadArgument::arg0.
    struct alignas(128) Spu2ControlBlock
    {
        Spu2ProducerState  producer; // offset   0 (128 B)
        Spu2ConsumerState  consumer; // offset 128 (128 B)
        Spu2InitConfig     initCfg;  // offset 256 (256 B)
        Spu2StatusSnapshot snapshot; // offset 512 (640 B)
    };
    static_assert(sizeof(Spu2ControlBlock) == 1152u, "Spu2ControlBlock must be 1152 bytes");
    static_assert(offsetof(Spu2ControlBlock, producer) == 0u);
    static_assert(offsetof(Spu2ControlBlock, consumer) == 128u);
    static_assert(offsetof(Spu2ControlBlock, initCfg)  == 256u);
    static_assert(offsetof(Spu2ControlBlock, snapshot) == 512u);

    // Full SPU2 internal state for save-state serialization (8960 B <= 16384 B, single MFC DMA!).
    struct alignas(16) Spu2VoicePod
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
        uint8_t  pad0;
        uint32_t pad1;
    };
    static_assert(sizeof(Spu2VoicePod) == 32u, "Spu2VoicePod must be 32 bytes");

    struct alignas(16) Spu2DecoderPod
    {
        int16_t  pcm[28];
        int32_t  history1;
        int32_t  history2;
        int32_t  previous;
        int32_t  current;
        uint32_t pad[2];
    };
    static_assert(sizeof(Spu2DecoderPod) == 80u, "Spu2DecoderPod must be 80 bytes");

    struct alignas(16) Spu2ReverbPod
    {
        int16_t  in[2][64];
        int16_t  out[2][64];
        uint32_t current;
        uint32_t frame;
        uint32_t pad[2];
    };
    static_assert(sizeof(Spu2ReverbPod) == 528u, "Spu2ReverbPod must be 528 bytes");

    struct alignas(128) Spu2FullState
    {
        uint16_t       regs[kSpu2RegHalfwords];                 // 2048 B
        Spu2VoicePod   voices[kSpu2Cores][kSpu2Voices];         // 1536 B
        Spu2DecoderPod decoders[kSpu2Cores][kSpu2Voices];       // 3840 B
        int16_t        interpolation[kSpu2Cores][kSpu2Voices][4]; // 384 B
        uint32_t       endx[kSpu2Cores];                        //    8 B
        uint32_t       transferAddress[kSpu2Cores];             //    8 B
        Spu2ReverbPod  reverb[kSpu2Cores];                      // 1056 B
        uint8_t        padTail[80];                             //   80 B -> total 8960 B (70 * 128 B)
    };
    static_assert(sizeof(Spu2FullState) == 8960u, "Spu2FullState must be 8960 bytes");

} // namespace ps3::spu2

#endif // PS3_SPU_SPU2_SHARED_H
