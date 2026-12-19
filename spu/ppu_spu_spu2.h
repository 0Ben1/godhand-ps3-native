// Cell PPU Host Manager for SPE 1 Asynchronous SPU2 Audio Synthesizer.
//
// Safe lifecycle:
//   - Lazy-initializes a single persistent Cell SPU Thread (SPE 1, independent thread group,
//     priority 110) unless PS2X_SPU_AUDIO=0 or diagnostic SPU2 logging/dumping is enabled.
//   - Gracefully falls back to PPU IopSpu2 mixing if SPU initialization fails.
//   - Lock-free PPU -> SPE 1 command & ADMA staging rings + SPE 1 -> PPU 16384-frame PCM ring.

#ifndef PS3_PPU_SPU_SPU2_H
#define PS3_PPU_SPU_SPU2_H

#include "spu_spu2_shared.h"

#include <cstddef>
#include <cstdint>

namespace ps3::spu2
{
    using PcmSinkFn = void (*)(void *ctx, const int16_t *samples, size_t sampleCount);

    // Initialize SPE 1 SPU2 worker thread attached to 128B-aligned 2 MiB SPU2 RAM `ramPtr`.
    // Returns true if SPE 1 offload is active.
    bool initSpu2Spu(uint16_t *ramPtr, const int16_t (*interpTable)[4], uint32_t configFlags) noexcept;

    // Returns true if SPE 1 offload is currently active.
    bool isSpu2SpuActive() noexcept;

    // Cleanly shuts down the persistent SPE 1 worker thread (also registered via atexit).
    void shutdownSpu2Spu() noexcept;

    // Non-blocking command ring enqueue helpers (auto-drain PCM ring if ring approaches full).
    void spu2EnqueueReset(uint16_t *ramPtr, PcmSinkFn sink, void *sinkCtx) noexcept;
    void spu2EnqueueWrite16(uint32_t offset, uint16_t value, PcmSinkFn sink, void *sinkCtx) noexcept;
    void spu2EnqueueAdvance(uint32_t samples, PcmSinkFn sink, void *sinkCtx) noexcept;
    void spu2EnqueueAdmaBlock(uint32_t core, const uint8_t *block1024, PcmSinkFn sink, void *sinkCtx) noexcept;
    void spu2EnqueueAdmaActive(uint32_t core, bool active, PcmSinkFn sink, void *sinkCtx) noexcept;
    void spu2EnqueueSetTransferAddr(uint32_t core, uint32_t addr, PcmSinkFn sink, void *sinkCtx) noexcept;
    void spu2UpdateRamEa(uint16_t *ramPtr, PcmSinkFn sink, void *sinkCtx) noexcept;

    // Publish any unpublished commands, wake SPE 1, and drain ready PCM frames into `sink`.
    void spu2PublishAndDrain(PcmSinkFn sink, void *sinkCtx) noexcept;

    // Non-blocking drain of ready PCM frames from SPE 1 -> PPU ring into `sink`.
    void spu2DrainPcm(PcmSinkFn sink, void *sinkCtx) noexcept;

    // Synchronous barrier: publish commands, wait for SPE 1 to complete all prior commands,
    // drain PCM frames while waiting, and populate `outSnapshot` (optional).
    void spu2Sync(uint32_t syncFlags, Spu2StatusSnapshot *outSnapshot, PcmSinkFn sink, void *sinkCtx) noexcept;

    // Access the 128B-aligned Spu2FullState staging buffer for save-state serialization.
    Spu2FullState *spu2FullStateBuffer() noexcept;

} // namespace ps3::spu2

#endif // PS3_PPU_SPU_SPU2_H
