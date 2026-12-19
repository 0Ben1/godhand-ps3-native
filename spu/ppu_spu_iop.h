// Cell PPU Host Manager for SPE 2 IOP MIPS-I R3000A Offload Engine.
//
// Safe lifecycle & zero-SMT1 blocking design:
//   - Lazy-initializes a persistent Cell SPU Thread (SPE 2, group "gh_iop_cpu_grp",
//     priority 120) unless PS2X_SPU_IOP=0 or diagnostic PC tracing/hist is active.
//   - Blocks the calling PPU thread in LV2 sysEventQueueReceive while SPE 2 runs
//     (0% PPU SMT1 CPU usage, 0% L1I/L1D thrashing against GameThread on SMT0!).
//   - Gracefully falls back to PPU runIopCpuFast() if SPU initialization fails.

#ifndef PS3_PPU_SPU_IOP_H
#define PS3_PPU_SPU_IOP_H

#include "spu_iop_shared.h"

#include <cstddef>
#include <cstdint>

namespace ps3::spu
{
    // Fast-path flags:
    //   g_iopSpuActive: true iff SPE 2 IOP offload is currently active (opt-in via PS2X_SPU_IOP=1).
    //   g_iopSpuDcacheDirty: true iff SPE 2's 64 KiB write-back D-cache may hold unflushed lines.
    extern bool g_iopSpuActive;
    extern bool g_iopSpuDcacheDirty;

    // Initialize SPE 2 IOP worker thread attached to 128B-aligned 2 MiB IOP RAM `ramPtr`.
    // Returns true if SPE 2 offload is active.
    bool initIopSpu(uint8_t *ramPtr) noexcept;

    // Returns true if SPE 2 IOP offload is currently active.
    inline bool isIopSpuActive() noexcept
    {
        return __builtin_expect(g_iopSpuActive, 0);
    }

    // Cleanly shuts down the persistent SPE 2 worker thread (also registered via atexit).
    void shutdownIopSpu() noexcept;

    // Updates SPE 2's attached XDR IOP RAM EA if m_ram reallocated (flushes old RAM & invalidates caches).
    void updateIopSpuRamEa(uint8_t *ramPtr) noexcept;

    // Slow out-of-line coherency helpers (only invoked when SPE 2 is active).
    void flushIopSpuDcacheSlow() noexcept;
    void notifyIopSpuPpuRamWriteSlow() noexcept;
    void invalidateIopSpuDcacheSlow() noexcept;
    void flushAndInvalidateIopSpuAllSlow() noexcept;
    void discardAndInvalidateIopSpuAllSlow() noexcept;
    void markIopSpuScratchDirtyOnPpuSlow() noexcept;

    // Inline fast-path D-cache dirty flush: zero cost when clean or SPE 2 inactive.
    inline void flushIopSpuDcache() noexcept
    {
        if (__builtin_expect(g_iopSpuDcacheDirty, 0))
            flushIopSpuDcacheSlow();
    }

    // Call BEFORE PPU writes to IopMemory::m_ram: flushes any dirty SPE 2 D-cache lines first
    // (so SPE 2 never overwrites PPU's write later), then bumps dcacheEpoch so SPE 2 reloads fresh data.
    inline void notifyIopSpuPpuRamWrite() noexcept
    {
        if (__builtin_expect(g_iopSpuActive, 0))
            notifyIopSpuPpuRamWriteSlow();
    }

    // Call AFTER PPU already flushed dirty lines and may have written to IopMemory::m_ram:
    // bumps dcacheEpoch without an SPU roundtrip.
    inline void invalidateIopSpuDcache() noexcept
    {
        if (__builtin_expect(g_iopSpuActive, 0))
            invalidateIopSpuDcacheSlow();
    }

    // Flush dirty D-cache lines (if any) and invalidate BOTH I-cache and D-cache (plus scratchpad).
    // Call on IRX load/stop, loadcore FlushIcache, etc.
    inline void flushAndInvalidateIopSpuAll() noexcept
    {
        if (__builtin_expect(g_iopSpuActive, 0))
            flushAndInvalidateIopSpuAllSlow();
    }

    // Discard any dirty D-cache lines WITHOUT writing back to XDR, and invalidate I+D caches + scratchpad.
    // Call on full IOP reset() or before/after savestate loadState().
    inline void discardAndInvalidateIopSpuAll() noexcept
    {
        if (__builtin_expect(g_iopSpuActive, 0))
            discardAndInvalidateIopSpuAllSlow();
    }

    // Mark PPU scratchpad modified so SPE 2 re-DMAs the 1 KiB scratchpad before the next slice.
    inline void markIopSpuScratchDirtyOnPpu() noexcept
    {
        if (__builtin_expect(g_iopSpuActive, 0))
            markIopSpuScratchDirtyOnPpuSlow();
    }

    struct IopSpuSliceParams
    {
        uint32_t maxSteps;
        uint64_t baseTotalCycles;
        uint32_t criBase;
        uint32_t currentThreadId;
        bool     checkIntrEnableBreak;
        bool     spu2DmaProgressEnabled;
        uint32_t iStat;
        uint32_t iMask;
        uint32_t iCtrl;
        SpuIopDmaProgress spu2Dma[2];
        const SpuIopFastImportSlot *fastImports; // 256 entries
        uint32_t fastImportsGen;
        uint8_t *scratchPtr;                     // 1024 B IopMemory::m_scratch
        const uint32_t *gpr;                     // 32 entries
        uint32_t hi;
        uint32_t lo;
        uint32_t pc;
        uint32_t cop0Status;
        uint32_t branchPending;
        uint32_t branchTarget;
        uint32_t pendingLoadReg;
        uint32_t pendingLoadVal;
    };

    // Execute one MIPS-I slice on SPE 2 while sleeping in LV2 sysEventQueueReceive (0% SMT1 CPU).
    // Returns pointer to completed SpuIopReply (or nullptr if SPE 2 is inactive).
    const SpuIopReply *execIopSpuSlice(const IopSpuSliceParams &params,
                                       const SpuIopMmioWrite *&mmioWritesOut,
                                       uint32_t &mmioCountOut) noexcept;

} // namespace ps3::spu

#endif // PS3_PPU_SPU_IOP_H
