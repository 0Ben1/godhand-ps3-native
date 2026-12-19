// Cell PPU Host Manager for SPE 0 Streaming VIF1 + 4-VU1-Override Offload Engine.
//
// Safe lifecycle:
//   - Lazy-initializes a single persistent Cell SPU Thread (SPE 0) on first eligible
//     runDirectSyncVif1Chain() call unless PS2X_SPU_VU1=0 or PS2X_VU1_OVERRIDES=0.
//   - Gracefully falls back to PPU ps2xProcessVif1Slices() if SPU initialization fails
//     or if diagnostics/async-VIF/non-clean VU1 state is active.
//   - Zero RDRAM lifetime/race risk: the entire chain drains concurrently into GS/RSX
//     before runVif1ChainOnSpu() returns to the EE game thread.

#ifndef PS3_PPU_SPU_VIF_VU1_H
#define PS3_PPU_SPU_VIF_VU1_H

#include <cstddef>
#include <cstdint>

#include "spu_vif_vu1_shared.h"

class PS2Memory;
struct Ps2Vif1Slice;

extern "C"
{
    // Fast dirty flag set whenever PPU modifies PS2Memory::m_vu1Data outside SPU
    // (boot init, savestate load, EE MMIO write to 0x1100C000, PPU VIF1/VU1 fallback).
    extern uint32_t g_ps3SpuVu1DataDirty;
}

namespace ps3::spu
{
    // Attempts to run the entire synchronous VIF1 DMA slice chain on SPE 0 while PPU
    // concurrently drains the output ring into GS::trySubmitDirectVu1Strip / Path2 DIRECT.
    // Returns true if the chain was completely handled (including any mid-chain fallback).
    // Returns false if SPU offload is disabled/unavailable/ineligible (caller runs PPU path).
    bool runVif1ChainOnSpu(PS2Memory &mem, const Ps2Vif1Slice *slices, size_t sliceCount) noexcept;

    // Single-pass direct SpuSliceDesc submission interface:
    //   1) Call beginDirectVif1SpuChain(mem, &cap): if non-null, write up to `cap`
    //      SpuSliceDesc entries directly into the returned 128-byte aligned XDR buffer
    //      (setting kSpuSliceFlagInline for <= 8B raw slices copied into desc[i].ea).
    //   2) Call submitDirectVif1SpuChain(mem, sliceCount) to kick SPE 0 with zero extra copy.
    SpuSliceDesc *beginDirectVif1SpuChain(PS2Memory &mem, size_t *outCapacity) noexcept;
    bool submitDirectVif1SpuChain(PS2Memory &mem, size_t sliceCount) noexcept;

    // Zero-copy execution of an externally owned 128-byte aligned SpuSliceDesc array
    // (used by async VUThread on PS3 so GameThread populates descriptors directly with
    // zero payload copy and zero descriptor copy).
    bool runPreparedSpuSlicesOnSpu(PS2Memory &mem, const SpuSliceDesc *descs, size_t sliceCount) noexcept;

    struct SpuDmaWalkParams
    {
        uint32_t tagAddr;
        uint32_t chcr;
        uint32_t asr0;
        uint32_t asr1;
    };

    // Direct SPE 0 VIF1 DMAC chain walk: GameThread hands only {TADR, CHCR, ASR0, ASR1}
    // to VUThread -> SPE 0, eliminating the ~2.1 ms/f PPU DMA chain walk and 192 KiB/f
    // descriptor traffic. `spillBuf` (128B-aligned) is used ONLY on rare mid-chain fallback.
    // On return==true, `inOutRegs` holds the exact final post-chain DMAC registers.
    bool runDmaWalkVif1ChainOnSpu(
        PS2Memory &mem,
        SpuDmaWalkParams &inOutRegs,
        SpuSliceDesc *spillBuf,
        size_t spillCap) noexcept;

    // Cleanly shuts down the persistent SPE 0 worker thread (also registered via atexit).
    void shutdownVif1Spu() noexcept;
} // namespace ps3::spu

#endif // PS3_PPU_SPU_VIF_VU1_H
