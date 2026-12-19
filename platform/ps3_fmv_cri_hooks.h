#pragma once

// Pass 17 Track D: Native C++ / AltiVec HLEs for Sony libmpeg (Clover FMV) and
// CRI ADXM / CRI lock primitives, plus extern "C" bridges to Runtime Core helpers
// (batched IPU cycles, direct fromIPU completion, and O(1) EeScheduler fast paths).

#include <cstdint>

struct R5900Context;
class PS2Runtime;
class PS2Memory;

extern "C" {

// -----------------------------------------------------------------------------
// 10 Pass 17 Fallback-Capable Native HLEs (return true if handled, false -> MIPS)
// -----------------------------------------------------------------------------
bool ps3_fast_doMC(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_decMB0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_sceMpegMbAddressIncrement(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_sceMpegPeepBit(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_receiveDataFromIPU(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_motionVectors(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_ADXM_Lock(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_ADXM_Unlock(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_CRI_Lock(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_CRI_Unlock(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

// -----------------------------------------------------------------------------
// Runtime Core Bridges (defined in ps2_memory.cpp and ps2_runtime.cpp)
// -----------------------------------------------------------------------------
void ps2xEeFlushPendingIpuCycles() noexcept;
void ps2xEeAddIpuCycles(uint32_t cycles) noexcept;
void ps2xIpuDirectFinishFromIpu(PS2Memory *memory, uint32_t madrEnd) noexcept;

int  ps2xEeFastCurrentThreadId(PS2Runtime *runtime) noexcept;
int  ps2xEeFastChangeCurrentPriority(PS2Runtime *runtime,
                                     int newPrio,
                                     int *oldPrioOut,
                                     bool *needReschedOut) noexcept;
bool ps2xEeFastSetThreadSuspended(PS2Runtime *runtime,
                                  int tid,
                                  bool suspend,
                                  bool *needReschedOut) noexcept;
bool ps2xEeFastCheckLockSafe(PS2Runtime *runtime,
                             int lockPrio,
                             int otherTid) noexcept;
void ps2xEeYieldToScheduler(PS2Runtime *runtime);

} // extern "C"
