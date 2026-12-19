#pragma once

// Direct-call declarations for PS3 native C++ / AltiVec libc and libvu0 hooks
// defined in platform/ps3_godhand_hooks.cpp. Included in generated-code PCHs
// so static JAL sites can call these directly via runtime->directCallNativeFast().

#include <cstdint>

struct R5900Context;
class PS2Runtime;

extern "C" {
void ps3_fast_memcmp(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_memcpy(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_memmove(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_memset(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_strcmp(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_strcpy(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_strlen(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_strncmp(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_strncpy(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

void ps3_fast_sceVu0ApplyMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0MulMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0OuterProduct(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0InnerProduct(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0Normalize(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0TransposeMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0InversMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0DivVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0AddVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0SubVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0MulVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0ScaleVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0ScaleVectorXYZ(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0TransMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0CopyVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0CopyMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0FTOI4Vector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0UnitMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0RotMatrixZ(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0RotMatrixX(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0RotMatrixY(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0RotMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0CameraMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0NormalLightMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
void ps3_fast_sceVu0RotTransPers(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

// Pass 14/15/16 fallback-capable native HLEs (return true if handled, false to fall back to MIPS).
bool ps3_fast_MtxInverse(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_MtxInitTransVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_MtxInitRotVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_MtxInitRotQuaternion(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_MtxInitRotY(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_MtxInitRotZ(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_MtxInitScaleVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_MtxInitCoord(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_MtxBuildTransRotScale(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_MtxMulTransVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_MtxMulRotVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_MtxMulRotQuaternion(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_MtxMulScaleVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_MtxGetScaleVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

bool ps3_fast_ADX_DecodeSte4AsSte(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_ADX_DecodeMono4(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_ADX_DecodeSte4AsMono(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

bool ps3_fast_func_0014FE78(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_00151398(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_cRoomSave_findEm(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_capVu0Length(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_Adjust_theta_vec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_cParts_calcLocal(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_cModel_calcPartsInline(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

bool ps3_fast_MPV_CheckDelim(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_MPV_SearchDelim(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_copyRefImage(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_copyAddRefImage(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_dmaRefImage(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_waitIpuIdle(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_sceMpegWaitIpuIdle(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_sceMpegWaitIpuIdle64(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

bool ps3_fast_rix_000(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_rix_001(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_rix_010(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_rix_011(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_rix_100(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_rix_101(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_rix_110(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_rix_111(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_ri0_000(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_ri0_001(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_ri0_010(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_ri0_011(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_ri0_100(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_ri0_101(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_ri0_110(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_ri0_111(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

// Pass 16 hot leaf & Clover FMV native HLEs
bool ps3_fast_func_00133408(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_002A38E8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_002A3930(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_getRef0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_sceMpegNextBit(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_motionVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

// Pass 17 Track D: Clover FMV & CRI Lock native HLEs (defined in ps3_fmv_cri_hooks.cpp)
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

// Pass 17 Track A -> Track D internal AltiVec MC helpers (defined in ps3_godhand_hooks.cpp)
bool ps3_internal_run_rix_by_addr(uint32_t fnAddr, uint8_t *rdram, PS2Runtime *runtime, uint32_t descAddr);
bool ps3_internal_run_ri0_by_addr(uint32_t fnAddr, uint8_t *rdram, PS2Runtime *runtime, uint32_t descAddr);
bool ps3_internal_copy_ref_image(uint8_t *rdram, PS2Runtime *runtime, uint32_t dstAddr, uint32_t srcAddr);
bool ps3_internal_copy_add_ref_image(uint8_t *rdram, PS2Runtime *runtime, uint32_t dstAddr, uint32_t src1Addr, uint32_t src2Addr);

// Pass 17 Track A: Stage 1-1 Hot Native HLEs (defined in ps3_godhand_hooks.cpp)
bool ps3_fast_capVu0LengthSq(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_0012F600(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_0012F750(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_0031BE88(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_cIDBase_calcEntries(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_00107360(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_001067B8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

// Pass 18 Track 2: Stage 1-1 Top Real-PS3 EE Native HLEs (defined in ps3_godhand_hooks.cpp)
bool ps3_fast_func_00159AD0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_0012ED60(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_0012F288(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_0012F4C8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_cIDBase_move(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_002ABDC0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_cIDBase_stepMoveAnim(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_002AC1C0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_002AC298(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_002AC378(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_HitBox_containsPoint(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

// Pass 25: Heavy-view EE hotspots (defined in ps3_godhand_hooks.cpp)
bool ps3_fast_ChkLine(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_cModel_calcParts(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_001501D0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
bool ps3_fast_func_001503B8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
}
