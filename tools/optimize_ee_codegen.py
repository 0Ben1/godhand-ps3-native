#!/usr/bin/env python3
"""
Pass 17 EE Codegen Optimizer for God Hand PS3 (Cell PPU).

Reads immutable upstream-generated PS2 recompiled C++ files from --src-dir
(ps3-port/generated/) and emits Cell-PPU-optimized copies into --out-dir
(ps3-port/build/generated_opt/) using write-if-changed semantics.

Transformations (100% ABI- and semantics-preserving):
  0. Strip dense JALR-only functions: prune every-4-byte entry switch(ctx->pc)
     down to only provably reachable resume PCs (call returns + checkpoint
     targets), strip unreachable delay-slot `if (ctx->pc == ...)` guards,
     guard ALL entry switches with `if (__builtin_expect(ctx->pc != entry, 0))`,
     and compact >=4-case switches via `((d >> 2) | (d << 30))` (4x smaller
     jump tables). Conservative for JR functions with indirect jumps.
  1. Add __restrict__ to (rdram, ctx, runtime) parameters on definitions so GCC
     proves RDRAM, R5900Context, and PS2Runtime::m_eeFast never alias.
  2. Eliminate WRAP_NATIVE_FUNCS double-call bug: emit pure MIPS body as
     `<fn>_impl(...)` (declared in generated_opt/ps2_recompiled_functions.h),
     thin public `<fn>(...)` wrapper that tail-calls `<fn>_impl`, and wire
     `directCallNativeFallbackFast` / `directJumpNativeFallbackFast` to jump
     straight to `<fn>_impl` on fallback.
  3. Strip dead `ctx->in_delay_slot = ...;` and `ctx->branch_pc = ...;` stores.
  4. Suppress false-positive `eeCheckpointDue()` on backward branches targeting
     provably acyclic return-only epilogues, and sink remaining `ctx->pc = ...;`
     inside cold `if (runtime->eeCheckpointDue())` blocks.
  5. Rewrite static base-ELF & intra-module overlay `JAL` (`DirectCall`), `J`
     (`DirectJump`), AND `JALR` (`IndirectCall`) to direct inline
     `directCallFast` / `directCallNativeFast` / `directCallNativeFallbackFast`
     / `directIndirectCallFast` / `directJump*`.
  6. Lower VU0 `vclipw.xyz` to branchless pure-AltiVec `ps2VuClipW()`, lower
     `lwc1`/`swc1`, and fuse 1..4-register interleaved float-copy sequences
     directly into GPR `READ32`/`WRITE32` (zero FPR / stack LHS stalls).
  7. Rewrite `$sp` (GPR 29) and `$gp` (GPR 28) `READ*`/`WRITE*` to branchless
     `FAST_READ*`/`FAST_WRITE*`.
  8. Eliminate provably dead `ctx->pc = 0x...u;` stores (now unlocked across
     all stripped JALR-only functions too!).
  9. Sound Loop-Weighted Local Scalar GPR + Scalar FPR (`ctx->f[0..31]` &
     `ctx->f_acc`) Promotion: caps static call penalty so call-heavy hot
     functions promote 8-12 GPRs + up to 12 FPRs into native Cell PPU registers
     with zero `120(r1)` LHS ping-pong and zero `ps3SlowMem*` `*ctx` barriers.
 10. Basic-Block Base-Pointer `andis. 0xD000` Range-Check Coalescing: hoists
     contiguous RDRAM range checks once per straight-line block using
     `ps3RangeIsFastRdram` + `PTR_READ*`/`PTR_WRITE*` with cold fallback.
"""

import argparse
import concurrent.futures
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Non-SDK base-ELF addresses hooked via FunctionHooks::observeEntry / replace
# in platform/ps3_godhand_hooks.cpp and platform/ps3_main.cpp.
EXPLICIT_HOOKED_EXCLUDES: Set[int] = {
    0x00100008,  # _start (ps3_main.cpp ps3_boot_entry observer)
    0x002B4BC0,  # kPollBusyWait (vsyncIdleSkipHook)
    0x003B0130,  # VSync (vsyncSleepHook — native EeScheduler::waitVSync sleep)
    0x003B01C0,  # VSync2 (vsync2SleepHook — native EeScheduler::waitVSync sleep)
    0x003950F8,  # func_003950F8 (gsSyncPathSleepHook — native asyncvif::sync wait)
    0x002A0940,  # classCFILTER_TAG_Filter_main (filterMainHook — gameplay DoF bit 0x08 skip, 1 caller)
    0x00394DD8,  # kSnr2LinkEntry (onLink observer)
    0x00394C18,  # kSnr2RegisterEntry (onRegister observer)
    0x00394D00,  # kSnr2UnregisterEntry (onUnregister observer)
    0x00200CB0,  # kReadAllocEntry (onReadAlloc observer)
    0x002A94F0,  # kHeapResetEntry (onHeapReset observer)
    0x0030B870,  # kFlipChainBuilder (hires_flip_copy observer)
    0x002B4EC8,  # kGetStatus (movie watchdog override)
}

# Pass 14/15/16/17 native HLE functions (declared in platform/ps3_fast_hooks_decl.h).
# Maps base-ELF function entry PC -> (extern "C" symbol name, can_fallback).
#   can_fallback=False: void fn(...);  total replacement at entry PC.
#   can_fallback=True:  bool fn(...);  returns true if handled, false to fall through to <fn>_impl.
WRAP_NATIVE_FUNCS: Dict[int, Tuple[str, bool]] = {
    # All 16 Mtx* functions (0x147528..0x148160)
    0x00147528: ("ps3_fast_sceVu0CopyMatrix", False),      # MtxCopy
    0x00147548: ("ps3_fast_sceVu0MulMatrix", False),       # MtxMultiply
    0x00147568: ("ps3_fast_MtxInverse", True),             # MtxInverse
    0x001476D0: ("ps3_fast_MtxInitTransVec", True),        # MtxInitTransVec
    0x00147728: ("ps3_fast_MtxInitRotVec", True),          # MtxInitRotVec
    0x001478A8: ("ps3_fast_MtxInitRotQuaternion", True),   # MtxInitRotQuaternion
    0x00147988: ("ps3_fast_MtxInitRotY", True),            # MtxInitRotY
    0x001479C8: ("ps3_fast_MtxInitRotZ", True),            # MtxInitRotZ
    0x00147A08: ("ps3_fast_MtxInitScaleVec", True),        # MtxInitScaleVec
    0x00147A48: ("ps3_fast_MtxInitCoord", True),           # MtxInitCoord
    0x00147AB8: ("ps3_fast_MtxBuildTransRotScale", True),  # MtxBuildTransRotScale
    0x00147B18: ("ps3_fast_MtxMulTransVec", True),         # MtxMulTransVec
    0x00147B60: ("ps3_fast_MtxMulRotVec", True),           # MtxMulRotVec
    0x00147BB0: ("ps3_fast_MtxMulRotQuaternion", True),    # BuildMatrixAndForward_147BB0
    0x00147BF8: ("ps3_fast_MtxMulScaleVec", True),         # MtxMulScaleVec
    0x00148160: ("ps3_fast_MtxGetScaleVec", True),         # MtxGetScaleVec
    # All 3 CRI ADX leaf decoders
    0x003424A8: ("ps3_fast_ADX_DecodeSte4AsSte", True),    # ADX_DecodeSte4AsSte
    0x00341F00: ("ps3_fast_ADX_DecodeMono4", True),        # func_00341F00
    0x003420E0: ("ps3_fast_ADX_DecodeSte4AsMono", True),   # func_003420E0
    # 4 clean leaf / fast-path HLEs (+ capVu0Length trampoline)
    0x0014FE78: ("ps3_fast_func_0014FE78", True),          # Ordering Table DMA chain reset
    0x00151398: ("ps3_fast_func_00151398", True),          # Texture cache backward scan
    0x002BEF60: ("ps3_fast_cRoomSave_findEm", True),       # cRoomSave_findEm
    0x001F7DF8: ("ps3_fast_capVu0Length", True),           # capVu0Length
    0x00101E28: ("ps3_fast_capVu0Length", True),           # Tramp_001F7DF8_00101E28
    # Pass 15: Native AltiVec bone-hierarchy chain
    0x001F7DA0: ("ps3_fast_Adjust_theta_vec", True),       # Adjust_theta_vec
    0x00150138: ("ps3_fast_cParts_calcLocal", True),       # cParts_calcLocal
    0x0014A170: ("ps3_fast_cModel_calcPartsInline", True), # cModel_calcPartsInline
    # Pass 15: CRI Sofdec & Sony libmpeg FMV 60 Hz hotspots
    0x003691D8: ("ps3_fast_MPV_CheckDelim", True),         # MPV_CheckDelim
    0x00369370: ("ps3_fast_MPV_SearchDelim", True),        # MPV_SearchDelim
    0x0039EEA8: ("ps3_fast_copyRefImage", True),           # _copyRefImage
    0x0039EDB8: ("ps3_fast_copyAddRefImage", True),        # _copyAddRefImage
    0x0039EF68: ("ps3_fast_dmaRefImage", True),            # dmaRefImage
    0x0039ECB8: ("ps3_fast_waitIpuIdle", True),            # _waitIpuIdle
    0x003A0DE8: ("ps3_fast_waitIpuIdle", True),            # _waitIpuIdle (dup)
    0x0039E7C0: ("ps3_fast_sceMpegWaitIpuIdle", True),     # _sceMpegWaitIpuIdle
    0x0039E928: ("ps3_fast_sceMpegWaitIpuIdle64", True),   # _sceMpegWaitIpuIdle64
    # Pass 15: Sony libmpeg 16-pixel luma & 8-pixel chroma AltiVec motion comp
    0x0039F0E8: ("ps3_fast_rix_000", True),                # _rix_000
    0x0039F1F8: ("ps3_fast_rix_001", True),                # _rix_001
    0x0039F380: ("ps3_fast_rix_010", True),                # _rix_010
    0x0039F4E8: ("ps3_fast_rix_011", True),                # _rix_011
    0x0039F6E0: ("ps3_fast_rix_100", True),                # _rix_100
    0x0039F830: ("ps3_fast_rix_101", True),                # _rix_101
    0x0039F9F8: ("ps3_fast_rix_110", True),                # _rix_110
    0x0039FBA0: ("ps3_fast_rix_111", True),                # _rix_111
    0x0039F160: ("ps3_fast_ri0_000", True),                # _ri0_000
    0x0039F2B0: ("ps3_fast_ri0_001", True),                # _ri0_001
    0x0039F430: ("ps3_fast_ri0_010", True),                # _ri0_010
    0x0039F5E0: ("ps3_fast_ri0_011", True),                # _ri0_011
    0x0039F780: ("ps3_fast_ri0_100", True),                # _ri0_100
    0x0039F910: ("ps3_fast_ri0_101", True),                # _ri0_101
    0x0039FAD0: ("ps3_fast_ri0_110", True),                # _ri0_110
    0x0039FCC0: ("ps3_fast_ri0_111", True),                # _ri0_111
    # Pass 16: Hot leaf geometry & Clover FMV HLEs
    0x00133408: ("ps3_fast_func_00133408", True),          # Leaf 3D AABB overlap test
    0x002A38E8: ("ps3_fast_func_002A38E8", True),          # VU0 matrix load + transform + vclipw
    0x002A3930: ("ps3_fast_func_002A3930", True),          # VU0 point transform + vclipw
    0x0039CF10: ("ps3_fast_getRef0", True),                # libmpeg _getRef0
    0x0039EAA8: ("ps3_fast_sceMpegNextBit", True),         # libmpeg _sceMpegNextBit
    0x0039DB28: ("ps3_fast_motionVector", True),           # libmpeg _motionVector
    # Pass 17 Track D: Clover FMV & CRI Lock hooks (defined in ps3_fmv_cri_hooks.cpp)
    0x0039D398: ("ps3_fast_doMC", True),                   # _doMC_0x39d398
    0x0039E0F0: ("ps3_fast_decMB0", True),                 # _decMB0_0x39e0f0
    0x0039E648: ("ps3_fast_sceMpegMbAddressIncrement", True),  # _sceMpegMbAddressIncrement_0x39e648
    0x0039EB90: ("ps3_fast_sceMpegPeepBit", True),         # _sceMpegPeepBit_0x39eb90
    0x0039FDD8: ("ps3_fast_receiveDataFromIPU", True),     # receiveDataFromIPU_0x39fdd8
    0x0039DF50: ("ps3_fast_motionVectors", True),          # _motionVectors_0x39df50
    0x00324C90: ("ps3_fast_ADXM_Lock", True),              # func_00324C90_0x324c90
    0x00324D18: ("ps3_fast_ADXM_Unlock", True),            # func_00324D18_0x324d18
    0x0033B568: ("ps3_fast_CRI_Lock", True),               # func_0033B568_0x33b568
    0x0033B5C8: ("ps3_fast_CRI_Unlock", True),             # func_0033B5C8_0x33b5c8
    # Pass 17 Track A: Stage 1-1 Hot Native HLEs (defined in ps3_godhand_hooks.cpp)
    0x001F7E28: ("ps3_fast_capVu0LengthSq", True),         # capVu0LengthSq
    0x0012F600: ("ps3_fast_func_0012F600", True),          # Spatial-grid poly flag clear
    0x0012F750: ("ps3_fast_func_0012F750", True),          # Spatial-grid poly ray/segment collision
    0x0031BE88: ("ps3_fast_func_0031BE88", True),          # Navmesh shortest-path iterative DFS
    0x002AA6E0: ("ps3_fast_cIDBase_calcEntries", True),    # 2D HUD/UI hierarchy transform
    0x00107360: ("ps3_fast_func_00107360", True),          # Capsule-vs-sphere/cylinder pushout
    0x001067B8: ("ps3_fast_func_001067B8", True),          # Sphere-list pushout fast-reject
    # Pass 18 Track 2: Stage 1-1 Top Real-PS3 EE Native HLEs (defined in ps3_godhand_hooks.cpp)
    0x00159AD0: ("ps3_fast_func_00159AD0", True),          # RecDecode cubic Hermite animation eval
    0x0012ED60: ("ps3_fast_func_0012ED60", True),          # Spatial-grid raycast driver
    0x0012F288: ("ps3_fast_func_0012F288", True),          # Spatial-grid ray AABB & cell index setup
    0x0012F4C8: ("ps3_fast_func_0012F4C8", True),          # Spatial-grid 3D cell flag clear
    0x002AAA40: ("ps3_fast_cIDBase_move", True),           # 2D HUD/UI manager tick
    0x002ABDC0: ("ps3_fast_func_002ABDC0", True),          # HUD anim early-exit #1
    0x002AC048: ("ps3_fast_cIDBase_stepMoveAnim", True),   # HUD anim early-exit #2
    0x002AC1C0: ("ps3_fast_func_002AC1C0", True),          # HUD anim early-exit #3
    0x002AC298: ("ps3_fast_func_002AC298", True),          # HUD anim early-exit #4
    0x002AC378: ("ps3_fast_func_002AC378", True),          # HUD anim early-exit #5
    0x001F9070: ("ps3_fast_HitBox_containsPoint", True),   # 3D padded HitBox point containment
    # Pass 25: Heavy-view EE hotspots (defined in ps3_godhand_hooks.cpp)
    0x00131E10: ("ps3_fast_ChkLine", True),                # Stepped & direct collision raycast wrapper
    0x00149EB8: ("ps3_fast_cModel_calcParts", True),       # Fused AltiVec root + bone chain
    0x001501D0: ("ps3_fast_func_001501D0", True),          # cParts::calcWorld fast AltiVec multiply
    0x001503B8: ("ps3_fast_func_001503B8", True),          # part world * local pivot translation
}

# Pass 28: Self-contained inline-entry native wrappers (zero header / zero PCH rebuild).
# Emits `extern "C" bool <sym>(...);` and `static void <fn>_orig(...)` inside the target .cpp only,
# keeping callers on fast directCallFast with zero dispatchGuestBranch overhead.
# Maps base-ELF entry PC -> (extern "C" bool symbol name, __builtin_expect hit polarity 0|1).
INLINE_ENTRY_WRAPS: Dict[int, Tuple[str, int]] = {
    0x001F8AD8: ("ps3_fast_func_001F8AD8", 1),  # AltiVec 8-corner OBB frustum test
    0x00158328: ("ps3_fast_func_00158328", 1),  # Native C++ character bone animation evaluator
    0x0031A650: ("ps3_fast_func_0031A650", 1),  # OT DMA queue wrapper + inlined 0x14FF00
    0x002BA250: ("ps3_fast_func_002BA250", 1),  # Object pool GC scanner fast-path
    0x0014EFA8: ("ps3_fast_func_0014EFA8", 0),  # cObjBase_KageDraw early-exits + off-screen shadow cull
    0x001573C8: ("ps3_fast_func_001573C8", 1),  # Leaf 2D XZ point-in-quad containment
    0x001F8488: ("ps3_fast_cArea_HitCheckQuad", 1),  # cArea_HitCheckQuad (inlines 0x1573C8, zero stack)
    # Pass 55: Top r101 gameplay & split-screen EE hotspots
    0x00155D60: ("ps3_fast_func_00155D60", 1),  # Mesh node value write (skips empty NOP countdown loop)
    0x0014B6F8: ("ps3_fast_cModel_getMeshPtr", 1),  # Direct mesh linked-list walk
    0x00319D60: ("ps3_fast_cModel_setNodeValues", 1),  # O(N) fused mesh list node value write
    0x002AD748: ("ps3_fast_func_002AD748", 1),  # Cloth/cape spring-mass force solver (10-12.5% EE)
    0x0014D828: ("ps3_fast_func_0014D828", 1),  # Dynamic world-light selection per model (4.3-9.4% EE)
    # Pass 67: Stage/model visibility + static UV-scroll fast-exit
    0x00319848: ("ps3_fast_func_00319848", 1),  # Fused per-model visibility + AltiVec OBB frustum test
    0x00319970: ("ps3_fast_func_00319970", 1),  # Static-chunk UV-scroll early-exit (skips 160B stack frame)
    # Split-screen EE hotspots. Keep caller and dispatch-table symbols unchanged.
    0x00135250: ("ps3_fast_func_00135250", 1),    # X/Z/Y AABB overlap with COP1 register results
    0x002D4DC8: ("ps3_fast_cSpline_setBasePoint", 1),  # Transpose control points and build coefficients
    0x002D4EF8: ("ps3_fast_cSpline_getPoint", 1),      # Evaluate the ribbon spline with the libvu0 operation order
    0x002EDEA0: ("ps3_fast_func_002EDEA0", 1),        # Sample one ribbon segment, including both cSpline calls
}

# Self-contained 2P Split-Screen Co-op around-wrappers (zero header / zero PCH rebuild;
# defined in platform/ps3_coop.cpp). Emits `extern "C" void <sym>(..., void(*)(...));`
# and `static void <fn>_orig(...)` inside only the target .cpp files.
COOP_AROUND_WRAPS: Dict[int, str] = {
    0x0031A808: "ps3_coop_hook_padPoll",
    0x0031C4E0: "ps3_coop_hook_createPlayer",
    0x00149738: "ps3_coop_hook_setupModel",
    0x002A5EC0: "ps3_coop_hook_stageLoad",
    0x0030F090: "ps3_coop_hook_moveObj",
    0x001FCF20: "ps3_coop_hook_damageCheck",
    0x001F7858: "ps3_coop_hook_actionBtnSet",
    0x001601D8: "ps3_coop_hook_subScrMove",
    0x00140E58: "ps3_coop_hook_cockpitMove",
    0x00138F98: "ps3_coop_hook_camPreMove",
    0x00138FC8: "ps3_coop_hook_camPostMove",
    0x002000F8: "ps3_coop_hook_doorExec",
    0x001FAF20: "ps3_coop_hook_setSkill",
    0x001FB8B8: "ps3_coop_hook_setGodReel",
    0x002C05B0: "ps3_coop_hook_setCheckPoint",
    0x002BF948: "ps3_coop_hook_retryCheckPoint",
    0x0015FBA8: "ps3_coop_hook_trans",
    0x0015FC10: "ps3_coop_hook_postFxAndSplit",
    0x002A9498: "ps3_coop_hook_arenaInit",
    0x00149AD8: "ps3_coop_hook_setTexExchange",
    0x002CDFF0: "ps3_coop_hook_seVoiceSetup",
    0x002A87E8: "ps3_coop_hook_camFadeObj",
    0x00276478: "ps3_coop_hook_camFadeBoss",
    0x00123160: "ps3_coop_hook_camFadePl",
    0x002AEFA8: "ps3_coop_hook_messageUpdate",
    0x002F02B8: "ps3_coop_hook_espWobbleTrans",
    0x00150098: "ps3_coop_hook_initPartsPool",
    0x001492E8: "ps3_coop_hook_initMeshPool",
    0x002A9538: "ps3_coop_hook_heapAlloc",
    0x002A9680: "ps3_coop_hook_heapFree",
    # Pass 65: Native 2P teleports, cutscenes, barriers, rumble, dual-listener 3D audio, Ring & pickups
    0x0012CE60: "ps3_coop_hook_plSetPos",
    0x00296458: "ps3_coop_hook_eventPlayStart",
    0x00297128: "ps3_coop_hook_eventEndPlay",
    0x002C39B0: "ps3_coop_hook_softEvtStart",
    0x002C3C10: "ps3_coop_hook_softEvtEnd",
    0x001BDCE8: "ps3_coop_hook_barrierCloseHard",
    0x001BDC20: "ps3_coop_hook_barrierCloseSoft",
    0x001BD120: "ps3_coop_hook_barrierCloseSoft",
    0x001A4E88: "ps3_coop_hook_barrierCloseHard",
    0x001AD9C8: "ps3_coop_hook_barrierCloseHard",
    0x0017B6E8: "ps3_coop_hook_barrierCloseSoft",
    0x001BD178: "ps3_coop_hook_barrierLockA1",
    0x001A4F28: "ps3_coop_hook_barrierLockA1",
    0x001332D0: "ps3_coop_hook_barrierCollA2",
    0x00133330: "ps3_coop_hook_barrierCollA2",
    0x0031BB08: "ps3_coop_hook_padActSet",
    0x0031BB80: "ps3_coop_hook_padActUpdate",
    0x002CA718: "ps3_coop_hook_sndDieDemoStart",
    0x002CA518: "ps3_coop_hook_sndMain",
    0x002CC150: "ps3_coop_hook_sndUpdateListener",
    0x002CE588: "ps3_coop_hook_sndSeVoicePlay",
    0x002CF058: "ps3_coop_hook_sndCalcPanDist",
    0x001EFA50: "ps3_coop_hook_ringApplyRules",
    0x002C4A18: "ps3_coop_hook_ringEndBattle",
    0x001C20C8: "ps3_coop_hook_itemSetPicked",
    # Phase 2: God Hand Premium Mod (.text hit-reaction overrides), Azel L1, Co-op Human Slingshot
    0x0010A408: "ps3_premium_mod_hook_set_hit_reaction_a",
    0x0010A420: "ps3_premium_mod_hook_set_hit_reaction_b",
    0x002A9648: "ps3_azel_hook_heapShrink",
    0x001FAC58: "ps3_coop_slingshot_hook_rouletteOpenGate",  # R1 checks the first orb, not the count
    0x001F7900: "ps3_coop_slingshot_hook_setCommandList",
    0x00125F38: "ps3_coop_slingshot_hook_rouletteDispatch",
}

# PS3 60 FPS gameplay timing/parity around-wrappers (defined in platform/ps3_sixty_fps.cpp).
# Each function body is emitted as `static void <fn>_orig(...)` and wrapped by the public `<fn>(...)`
# entry point so BOTH direct C++ calls and indirect dispatch table / overlay calls pass through the hook.
SIXTY_FPS_AROUND_FUNCS: Dict[int, str] = {
    0x002A6690: "ps3_60fps_hook_gameLoop",            # cGame_gameLoop
    0x00290250: "ps3_60fps_hook_emManageMain",        # cEmManage_Main
    0x00157568: "ps3_60fps_hook_setMotionInfo",       # setMotionInfo
    0x00158288: "ps3_60fps_hook_setMotionStep",       # SetMotionStep
    0x00157C18: "ps3_60fps_hook_moveMotion",          # moveMotion
    0x002C7FD0: "ps3_60fps_hook_motionSeqCtr",        # Motion_seq_ctr
    0x001FE348: "ps3_60fps_hook_setHitStop",          # SetField_ACD0 (set hitstop)
    0x0030F228: "ps3_60fps_hook_moveEffect",          # MoveEffect
    0x002F01B8: "ps3_60fps_hook_espWobble",           # EspWobble_step
    0x001F6F58: "ps3_60fps_hook_timedButtonTick",     # TimedButton_tick
    0x001F70C8: "ps3_60fps_hook_actionButtonCheck",   # ActionButton_check
    0x00307388: "ps3_60fps_hook_classFade",           # classFADE
    0x00160C48: "ps3_60fps_hook_fadeOverlay",         # FadeOverlay_tick
    0x00145238: "ps3_60fps_hook_rouletteUpdate",      # God Roulette countdown
    0x00145810: "ps3_60fps_hook_rouletteSpin1",       # God Roulette spin decay 1
    0x00145FC8: "ps3_60fps_hook_rouletteSpin2",       # God Roulette spin decay 2
    0x00114608: "ps3_60fps_hook_playerRouletteState", # cPl God Roulette master timer
    0x001C2C40: "ps3_60fps_hook_enemyHitStun",        # cEm00_stepHitStun
    0x00126820: "ps3_60fps_hook_slotCooldown",        # cEm00_updateSlotCooldown
    0x001B5430: "ps3_60fps_hook_startStun",           # StunObj_startStun
    0x00138558: "ps3_60fps_hook_cameraVib",           # cCamera_stepVib
    0x002557F8: "ps3_60fps_hook_enemyBackJump",       # cEm00 st2f5=9 backward jump
    0x00256898: "ps3_60fps_hook_enemySt11",           # cEm00 st2f5=11 slow-mo exit guard
    0x002C3678: "ps3_60fps_hook_scenarioMove",        # cScenario_move
    0x002D57C8: "ps3_60fps_hook_taskWorkStep",        # cTaskWork_step
    0x002C4040: "ps3_60fps_hook_scenarioIsCamEnd",    # cScenario_isCamEnd
    0x0010F720: "ps3_60fps_hook_mash10f720",          # cPl rapid-mash grab 1
    0x001162C0: "ps3_60fps_hook_mash1162c0",          # cPl rapid-mash grab 2
    0x00116A88: "ps3_60fps_hook_mash116a88",          # cPl rapid-mash grab 3 (Pummel)
    0x001179C8: "ps3_60fps_hook_mash1179c8",          # cPl rapid-mash grab 4
    0x00118158: "ps3_60fps_hook_mash118158",          # cPl rapid-mash grab 5
    0x00118690: "ps3_60fps_hook_mash118690",          # cPl rapid-mash grab 6
    0x00118B68: "ps3_60fps_hook_mash118b68",          # cPl rapid-mash grab 7
    0x001191A0: "ps3_60fps_hook_mash1191a0",          # cPl rapid-mash grab 8
    0x00119750: "ps3_60fps_hook_mash119750",          # cPl rapid-mash grab 9
    0x00119BF0: "ps3_60fps_hook_mash119bf0",          # cPl rapid-mash grab 10
    0x0011FD10: "ps3_60fps_hook_mash11fd10",          # cPl rapid-mash grab 11
}

# The 7 SLUS-21503 `lui $at, 0x3F80` speed-rate sites (1.0f in 30 FPS / cutscenes <-> 0.5f in 60 FPS gameplay)
# and their enclosing base function entry PCs.
SIXTY_FPS_SPEED_FUNCS: Set[int] = {
    0x00290250, # cEmManage_Main (0x29059c: Enemy Speed & Physics)
    0x003029C0, # func_003029C0  (0x302d04: Special Attack Speed)
    0x0010D3A8, # func_0010D3A8  (0x10d694: God Hand Gauge Drain Speed)
    0x0010B780, # UpdateBossPhase_10B780 (0x10b7b8: Gene in Menu Speed)
    0x002FC9A8, # StepObj_advanceFrame   (0x2fca8c: ESP effect frame step)
    0x002FCAC8, # EspAnim_step           (0x2fcb2c: ESP UV/tex anim step)
    0x002FCF88, # EspAnim2_stepLoop      (0x2fcff0: ESP loop anim step)
}
SIXTY_FPS_SPEED_PCS: Set[int] = {
    0x0029059C,
    0x00302D04,
    0x0010D694,
    0x0010B7B8,
    0x002FCA8C,
    0x002FCB2C,
    0x002FCFF0,
}
RE_INSN_PC_COMMENT = re.compile(r'^\s*//\s*0x([0-9a-fA-F]+):')

BASE_TABLE_MIN = 0x00100000
BASE_TABLE_MAX = 0x003FDD44
MAX_PROMOTED_GPRS = 12
MAX_PROMOTED_FPRS = 12

# MIPS ABI callee-saved / frame / global pointer registers (prioritized in promotion)
CALLEE_SAVED_GPRS: Set[int] = {16, 17, 18, 19, 20, 21, 22, 23, 28, 29, 30}

# Precompiled regexes
RE_FUNC_DECL = re.compile(
    r'^\s*void\s+([A-Za-z_][A-Za-z0-9_]*_0x([0-9a-fA-F]+))\s*\(\s*uint8_t\s*\*\s*rdram\s*,\s*R5900Context\s*\*\s*ctx\s*,\s*PS2Runtime\s*\*\s*runtime\s*\)\s*;'
)
RE_SDK_ENTRY = re.compile(r'^\s*X\(\s*0x([0-9a-fA-F]+)u?\s*,')
RE_FAST_ENTRY = re.compile(
    r'\{kHk[A-Za-z0-9_]+\s*,\s*0x([0-9a-fA-F]+)u?\s*,\s*"[^"]+"\s*,\s*&::(ps3_fast_[A-Za-z0-9_]+)\s*,'
)

RE_FUNC_DEF = re.compile(
    r'^(\s*void\s+([A-Za-z_][A-Za-z0-9_]*))\(\s*uint8_t\s*\*\s*rdram\s*,\s*R5900Context\s*\*\s*ctx\s*,\s*PS2Runtime\s*\*\s*runtime\s*\)\s*\{'
)
RE_ADDR_COMMENT = re.compile(r'^\s*//\s*Address:\s*0x([0-9a-fA-F]+)\s*-\s*0x([0-9a-fA-F]+)', re.MULTILINE)
RE_CASE_PC = re.compile(r'^\s*case\s+0x([0-9a-fA-F]+)u?\s*:')
RE_CASE_PC_LABEL = re.compile(r'^\s*case\s+0x([0-9a-fA-F]+)u?\s*:\s*goto\s+(label_[0-9a-fA-F]+)\s*;\s*$')
RE_DELAY_GUARD = re.compile(r'^(\s*)if\s*\(\s*ctx->pc\s*==\s*0x([0-9a-fA-F]+)u?\s*\)\s*\{\s*$')
RE_DEAD_DELAY_OR_BRANCH = re.compile(
    r'^\s*ctx->(?:in_delay_slot\s*=\s*(?:true|false)|branch_pc\s*=\s*0x[0-9a-fA-F]+u?)\s*;\s*$'
)
RE_PC_CONST_ASSIGN = re.compile(r'^(\s*)ctx->pc\s*=\s*(0x[0-9a-fA-F]+u?)\s*;\s*$')
RE_PC_ANY_ASSIGN = re.compile(r'^\s*ctx->pc\s*=')
RE_CHECKPOINT_IF = re.compile(r'^(\s*)if\s*\(\s*runtime->eeCheckpointDue\(\)\s*\)\s*\{\s*$')
RE_RETURN_ONLY = re.compile(r'^\s*return\s*;\s*$')
RE_DIRECT_CALL = re.compile(
    r'runtime->dispatchGuestBranch\(\s*rdram\s*,\s*ctx\s*,\s*0x([0-9a-fA-F]+)u\s*,\s*0x([0-9a-fA-F]+)u\s*,\s*0x([0-9a-fA-F]+)u\s*,\s*PS2Runtime::GuestBranchKind::DirectCall\s*,\s*"JAL"\s*\)'
)
RE_INDIRECT_CALL = re.compile(
    r'runtime->dispatchGuestBranch\(\s*rdram\s*,\s*ctx\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*0x([0-9a-fA-F]+)u\s*,\s*0x([0-9a-fA-F]+)u\s*,\s*PS2Runtime::GuestBranchKind::IndirectCall\s*,\s*"JALR"\s*\)'
)
RE_ANY_CALL_FALLTHROUGH = re.compile(
    r'dispatchGuestBranch\(\s*rdram\s*,\s*ctx\s*,\s*[^,]+\s*,\s*0x[0-9a-fA-F]+u\s*,\s*0x([0-9a-fA-F]+)u\s*,\s*PS2Runtime::GuestBranchKind::(?:DirectCall|IndirectCall)\b'
)
RE_DIRECT_JUMP_IF = re.compile(
    r'^(\s*)if\s*\(\s*!\s*runtime->dispatchGuestBranch\(\s*rdram\s*,\s*ctx\s*,\s*0x([0-9a-fA-F]+)u\s*,\s*0x([0-9a-fA-F]+)u\s*,\s*0x0u\s*,\s*PS2Runtime::GuestBranchKind::DirectJump\s*,\s*"J"\s*\)\s*\)\s*\{\s*$'
)
RE_EXT_DIRECT_TARGET = re.compile(
    r'dispatchGuestBranch\([^,]+,\s*[^,]+,\s*0x([0-9a-fA-F]+)u,\s*0x[0-9a-fA-F]+u,\s*0x[0-9a-fA-F]+u,\s*PS2Runtime::GuestBranchKind::Direct(?:Call|Jump)'
)
RE_VCLIPW = re.compile(
    r'^(\s*)\{\s*uint32_t\s+fs_bits\[4\];\s*std::memcpy\(fs_bits,\s*&ctx->vu0_vf\[(\d+)\],\s*sizeof\(fs_bits\)\);\s*'
    r'float\s+ft_w\s*=\s*_mm_cvtss_f32\(_mm_shuffle_ps\(ctx->vu0_vf\[(\d+)\],\s*ctx->vu0_vf\[\3\],\s*_MM_SHUFFLE\(3,3,3,3\)\)\);'
    r'.*ctx->vu0_clip_flags\s*=\s*\(\(ctx->vu0_clip_flags\s*<<\s*6\)\s*\|\s*flags\)\s*&\s*0xFFFFFF;\s*\}\s*$'
)
RE_LWC1_ORIG = re.compile(
    r'^(\s*)\{\s*uint32_t\s+bits\s*=\s*((?:FAST_)?READ32\([^;]+\));\s*float\s+f;\s*std::memcpy\(&f,\s*&bits,\s*sizeof\(f\)\);\s*ctx->f\[(\d+)\]\s*=\s*f;\s*\}\s*$'
)
RE_SWC1_ORIG = re.compile(
    r'^(\s*)\{\s*float\s+f\s*=\s*ctx->f\[(\d+)\];\s*uint32_t\s+bits;\s*std::memcpy\(&bits,\s*&f,\s*sizeof\(bits\)\);\s*((?:FAST_)?WRITE32\([^;]+,\s*bits\));\s*\}\s*$'
)
RE_LWC1_OPT = re.compile(
    r'^(\s*)\{\s*uint32_t\s+bits\s*=\s*((?:FAST_)?READ32\([^;]+\));\s*std::memcpy\(&ctx->f\[(\d+)\],\s*&bits,\s*sizeof\(bits\)\);\s*\}\s*$'
)
RE_SWC1_OPT = re.compile(
    r'^(\s*)\{\s*uint32_t\s+bits;\s*std::memcpy\(&bits,\s*&ctx->f\[(\d+)\],\s*sizeof\(bits\)\);\s*((?:FAST_)?WRITE32\([^;]+,\s*bits\));\s*\}\s*$'
)
RE_MTC1_OPT = re.compile(
    r'^(\s*)\{\s*uint32_t\s+bits\s*=\s*([^;]+);\s*std::memcpy\(&ctx->f\[(\d+)\],\s*&bits,\s*sizeof\(bits\)\);\s*\}\s*$'
)
RE_FUSED_F_STORE = re.compile(
    r'std::memcpy\(&ctx->f\[(\d+)\],\s*&(_b\d+|bits),\s*sizeof\(\2\)\);'
)
RE_SP_GP_READ = re.compile(
    r'(?<![A-Za-z0-9_])READ(8|16|32|64|128)\(\s*(ADD32\(\s*GPR_U32\(\s*ctx\s*,\s*(?:28|29)\s*\)\s*,\s*[^()]+\)|GPR_U32\(\s*ctx\s*,\s*(?:28|29)\s*\))\s*\)'
)
RE_SP_GP_WRITE = re.compile(
    r'(?<![A-Za-z0-9_])WRITE(8|16|32|64|128)\(\s*(ADD32\(\s*GPR_U32\(\s*ctx\s*,\s*(?:28|29)\s*\)\s*,\s*[^()]+\)|GPR_U32\(\s*ctx\s*,\s*(?:28|29)\s*\))\s*,'
)
RE_LABEL = re.compile(r'^\s*(label_[0-9a-fA-F]+)\s*:')
RE_LABEL_STANDALONE = re.compile(r'^\s*(label_[0-9a-fA-F]+)\s*:\s*$')
RE_LABEL_ANY_REF = re.compile(r'\b(label_[0-9a-fA-F]+)\b')
RE_GOTO_INTERNAL = re.compile(r'^\s*goto\s+(label_[0-9a-fA-F]+)\s*;\s*$')
RE_GOTO_ANY_LABEL = re.compile(r'\bgoto\s+label_([0-9a-fA-F]+)\s*;')
RE_DIRECT_OR_DISPATCH_CALL = re.compile(
    r'^\s*if\s*\(\s*!\s*runtime->(?:dispatchGuestBranch|directCallFast|directCallNativeFast|directCallNativeFallbackFast|directIndirectCallFast)\('
)
RE_DIRECT_JUMP_STMT = re.compile(
    r'^\s*runtime->(?:directJumpFast|directJumpNativeFast|directJumpNativeFallbackFast)\('
)
RE_BRANCH_TAKEN_IF = re.compile(r'^\s*if\s*\(\s*branch_taken_[0-9a-fA-Fx]+\s*\)\s*\{\s*$')
RE_PC_HARD_BARRIER = re.compile(
    r'SignalException|ps2_syscalls::|ps2_stubs::|handleSyscall|handleBreak|handleTrap|handleTLB|'
    r'executeVU0|vu0StartMicroProgram|PS2_SYSCALL|eeCheckpointDue|PS_LOG_|runtime->|throw\b|'
    r'\breturn\b|\bgoto\b|\bswitch\b|\bcase\b|\bdefault\b|\bfor\b|\bwhile\b'
)
RE_CTX_PC_READ = re.compile(r'ctx->pc\b(?!\s*=[^=])')
RE_NO_ENTRY_PC_FORBID = re.compile(
    r'switch\s*\(\s*ctx->pc\s*\)|eeCheckpointDue|handleSyscall|handleBreak|handleTrap|handleTLB|'
    r'SignalException|TODO_NAMED|ps2_syscalls::|ps2_stubs::|getRegU32'
)

# Pass 4 (Scalar GPR + FPR Promotion) regexes
RE_GPR_SCALAR_READ = re.compile(r'(?<![A-Za-z0-9_])GPR_(U32|S32|U64|S64)\(\s*ctx\s*,\s*(\d+)\s*\)')
RE_GPR_SCALAR_WRITE_START = re.compile(r'(?<![A-Za-z0-9_])SET_GPR_(S32|U32|ZE32|U64|S64)\(\s*ctx\s*,\s*(\d+)\s*,\s*')
RE_GPR_VEC_ANY = re.compile(r'(?<![A-Za-z0-9_])(?:SET_)?GPR_VEC\(\s*ctx\s*,\s*(\d+)\b')
RE_VEC_SQ = re.compile(r'^(\s*)(?:FAST_|SYNC_)?WRITE128\([^;]+,\s*GPR_VEC\(\s*ctx\s*,\s*(\d+)\s*\)\s*\)\s*;\s*$')
RE_VEC_LQ = re.compile(r'^(\s*)SET_GPR_VEC\(\s*ctx\s*,\s*(\d+)\s*,\s*(?:FAST_|SYNC_)?READ128\([^;]+\)\s*\)\s*;\s*$')
RE_VEC_MOV = re.compile(
    r'^(\s*)if\s*\((.+)\)\s*SET_GPR_VEC\(\s*ctx\s*,\s*(\d+)\s*,\s*GPR_VEC\(\s*ctx\s*,\s*(\d+)\s*\)\s*\)\s*;\s*$'
)
RE_RUNTIME_CALL_BLOCK = re.compile(
    r'^(\s*)if\s*\(\s*!\s*runtime->(?:dispatchGuestBranch|directCallFast|directCallNativeFast|directCallNativeFallbackFast|directIndirectCallFast|handleSyscall)\('
)
RE_RUNTIME_DIRECT_JUMP = re.compile(
    r'^(\s*)runtime->(?:directJumpFast|directJumpNativeFast|directJumpNativeFallbackFast)\('
)
RE_RUNTIME_VOID_DISPATCH = re.compile(r'^(\s*)\(void\)runtime->dispatchGuestBranch\(')
RE_RUNTIME_STANDALONE_STMT = re.compile(
    r'^(\s*)(?:runtime->(?:handleBreak|handleTrap|handleTLB\w*|clearLLBit|executeVU0\w*|vu0StartMicroProgram)|ps2_syscalls::|ps2_stubs::)'
)
RE_RUNTIME_STORE128_VEC = re.compile(
    r'^(\s*)runtime->Store128\([^;]+,\s*GPR_VEC\(\s*ctx\s*,\s*(\d+)\s*\)\s*\)\s*;\s*$'
)
RE_SIGNAL_EXC_STMT = re.compile(r'runtime->SignalException\([^)]+\);')
RE_CTX_RAW_R = re.compile(r'ctx->r\b')

# FPR promotion regexes
RE_CTX_F_ANY = re.compile(r'ctx->f\[(\d+)\]')
RE_CTX_F_ADDR = re.compile(r'&ctx->f\[(\d+)\]')
RE_CTX_F_ASSIGN = re.compile(r'ctx->f\[(\d+)\]\s*=')
RE_FPU_FORBID_FOR_REG = re.compile(
    r'FPU_(?:CVT_|ROUND_|TRUNC_|CEIL_|FLOOR_)|SET_GPR_'
)
RE_FPU_ARITH_OP = re.compile(
    r'FPU_(?:ADD_S|SUB_S|MUL_S|DIV_S|SQRT_S|ABS_S|MOV_S|NEG_S|C_|SET_ACC)|ps2Fpu(?:Divide|Sqrt|Rsqrt)|ctx->f_acc'
)
RE_FPU_SET_ACC_START = re.compile(r'FPU_SET_ACC\(\s*ctx\s*,\s*')

# Pass 5 (Base-pointer range-check coalescing) regexes
RE_MEM_OP_START = re.compile(r'(?<![A-Za-z0-9_])(READ|WRITE)(8|16|32|64|128)\(')
RE_BASE_ADDR_ADD = re.compile(r'^ADD32\(\s*\(\(uint32_t\)_r(\d+)\)\s*,\s*(0x[0-9a-fA-F]+u?|\d+u?)\s*\)$')
RE_BASE_ADDR_ZERO = re.compile(r'^\(\(uint32_t\)_r(\d+)\)$')
RE_PROMOTED_REG_WRITE = re.compile(r'\b_r(\d+)\s*=(?!=)')
RE_SIMPLE_SINGLE_REG_ASSIGN = re.compile(r'^\s*\(_r(\d+)\s*=(?!=)[^;]+\)\s*;\s*$')


def parse_functions_header(header_path: Path, min_addr: int = 0, max_addr: int = 0xFFFFFFFF) -> Dict[int, str]:
    funcs: Dict[int, str] = {}
    with header_path.open("r", encoding="utf-8") as f:
        for line in f:
            m = RE_FUNC_DECL.match(line)
            if m:
                name = m.group(1)
                addr = int(m.group(2), 16)
                if min_addr <= addr < max_addr:
                    funcs[addr] = name
    return funcs


def parse_sdk_excludes(sdk_inc_path: Path) -> Set[int]:
    excludes: Set[int] = set(EXPLICIT_HOOKED_EXCLUDES)
    with sdk_inc_path.open("r", encoding="utf-8") as f:
        for line in f:
            m = RE_SDK_ENTRY.match(line)
            if m:
                excludes.add(int(m.group(1), 16))
    return excludes


def parse_fast_native_hooks(hooks_cpp_path: Optional[Path]) -> Dict[int, str]:
    hooks: Dict[int, str] = {}
    if hooks_cpp_path is None or not hooks_cpp_path.is_file():
        return hooks
    with hooks_cpp_path.open("r", encoding="utf-8") as f:
        for line in f:
            m = RE_FAST_ENTRY.search(line)
            if m:
                addr = int(m.group(1), 16)
                sym = m.group(2)
                hooks[addr] = sym
    if len(hooks) < 34:
        raise RuntimeError(f"Expected >= 34 ps3_fast_* hooks in {hooks_cpp_path}, found {len(hooks)}")
    return hooks


def scan_base_corpus_metadata(
    src_dir: Path,
    base_funcs: Dict[int, str],
    excludes: Set[int],
    fast_hooks: Dict[int, str],
) -> Tuple[Set[int], Set[int]]:
    """Single pass over base generated/*.cpp to identify:
    1. Entry-only leaf base functions eligible for directCallNativeFast.
    2. All static DirectCall/DirectJump target addresses (to verify no external
       interior jump targets any dense JALR-only function).
    """
    eligible: Set[int] = set()
    ext_targets: Set[int] = set()
    for entry in src_dir.iterdir():
        if not entry.is_file() or entry.suffix != ".cpp" or entry.name == "register_functions.cpp":
            continue
        text = entry.read_text(encoding="utf-8")
        for dm in RE_EXT_DIRECT_TARGET.finditer(text):
            ext_targets.add(int(dm.group(1), 16))
        m_addr = RE_ADDR_COMMENT.search(text)
        if not m_addr:
            continue
        pc = int(m_addr.group(1), 16)
        if (
            pc not in base_funcs
            or pc in excludes
            or pc in fast_hooks
            or pc in WRAP_NATIVE_FUNCS
        ):
            continue
        if RE_NO_ENTRY_PC_FORBID.search(text):
            continue
        if RE_CTX_PC_READ.search(text):
            continue
        eligible.add(pc)
    return eligible, ext_targets


def scan_module_ext_targets(mod_dir: Path) -> Set[int]:
    targets: Set[int] = set()
    for f in mod_dir.iterdir():
        if not f.is_file() or f.suffix != ".cpp" or f.name.endswith("_pack.cpp"):
            continue
        text = f.read_text(encoding="utf-8")
        for dm in RE_EXT_DIRECT_TARGET.finditer(text):
            targets.add(int(dm.group(1), 16))
    return targets


def find_matching_paren(s: str, open_idx: int) -> int:
    """Given index of '(', return index of matching ')' or -1."""
    depth = 0
    for idx in range(open_idx, len(s)):
        ch = s[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def split_top_level_comma(s: str) -> int:
    """Return index of first top-level comma in argument string `s`, or -1."""
    depth = 0
    for idx, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            return idx
    return -1


def find_func_body_bounds(lines: List[str]) -> Tuple[int, int, int]:
    """Return (func_open_idx, body_start, func_close_idx) for the recompiled function."""
    func_open_idx = -1
    func_close_idx = -1
    cur_depth = 0
    func_body_depth = -1
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if not s or s.startswith("//"):
            continue
        opens = s.count("{")
        closes = s.count("}")
        if func_open_idx < 0 and "uint8_t* __restrict__ rdram" in ln and ln.rstrip().endswith("{"):
            func_open_idx = idx
            func_body_depth = cur_depth + opens
        elif func_open_idx >= 0 and cur_depth == func_body_depth and closes > opens and s == "}":
            func_close_idx = idx
            break
        cur_depth += opens - closes
    if func_open_idx < 0 or func_close_idx < 0:
        return -1, -1, -1
    body_start = func_open_idx + 1
    while body_start < func_close_idx:
        st = lines[body_start].strip()
        if st.startswith("#ifdef PS2_FUNCTION_LOG_TRACKER"):
            while body_start < func_close_idx and not lines[body_start].strip().startswith("#endif"):
                body_start += 1
            body_start += 1
            continue
        if not st or st.startswith("//"):
            body_start += 1
            continue
        break
    return func_open_idx, body_start, func_close_idx


def find_entry_dispatch_span(lines: List[str], body_start: int, func_close_idx: int) -> Tuple[int, int]:
    """Locate the entry ctx->pc dispatch construct right after `body_start` (or wrap line).
    Returns (start_idx, end_idx_exclusive), or (-1, body_start) if none exists.
    Handles:
      - `if (__builtin_expect(ctx->pc == 0x...u, 0)) goto label_...;`
      - `if (__builtin_expect(ctx->pc != 0x...u, 0)) { ... }`
      - `if (__builtin_expect(ctx->pc != 0x...u, 0)) switch (...) { ... }`
      - `switch (ctx->pc) { ... }`
    """
    limit = min(func_close_idx, body_start + 8)
    for idx in range(body_start, limit):
        st = lines[idx].strip()
        if not st or st.startswith("//"):
            continue
        if st.startswith("if (__builtin_expect(ctx->pc == ") and "goto label_" in st and st.endswith(";"):
            return idx, idx + 1
        if (
            (st.startswith("if (__builtin_expect(ctx->pc != ") and st.endswith("{"))
            or st == "switch (ctx->pc) {"
        ):
            depth = st.count("{") - st.count("}")
            j = idx + 1
            while j < func_close_idx and depth > 0:
                js = lines[j].strip()
                if js and not js.startswith("//"):
                    depth += js.count("{") - js.count("}")
                j += 1
            return idx, j
        break
    return -1, body_start


def has_mid_body_pc_read(lines: List[str], scan_start: int, func_close_idx: int) -> bool:
    for ln in lines[scan_start:func_close_idx]:
        stripped = ln.strip()
        if not stripped or stripped.startswith("//"):
            continue
        if RE_CTX_PC_READ.search(stripped):
            return True
    return False


def is_single_line_pure_stmt(stripped: str) -> bool:
    """True for self-contained single-line statements (including single-line `{ ... }`
    ALU/FPU/mem blocks and `if (cond) SET_GPR_...;` movz/movn) that cannot branch out,
    unwind, or read ctx->pc."""
    if not stripped or stripped.startswith("//"):
        return True
    if RE_LABEL.match(stripped):
        return False
    if RE_CTX_PC_READ.search(stripped):
        return False
    if RE_PC_HARD_BARRIER.search(stripped):
        return False
    if stripped.count("{") != stripped.count("}"):
        return False
    if re.search(r'\b(?:if|else)\b', stripped):
        if not (stripped.endswith(";") or stripped.endswith("}")):
            return False
    return True


def find_return_only_epilogues(lines: List[str]) -> Set[str]:
    """Return labels whose straight-line body executes only pure epilogue restores and
    exits via a JR $ra return block (provably acyclic -> no eeCheckpointDue needed)."""
    epilogues: Set[str] = set()
    n = len(lines)
    for i, ln in enumerate(lines):
        m = RE_LABEL.match(ln)
        if not m:
            continue
        lbl = m.group(1)
        j = i + 1
        steps = 0
        ok = False
        while j < n and steps < 55:
            s = lines[j].strip()
            steps += 1
            if not s or s.startswith("//") or RE_PC_CONST_ASSIGN.match(s):
                j += 1
                continue
            if s == "{":
                if j + 1 < n and "const uint32_t jumpTarget = GPR_U32(ctx, 31);" in lines[j + 1]:
                    k = j + 2
                    found_ret = False
                    while k < n and k < j + 20:
                        ks = lines[k].strip()
                        if ks == "}":
                            break
                        if (
                            not ks
                            or ks.startswith("//")
                            or ks.startswith("#if")
                            or ks.startswith("#else")
                            or ks.startswith("#endif")
                            or RE_PC_ANY_ASSIGN.match(ks)
                            or RE_RETURN_ONLY.match(ks)
                            or "GuestBranchKind::Return" in ks
                            or is_single_line_pure_stmt(ks)
                        ):
                            if RE_RETURN_ONLY.match(ks):
                                found_ret = True
                            k += 1
                            continue
                        found_ret = False
                        break
                    if found_ret:
                        ok = True
                break
            if is_single_line_pure_stmt(s):
                j += 1
                continue
            break
        if ok:
            epilogues.add(lbl)
    return epilogues


def preprocess_jalr_and_switch(
    lines: List[str],
    func_start_pc: Optional[int],
    func_end_pc: Optional[int],
    ext_interior_targets: Set[int],
    stats: Dict[str, int],
) -> List[str]:
    """Pass 0:
    1. For dense JALR-only functions (no IndirectJump / switch(jumpTarget) / traps /
       external interior targets), prune entry `switch (ctx->pc)` to ONLY provably
       reachable resume PCs (call returns + checkpoint targets) and remove all
       unreachable delay-slot `if (ctx->pc == 0x...u) { ... }` guards.
    2. For ALL functions with an entry `switch (ctx->pc)` (including JALR+JR and
       normal JAL functions), add the fast-path `if (__builtin_expect(ctx->pc != entry, 0))`
       entry guard (verifying entry falls through immediately) and compact >=4-case
       4-byte-aligned switches via `((d >> 2u) | (d << 30u))` (4x smaller jump tables).
    """
    if func_start_pc is None:
        return lines

    # Locate the raw entry `switch (ctx->pc) { ... }`
    sw_start = -1
    sw_end = -1
    for i, ln in enumerate(lines):
        if ln.strip() == "switch (ctx->pc) {":
            sw_start = i
            for j in range(i + 1, len(lines)):
                if lines[j].strip() == "}":
                    sw_end = j
                    break
            break

    if sw_start < 0 or sw_end <= sw_start:
        return lines

    # Parse all switch cases
    switch_cases: List[Tuple[int, str]] = []
    all_parsed = True
    for k in range(sw_start + 1, sw_end):
        st = lines[k].strip()
        if not st or st.startswith("//") or st == "default: break;":
            continue
        mc = RE_CASE_PC_LABEL.match(st)
        if mc:
            switch_cases.append((int(mc.group(1), 16), mc.group(2)))
        else:
            all_parsed = False
            break
    if not all_parsed or not switch_cases:
        return lines

    body_text = "\n".join(lines[sw_end + 1 :])
    has_delay_guards = bool(re.search(r'^\s*if\s*\(\s*ctx->pc\s*==\s*0x[0-9a-fA-F]+u?\s*\)\s*\{', body_text, re.M))
    has_indirect_jump = ("IndirectJump" in body_text) or ("switch (jumpTarget)" in body_text)
    has_exc_or_stub = any(
        tok in body_text
        for tok in ("handleBreak", "handleTrap", "handleTLB", "SignalException", "ps2_syscalls::", "ps2_stubs::")
    )

    # Verify whether entry_pc (if in switch_cases) jumps directly to the label right after switch
    entry_in_cases = any(pc == func_start_pc for pc, _ in switch_cases)
    entry_falls_through = not entry_in_cases
    if entry_in_cases:
        entry_lbl = f"label_{func_start_pc:x}"
        for k in range(sw_end + 1, min(len(lines), sw_end + 12)):
            st = lines[k].strip()
            if not st or st.startswith("//") or RE_PC_CONST_ASSIGN.match(st):
                continue
            if st == f"{entry_lbl}:":
                entry_falls_through = True
            break

    can_strip_jalr = (
        has_delay_guards
        and entry_falls_through
        and not has_indirect_jump
        and not has_exc_or_stub
        and not ext_interior_targets
    )

    removed_line_indices: Set[int] = set()
    kept_cases: List[Tuple[int, str]]

    if can_strip_jalr:
        # 1. Collect all provably reachable resume PCs inside this function
        resume_pcs: Set[int] = set()
        n = len(lines)
        for i in range(sw_end + 1, n):
            ln = lines[i]
            # Call fallthrough PCs (DirectCall & IndirectCall)
            for mc in RE_ANY_CALL_FALLTHROUGH.finditer(ln):
                resume_pcs.add(int(mc.group(1), 16))
            # Checkpoint resume PCs
            if RE_CHECKPOINT_IF.match(ln):
                for b in range(i - 1, max(sw_end, i - 4), -1):
                    mp = RE_PC_CONST_ASSIGN.match(lines[b])
                    if mp:
                        resume_pcs.add(int(mp.group(2).rstrip("u"), 16))
                        break
            # Syscall fallthrough PCs (just in case)
            if "handleSyscall(" in ln:
                for f in range(i + 1, min(n, i + 6)):
                    mp = RE_PC_CONST_ASSIGN.match(lines[f])
                    if mp:
                        resume_pcs.add(int(mp.group(2).rstrip("u"), 16))
                        break

        # 2. Identify all delay-slot guard blocks and internal goto targets OUTSIDE them
        delay_blocks: List[Tuple[int, int, int]] = []  # (start_idx, end_idx_incl, delay_pc)
        in_delay_mask = [False] * n
        i = sw_end + 1
        while i < n:
            mg = RE_DELAY_GUARD.match(lines[i])
            if mg:
                delay_pc = int(mg.group(2), 16)
                depth = 1
                j = i + 1
                while j < n and depth > 0:
                    s = lines[j].strip()
                    if s and not s.startswith("//"):
                        depth += s.count("{") - s.count("}")
                    j += 1
                if depth == 0 and (j - i) <= 16:
                    delay_blocks.append((i, j - 1, delay_pc))
                    for k in range(i, j):
                        in_delay_mask[k] = True
                    i = j
                    continue
            i += 1

        internal_gotos: Set[int] = set()
        for i in range(sw_end + 1, n):
            if in_delay_mask[i]:
                continue
            for mg in RE_GOTO_ANY_LABEL.finditer(lines[i]):
                internal_gotos.add(int(mg.group(1), 16))

        kept_delay_pcs: Set[int] = set()
        for b_start, b_end, delay_pc in delay_blocks:
            if delay_pc not in resume_pcs and delay_pc not in internal_gotos:
                for k in range(b_start, b_end + 1):
                    removed_line_indices.add(k)
                stats["jalr_delay_guards_removed"] += 1
            else:
                kept_delay_pcs.add(delay_pc)

        valid_targets = resume_pcs | kept_delay_pcs
        kept_cases = [(pc, lbl) for pc, lbl in switch_cases if pc in valid_targets and pc != func_start_pc]
        stats["jalr_funcs_stripped"] += 1
    else:
        if entry_falls_through:
            kept_cases = [(pc, lbl) for pc, lbl in switch_cases if pc != func_start_pc]
        else:
            return lines  # ultra-conservative fallback

    # Rebuild the entry dispatch cleanly
    ind = lines[sw_start][: len(lines[sw_start]) - len(lines[sw_start].lstrip())]
    dispatch_lines: List[str] = []
    if len(kept_cases) == 0:
        stats["switch_guarded"] += 1
    elif len(kept_cases) == 1:
        pc0, lbl0 = kept_cases[0]
        dispatch_lines.append(f"{ind}if (__builtin_expect(ctx->pc == 0x{pc0:x}u, 0)) goto {lbl0};")
        stats["switch_guarded"] += 1
    elif len(kept_cases) < 4 or any((pc & 3) != 0 for pc, _ in kept_cases):
        dispatch_lines.append(f"{ind}if (__builtin_expect(ctx->pc != 0x{func_start_pc:x}u, 0)) {{")
        dispatch_lines.append(f"{ind}    switch (ctx->pc) {{")
        for pc, lbl in kept_cases:
            dispatch_lines.append(f"{ind}        case 0x{pc:x}u: goto {lbl};")
        dispatch_lines.append(f"{ind}        default: break;")
        dispatch_lines.append(f"{ind}    }}")
        dispatch_lines.append(f"{ind}}}")
        stats["switch_guarded"] += 1
    else:
        # Compact 4x smaller switch jump table using right-rotate by 2 bits
        min_pc = min(pc for pc, _ in kept_cases)
        dispatch_lines.append(f"{ind}if (__builtin_expect(ctx->pc != 0x{func_start_pc:x}u, 0)) {{")
        dispatch_lines.append(f"{ind}    const uint32_t _gh_sw = ctx->pc - 0x{min_pc:x}u;")
        dispatch_lines.append(f"{ind}    switch ((_gh_sw >> 2u) | (_gh_sw << 30u)) {{")
        for pc, lbl in kept_cases:
            slot = (pc - min_pc) >> 2
            dispatch_lines.append(f"{ind}        case 0x{slot:x}u: goto {lbl};")
        dispatch_lines.append(f"{ind}        default: break;")
        dispatch_lines.append(f"{ind}    }}")
        dispatch_lines.append(f"{ind}}}")
        stats["switch_guarded"] += 1
        stats["switch_compacted"] += 1

    out: List[str] = list(lines[:sw_start])
    out.extend(dispatch_lines)
    for k in range(sw_end + 1, len(lines)):
        if k not in removed_line_indices:
            out.append(lines[k])

    # Strip unreferenced standalone `label_XXXXXX:` lines so stripped JALR functions
    # form long straight-line basic blocks (unblocking Pass 4 prologue elision & Pass 5 coalescing).
    referenced_labels: Set[str] = set()
    for ln in out:
        if RE_LABEL_STANDALONE.match(ln):
            continue
        for ml in RE_LABEL_ANY_REF.finditer(ln):
            referenced_labels.add(ml.group(1))
    pruned: List[str] = []
    for ln in out:
        ml = RE_LABEL_STANDALONE.match(ln)
        if ml and ml.group(1) not in referenced_labels:
            continue
        pruned.append(ln)
    return pruned


def optimize_lwc1_swc1_copies(lines: List[str], stats: Dict[str, int]) -> List[str]:
    """Fuse 1..4-register consecutive/interleaved `lwc1` + `swc1` float copies so
    32-bit values flow directly from READ32 to WRITE32 in GPRs without touching
    FPRs or stalling on `ctx->f[]` / stack LHS. Omits `ctx->f[N]` stores for
    any register provably overwritten before next use."""
    n = len(lines)
    out: List[str] = []

    def is_freg_dead_after(freg: str, start_k: int) -> bool:
        ftok = f"ctx->f[{freg}]"
        k = start_k
        while k < n and k < start_k + 32:
            ks = lines[k].strip()
            if not ks or ks.startswith("//") or RE_PC_CONST_ASSIGN.match(ks):
                k += 1
                continue
            if RE_LABEL.match(ks) or RE_PC_HARD_BARRIER.search(ks):
                return False
            ml2 = RE_LWC1_OPT.match(lines[k])
            if ml2 and ml2.group(3) == freg:
                return True
            if ftok in ks:
                m_ov = re.match(rf'^ctx->f\[{freg}\]\s*=\s*([^;]+);\s*$', ks)
                if m_ov and ftok not in m_ov.group(1):
                    return True
                return False
            if not is_single_line_pure_stmt(ks):
                return False
            k += 1
        return False

    i = 0
    while i < n:
        ml = RE_LWC1_OPT.match(lines[i])
        if not ml:
            out.append(lines[i])
            i += 1
            continue

        # Collect up to 4 consecutive lwc1 loads into distinct FPRs
        loads: List[Tuple[int, str, str, str]] = []  # (idx, indent, read_expr, freg)
        load_fregs: Set[str] = set()
        load_comments: List[str] = []
        j = i
        while j < n and len(loads) < 4:
            s = lines[j].strip()
            if not s or s.startswith("//") or RE_PC_CONST_ASSIGN.match(s):
                if s.startswith("//"):
                    load_comments.append(lines[j])
                j += 1
                continue
            m_l = RE_LWC1_OPT.match(lines[j])
            if m_l and m_l.group(3) not in load_fregs:
                loads.append((j, m_l.group(1), m_l.group(2), m_l.group(3)))
                load_fregs.add(m_l.group(3))
                j += 1
                continue
            break

        # Now collect consecutive swc1 stores whose freg is in load_fregs (no duplicate fregs)
        stores: List[Tuple[int, str, str, str]] = []  # (idx, indent, freg, write_stmt)
        store_fregs: Set[str] = set()
        store_comments: List[str] = []
        k = j
        while k < n and len(stores) < len(loads):
            s = lines[k].strip()
            if not s or s.startswith("//") or RE_PC_CONST_ASSIGN.match(s):
                if s.startswith("//"):
                    store_comments.append(lines[k])
                k += 1
                continue
            m_s = RE_SWC1_OPT.match(lines[k])
            if m_s and m_s.group(2) in load_fregs and m_s.group(2) not in store_fregs:
                stores.append((k, m_s.group(1), m_s.group(2), m_s.group(3)))
                store_fregs.add(m_s.group(2))
                k += 1
                continue
            break

        # Match a trailing slice of `loads` whose register set equals `store_fregs`
        matched = False
        if stores:
            m_cnt = len(stores)
            tail_loads = loads[len(loads) - m_cnt :]
            tail_fregs = {ld[3] for ld in tail_loads}
            if tail_fregs == store_fregs:
                # Emit any leading unmatched loads unchanged
                lead_end = tail_loads[0][0]
                for idx_lead in range(i, lead_end):
                    out.append(lines[idx_lead])

                indent = tail_loads[0][1]
                after_stores = stores[-1][0] + 1
                freg_to_var: Dict[str, str] = {}
                parts: List[str] = []
                for li, (_, _, read_expr, freg) in enumerate(tail_loads):
                    vname = f"_b{li}"
                    freg_to_var[freg] = vname
                    parts.append(f"uint32_t {vname} = {read_expr};")
                for _, _, freg, write_stmt in stores:
                    vname = freg_to_var[freg]
                    # Replace trailing `, bits)` with `, _bN)`
                    w_rw = re.sub(r',\s*bits\)$', f', {vname})', write_stmt)
                    parts.append(f"{w_rw};")
                # Emit ctx->f[freg] store only for registers not provably dead
                for _, _, _, freg in tail_loads:
                    if not is_freg_dead_after(freg, after_stores):
                        vname = freg_to_var[freg]
                        parts.append(f"std::memcpy(&ctx->f[{freg}], &{vname}, sizeof({vname}));")

                out.append(f"{indent}{{ " + " ".join(parts) + " }")
                stats["fp_copy_fused"] += m_cnt
                if m_cnt >= 2:
                    stats["fp_multi_copy_fused"] += 1
                i = after_stores
                matched = True

        if not matched:
            out.append(lines[i])
            i += 1

    return out


def rewrite_set_gpr_line(line: str, promoted_set: Set[int]) -> str:
    """Rewrite SET_GPR_{S32,U32,ZE32,U64,S64}(ctx, N, <expr>) for promoted N using
    balanced parenthesis matching so arbitrarily nested expressions are preserved."""
    out_parts: List[str] = []
    pos = 0
    while True:
        m = RE_GPR_SCALAR_WRITE_START.search(line, pos)
        if not m:
            out_parts.append(line[pos:])
            break
        kind = m.group(1)
        reg = int(m.group(2))
        if reg not in promoted_set:
            out_parts.append(line[pos : m.end()])
            pos = m.end()
            continue
        open_idx = line.find("(", m.start())
        close_idx = find_matching_paren(line, open_idx)
        if close_idx < 0:
            out_parts.append(line[pos : m.end()])
            pos = m.end()
            continue
        expr = line[m.end() : close_idx]
        out_parts.append(line[pos : m.start()])
        if kind in ("S32", "U32"):
            out_parts.append(f"(_r{reg} = (uint64_t)(int64_t)(int32_t)({expr}))")
        elif kind == "ZE32":
            out_parts.append(f"(_r{reg} = (uint64_t)(uint32_t)({expr}))")
        elif kind == "S64":
            out_parts.append(f"(_r{reg} = (uint64_t)(int64_t)({expr}))")
        else:  # U64
            out_parts.append(f"(_r{reg} = (uint64_t)({expr}))")
        pos = close_idx + 1
    return "".join(out_parts)


def rewrite_scalar_gpr_reads(line: str, promoted_set: Set[int]) -> str:
    if not promoted_set:
        return line

    def _repl(m: re.Match) -> str:
        kind = m.group(1)
        reg = int(m.group(2))
        if reg not in promoted_set:
            return m.group(0)
        if kind == "U32":
            return f"((uint32_t)_r{reg})"
        if kind == "S32":
            return f"((int32_t)_r{reg})"
        if kind == "S64":
            return f"((int64_t)_r{reg})"
        return f"(_r{reg})"

    return RE_GPR_SCALAR_READ.sub(_repl, line)


def rewrite_fpu_set_acc(line: str) -> str:
    out_parts: List[str] = []
    pos = 0
    while True:
        m = RE_FPU_SET_ACC_START.search(line, pos)
        if not m:
            out_parts.append(line[pos:])
            break
        open_idx = line.find("(", m.start())
        close_idx = find_matching_paren(line, open_idx)
        if close_idx < 0:
            out_parts.append(line[pos : m.end()])
            pos = m.end()
            continue
        expr = line[m.end() : close_idx]
        out_parts.append(line[pos : m.start()])
        out_parts.append(f"(_f_acc = ({expr}))")
        pos = close_idx + 1
    return "".join(out_parts)


def rewrite_fpr_line(
    line: str,
    promoted_fpr_set: Set[int],
    promote_f_acc: bool,
    clean_fprs: Set[int],
) -> Tuple[str, Set[int], bool]:
    """Rewrite ctx->f[N] and ctx->f_acc accesses on a line for promoted FPRs.
    Returns (rewritten_line, written_fprs_on_line, wrote_f_acc)."""
    written_f: Set[int] = set()
    wrote_acc = False
    if not promoted_fpr_set and not promote_f_acc:
        return line, written_f, wrote_acc

    out = line

    if promoted_fpr_set and "ctx->f[" in out:
        # 1. `lwc1` / `mtc1`: `{ uint32_t bits = EXPR; std::memcpy(&ctx->f[N], &bits, sizeof(bits)); }`
        m_mt = RE_MTC1_OPT.match(out)
        if m_mt:
            freg = int(m_mt.group(3))
            if freg in promoted_fpr_set:
                ind, rhs = m_mt.group(1), m_mt.group(2).strip()
                written_f.add(freg)
                if rhs == "GPR_U32(ctx, 0)":
                    return f"{ind}_f{freg} = 0.0f;", written_f, wrote_acc
                return f"{ind}_f{freg} = ps3BitsToF32({rhs});", written_f, wrote_acc

        # 2. `swc1`: `{ uint32_t bits; std::memcpy(&bits, &ctx->f[N], sizeof(bits)); WRITE32(..., bits); }`
        m_sw = RE_SWC1_OPT.match(out)
        if m_sw:
            freg = int(m_sw.group(2))
            if freg in promoted_fpr_set:
                if freg in clean_fprs:
                    # Keep raw ctx->f[N] read when unmodified since sync (zero LHS + bit-exact)
                    return out, written_f, wrote_acc
                ind, write_stmt = m_sw.group(1), m_sw.group(3)
                w_rw = re.sub(r',\s*bits\)$', f', ps3F32ToBits(_f{freg}))', write_stmt)
                return f"{ind}{w_rw};", written_f, wrote_acc

        # 3. Fused float-copy live store `std::memcpy(&ctx->f[N], &_bK, sizeof(_bK));`
        if "std::memcpy(&ctx->f[" in out:
            def _repl_fused(mf: re.Match) -> str:
                freg = int(mf.group(1))
                vname = mf.group(2)
                if freg not in promoted_fpr_set:
                    return mf.group(0)
                written_f.add(freg)
                return f"_f{freg} = ps3BitsToF32({vname});"

            out = RE_FUSED_F_STORE.sub(_repl_fused, out)

        # 4. Track writes (`ctx->f[N] = ...`)
        for ma in RE_CTX_F_ASSIGN.finditer(out):
            fr = int(ma.group(1))
            if fr in promoted_fpr_set:
                written_f.add(fr)

        # 5. General value uses of `ctx->f[N]` (guaranteed not address-taken for promoted N)
        def _repl_fval(mf: re.Match) -> str:
            freg = int(mf.group(1))
            return f"_f{freg}" if freg in promoted_fpr_set else mf.group(0)

        out = RE_CTX_F_ANY.sub(_repl_fval, out)

    if promote_f_acc:
        if "FPU_SET_ACC(" in out:
            out = rewrite_fpu_set_acc(out)
            wrote_acc = True
        if "ctx->f_acc" in out:
            if re.search(r'ctx->f_acc\s*=', out):
                wrote_acc = True
            out = out.replace("ctx->f_acc", "_f_acc")

    return out, written_f, wrote_acc


def compute_loop_line_masks(lines: List[str], start_idx: int, end_idx: int) -> Tuple[List[bool], List[bool]]:
    """Identify lines inside (1) any backward-branch loop and (2) call-free inner loops."""
    n = len(lines)
    in_any_loop = [False] * n
    in_cf_loop = [False] * n
    label_pos: Dict[str, int] = {}
    is_call_line = [False] * n
    for i in range(start_idx, end_idx):
        ln = lines[i]
        ml = RE_LABEL.match(ln)
        if ml:
            label_pos[ml.group(1)] = i
        if RE_RUNTIME_CALL_BLOCK.match(ln) or RE_RUNTIME_STANDALONE_STMT.match(ln):
            is_call_line[i] = True
    for i in range(start_idx, end_idx):
        mg = RE_GOTO_INTERNAL.match(lines[i])
        if mg:
            lbl = mg.group(1)
            lp = label_pos.get(lbl)
            if lp is not None and lp < i:
                has_call = any(is_call_line[k] for k in range(lp, i + 1))
                for k in range(lp, i + 1):
                    in_any_loop[k] = True
                    if not has_call:
                        in_cf_loop[k] = True
    return in_any_loop, in_cf_loop


def promote_scalar_gprs_and_fprs(
    lines: List[str],
    wrap_end_idx: int,
    can_fallback_false_wrapped: bool,
    stats: Dict[str, int],
) -> List[str]:
    """Pass 4: Sound Loop-Weighted Local Scalar GPR + Scalar FPR Promotion with
    exact straight-line dirty tracking (`clean_gprs`/`clean_fprs`) so calls and
    epilogues only flush registers actually modified since the previous sync."""
    if can_fallback_false_wrapped:
        return lines

    func_open_idx, body_start, func_close_idx = find_func_body_bounds(lines)
    if func_open_idx < 0 or func_close_idx <= func_open_idx + 1:
        return lines

    body_start = max(body_start, wrap_end_idx)
    while body_start < func_close_idx and not lines[body_start].strip():
        body_start += 1

    # Safety skip: stub files using getRegU32, TODO_NAMED, or raw ctx->r[]
    for ln in lines[body_start:func_close_idx]:
        st = ln.strip()
        if not st or st.startswith("//"):
            continue
        if "getRegU32" in st or "TODO_NAMED" in st or RE_CTX_RAW_R.search(st):
            return lines

    disp_start, disp_end = find_entry_dispatch_span(lines, body_start, func_close_idx)
    scan_start = disp_end if disp_start >= 0 else body_start

    in_any_loop, in_cf_loop = compute_loop_line_masks(lines, scan_start, func_close_idx)

    # Analyze scalar & vector GPR usage, scalar FPR usage, and call-boundary count
    scalar_reads: Dict[int, int] = {}
    scalar_writes: Dict[int, int] = {}
    gpr_weighted: Dict[int, int] = {}
    gpr_cf_loop_uses: Dict[int, int] = {}
    gpr_mem_base_uses: Dict[int, int] = {}
    non_sp_vec_uses: Dict[int, int] = {}
    sp_vec_uses: Dict[int, int] = {}
    excluded_vec_regs: Set[int] = set()

    fp_reads: Dict[int, int] = {}
    fp_writes: Dict[int, int] = {}
    fp_arith: Dict[int, int] = {}
    fp_mem_uses: Dict[int, int] = {}
    fp_weighted: Dict[int, int] = {}
    fp_cf_loop_uses: Dict[int, int] = {}
    excluded_fprs: Set[int] = set()
    f_acc_uses = 0
    f_acc_written = False
    f_acc_forbidden = False

    num_sync_calls = 0
    re_checked_base_gpr = re.compile(
        r'(?<![A-Za-z0-9_])(?:READ|WRITE)(?:8|16|32|64|128)\(\s*(?:ADD32\(\s*)?GPR_U32\(\s*ctx\s*,\s*(\d+)\s*\)'
    )

    for idx_l in range(scan_start, func_close_idx):
        ln = lines[idx_l]
        st = ln.strip()
        if not st or st.startswith("//") or st.startswith("#"):
            continue
        wgt = 6 if in_cf_loop[idx_l] else (2 if in_any_loop[idx_l] else 1)

        if RE_RUNTIME_CALL_BLOCK.match(ln) or RE_RUNTIME_STANDALONE_STMT.match(ln):
            num_sync_calls += 1

        # GPR stats
        for m in RE_GPR_SCALAR_READ.finditer(st):
            r = int(m.group(2))
            if 1 <= r <= 31:
                scalar_reads[r] = scalar_reads.get(r, 0) + 1
                gpr_weighted[r] = gpr_weighted.get(r, 0) + wgt
                if in_cf_loop[idx_l]:
                    gpr_cf_loop_uses[r] = gpr_cf_loop_uses.get(r, 0) + 1
        for m in RE_GPR_SCALAR_WRITE_START.finditer(st):
            r = int(m.group(2))
            if 1 <= r <= 31:
                scalar_writes[r] = scalar_writes.get(r, 0) + 1
                gpr_weighted[r] = gpr_weighted.get(r, 0) + wgt
                if in_cf_loop[idx_l]:
                    gpr_cf_loop_uses[r] = gpr_cf_loop_uses.get(r, 0) + 1
        if "READ" in st or "WRITE" in st:
            for mb in re_checked_base_gpr.finditer(st):
                rb = int(mb.group(1))
                if 1 <= rb <= 31:
                    gpr_mem_base_uses[rb] = gpr_mem_base_uses.get(rb, 0) + 1
        if "GPR_VEC(" in st:
            m_sq = RE_VEC_SQ.match(ln)
            m_lq = RE_VEC_LQ.match(ln)
            m_mv = RE_VEC_MOV.match(ln)
            m_s128 = RE_RUNTIME_STORE128_VEC.match(ln)
            is_sp_slot = "GPR_U32(ctx, 29)" in st
            if m_sq:
                r = int(m_sq.group(2))
                if is_sp_slot:
                    sp_vec_uses[r] = sp_vec_uses.get(r, 0) + 1
                else:
                    non_sp_vec_uses[r] = non_sp_vec_uses.get(r, 0) + 1
            elif m_lq:
                r = int(m_lq.group(2))
                if is_sp_slot:
                    sp_vec_uses[r] = sp_vec_uses.get(r, 0) + 1
                else:
                    non_sp_vec_uses[r] = non_sp_vec_uses.get(r, 0) + 1
            elif m_mv:
                rd, rs = int(m_mv.group(3)), int(m_mv.group(4))
                non_sp_vec_uses[rd] = non_sp_vec_uses.get(rd, 0) + 1
                non_sp_vec_uses[rs] = non_sp_vec_uses.get(rs, 0) + 1
            elif m_s128:
                r = int(m_s128.group(2))
                non_sp_vec_uses[r] = non_sp_vec_uses.get(r, 0) + 1
            else:
                for mv in RE_GPR_VEC_ANY.finditer(st):
                    excluded_vec_regs.add(int(mv.group(1)))

        # FPR stats
        if "ctx->f[" in st:
            fregs_in_line = [int(mf.group(1)) for mf in RE_CTX_F_ANY.finditer(st)]
            if RE_FPU_FORBID_FOR_REG.search(st):
                for fr in fregs_in_line:
                    excluded_fprs.add(fr)
            else:
                if "&ctx->f[" in st:
                    is_known_addr = bool(
                        RE_MTC1_OPT.match(ln)
                        or RE_SWC1_OPT.match(ln)
                        or RE_FUSED_F_STORE.search(st)
                    )
                    if not is_known_addr:
                        for ma in RE_CTX_F_ADDR.finditer(st):
                            excluded_fprs.add(int(ma.group(1)))
                is_arith = bool(RE_FPU_ARITH_OP.search(st))
                m_mt = RE_MTC1_OPT.match(ln)
                m_sw = RE_SWC1_OPT.match(ln)
                if m_mt:
                    fr = int(m_mt.group(3))
                    fp_writes[fr] = fp_writes.get(fr, 0) + 1
                    fp_mem_uses[fr] = fp_mem_uses.get(fr, 0) + 1
                    fp_weighted[fr] = fp_weighted.get(fr, 0) + wgt
                    if in_cf_loop[idx_l]:
                        fp_cf_loop_uses[fr] = fp_cf_loop_uses.get(fr, 0) + 1
                elif m_sw:
                    fr = int(m_sw.group(2))
                    fp_reads[fr] = fp_reads.get(fr, 0) + 1
                    fp_mem_uses[fr] = fp_mem_uses.get(fr, 0) + 1
                    fp_weighted[fr] = fp_weighted.get(fr, 0) + wgt
                    if in_cf_loop[idx_l]:
                        fp_cf_loop_uses[fr] = fp_cf_loop_uses.get(fr, 0) + 1
                elif RE_FUSED_F_STORE.search(st):
                    for mf in RE_FUSED_F_STORE.finditer(st):
                        fr = int(mf.group(1))
                        fp_writes[fr] = fp_writes.get(fr, 0) + 1
                        fp_mem_uses[fr] = fp_mem_uses.get(fr, 0) + 1
                        fp_weighted[fr] = fp_weighted.get(fr, 0) + wgt
                else:
                    assigned_f = {int(ma.group(1)) for ma in RE_CTX_F_ASSIGN.finditer(st)}
                    for fr in fregs_in_line:
                        if fr in assigned_f:
                            fp_writes[fr] = fp_writes.get(fr, 0) + 1
                        else:
                            fp_reads[fr] = fp_reads.get(fr, 0) + 1
                        fp_weighted[fr] = fp_weighted.get(fr, 0) + wgt
                        if is_arith:
                            fp_arith[fr] = fp_arith.get(fr, 0) + 1
                        if in_cf_loop[idx_l]:
                            fp_cf_loop_uses[fr] = fp_cf_loop_uses.get(fr, 0) + 1

        if "f_acc" in st or "FPU_SET_ACC(" in st:
            if "&ctx->f_acc" in st:
                f_acc_forbidden = True
            else:
                f_acc_uses += 1
                if "FPU_SET_ACC(" in st or re.search(r'ctx->f_acc\s*=', st):
                    f_acc_written = True

    for r, cnt in non_sp_vec_uses.items():
        if cnt > 4:
            excluded_vec_regs.add(r)
    for r, cnt in sp_vec_uses.items():
        if cnt > 32:
            excluded_vec_regs.add(r)

    # Select promoted GPRs with call-free-loop & real call-cost awareness
    gpr_candidates: List[Tuple[int, int, int]] = []
    for r in range(1, 32):
        if r in excluded_vec_regs:
            continue
        w = scalar_writes.get(r, 0)
        raw_tot = scalar_reads.get(r, 0) + w
        if raw_tot < 2:
            continue
        if r == 31 and num_sync_calls >= 1 and raw_tot < (2 * num_sync_calls + 4):
            continue
        wtot = gpr_weighted.get(r, 0)
        cf_uses = gpr_cf_loop_uses.get(r, 0)
        is_base = gpr_mem_base_uses.get(r, 0) >= 3
        if cf_uses >= 3:
            # Hot inner loop without calls: dynamic benefit outweighs static call flushes
            eff_calls = min(num_sync_calls, 5 if num_sync_calls <= 20 else 8)
        elif (r in CALLEE_SAVED_GPRS or is_base) and num_sync_calls <= 16:
            eff_calls = min(num_sync_calls, 6)
        elif r in CALLEE_SAVED_GPRS:
            # In very call-heavy functions (>16 calls), only promote heavily-used callee-saved bases
            eff_calls = max(6, num_sync_calls // 2)
        else:
            # Caller-saved scratch/arg register outside call-free loops: pay full call cost!
            eff_calls = num_sync_calls
        base_min = 2 if num_sync_calls == 0 else 3
        min_needed = max(base_min, (2 * eff_calls + 1) if w > 0 else (eff_calls + 1))
        if wtot >= min_needed:
            gpr_candidates.append((-wtot, -raw_tot, r))

    gpr_candidates.sort()
    max_gprs = MAX_PROMOTED_GPRS if num_sync_calls <= 12 else (8 if num_sync_calls <= 24 else 6)
    promoted_gprs = sorted(r for _, _, r in gpr_candidates[:max_gprs])
    promoted_gpr_set = set(promoted_gprs)
    written_gprs = [r for r in promoted_gprs if scalar_writes.get(r, 0) > 0]
    written_gpr_set = set(written_gprs)

    # Select promoted scalar FPRs: only promote true FP-arithmetic registers (not pure lwc1/swc1
    # shuffles or caller-saved temps across many calls)
    fpr_candidates: List[Tuple[int, int, int]] = []
    for fr in range(0, 32):
        if fr in excluded_fprs:
            continue
        arith_cnt = fp_arith.get(fr, 0)
        mem_cnt = fp_mem_uses.get(fr, 0)
        cf_uses = fp_cf_loop_uses.get(fr, 0)
        if arith_cnt < (3 if cf_uses >= 3 else 4):
            continue
        if arith_cnt < mem_cnt + (0 if cf_uses >= 3 else 2):
            continue
        w = fp_writes.get(fr, 0)
        raw_tot = fp_reads.get(fr, 0) + w
        wtot = fp_weighted.get(fr, 0)
        eff_calls = min(num_sync_calls, 4) if cf_uses >= 3 else num_sync_calls
        min_needed = max(4, (2 * eff_calls + 2) if w > 0 else (eff_calls + 2))
        if wtot >= min_needed:
            fpr_candidates.append((-wtot, -raw_tot, fr))

    fpr_candidates.sort()
    max_fprs = 8 if num_sync_calls <= 4 else (4 if num_sync_calls <= 12 else 2)
    promoted_fprs = sorted(fr for _, _, fr in fpr_candidates[:max_fprs])
    promoted_fpr_set = set(promoted_fprs)
    written_fprs = [fr for fr in promoted_fprs if fp_writes.get(fr, 0) > 0]

    promote_f_acc = (not f_acc_forbidden) and (f_acc_uses >= max(2, num_sync_calls + 1))

    if not promoted_gprs and not promoted_fprs and not promote_f_acc:
        return lines

    if promoted_gprs:
        stats["gpr_prom_funcs"] += 1
        stats["gpr_prom_regs"] += len(promoted_gprs)
    if promoted_fprs or promote_f_acc:
        stats["fpr_prom_funcs"] += 1
        stats["fpr_prom_regs"] += len(promoted_fprs) + (1 if promote_f_acc else 0)

    # Build _GH_FLUSH() and _GH_RELOAD() macros
    flush_parts: List[str] = [f"Ps2SetGprScalar64(ctx, {r}, (int64_t)_r{r});" for r in written_gprs]
    flush_parts.extend(f"ctx->f[{fr}] = _f{fr};" for fr in written_fprs)
    if promote_f_acc and f_acc_written:
        flush_parts.append("ctx->f_acc = _f_acc;")
    flush_stmts = " ".join(flush_parts)

    reload_parts: List[str] = [f"_r{r} = GPR_U64(ctx, {r});" for r in promoted_gprs]
    reload_parts.extend(f"_f{fr} = ctx->f[{fr}];" for fr in promoted_fprs)
    if promote_f_acc:
        reload_parts.append("_f_acc = ctx->f_acc;")
    reload_stmts = " ".join(reload_parts)

    out: List[str] = list(lines[:body_start])
    indent = "    "
    out.append(f"#define _GH_FLUSH() do {{ {flush_stmts} }} while (0)")
    out.append(f"#define _GH_RELOAD() do {{ {reload_stmts} }} while (0)")

    # Declare & initialize promoted registers BEFORE the entry dispatch (so no goto crosses init!)
    if promoted_gprs:
        decl_gpr = ", ".join(f"_r{r} = GPR_U64(ctx, {r})" for r in promoted_gprs)
        out.append(f"{indent}uint64_t {decl_gpr};")
    if promoted_fprs or promote_f_acc:
        f_decls = [f"_f{fr} = ctx->f[{fr}]" for fr in promoted_fprs]
        if promote_f_acc:
            f_decls.append("_f_acc = ctx->f_acc")
        out.append(f"{indent}float " + ", ".join(f_decls) + ";")

    # Emit entry dispatch verbatim (unchanged)
    if disp_start >= 0:
        out.extend(lines[body_start:disp_end])
        rewrite_start = disp_end
    else:
        rewrite_start = body_start

    # Labels targeted ONLY by the entry switch (never by a mid-body goto) receive
    # all-clean registers from the entry switch (which runs immediately after init),
    # so they preserve the fallthrough clean set instead of wiping it!
    body_goto_targets: Set[str] = set()
    for k_g in range(rewrite_start, func_close_idx):
        if RE_LABEL_STANDALONE.match(lines[k_g]):
            continue
        for mg in RE_LABEL_ANY_REF.finditer(lines[k_g]):
            body_goto_targets.add(mg.group(1))

    # Exact straight-line clean-set tracking (brace-depth aware so MIPS branch-scoping
    # `{ const bool branch_taken_...; if (...) { goto ...; } }` blocks do NOT wipe clean_gprs!):
    # Invariant: if `r in clean_gprs`, then on EVERY execution path to this point,
    # `ctx->r[r]` (low 64 bits) is guaranteed bit-identical to `_r{r}`.
    clean_gprs: Set[int] = set(promoted_gprs)
    clean_fprs: Set[int] = set(promoted_fprs)
    clean_f_acc: bool = promote_f_acc
    rel_depth = 0  # brace depth relative to top-level function body

    def clear_clean() -> None:
        nonlocal clean_f_acc
        clean_gprs.clear()
        clean_fprs.clear()
        clean_f_acc = False

    def reset_all_clean() -> None:
        nonlocal clean_f_acc
        if rel_depth == 0:
            clean_gprs.clear()
            clean_gprs.update(promoted_gprs)
            clean_fprs.clear()
            clean_fprs.update(promoted_fprs)
            clean_f_acc = promote_f_acc
        else:
            clear_clean()

    def emit_dirty_flush(ind_s: str) -> None:
        dirty_g = [r for r in written_gprs if r not in clean_gprs]
        dirty_f = [fr for fr in written_fprs if fr not in clean_fprs]
        dirty_acc = promote_f_acc and f_acc_written and not clean_f_acc
        if not dirty_g and not dirty_f and not dirty_acc:
            return
        if (
            len(dirty_g) == len(written_gprs)
            and len(dirty_f) == len(written_fprs)
            and dirty_acc == (promote_f_acc and f_acc_written)
        ):
            out.append(f"{ind_s}_GH_FLUSH();")
            return
        parts = [f"Ps2SetGprScalar64(ctx, {r}, (int64_t)_r{r});" for r in dirty_g]
        parts.extend(f"ctx->f[{fr}] = _f{fr};" for fr in dirty_f)
        if dirty_acc:
            parts.append("ctx->f_acc = _f_acc;")
        out.append(f"{ind_s}" + " ".join(parts))

    i = rewrite_start
    while i < func_close_idx:
        ln = lines[i]
        st = ln.strip()

        if not st or st.startswith("//") or st.startswith("#"):
            out.append(ln)
            i += 1
            continue

        m_lbl = RE_LABEL.match(st)
        if m_lbl:
            if m_lbl.group(1) in body_goto_targets:
                clear_clean()
            out.append(ln)
            i += 1
            continue

        # 1. Multi-line call block `if (!runtime->(...)(...)) { return; }`
        m_call = RE_RUNTIME_CALL_BLOCK.match(ln)
        if (
            m_call
            and i + 2 < func_close_idx
            and RE_RETURN_ONLY.match(lines[i + 1])
            and lines[i + 2].strip() == "}"
        ):
            ind = m_call.group(1)
            ln_rw = rewrite_scalar_gpr_reads(ln, promoted_gpr_set)
            emit_dirty_flush(ind)
            out.append(ln_rw)
            out.append(lines[i + 1])
            out.append(lines[i + 2])
            out.append(f"{ind}_GH_RELOAD();")
            reset_all_clean()
            i += 3
            continue

        # 2. `runtime->directJump*(...);` followed by `return;`
        m_dj = RE_RUNTIME_DIRECT_JUMP.match(ln)
        if m_dj and i + 1 < func_close_idx and RE_RETURN_ONLY.match(lines[i + 1]):
            ind = m_dj.group(1)
            ln_rw = rewrite_scalar_gpr_reads(ln, promoted_gpr_set)
            emit_dirty_flush(ind)
            out.append(ln_rw)
            out.append(lines[i + 1])
            if rel_depth == 0:
                clear_clean()
            i += 2
            continue

        # 3. `(void)runtime->dispatchGuestBranch(... Return ...);` followed by `return;`
        m_vd = RE_RUNTIME_VOID_DISPATCH.match(ln)
        if m_vd and i + 1 < func_close_idx and RE_RETURN_ONLY.match(lines[i + 1]):
            ind = m_vd.group(1)
            ln_rw = rewrite_scalar_gpr_reads(ln, promoted_gpr_set)
            emit_dirty_flush(ind)
            out.append(ln_rw)
            out.append(lines[i + 1])
            if rel_depth == 0:
                clear_clean()
            i += 2
            continue

        # 4. Standalone `return;`
        if RE_RETURN_ONLY.match(ln):
            ind = ln[: len(ln) - len(ln.lstrip())]
            emit_dirty_flush(ind)
            out.append(ln)
            if rel_depth == 0:
                clear_clean()
            i += 1
            continue

        # 5. Standalone runtime calls touching ctx
        m_rt = RE_RUNTIME_STANDALONE_STMT.match(ln)
        if m_rt:
            ind = m_rt.group(1)
            ln_rw = rewrite_scalar_gpr_reads(ln, promoted_gpr_set)
            emit_dirty_flush(ind)
            out.append(ln_rw)
            out.append(f"{ind}_GH_RELOAD();")
            reset_all_clean()
            i += 1
            continue

        # 6. Simple `movz`/`movn` vector GPR move
        m_mv = RE_VEC_MOV.match(ln)
        if m_mv:
            ind, cond, rd_s, rs_s = m_mv.group(1), m_mv.group(2), m_mv.group(3), m_mv.group(4)
            rd, rs = int(rd_s), int(rs_s)
            cond_rw = rewrite_scalar_gpr_reads(cond, promoted_gpr_set)
            need_flush_rs = rs in written_gpr_set and rs not in clean_gprs
            pre = f"Ps2SetGprScalar64(ctx, {rs}, (int64_t)_r{rs}); " if need_flush_rs else ""
            post = f" _r{rd} = GPR_U64(ctx, {rd});" if rd in promoted_gpr_set else ""
            if pre or post:
                out.append(f"{ind}if ({cond_rw}) {{ {pre}SET_GPR_VEC(ctx, {rd}, GPR_VEC(ctx, {rs}));{post} }}")
            else:
                out.append(f"{ind}if ({cond_rw}) SET_GPR_VEC(ctx, {rd}, GPR_VEC(ctx, {rs}));")
            clean_gprs.discard(rd)
            i += 1
            continue

        # 7. Simple `sq` or `runtime->Store128(..., GPR_VEC(ctx, S));`
        m_sq = RE_VEC_SQ.match(ln) or RE_RUNTIME_STORE128_VEC.match(ln)
        if m_sq:
            ind = m_sq.group(1)
            rs = int(m_sq.group(2))
            ln_rw = rewrite_scalar_gpr_reads(ln, promoted_gpr_set)
            if rs in written_gpr_set and rs not in clean_gprs:
                out.append(f"{ind}Ps2SetGprScalar64(ctx, {rs}, (int64_t)_r{rs});")
                if rel_depth == 0:
                    clean_gprs.add(rs)
            out.append(ln_rw)
            i += 1
            continue

        # 8. Simple `lq`
        m_lq = RE_VEC_LQ.match(ln)
        if m_lq:
            ind = m_lq.group(1)
            rd = int(m_lq.group(2))
            ln_rw = rewrite_scalar_gpr_reads(ln, promoted_gpr_set)
            out.append(ln_rw)
            if rd in promoted_gpr_set:
                out.append(f"{ind}_r{rd} = GPR_U64(ctx, {rd});")
                if rel_depth == 0:
                    clean_gprs.add(rd)
                else:
                    clean_gprs.discard(rd)
            i += 1
            continue

        # 9. General statement line
        opens = st.count("{")
        closes = st.count("}")
        if re.search(r'\b(?:else|switch|case|default)\b', st):
            clear_clean()

        ln_rw = rewrite_scalar_gpr_reads(ln, promoted_gpr_set)
        if "SignalException" in ln_rw:
            ln_rw = RE_SIGNAL_EXC_STMT.sub(r"{ _GH_FLUSH(); \g<0> _GH_RELOAD(); }", ln_rw)
        if "SET_GPR_" in ln_rw and promoted_gpr_set:
            for mw in RE_GPR_SCALAR_WRITE_START.finditer(ln_rw):
                clean_gprs.discard(int(mw.group(2)))
            ln_rw = rewrite_set_gpr_line(ln_rw, promoted_gpr_set)
        if promoted_fpr_set or promote_f_acc:
            ln_rw, written_f, wrote_acc = rewrite_fpr_line(
                ln_rw, promoted_fpr_set, promote_f_acc, clean_fprs
            )
            clean_fprs.difference_update(written_f)
            if wrote_acc:
                clean_f_acc = False
        out.append(ln_rw)
        rel_depth = max(0, rel_depth + opens - closes)
        if rel_depth == 0 and RE_GOTO_INTERNAL.match(st):
            clear_clean()
        i += 1

    emit_dirty_flush(indent)
    out.append("#undef _GH_FLUSH")
    out.append("#undef _GH_RELOAD")
    out.extend(lines[func_close_idx:])
    return out


def _parse_base_offset(addr_expr: str) -> Optional[Tuple[int, int]]:
    """If `addr_expr` is `((uint32_t)_rB)` or `ADD32(((uint32_t)_rB), IMM)`,
    return (B, signed_int32_offset), else None."""
    s = addr_expr.strip()
    m0 = RE_BASE_ADDR_ZERO.match(s)
    if m0:
        return int(m0.group(1)), 0
    m1 = RE_BASE_ADDR_ADD.match(s)
    if m1:
        reg = int(m1.group(1))
        raw = int(m1.group(2).rstrip("u"), 0) & 0xFFFFFFFF
        off = raw - 0x100000000 if raw >= 0x80000000 else raw
        return reg, off
    return None


def _extract_mem_ops_in_line(line: str) -> List[Tuple[int, int, int]]:
    """Return list of (base_reg, signed_off, size_bytes) for all checked READ*/WRITE*
    with constant-offset promoted base pointer in `line`."""
    ops: List[Tuple[int, int, int]] = []
    pos = 0
    while True:
        m = RE_MEM_OP_START.search(line, pos)
        if not m:
            break
        kind = m.group(1)
        bits = int(m.group(2))
        open_idx = m.end() - 1
        close_idx = find_matching_paren(line, open_idx)
        if close_idx < 0:
            pos = m.end()
            continue
        inner = line[open_idx + 1 : close_idx]
        if kind == "READ":
            addr_expr = inner
        else:
            comma_idx = split_top_level_comma(inner)
            if comma_idx < 0:
                pos = m.end()
                continue
            addr_expr = inner[:comma_idx]
        parsed = _parse_base_offset(addr_expr)
        if parsed is not None:
            ops.append((parsed[0], parsed[1], bits // 8))
        # Advance past `(` so nested READs inside WRITE values are also found!
        pos = m.end()
    return ops


def _rewrite_mem_ops_fast(line: str, base_map: Dict[int, Tuple[int, int, int]]) -> Tuple[str, int]:
    """Recursively rewrite READ*/WRITE* on bases in `base_map` (`reg -> (slot_idx, min_off, span)`)
    to PTR_READ*/PTR_WRITE* (for 8..64 bit) and FAST_READ128/FAST_WRITE128 (for 128 bit).
    Asserts every rewritten access lies strictly within `[min_off, min_off + span)`.
    Returns (rewritten_line, num_ops_rewritten)."""
    out_parts: List[str] = []
    pos = 0
    count = 0
    while True:
        m = RE_MEM_OP_START.search(line, pos)
        if not m:
            out_parts.append(line[pos:])
            break
        kind = m.group(1)
        bits = int(m.group(2))
        open_idx = m.end() - 1
        close_idx = find_matching_paren(line, open_idx)
        if close_idx < 0:
            out_parts.append(line[pos : m.end()])
            pos = m.end()
            continue
        inner = line[open_idx + 1 : close_idx]
        if kind == "READ":
            addr_expr = inner
            val_expr = None
        else:
            comma_idx = split_top_level_comma(inner)
            if comma_idx < 0:
                out_parts.append(line[pos : m.end()])
                pos = m.end()
                continue
            addr_expr = inner[:comma_idx]
            val_expr = inner[comma_idx + 1 :]

        parsed = _parse_base_offset(addr_expr)
        if parsed is not None and parsed[0] in base_map:
            slot_idx, min_off, span = base_map[parsed[0]]
            delta = parsed[1] - min_off
            sz = bits // 8
            if delta < 0 or (delta + sz) > span:
                raise AssertionError(
                    f"Pass 5 range violation: reg=_r{parsed[0]} off={parsed[1]} sz={sz} "
                    f"not in [{min_off}, {min_off + span}) on line: {line.strip()}"
                )
            out_parts.append(line[pos : m.start()])
            if val_expr is not None:
                val_rw, sub_cnt = _rewrite_mem_ops_fast(val_expr, base_map)
                count += sub_cnt
            else:
                val_rw = None
            if bits == 128:
                bexpr = f"_gh_b{slot_idx}" if delta == 0 else f"(_gh_b{slot_idx} + {delta}u)"
                if kind == "READ":
                    out_parts.append(f"FAST_READ128({bexpr})")
                else:
                    out_parts.append(f"FAST_WRITE128({bexpr},{val_rw})")
            else:
                if kind == "READ":
                    out_parts.append(f"PTR_READ{bits}(_gh_p{slot_idx}, {delta}u)")
                else:
                    out_parts.append(f"PTR_WRITE{bits}(_gh_p{slot_idx}, {delta}u,{val_rw})")
            count += 1
            pos = close_idx + 1
        else:
            # Keep outer op unchanged, but still scan inside its arguments
            out_parts.append(line[pos : m.end()])
            pos = m.end()
    return "".join(out_parts), count


def is_coalescable_straight_line(line: str) -> bool:
    """True if `line` is safe inside a coalesced fast/cold basic-block window."""
    s = line.strip()
    if not s or s.startswith("//"):
        return True
    if s.startswith("#"):
        return False
    if RE_LABEL.match(s):
        return False
    if s.count("{") != s.count("}"):
        return False
    if any(
        tok in s
        for tok in (
            "_GH_FLUSH",
            "_GH_RELOAD",
            "branch_taken_",
            "jumpTarget",
            "runtime->",
            "ps2_syscalls::",
            "ps2_stubs::",
            "SignalException",
            "goto ",
            "return",
            "switch",
            "case ",
            "default:",
            "for ",
            "while ",
            "uint64_t _r",
            "float _f",
        )
    ):
        return False
    return s.endswith(";") or s.endswith("}")


def coalesce_base_range_checks(lines: List[str], stats: Dict[str, int]) -> List[str]:
    """Pass 5: Basic-block base-pointer `andis. 0xD000` range-check coalescing.
    Within straight-line basic blocks (no labels, calls, branches, or intervening
    writes to a hoisted base GPR), coalesces >= 2 checked READ*/WRITE* accesses
    sharing the same promoted base GPR into a single `ps3RangeIsFastRdram` guard
    + direct `PTR_READ*`/`PTR_WRITE*` fast path, with the original slow-capable
    block pushed into `.text.unlikely` via `__builtin_expect(..., 1)`."""
    func_open_idx, body_start, func_close_idx = find_func_body_bounds(lines)
    if func_open_idx < 0 or func_close_idx <= func_open_idx + 1:
        return lines

    # Skip `#define _GH_FLUSH` / `#define _GH_RELOAD` / decls / entry dispatch
    scan_start = body_start
    while scan_start < func_close_idx:
        st = lines[scan_start].strip()
        if (
            not st
            or st.startswith("//")
            or st.startswith("#define _GH_")
            or st.startswith("uint64_t _r")
            or st.startswith("float _f")
        ):
            scan_start += 1
            continue
        break
    disp_start, disp_end = find_entry_dispatch_span(lines, scan_start, func_close_idx)
    if disp_start >= 0:
        scan_start = disp_end

    # Track brace depth relative to function body so we only coalesce top-level straight lines
    cur_depth = 0
    for k in range(func_open_idx, scan_start):
        s = lines[k].strip()
        if s and not s.startswith("//") and not s.startswith("#"):
            cur_depth += s.count("{") - s.count("}")
    body_depth = 1

    out: List[str] = list(lines[:scan_start])
    i = scan_start
    while i < func_close_idx:
        ln = lines[i]
        s = ln.strip()
        if cur_depth != body_depth or not is_coalescable_straight_line(ln):
            out.append(ln)
            if s and not s.startswith("//") and not s.startswith("#"):
                cur_depth += s.count("{") - s.count("}")
            i += 1
            continue

        # Collect maximal straight-line segment at `body_depth`
        seg_start = i
        while i < func_close_idx and cur_depth == body_depth and is_coalescable_straight_line(lines[i]):
            i += 1
        seg_end = i

        # Greedily process coalescable windows within `lines[seg_start:seg_end]`
        pos = seg_start
        while pos < seg_end:
            # Skip leading lines with no checked READ*/WRITE* on promoted bases
            first_ops = _extract_mem_ops_in_line(lines[pos])
            if not first_ops:
                out.append(lines[pos])
                pos += 1
                continue

            # Scan forward up to 48 lines to gather ops on bases that are NOT written
            # before/between their uses in [pos .. cur].
            max_end = min(seg_end, pos + 48)
            written_before: Set[int] = set()
            base_ops: Dict[int, List[Tuple[int, int, int]]] = {}  # reg -> [(line_idx, off, sz)]
            base_closed: Set[int] = set()

            for cur in range(pos, max_end):
                cur_ln = lines[cur]
                cur_writes = {int(mw.group(1)) for mw in RE_PROMOTED_REG_WRITE.finditer(cur_ln)}
                is_simple_single = bool(RE_SIMPLE_SINGLE_REG_ASSIGN.match(cur_ln))
                ops_here = _extract_mem_ops_in_line(cur_ln)
                for reg, off, sz in ops_here:
                    if reg in written_before or reg in base_closed:
                        continue
                    # If this line writes `reg` in a multi-stmt block, don't include it
                    if reg in cur_writes and not is_simple_single:
                        base_closed.add(reg)
                        continue
                    base_ops.setdefault(reg, []).append((cur, off, sz))
                    if reg in cur_writes:
                        # Valid as final access on `reg`, close `reg` after this line
                        base_closed.add(reg)
                # Any register written on `cur` cannot be newly hoisted on later lines
                for wr in cur_writes:
                    if wr in base_ops:
                        base_closed.add(wr)
                    written_before.add(wr)

            # Select up to 3 bases with >= 2 ops and span <= 65536
            selected: List[Tuple[int, int, int, int, int]] = []  # (cnt, reg, min_off, span, last_ln)
            for reg, oplist in base_ops.items():
                if len(oplist) < 2:
                    continue
                min_off = min(o for _, o, _ in oplist)
                max_byte = max(o + sz for _, o, sz in oplist)
                span = max_byte - min_off
                if 0 < span <= 0x10000:
                    selected.append((len(oplist), reg, min_off, span, oplist[-1][0]))

            if not selected:
                out.append(lines[pos])
                pos += 1
                continue

            selected.sort(key=lambda x: (-x[0], x[1]))
            chosen = selected[:3]

            # Re-verify strict invariant on the exact trimmed window [win_start .. win_end]
            chosen_regs = {c[1] for c in chosen}
            win_start = min(base_ops[r][0][0] for r in chosen_regs)
            win_end = max(base_ops[r][-1][0] for r in chosen_regs)

            # Emit any untouched lines before win_start
            for k in range(pos, win_start):
                out.append(lines[k])

            # Build base_map: reg -> (slot_idx, min_off, span) and exact last valid line per reg
            base_map: Dict[int, Tuple[int, int, int]] = {}
            reg_last_line: Dict[int, int] = {}
            ind = lines[win_start][: len(lines[win_start]) - len(lines[win_start].lstrip())]
            out.append(f"{ind}{{")
            mask_parts: List[str] = []
            ptr_decls: List[str] = []
            for slot_idx, (_, reg, min_off, span, last_ln) in enumerate(chosen):
                base_map[reg] = (slot_idx, min_off, span)
                reg_last_line[reg] = last_ln
                if min_off == 0:
                    out.append(f"{ind}    const uint32_t _gh_b{slot_idx} = ((uint32_t)_r{reg});")
                else:
                    min_u32 = min_off & 0xFFFFFFFF
                    out.append(f"{ind}    const uint32_t _gh_b{slot_idx} = ((uint32_t)_r{reg}) + 0x{min_u32:x}u;")
                mask_parts.append(f"ps3RangeBadMask(_gh_b{slot_idx}, {span}u)")
                ptr_decls.append(f"{ind}        uint8_t* const _gh_p{slot_idx} = rdram + (_gh_b{slot_idx} & PS2_RAM_MASK);")

            bad_expr = mask_parts[0] if len(mask_parts) == 1 else "(" + " | ".join(mask_parts) + ")"
            out.append(f"{ind}    if (__builtin_expect({bad_expr} == 0u, 1)) {{")
            out.extend(ptr_decls)
            total_rewritten = 0
            active_base_map = dict(base_map)
            for k in range(win_start, win_end + 1):
                cur_ln = lines[k]
                cur_writes = {int(mw.group(1)) for mw in RE_PROMOTED_REG_WRITE.finditer(cur_ln)}
                is_simple_single = bool(RE_SIMPLE_SINGLE_REG_ASSIGN.match(cur_ln))
                # Drop any base reg past its verified un-modified op span, or modified in a multi-stmt line.
                for r_chk in list(active_base_map.keys()):
                    if k > reg_last_line[r_chk] or (r_chk in cur_writes and not is_simple_single):
                        del active_base_map[r_chk]
                if active_base_map:
                    rw_ln, c_rw = _rewrite_mem_ops_fast(cur_ln, active_base_map)
                else:
                    rw_ln, c_rw = cur_ln, 0
                total_rewritten += c_rw
                out.append(f"        {rw_ln.lstrip()}")
                # Drop any base reg written by this line so later lines never use a stale hoisted pointer!
                for wr in cur_writes:
                    active_base_map.pop(wr, None)
            out.append(f"{ind}    }} else {{")
            # Rewrite checked READ*/WRITE* in the cold fallback arm to [[gnu::cold]] SLOW_READ*/SLOW_WRITE*
            # so GCC -freorder-blocks-and-partition moves 100% of the else arm into `.text.unlikely`
            # with zero duplicated `andis. 0xD000` or inline RDRAM bloat in hot `.text`.
            for k in range(win_start, win_end + 1):
                slow_ln = RE_MEM_OP_START.sub(r"SLOW_\1\2(", lines[k].lstrip())
                out.append(f"        {slow_ln}")
            out.append(f"{ind}    }}")
            out.append(f"{ind}}}")

            stats["range_blocks_coalesced"] += 1
            stats["range_checks_saved"] += max(0, total_rewritten - len(chosen))
            pos = win_end + 1

    out.extend(lines[func_close_idx:])
    return out


# Global worker tables (set via initializer in multiprocessing)
_G_BASE_FUNCS: Dict[int, str] = {}
_G_EXCLUDES: Set[int] = set()
_G_FAST_HOOKS: Dict[int, str] = {}
_G_NO_ENTRY_PC_BASE: Set[int] = set()
_G_BASE_EXT_TARGETS: Set[int] = set()


def _init_worker(
    base_funcs: Dict[int, str],
    excludes: Set[int],
    fast_hooks: Dict[int, str],
    no_entry_pc_base: Set[int],
    base_ext_targets: Set[int],
) -> None:
    global _G_BASE_FUNCS, _G_EXCLUDES, _G_FAST_HOOKS, _G_NO_ENTRY_PC_BASE, _G_BASE_EXT_TARGETS
    _G_BASE_FUNCS = base_funcs
    _G_EXCLUDES = excludes
    _G_FAST_HOOKS = fast_hooks
    _G_NO_ENTRY_PC_BASE = no_entry_pc_base
    _G_BASE_EXT_TARGETS = base_ext_targets


def matches_guest_words(source: str, start: int, words: Tuple[int, ...]) -> bool:
    """Recognize one contiguous instruction sequence, including its delay slots."""
    return all(
        re.search(rf"//\s+0x{start + 4 * i:x}:\s+0x{word:x}\s", source, re.IGNORECASE)
        for i, word in enumerate(words)
    )


def add_particle_slot_reset_fast_path(lines: List[str], source: str) -> List[str]:
    """Enter the native loop at 0x150BD0, including on scheduler resume.

    Keep the original loop for unusual memory and counts. Match the guest words
    before inserting anything so an updated guest loop keeps its own behavior.
    """
    if not matches_guest_words(source, 0x150BD0, (
        0xAC45ED40, 0x24C6FFFF, 0xAC45F6A0, 0xAC450000,  # sw, addiu, sw, sw
        0x14C0FFFB, 0x2442FFF0,  # bnez a2,0x150bd0 / addiu v0,v0,-16
    )):
        return lines

    entry = [i for i, line in enumerate(lines) if line.strip() == "label_150bd0:"]
    end = [i for i, line in enumerate(lines) if re.match(r"\s*// 0x150be8:", line, re.IGNORECASE)]
    func_start, _, _ = find_func_body_bounds(lines)
    if len(entry) != 1 or len(end) != 1 or not 0 <= func_start < entry[0] < end[0]:
        return lines

    promoted = any(line.startswith("#define _GH_FLUSH()") for line in lines)
    fast_path = []
    if promoted:
        fast_path.append("    _GH_FLUSH();")
    fast_path.extend([
        "    if (__builtin_expect(::ps3_fast_clearParticleBufferSlots(rdram, ctx, runtime), 1)) {",
        "        if (GPR_U64(ctx, 6) != 0u) return; // EE checkpoint at 0x150bd0",
    ])
    if promoted:
        fast_path.append("        _GH_RELOAD();")
    fast_path.extend(["        goto label_150be8;", "    }"])
    return (
        lines[:func_start]
        + ['extern "C" bool ps3_fast_clearParticleBufferSlots(uint8_t*, R5900Context*, PS2Runtime*);']
        + lines[func_start:entry[0] + 1] + fast_path
        + lines[entry[0] + 1:end[0]] + ["label_150be8:"] + lines[end[0]:]
    )


def add_billboard_vertex_fast_path(lines: List[str], source: str) -> List[str]:
    """Fuse only the three libvu0 calls at the top of the four-vertex loop."""
    if not matches_guest_words(source, 0x2FE718, (
        0x03A0282D, 0x0240302D, 0x0C0C28AC, 0x0220202D,  # ApplyMatrix
        0xC7A0009C, 0x0220202D, 0x0220282D, 0, 0, 0x4600A803,  # div.s
        0x46000306, 0x0C0C293A, 0xE6800000,  # ScaleVector / swc1 f0,0(s4)
        0x0200202D, 0x0C0C295C, 0x0220282D,  # FTOI4Vector
    )):
        return lines

    func_start, _, func_end = find_func_body_bounds(lines)
    labels = ("label_2fe718:", "label_2fe728:", "label_2fe74c:", "label_2fe758:")
    if any(lines.count(label) != 1 for label in labels):
        return lines
    begin, apply, scale, end = map(lines.index, labels)
    if not 0 <= func_start < begin < apply < scale < end < func_end:
        return lines
    calls = [line for line in lines[begin:end] if "runtime->directCall" in line]
    leaves = ("sceVu0ApplyMatrix_0x30a2b0", "sceVu0ScaleVector_0x30a4e8", "sceVu0FTOI4Vector_0x30a570")
    if len(calls) != len(leaves) or any(
        f"directCallFast(rdram, ctx, &::{name}," not in line
        for name, line in zip(leaves, calls)
    ):
        return lines

    # Flush once on entry and rejoin the generated code immediately after the
    # last completed call. The original labels still handle external resumes.
    promoted = any(line.startswith("#define _GH_FLUSH()") for line in lines)
    fast_path = ["    {"]
    if promoted:
        fast_path.append("        _GH_FLUSH();")
    fast_path.extend([
        "        const uint32_t next = ::ps3_fast_projectBillboardVertex(rdram, ctx, runtime);",
        "        if (__builtin_expect(next == 0u, 0)) return; // scheduler unwind",
    ])
    if promoted:
        fast_path.append("        _GH_RELOAD();")
    fast_path.extend([
        "        if (__builtin_expect(next == 0x2FE758u, 1)) goto label_2fe758;",
        "        if (next == 0x2FE74Cu) goto label_2fe74c;",
        "        if (next == 0x2FE728u) goto label_2fe728;",
        "    }",
    ])
    return (
        lines[:func_start]
        + ['extern "C" uint32_t ps3_fast_projectBillboardVertex(uint8_t*, R5900Context*, PS2Runtime*);']
        + lines[func_start:begin + 1] + fast_path + lines[begin + 1:]
    )


def add_effect_block_fast_paths(lines: List[str], source: str, entry_pc: int) -> List[str]:
    """Skip only complete straight-line blocks. Keep the original resume labels."""
    func_start, _, func_end = find_func_body_bounds(lines)
    if func_start < 0:
        return lines
    ribbon = entry_pc == 0x002EDF70
    if ribbon:
        starts = (0x2EE868, 0x2EF560)
        words = (
            0x27A50080, 0x0C0C28CA, 0x27A60090,  # OuterProduct
            0x27A40070, 0x0C0C28DC, 0x0080282D,  # Normalize
            0x27A40070, 0x4600A306, 0x0C0C293A, 0x0080282D,  # ScaleVector
        )
        symbol = "ps3_fast_ribbonNormal"
        params = "uint8_t*, R5900Context*, PS2Runtime*, uint32_t"
    else:
        starts = (0x2FF024,)
        words = (
            0x6A42018F, 0x6E420188, 0x6A430197, 0x6E430190,  # copy RGBA
            0xB3A20017, 0xB7A20010, 0xB3A3001F, 0xB7A30018,
            0x3C014300, 0x44810000, 0xC7A20010, 0xC7A30014,  # scale by 128
            0xC7A40018, 0x46001082, 0xC7A1001C, 0x460018C2,
            0x46002102, 0x3C01437F, 0x44812800, 0x46000842,
            0xE7A20010, 0xE7A30014, 0xE7A40018, 0xE7A1001C,
            0x6BA60017, 0x6FA60010, 0x6BAC001F, 0x6FAC0018,  # copy scaled RGBA
            0xB3A60007, 0xB7A60000, 0xB3AC000F, 0xB7AC0008, 0x44800800,
        )
        for compare, store in ((0x46010034, 0xE7A10000), (0x46002834, 0xE7A50000)):
            for offset in (0, 4, 8, 12):
                words += (0xC7A00000 + offset, compare, 0, 0x45030001, store + offset)
        symbol = "ps3_fast_particleColor"
        params = "uint8_t*, R5900Context*"

    promoted = any(line.startswith("#define _GH_FLUSH()") for line in lines)
    result = lines.copy()
    for start in reversed(starts):
        end = start + 4 * len(words)
        begin_label, end_label = f"label_{start:x}:", f"label_{end:x}:"
        if not matches_guest_words(source, start, words) or any(
            lines.count(label) != 1 for label in (begin_label, end_label)
        ):
            return lines
        begin, finish = lines.index(begin_label), lines.index(end_label)
        if not func_start < begin < finish < func_end:
            return lines
        if ribbon:
            # Use the same native leaves as the original, including their VU status effects.
            calls = [line for line in lines[begin:finish] if "runtime->directCall" in line]
            leaves = ("OuterProduct", "Normalize", "ScaleVector")
            if len(calls) != len(leaves) or any(
                f"directCallNativeFast(rdram, ctx, &::ps3_fast_sceVu0{name}," not in line
                for line, name in zip(calls, leaves)
            ):
                return lines
        args = f"rdram, ctx, runtime, 0x{end:X}u" if ribbon else "rdram, ctx"
        block = ["    _GH_FLUSH();"] if promoted else []
        block.append(f"    if (__builtin_expect(::{symbol}({args}), 1)) {{")
        if ribbon:
            block.append("        if (runtime->m_eeFast.fastUnwind.load(std::memory_order_relaxed)) return;")
        if promoted:
            block.append("        _GH_RELOAD();")
        block.extend([f"        goto label_{end:x};", "    }"])
        result[begin + 1:begin + 1] = block
    result.insert(func_start, f'extern "C" bool {symbol}({params});')
    return result


def optimize_source_text(
    text: str,
    is_overlay: bool,
    mod_funcs: Optional[Dict[int, str]] = None,
    mod_ext_targets: Optional[Set[int]] = None,
) -> Tuple[str, Dict[str, int]]:
    stats = {
        "funcs": 0,
        "native_wrapped": 0,
        "inline_wrapped": 0,
        "sixty_fps_wrapped": 0,
        "sixty_fps_speed": 0,
        "double_calls_eliminated": 0,
        "jalr_funcs_stripped": 0,
        "jalr_delay_guards_removed": 0,
        "switch_guarded": 0,
        "switch_compacted": 0,
        "delay_stripped": 0,
        "chk_epilogue_removed": 0,
        "chk_sunk": 0,
        "direct_base": 0,
        "direct_overlay": 0,
        "direct_native": 0,
        "direct_native_fb": 0,
        "direct_leaf_native": 0,
        "direct_indirect_call": 0,
        "direct_jump": 0,
        "direct_skipped_hook": 0,
        "fast_sp_gp": 0,
        "vclipw_lowered": 0,
        "fp_mem_lowered": 0,
        "fp_copy_fused": 0,
        "fp_multi_copy_fused": 0,
        "pc_stripped": 0,
        "gpr_prom_funcs": 0,
        "gpr_prom_regs": 0,
        "fpr_prom_funcs": 0,
        "fpr_prom_regs": 0,
        "range_blocks_coalesced": 0,
        "range_checks_saved": 0,
    }

    raw_lines = text.splitlines()

    # Parse function address range up front
    func_start_pc: Optional[int] = None
    func_end_pc: Optional[int] = None
    m_addr0 = RE_ADDR_COMMENT.search(text)
    if m_addr0:
        func_start_pc = int(m_addr0.group(1), 16)
        func_end_pc = int(m_addr0.group(2), 16)

    # Check if any external DirectCall/DirectJump targets strictly inside (func_start_pc, func_end_pc)
    ext_interior: Set[int] = set()
    if func_start_pc is not None and func_end_pc is not None:
        pool_targets = mod_ext_targets if is_overlay else _G_BASE_EXT_TARGETS
        if pool_targets:
            for tpc in pool_targets:
                if func_start_pc < tpc < func_end_pc:
                    ext_interior.add(tpc)

    # Pass 0: JALR-only stripping + switch pruning/guarding/compaction
    lines = preprocess_jalr_and_switch(raw_lines, func_start_pc, func_end_pc, ext_interior, stats)

    # Pass 1: includes, __restrict__, WRAP_NATIVE_FUNCS _impl split (fixes double-call bug!),
    # delay/branch strip, direct JAL/JALR/J rewrites, vclipw / lwc1 / swc1 lowering, $sp/$gp FAST_READ/WRITE.
    out: List[str] = []
    injected_hdr = False
    entry_pc: Optional[int] = None
    can_fallback_false_wrapped = False
    wrap_end_out_idx = 0
    wrap_fallback_info: Optional[Tuple[str, int, str]] = None  # (bare_fn, entry_pc, wrap_sym)
    wrap_around_info: Optional[Tuple[str, int, str, bool]] = None  # (bare_fn, entry_pc, hook_sym, is_leaf)
    wrap_inline_info: Optional[Tuple[str, int, str, bool, int]] = None  # (bare_fn, entry_pc, sym, is_leaf, expect_hit)
    m_file_addr = None if is_overlay else RE_ADDR_COMMENT.search(text)
    file_entry_pc = int(m_file_addr.group(1), 16) if m_file_addr else None
    need_60fps_hdr = (
        file_entry_pc is not None
        and (file_entry_pc in SIXTY_FPS_AROUND_FUNCS or file_entry_pc in SIXTY_FPS_SPEED_FUNCS)
    )
    in_60fps_speed_fn = (file_entry_pc is not None and file_entry_pc in SIXTY_FPS_SPEED_FUNCS)
    cur_insn_pc: Optional[int] = None
    # Native continuations restore the branch metadata at each yield. Retain
    # the same stores on the fallback/resume paths.
    keep_delay_state = file_entry_pc in (0x00135250, 0x002D4DC8, 0x002D4EF8, 0x002EDEA0)
    loop_entry = {0x00150AA8: "label_150bd0:", 0x002FE0D8: "label_2fe718:"}.get(file_entry_pc)

    def repl_jal(m: re.Match) -> str:
        target = int(m.group(1), 16)
        fall = m.group(3)
        # The fused paths reproduce the guest libvu0 clamping, t0 and VF/ACC
        # writes. Use the same generated leaves on fallback. The dispatch-table
        # counterpart for a slow call is dispatchVuCall in ps3_godhand_hooks.cpp.
        if file_entry_pc in (0x002D4DC8, 0x002D4EF8) or (
            file_entry_pc == 0x002FE0D8 and int(fall, 16) in (0x2FE728, 0x2FE74C, 0x2FE758)
        ):
            if target in (0x30A2B0, 0x30A4A0, 0x30A4E8, 0x30A570, 0x30ABA0) and target in _G_BASE_FUNCS:
                stats["direct_base"] += 1
                return f"runtime->directCallFast(rdram, ctx, &::{_G_BASE_FUNCS[target]}, 0x{m.group(1)}u, 0x{fall}u)"
        if target in _G_FAST_HOOKS:
            stats["direct_native"] += 1
            return f"runtime->directCallNativeFast(rdram, ctx, &::{_G_FAST_HOOKS[target]}, 0x{m.group(1)}u, 0x{fall}u)"
        if target in _G_EXCLUDES:
            stats["direct_skipped_hook"] += 1
            return m.group(0)
        wrap_spec = WRAP_NATIVE_FUNCS.get(target)
        if wrap_spec is not None:
            wrap_sym, can_fb = wrap_spec
            if not can_fb:
                stats["direct_native"] += 1
                return f"runtime->directCallNativeFast(rdram, ctx, &::{wrap_sym}, 0x{m.group(1)}u, 0x{fall}u)"
            fn_name = _G_BASE_FUNCS.get(target)
            if fn_name is not None:
                stats["direct_native_fb"] += 1
                stats["double_calls_eliminated"] += 1
                # Pass 17: jump directly to unchecked `<fn>_impl` on fallback (zero double call!)
                return (
                    f"runtime->directCallNativeFallbackFast(rdram, ctx, &::{wrap_sym}, &::{fn_name}_impl, "
                    f"0x{m.group(1)}u, 0x{fall}u)"
                )
        if target in _G_NO_ENTRY_PC_BASE:
            stats["direct_leaf_native"] += 1
            return f"runtime->directCallNativeFast(rdram, ctx, &::{_G_BASE_FUNCS[target]}, 0x{m.group(1)}u, 0x{fall}u)"
        fn_name = _G_BASE_FUNCS.get(target)
        if fn_name is not None:
            stats["direct_base"] += 1
            return f"runtime->directCallFast(rdram, ctx, &::{fn_name}, 0x{m.group(1)}u, 0x{fall}u)"
        if is_overlay and mod_funcs is not None:
            mfn = mod_funcs.get(target)
            if mfn is not None:
                stats["direct_overlay"] += 1
                return f"runtime->directCallFast(rdram, ctx, &{mfn}, 0x{m.group(1)}u, 0x{fall}u)"
        return m.group(0)

    def repl_jalr(m: re.Match) -> str:
        stats["direct_indirect_call"] += 1
        return f"runtime->directIndirectCallFast(rdram, ctx, {m.group(1)}, 0x{m.group(3)}u, 0x{m.group(2)}u)"

    def make_direct_jump_stmt(target_hex: str) -> Optional[str]:
        target = int(target_hex, 16)
        if target in _G_EXCLUDES:
            return None
        if target in _G_FAST_HOOKS:
            return f"runtime->directJumpNativeFast(rdram, ctx, &::{_G_FAST_HOOKS[target]}, 0x{target_hex}u);"
        wrap_spec = WRAP_NATIVE_FUNCS.get(target)
        if wrap_spec is not None:
            wrap_sym, can_fb = wrap_spec
            if not can_fb:
                return f"runtime->directJumpNativeFast(rdram, ctx, &::{wrap_sym}, 0x{target_hex}u);"
            fn_name = _G_BASE_FUNCS.get(target)
            if fn_name is not None:
                stats["double_calls_eliminated"] += 1
                return (
                    f"runtime->directJumpNativeFallbackFast(rdram, ctx, &::{wrap_sym}, &::{fn_name}_impl, "
                    f"0x{target_hex}u);"
                )
        if target in _G_NO_ENTRY_PC_BASE:
            return f"runtime->directJumpNativeFast(rdram, ctx, &::{_G_BASE_FUNCS[target]}, 0x{target_hex}u);"
        fn_name = _G_BASE_FUNCS.get(target)
        if fn_name is not None:
            return f"runtime->directJumpFast(rdram, ctx, &::{fn_name}, 0x{target_hex}u);"
        if is_overlay and mod_funcs is not None:
            mfn = mod_funcs.get(target)
            if mfn is not None:
                return f"runtime->directJumpFast(rdram, ctx, &{mfn}, 0x{target_hex}u);"
        return None

    n_in = len(lines)
    idx = 0
    while idx < n_in:
        line = lines[idx]

        if line == loop_entry:
            keep_delay_state = True
        if not keep_delay_state and RE_DEAD_DELAY_OR_BRANCH.match(line):
            stats["delay_stripped"] += 1
            idx += 1
            continue

        if not injected_hdr and line.strip() == '#include "ps2_runtime.h"':
            out.append(line)
            out.append('#include "ps3_fast_hooks_decl.h"')
            if need_60fps_hdr:
                out.append('#include "ps3_sixty_fps_decl.h"')
            if is_overlay:
                out.append('#include "ps2_recompiled_functions.h"')
            injected_hdr = True
            idx += 1
            continue

        m_addr = RE_ADDR_COMMENT.match(line)
        if m_addr:
            entry_pc = int(m_addr.group(1), 16)
            out.append(line)
            idx += 1
            continue

        m_def = RE_FUNC_DEF.match(line)
        if m_def:
            stats["funcs"] += 1
            wrap_spec = None if is_overlay or entry_pc is None else WRAP_NATIVE_FUNCS.get(entry_pc)
            if wrap_spec is not None:
                wrap_sym, can_fallback = wrap_spec
                if can_fallback:
                    bare_fn = m_def.group(2)
                    # Emit pure unchecked MIPS body as `<fn>_impl`; public `<fn>` wrapper appended at EOF
                    out.append(
                        f"void {bare_fn}_impl(uint8_t* __restrict__ rdram, R5900Context* __restrict__ ctx, PS2Runtime* __restrict__ runtime) {{"
                    )
                    wrap_fallback_info = (bare_fn, entry_pc, wrap_sym)
                    stats["native_wrapped"] += 1
                else:
                    inline_spec = None if is_overlay or entry_pc is None else INLINE_ENTRY_WRAPS.get(entry_pc)
                    if inline_spec is not None:
                        inline_sym, expect_hit = inline_spec
                        bare_fn = m_def.group(2)
                        out.append(
                            f'extern "C" bool {inline_sym}(uint8_t* rdram, R5900Context* ctx, PS2Runtime* runtime);'
                        )
                        out.append(
                            f"static void {bare_fn}_orig(uint8_t* __restrict__ rdram, R5900Context* __restrict__ ctx, PS2Runtime* __restrict__ runtime) {{"
                        )
                        wrap_inline_info = (bare_fn, entry_pc, inline_sym, entry_pc in _G_NO_ENTRY_PC_BASE, expect_hit)
                        stats["inline_wrapped"] += 1
                    else:
                        out.append(
                            f"{m_def.group(1)}(uint8_t* __restrict__ rdram, R5900Context* __restrict__ ctx, PS2Runtime* __restrict__ runtime) {{"
                        )
                    out.append(
                        f"    if (__builtin_expect(ctx->pc == 0x{entry_pc:x}u, 1)) {{ {wrap_sym}(rdram, ctx, runtime); return; }}"
                    )
                    can_fallback_false_wrapped = True
                    wrap_end_out_idx = len(out)
                    stats["native_wrapped"] += 1
            else:
                around_sym = None if is_overlay or entry_pc is None else SIXTY_FPS_AROUND_FUNCS.get(entry_pc)
                coop_around_sym = None if (around_sym is not None or is_overlay or entry_pc is None) else COOP_AROUND_WRAPS.get(entry_pc)
                if around_sym is not None or coop_around_sym is not None:
                    bare_fn = m_def.group(2)
                    if coop_around_sym is not None:
                        out.append(
                            f'extern "C" void {coop_around_sym}(uint8_t* rdram, R5900Context* ctx, PS2Runtime* runtime, void (*origFn)(uint8_t*, R5900Context*, PS2Runtime*));'
                        )
                        out.append(
                            f"static void {bare_fn}_orig(uint8_t* rdram, R5900Context* ctx, PS2Runtime* runtime) {{"
                        )
                        wrap_around_info = (bare_fn, entry_pc, coop_around_sym, entry_pc in _G_NO_ENTRY_PC_BASE)
                    else:
                        out.append(
                            f"static void {bare_fn}_orig(uint8_t* __restrict__ rdram, R5900Context* __restrict__ ctx, PS2Runtime* __restrict__ runtime) {{"
                        )
                        wrap_around_info = (bare_fn, entry_pc, around_sym, entry_pc in _G_NO_ENTRY_PC_BASE)
                    stats["sixty_fps_wrapped"] += 1
                else:
                    inline_spec = None if is_overlay or entry_pc is None else INLINE_ENTRY_WRAPS.get(entry_pc)
                    if inline_spec is not None:
                        inline_sym, expect_hit = inline_spec
                        bare_fn = m_def.group(2)
                        out.append(
                            f'extern "C" bool {inline_sym}(uint8_t* rdram, R5900Context* ctx, PS2Runtime* runtime);'
                        )
                        out.append(
                            f"static void {bare_fn}_orig(uint8_t* __restrict__ rdram, R5900Context* __restrict__ ctx, PS2Runtime* __restrict__ runtime) {{"
                        )
                        wrap_inline_info = (bare_fn, entry_pc, inline_sym, entry_pc in _G_NO_ENTRY_PC_BASE, expect_hit)
                        stats["inline_wrapped"] += 1
                    else:
                        out.append(
                            f"{m_def.group(1)}(uint8_t* __restrict__ rdram, R5900Context* __restrict__ ctx, PS2Runtime* __restrict__ runtime) {{"
                        )
            idx += 1
            continue

        if in_60fps_speed_fn:
            m_ipc = RE_INSN_PC_COMMENT.match(line)
            if m_ipc:
                cur_insn_pc = int(m_ipc.group(1), 16)
            elif (
                cur_insn_pc in SIXTY_FPS_SPEED_PCS
                and "SET_GPR_S32(ctx, 1, (int32_t)((uint32_t)16256 << 16));" in line
            ):
                line = line.replace(
                    "(int32_t)((uint32_t)16256 << 16)",
                    "ps3_sixty_fps_speed_bits(rdram)",
                )
                stats["sixty_fps_speed"] += 1
                cur_insn_pc = None

        # Rewrite static DirectJump (J tail-call) 3-line block
        if "DirectJump" in line and idx + 2 < n_in:
            m_dj = RE_DIRECT_JUMP_IF.match(line)
            if m_dj and RE_RETURN_ONLY.match(lines[idx + 1]) and lines[idx + 2].strip() == "}":
                dj_stmt = make_direct_jump_stmt(m_dj.group(2))
                if dj_stmt is not None:
                    ind = m_dj.group(1)
                    out.append(f"{ind}{dj_stmt}")
                    out.append(f"{ind}return;")
                    stats["direct_jump"] += 1
                    idx += 3
                    continue

        # Rewrite static DirectCall (JAL) and IndirectCall (JALR)
        if "dispatchGuestBranch(" in line:
            if "DirectCall" in line:
                line = RE_DIRECT_CALL.sub(repl_jal, line)
            elif "IndirectCall" in line:
                line = RE_INDIRECT_CALL.sub(repl_jalr, line)

        # Lower VU0 vclipw.xyz to branchless AltiVec ps2VuClipW()
        if "vu0_clip_flags" in line and "fs_bits" in line:
            m_vc = RE_VCLIPW.match(line)
            if m_vc:
                line = (
                    f"{m_vc.group(1)}ctx->vu0_clip_flags = ((ctx->vu0_clip_flags << 6) | "
                    f"ps2VuClipW(ctx->vu0_vf[{m_vc.group(2)}], ctx->vu0_vf[{m_vc.group(3)}])) & 0xFFFFFFu;"
                )
                stats["vclipw_lowered"] += 1

        # Rewrite $sp/$gp READ*/WRITE* to FAST_READ*/FAST_WRITE*
        if "GPR_U32(ctx, 29)" in line or "GPR_U32(ctx, 28)" in line:
            if "READ" in line:
                line, n1 = RE_SP_GP_READ.subn(r"FAST_READ\1(\2)", line)
                stats["fast_sp_gp"] += n1
            if "WRITE" in line:
                line, n2 = RE_SP_GP_WRITE.subn(r"FAST_WRITE\1(\2,", line)
                stats["fast_sp_gp"] += n2

        # Lower lwc1 / swc1 to zero-FPR-roundtrip std::memcpy directly to/from ctx->f[N]
        if "std::memcpy(&f, &bits" in line:
            ml = RE_LWC1_ORIG.match(line)
            if ml:
                line = f"{ml.group(1)}{{ uint32_t bits = {ml.group(2)}; std::memcpy(&ctx->f[{ml.group(3)}], &bits, sizeof(bits)); }}"
                stats["fp_mem_lowered"] += 1
        elif "std::memcpy(&bits, &f" in line:
            ms = RE_SWC1_ORIG.match(line)
            if ms:
                line = f"{ms.group(1)}{{ uint32_t bits; std::memcpy(&bits, &ctx->f[{ms.group(2)}], sizeof(bits)); {ms.group(3)}; }}"
                stats["fp_mem_lowered"] += 1

        out.append(line)
        idx += 1

    # Pass 2: Suppress false-positive eeCheckpointDue() targeting acyclic return-only epilogues,
    # then sink remaining `ctx->pc = 0x...u;` into cold `if (runtime->eeCheckpointDue()) { return; }`.
    ret_epilogues = find_return_only_epilogues(out)
    if file_entry_pc == 0x00135250:
        # Four backward BC1Ts can yield *before* the JR delay slot clears v0.
        # Keep the same scheduler charges on the native and fallback paths.
        ret_epilogues.discard("label_135280")
    if ret_epilogues:
        cleaned: List[str] = []
        n_out = len(out)
        i = 0
        while i < n_out:
            if (
                i + 3 < n_out
                and RE_CHECKPOINT_IF.match(out[i])
                and RE_RETURN_ONLY.match(out[i + 1])
                and out[i + 2].strip() == "}"
            ):
                mg = RE_GOTO_INTERNAL.match(out[i + 3])
                if mg and mg.group(1) in ret_epilogues:
                    stats["chk_epilogue_removed"] += 1
                    i += 3
                    continue
            cleaned.append(out[i])
            i += 1
        out = cleaned

    n_out = len(out)
    i = 0
    while i + 2 < n_out:
        m_pc = RE_PC_CONST_ASSIGN.match(out[i])
        if m_pc:
            m_chk = RE_CHECKPOINT_IF.match(out[i + 1])
            if m_chk and RE_RETURN_ONLY.match(out[i + 2]):
                pc_val = m_pc.group(2)
                inner_indent = m_chk.group(1) + "    "
                out[i] = ""
                out[i + 2] = f"{inner_indent}ctx->pc = {pc_val};\n{inner_indent}return;"
                stats["chk_sunk"] += 1
                i += 3
                continue
        i += 1
    if stats["chk_sunk"] > 0:
        flattened: List[str] = []
        for ln in out:
            if ln == "":
                continue
            if "\n" in ln:
                flattened.extend(ln.split("\n"))
            else:
                flattened.append(ln)
        out = flattened

    # Fuse 1..4-register lwc1/swc1 float-copy sequences
    if stats["fp_mem_lowered"] >= 2:
        out = optimize_lwc1_swc1_copies(out, stats)

    # Pass 3: Sound dead `ctx->pc = 0x...u;` elimination.
    func_open_idx, body_start, func_close_idx = find_func_body_bounds(out)
    if func_open_idx >= 0 and func_close_idx > func_open_idx:
        check_start = max(body_start, wrap_end_out_idx)
        disp_start, disp_end = find_entry_dispatch_span(out, check_start, func_close_idx)
        mid_scan_start = disp_end if disp_start >= 0 else check_start
        mid_pc_read = has_mid_body_pc_read(out, mid_scan_start, func_close_idx)
    else:
        mid_pc_read = True

    n_out = len(out)
    depths: List[int] = [0] * n_out
    cur_depth = 0
    in_func = False
    func_body_depth = 1
    for idx_d, ln in enumerate(out):
        depths[idx_d] = cur_depth
        s = ln.strip()
        if not s or s.startswith("//"):
            continue
        opens = s.count("{")
        closes = s.count("}")
        if not in_func and "uint8_t* __restrict__ rdram" in ln and ln.rstrip().endswith("{"):
            in_func = True
            func_body_depth = cur_depth + opens
        cur_depth += opens - closes

    # 3a: Mark redundant fallthrough `ctx->pc = 0xFALLu;` right after a call block
    redundant_fall_pc: Set[int] = set()
    for idx_c in range(n_out - 3):
        if RE_DIRECT_OR_DISPATCH_CALL.match(out[idx_c]):
            if RE_RETURN_ONLY.match(out[idx_c + 1]) and out[idx_c + 2].strip() == "}":
                if RE_PC_CONST_ASSIGN.match(out[idx_c + 3]):
                    redundant_fall_pc.add(idx_c + 3)

    # 3b: Intra-block & branch-likely-aware dead-store scan
    final_lines: List[str] = []
    for idx_p, line in enumerate(out):
        if idx_p in redundant_fall_pc:
            stats["pc_stripped"] += 1
            continue
        if RE_PC_CONST_ASSIGN.match(line):
            dead = False
            j = idx_p + 1
            while j < n_out:
                s = out[j].strip()
                if not s or s.startswith("//"):
                    j += 1
                    continue
                if RE_PC_ANY_ASSIGN.match(s):
                    dead = True
                    break
                if RE_DIRECT_OR_DISPATCH_CALL.match(s) or RE_DIRECT_JUMP_STMT.match(s):
                    dead = True
                    break
                if not mid_pc_read and RE_GOTO_INTERNAL.match(s):
                    dead = True
                    break
                if not mid_pc_read and (RE_LABEL.match(s) or s == "{"):
                    j += 1
                    continue
                if not mid_pc_read and s == "}" and depths[j] > func_body_depth:
                    j += 1
                    continue
                if not mid_pc_read and RE_BRANCH_TAKEN_IF.match(s):
                    k = j + 1
                    safe_branch = True
                    if_depth = 1
                    while k < n_out and if_depth > 0:
                        ks = out[k].strip()
                        if not ks or ks.startswith("//"):
                            k += 1
                            continue
                        if ks == "}":
                            if_depth -= 1
                            k += 1
                            continue
                        if RE_GOTO_INTERNAL.match(ks) or RE_PC_CONST_ASSIGN.match(ks):
                            k += 1
                            continue
                        if (
                            RE_CHECKPOINT_IF.match(out[k])
                            and k + 3 < n_out
                            and RE_PC_CONST_ASSIGN.match(out[k + 1])
                            and RE_RETURN_ONLY.match(out[k + 2])
                            and out[k + 3].strip() == "}"
                        ):
                            k += 4
                            continue
                        if is_single_line_pure_stmt(ks):
                            k += 1
                            continue
                        safe_branch = False
                        break
                    if safe_branch and if_depth == 0:
                        j = k
                        continue
                    break
                if is_single_line_pure_stmt(s):
                    j += 1
                    continue
                break
            if dead:
                stats["pc_stripped"] += 1
                continue
        final_lines.append(line)

    # Pass 4: Loop-Weighted Local Scalar GPR + Scalar FPR Promotion
    wrap_end_final = 0
    if can_fallback_false_wrapped:
        for k, ln in enumerate(final_lines):
            if "if (__builtin_expect(ctx->pc == " in ln and "return; }" in ln:
                wrap_end_final = k + 1
                break

    final_lines = promote_scalar_gprs_and_fprs(
        final_lines,
        wrap_end_final,
        can_fallback_false_wrapped,
        stats,
    )

    # Pass 5: Basic-Block Base-Pointer `andis. 0xD000` Range-Check Coalescing
    if not can_fallback_false_wrapped and stats["gpr_prom_funcs"] > 0:
        final_lines = coalesce_base_range_checks(final_lines, stats)

    if file_entry_pc == 0x00150AA8:
        final_lines = add_particle_slot_reset_fast_path(final_lines, text)
    elif file_entry_pc == 0x002FE0D8:
        final_lines = add_billboard_vertex_fast_path(final_lines, text)
    elif file_entry_pc in (0x002EDF70, 0x002FEC38):
        final_lines = add_effect_block_fast_paths(final_lines, text, file_entry_pc)

    # Append thin public wrapper for can_fallback=True WRAP_NATIVE_FUNCS (zero double-call!)
    if wrap_fallback_info is not None:
        bare_fn, f_entry_pc, wrap_sym = wrap_fallback_info
        final_lines.append("")
        final_lines.append(
            f"void {bare_fn}(uint8_t* __restrict__ rdram, R5900Context* __restrict__ ctx, PS2Runtime* __restrict__ runtime) {{"
        )
        final_lines.append(
            f"    if (__builtin_expect(ctx->pc == 0x{f_entry_pc:x}u && {wrap_sym}(rdram, ctx, runtime), 1)) {{ return; }}"
        )
        final_lines.append(f"    {bare_fn}_impl(rdram, ctx, runtime);")
        final_lines.append("}")

    # Append thin public around-wrapper for PS3 60 FPS gameplay timing/parity hooks
    if wrap_around_info is not None:
        bare_fn, f_entry_pc, around_sym, is_leaf = wrap_around_info
        final_lines.append("")
        final_lines.append(
            f"void {bare_fn}(uint8_t* __restrict__ rdram, R5900Context* __restrict__ ctx, PS2Runtime* __restrict__ runtime) {{"
        )
        if is_leaf:
            final_lines.append(f"    {around_sym}(rdram, ctx, runtime, &{bare_fn}_orig);")
        else:
            final_lines.append(f"    if (__builtin_expect(ctx->pc == 0x{f_entry_pc:x}u, 1)) {{")
            final_lines.append(f"        {around_sym}(rdram, ctx, runtime, &{bare_fn}_orig);")
            final_lines.append("        return;")
            final_lines.append("    }")
            final_lines.append(f"    {bare_fn}_orig(rdram, ctx, runtime);")
        final_lines.append("}")

    # Append thin public inline-entry wrapper (zero header / zero PCH rebuild)
    if wrap_inline_info is not None:
        bare_fn, f_entry_pc, inline_sym, is_leaf, expect_hit = wrap_inline_info
        final_lines.append("")
        final_lines.append(
            f"void {bare_fn}(uint8_t* __restrict__ rdram, R5900Context* __restrict__ ctx, PS2Runtime* __restrict__ runtime) {{"
        )
        if is_leaf:
            final_lines.append(
                f"    if (__builtin_expect(::{inline_sym}(rdram, ctx, runtime), {expect_hit})) {{ return; }}"
            )
        else:
            final_lines.append(
                f"    if (__builtin_expect(ctx->pc == 0x{f_entry_pc:x}u && ::{inline_sym}(rdram, ctx, runtime), {expect_hit})) {{ return; }}"
            )
        final_lines.append(f"    {bare_fn}_orig(rdram, ctx, runtime);")
        final_lines.append("}")

    return "\n".join(final_lines) + "\n", stats


def write_if_different(dst: Path, content: str) -> bool:
    if dst.exists():
        try:
            if dst.read_text(encoding="utf-8") == content:
                return False
        except OSError:
            pass
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(content, encoding="utf-8")
    return True


def process_one_file(
    task: Tuple[str, str, bool, Optional[Dict[int, str]], Optional[Set[int]]]
) -> Tuple[bool, Dict[str, int]]:
    src_str, dst_str, is_overlay, mod_funcs, mod_ext_targets = task
    src_path = Path(src_str)
    dst_path = Path(dst_str)
    text = src_path.read_text(encoding="utf-8")
    opt_text, stats = optimize_source_text(text, is_overlay, mod_funcs, mod_ext_targets)
    written = write_if_different(dst_path, opt_text)
    return written, stats


def augment_functions_header(orig_text: str, base_funcs: Dict[int, str]) -> str:
    """Append forward declarations for all `<fn>_impl` unchecked fallback bodies
    before the closing `#endif` of ps2_recompiled_functions.h."""
    decls: List[str] = [
        "",
        "// Pass 17: Unchecked MIPS fallback bodies for can_fallback WRAP_NATIVE_FUNCS",
    ]
    for pc in sorted(WRAP_NATIVE_FUNCS.keys()):
        _, can_fb = WRAP_NATIVE_FUNCS[pc]
        if can_fb and pc in base_funcs:
            decls.append(
                f"void {base_funcs[pc]}_impl(uint8_t* rdram, R5900Context* ctx, PS2Runtime *runtime);"
            )
    block = "\n".join(decls) + "\n"
    idx_endif = orig_text.rfind("#endif")
    if idx_endif >= 0:
        return orig_text[:idx_endif] + block + "\n" + orig_text[idx_endif:]
    return orig_text + block


def main() -> int:
    ap = argparse.ArgumentParser(description="Optimize God Hand PS3 generated EE C++ files.")
    ap.add_argument("--src-dir", required=True, help="Path to immutable ps3-port/generated")
    ap.add_argument("--out-dir", required=True, help="Path to build/generated_opt")
    ap.add_argument("--sdk-inc", required=True, help="Path to godhand_sdk_functions.inc")
    ap.add_argument("--hooks-cpp", required=False, default="", help="Path to platform/ps3_godhand_hooks.cpp")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4, help="Worker processes")
    ap.add_argument("--only-base", type=lambda s: int(s, 0), nargs="+", metavar="PC",
                    help="Refresh only these base entry PCs in an existing output tree (no headers or overlays)")
    args = ap.parse_args()

    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    sdk_inc = Path(args.sdk_inc).resolve()
    hooks_cpp = Path(args.hooks_cpp).resolve() if args.hooks_cpp else None

    base_funcs = parse_functions_header(
        src_dir / "ps2_recompiled_functions.h", BASE_TABLE_MIN, BASE_TABLE_MAX
    )
    excludes = parse_sdk_excludes(sdk_inc)
    fast_hooks = parse_fast_native_hooks(hooks_cpp)

    overlap_fast = excludes.intersection(fast_hooks.keys())
    if overlap_fast:
        raise RuntimeError(
            f"Overlap between excluded hooks and fast native hooks: {[hex(x) for x in sorted(overlap_fast)]}"
        )
    overlap_wrap = excludes.intersection(WRAP_NATIVE_FUNCS.keys())
    if overlap_wrap:
        raise RuntimeError(
            f"Overlap between excluded hooks and WRAP_NATIVE_FUNCS: {[hex(x) for x in sorted(overlap_wrap)]}"
        )
    overlap_fw = set(fast_hooks.keys()).intersection(WRAP_NATIVE_FUNCS.keys())
    if overlap_fw:
        raise RuntimeError(
            f"Overlap between fast native hooks and WRAP_NATIVE_FUNCS: {[hex(x) for x in sorted(overlap_fw)]}"
        )

    no_entry_pc_base, base_ext_targets = scan_base_corpus_metadata(
        src_dir, base_funcs, excludes, fast_hooks
    )

    if args.only_base:
        # Keep the full corpus analysis above so leaf dispatch and interior
        # jump targets are identical to a full configure-time regeneration.
        if src_dir == out_dir or not (out_dir / "ps2_recompiled_functions.h").is_file():
            ap.error("--only-base needs a separate, previously generated output tree")
        files = []
        for pc in sorted(set(args.only_base)):
            if pc not in base_funcs or not (src_dir / f"{base_funcs[pc]}.cpp").is_file():
                ap.error(f"Unknown base function at {pc:#x}")
            files.append(f"{base_funcs[pc]}.cpp")
        _init_worker(base_funcs, excludes, fast_hooks, no_entry_pc_base, base_ext_targets)
        for name in files:
            changed, _ = process_one_file((str(src_dir / name), str(out_dir / name), False, None, None))
            print(f"[optimize_ee_codegen] {'updated' if changed else 'unchanged'} {name}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)

    # Write augmented ps2_recompiled_functions.h (with `<fn>_impl` decls) and stubs header
    src_funcs_hdr = src_dir / "ps2_recompiled_functions.h"
    if src_funcs_hdr.exists():
        aug_hdr = augment_functions_header(src_funcs_hdr.read_text(encoding="utf-8"), base_funcs)
        write_if_different(out_dir / "ps2_recompiled_functions.h", aug_hdr)
    src_stubs_hdr = src_dir / "ps2_recompiled_stubs.h"
    if src_stubs_hdr.exists():
        write_if_different(out_dir / "ps2_recompiled_stubs.h", src_stubs_hdr.read_text(encoding="utf-8"))

    tasks: List[Tuple[str, str, bool, Optional[Dict[int, str]], Optional[Set[int]]]] = []

    # Base .cpp files (exclude giant register_functions.cpp)
    for entry in sorted(src_dir.iterdir()):
        if entry.is_file() and entry.suffix == ".cpp" and entry.name != "register_functions.cpp":
            tasks.append((str(entry), str(out_dir / entry.name), False, None, None))

    # Overlay modules/*
    modules_src = src_dir / "modules"
    modules_out = out_dir / "modules"
    copied_aux = 0
    if modules_src.is_dir():
        for mod_dir in sorted(modules_src.iterdir()):
            if not mod_dir.is_dir():
                continue
            dst_mod_dir = modules_out / mod_dir.name
            dst_mod_dir.mkdir(parents=True, exist_ok=True)
            mod_hdr = mod_dir / f"{mod_dir.name}_functions.h"
            mod_funcs: Optional[Dict[int, str]] = (
                parse_functions_header(mod_hdr) if mod_hdr.is_file() else None
            )
            mod_ext = scan_module_ext_targets(mod_dir)
            for f in sorted(mod_dir.iterdir()):
                if not f.is_file():
                    continue
                if f.suffix == ".cpp" and not f.name.endswith("_pack.cpp"):
                    tasks.append((str(f), str(dst_mod_dir / f.name), True, mod_funcs, mod_ext))
                else:
                    if write_if_different(dst_mod_dir / f.name, f.read_text(encoding="utf-8")):
                        copied_aux += 1

    totals: Dict[str, int] = {
        "funcs": 0,
        "native_wrapped": 0,
        "inline_wrapped": 0,
        "sixty_fps_wrapped": 0,
        "sixty_fps_speed": 0,
        "double_calls_eliminated": 0,
        "jalr_funcs_stripped": 0,
        "jalr_delay_guards_removed": 0,
        "switch_guarded": 0,
        "switch_compacted": 0,
        "delay_stripped": 0,
        "chk_epilogue_removed": 0,
        "chk_sunk": 0,
        "direct_base": 0,
        "direct_overlay": 0,
        "direct_native": 0,
        "direct_native_fb": 0,
        "direct_leaf_native": 0,
        "direct_indirect_call": 0,
        "direct_jump": 0,
        "direct_skipped_hook": 0,
        "fast_sp_gp": 0,
        "vclipw_lowered": 0,
        "fp_mem_lowered": 0,
        "fp_copy_fused": 0,
        "fp_multi_copy_fused": 0,
        "pc_stripped": 0,
        "gpr_prom_funcs": 0,
        "gpr_prom_regs": 0,
        "fpr_prom_funcs": 0,
        "fpr_prom_regs": 0,
        "range_blocks_coalesced": 0,
        "range_checks_saved": 0,
    }
    written_count = 0

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=max(1, args.jobs),
        initializer=_init_worker,
        initargs=(base_funcs, excludes, fast_hooks, no_entry_pc_base, base_ext_targets),
    ) as pool:
        for written, st in pool.map(process_one_file, tasks, chunksize=64):
            if written:
                written_count += 1
            for k, v in st.items():
                totals[k] += v

    print(
        f"[optimize_ee_codegen] processed={len(tasks)} written={written_count} aux_written={copied_aux} "
        f"base_syms={len(base_funcs)} sdk_excludes={len(excludes)} fast_native={len(fast_hooks)} "
        f"wrap_native={len(WRAP_NATIVE_FUNCS)} leaf_no_entry_pc={len(no_entry_pc_base)}"
    )
    print(
        f"[optimize_ee_codegen] stats: funcs={totals['funcs']} native_wrapped={totals['native_wrapped']} "
        f"inline_wrapped={totals['inline_wrapped']} "
        f"60fps_wrapped={totals['sixty_fps_wrapped']} 60fps_speed={totals['sixty_fps_speed']} "
        f"dbl_calls_elim={totals['double_calls_eliminated']} "
        f"jalr_stripped={totals['jalr_funcs_stripped']} jalr_dguards_rm={totals['jalr_delay_guards_removed']} "
        f"switch_guarded={totals['switch_guarded']} switch_compacted={totals['switch_compacted']} "
        f"direct_base={totals['direct_base']} direct_overlay={totals['direct_overlay']} "
        f"direct_native={totals['direct_native']} direct_native_fb={totals['direct_native_fb']} "
        f"direct_leaf_native={totals['direct_leaf_native']} direct_jalr={totals['direct_indirect_call']} "
        f"direct_jump={totals['direct_jump']} skipped_hooks={totals['direct_skipped_hook']} "
        f"fast_sp_gp={totals['fast_sp_gp']} vclipw={totals['vclipw_lowered']} "
        f"fp_mem={totals['fp_mem_lowered']} fp_fused={totals['fp_copy_fused']} "
        f"fp_multi_fused={totals['fp_multi_copy_fused']} "
        f"chk_epilogue_rm={totals['chk_epilogue_removed']} chk_sunk={totals['chk_sunk']} "
        f"delay_stripped={totals['delay_stripped']} pc_stripped={totals['pc_stripped']} "
        f"gpr_prom_funcs={totals['gpr_prom_funcs']} gpr_prom_regs={totals['gpr_prom_regs']} "
        f"fpr_prom_funcs={totals['fpr_prom_funcs']} fpr_prom_regs={totals['fpr_prom_regs']} "
        f"range_blks={totals['range_blocks_coalesced']} range_saved={totals['range_checks_saved']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
