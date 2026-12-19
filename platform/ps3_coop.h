#pragma once

#include <cstddef>
#include <cstdint>

struct R5900Context;
class PS2Runtime;

using Ps3CoopGuestFn = void (*)(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

// Initialize 2P split-screen co-op subsystem with the active God Hand (USA) ISO path.
void ps3_coop_init(const char *isoPath, const char *mcRootDir) noexcept;

// Fast read-only queries used by Pass 28 fast hooks, 60 FPS parity, pad rumble, and heartbeat.
extern "C" {
uint8_t  ps3_coop_is_active(void) noexcept;
uint8_t  ps3_coop_is_split_rendering(void) noexcept;
uint32_t ps3_coop_get_p1_ptr(void) noexcept;
uint32_t ps3_coop_get_p2_ptr(void) noexcept;
uint32_t ps3_coop_get_p2_cam_ptr(void) noexcept;
uint32_t ps3_coop_get_render_slot(void) noexcept;
uint8_t  ps3_coop_is_player_obj(uint32_t objAddr) noexcept;
uint8_t  ps3_coop_is_vibration_enabled(uint32_t port) noexcept;

// Pass 62: Scoped split-screen eye-space far-plane OBB clip distance (meters; 0 = disabled).
// Mutated strictly on GameThread around split-screen Trans; read by fast_func_001F8AD8.
extern float    g_ps3CoopSplitFarClip;
extern uint32_t g_ps3CoopFarClipTested;
extern uint32_t g_ps3CoopFarClipCulled;

// Called from existing ps3_sixty_fps around-hooks (zero extra wrapped files for these VAs).
void ps3_coop_on_gameloop_around(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                 Ps3CoopGuestFn origFn) noexcept;
void ps3_coop_on_emmanage_after(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept;
void ps3_coop_on_scenario_move_around(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                      Ps3CoopGuestFn origFn) noexcept;
void ps3_coop_on_setMotionInfo_before(uint8_t *rdram, R5900Context *ctx) noexcept;

// Self-contained codegen around-wrappers (registered in tools/optimize_ee_codegen.py COOP_AROUND_WRAPS).
void ps3_coop_hook_padPoll(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_createPlayer(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_setupModel(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_stageLoad(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_moveObj(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_damageCheck(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_actionBtnSet(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_subScrMove(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_cockpitMove(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_camPreMove(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_camPostMove(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_doorExec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_setSkill(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_setGodReel(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_setCheckPoint(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_retryCheckPoint(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_trans(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_postFxAndSplit(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_arenaInit(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_setTexExchange(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_seVoiceSetup(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_camFadeObj(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_camFadeBoss(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_camFadePl(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_messageUpdate(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_espWobbleTrans(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_initPartsPool(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_initMeshPool(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_heapAlloc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_heapFree(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_on_heap2_reset(uint8_t *rdram, uint32_t heapStruct) noexcept;
// Pass 65: Native 2P co-op teleports, cutscenes, barriers, rumble, dual-listener 3D audio, Ring & pickups
void ps3_coop_hook_plSetPos(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_eventPlayStart(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_eventEndPlay(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_softEvtStart(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_softEvtEnd(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_barrierCloseHard(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_barrierCloseSoft(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_barrierLockA1(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_barrierCollA2(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_padActSet(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_padActUpdate(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_sndDieDemoStart(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_sndMain(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_sndUpdateListener(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_sndSeVoicePlay(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_sndCalcPanDist(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_ringApplyRules(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_ringEndBattle(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
void ps3_coop_hook_itemSetPicked(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn);
}

// Formats a compact status string for heartbeat logs in ps3_main.cpp.
void ps3_coop_format_status(char *buf, size_t bufSize) noexcept;
