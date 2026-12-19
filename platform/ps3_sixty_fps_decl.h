#pragma once

#include <cstdint>

struct R5900Context;
class PS2Runtime;

using Ps3SixtyFpsGuestFn = void (*)(uint8_t *, R5900Context *, PS2Runtime *);

extern "C" {

// Volatile byte read inline by the 7 speed-rate constant sites (1 = 60 FPS enabled, 0 = 30 FPS).
extern volatile uint8_t g_ps3SixtyFpsEnabledFlag;

// Inline speed-rate constant selector for the 7 SLUS-21503 `lui $at, 0x3F80` sites:
// returns 0.5f (0x3F000000) during active 60 FPS gameplay (div == 1), and 1.0f (0x3F800000)
// during 30 FPS mode or 30 Hz Event.rel cutscenes (div == 2).
static inline __attribute__((always_inline)) int32_t ps3_sixty_fps_speed_bits(const uint8_t *rdram) noexcept
{
    return (g_ps3SixtyFpsEnabledFlag != 0u && rdram[0x00747A09u] == 1u)
               ? static_cast<int32_t>(0x3F000000u)
               : static_cast<int32_t>(0x3F800000u);
}

void    ps3_sixty_fps_init() noexcept;
void    ps3_sixty_fps_set_enabled(bool enabled) noexcept;
bool    ps3_sixty_fps_toggle() noexcept;
bool    ps3_sixty_fps_is_enabled() noexcept;
uint8_t ps3_sixty_fps_last_div() noexcept;
void    ps3_sixty_fps_on_vblank(uint8_t *rdram) noexcept;

// 37 gameplay timing/parity wrapper hooks ported 1:1 from path-b/compat/SixtyFpsAudit.cpp (Big-Endian safe).
void ps3_60fps_hook_gameLoop(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_emManageMain(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_setMotionInfo(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_setMotionStep(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_moveMotion(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_motionSeqCtr(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_setHitStop(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_moveEffect(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_espWobble(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_timedButtonTick(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_actionButtonCheck(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_classFade(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_fadeOverlay(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_rouletteUpdate(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_rouletteSpin1(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_rouletteSpin2(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_playerRouletteState(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_enemyHitStun(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_slotCooldown(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_startStun(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_cameraVib(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_enemyBackJump(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_enemySt11(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_scenarioMove(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_taskWorkStep(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_scenarioIsCamEnd(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_mash10f720(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_mash1162c0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_mash116a88(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_mash1179c8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_mash118158(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_mash118690(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_mash118b68(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_mash1191a0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_mash119750(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_mash119bf0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);
void ps3_60fps_hook_mash11fd10(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn);

} // extern "C"
