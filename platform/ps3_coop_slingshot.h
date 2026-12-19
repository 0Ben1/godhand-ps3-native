#pragma once

#include <cstdint>

struct R5900Context;
class PS2Runtime;

using Ps3CoopSlingshotGuestFn = void (*)(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

// =============================================================================
// God Hand (SLUS-21503) PS3 2-Player Co-op "HUMAN SLINGSHOT" Roulette Move
// =============================================================================
// Inspired by Mr. Gold & Mr. Silver's spin-up & throw duo attack (0x3B / 0x3C).
//
// Features:
//   * Appears in both P1's and P2's R1 God Reel Roulette Wheel (1-Orb cost).
//   * Uses synthetic Reel ID 32 (0x20) with a dedicated 128x64 8bpp TIM2 plaque
//     ("HUMAN SLINGSHOT") materialized into unused low EE RDRAM [0x0003C000..0x0003E440).
//   * Grayed out & unselectable whenever players are NOT next to each other
//     (> 4.0f world units), P2 is inactive/dead/grabbed/busy, or orb count < 1.
//   * Whichever player spends 1 Roulette Orb is the Spinner/Thrower; the partner
//     is pulled in, spun around with accelerating angular velocity (clipping nearby
//     enemies with spin damage & sparks), and launched like a homing human missile
//     at the closest alive enemy, detonating in a heavy AoE shockwave!
//   * Works symmetrically for P1 -> P2 and P2 -> P1, with full 30/60 FPS parity,
//     DualShock 3 rumble, camera shake, hitstop, SFX, and clean abort recovery on
//     cutscenes / room transitions / retries / target death.
// =============================================================================

extern "C" {

// Retail IDs 0..30 are real reels and 31 (0x1F) is the action-entry empty sentinel.
// The wheel carries IDs as payloads. Keep synthetic IDs outside the retail table.
constexpr uint16_t kPs3CoopSlingshotReelId = 32u;
constexpr uint16_t kPs3CoopSkySpikeReelId  = 33u;

// Allow a read-only co-op wheel at the R1 check without changing either inventory.
void ps3_coop_slingshot_hook_rouletteOpenGate(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                             Ps3CoopSlingshotGuestFn origFn);

// Called with the wheel owner's pad, action list and profile bound, before the retail update.
void ps3_coop_slingshot_update_wheel(uint8_t *rdram, uint32_t wheel) noexcept;

// Around-hook for cActionButton_setCommandList (0x001F7900):
//   Appends the "HUMAN SLINGSHOT" entry (Reel ID 32) to the R1 Roulette Wheel
//   command list when 2P co-op is active, setting its grayed-out / unselectable
//   flag (byte == 1) whenever players are not close enough, partner is unavailable,
//   or the opening player has < 1 Roulette Orb.
void ps3_coop_slingshot_hook_setCommandList(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                            Ps3CoopSlingshotGuestFn origFn);

// Around-hook for func_00125F38 (0x00125F38 — cPl Roulette selection dispatch):
//   Intercepts when the confirmed Roulette selection (ent+0x2C) is Reel ID 32:
//   deducts 1 Roulette Orb from the activating player, cleans up the Roulette
//   wheel / slow-mo / sound state, and starts the Human Slingshot choreography.
void ps3_coop_slingshot_hook_rouletteDispatch(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                              Ps3CoopSlingshotGuestFn origFn);

// Watchdog runs at gameLoop entry even when loading or simulation is stopped.
void ps3_coop_slingshot_on_frame(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept;

// Advance choreography at MoveObj entry after retail clears cDamageReceive.
void ps3_coop_slingshot_tick(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept;

// Per-object move guard called from ps3_coop_hook_moveObj (0x0030F090):
//   Returns 1 if `objAddr` is currently being choreographed by Human Slingshot
//   and its normal player-input/gravity move should be suppressed for this tick
//   (while still keeping invulnerability & transform synced).
uint8_t ps3_coop_slingshot_should_override_move(uint32_t objAddr) noexcept;

// Fast read-only queries for ps3_coop.cpp integration:
//   * ps3_coop_slingshot_is_active(): 1 while any phase of Human Slingshot is running.
//   * ps3_coop_slingshot_is_available(): 1 if 2P co-op is active and both players
//     currently satisfy proximity & readiness checks for Human Slingshot.
uint8_t ps3_coop_slingshot_is_active(void) noexcept;
uint8_t ps3_coop_slingshot_is_available(const uint8_t *rdram) noexcept;

// Immediate clean abort & state reset (call on stage load, checkpoint retry,
// room exit, or 2P co-op teardown). Safe to call even if rdram == nullptr.
void ps3_coop_slingshot_reset(uint8_t *rdram) noexcept;

} // extern "C"
