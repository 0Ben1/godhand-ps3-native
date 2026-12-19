// =============================================================================
// God Hand (SLUS-21503) Native PS3 60 FPS Patch & Gameplay Timing Parity Module
// Ported 1:1 from path-b/compat/SixtyFpsAudit.cpp + BridgeVK.cpp for Cell PPU
// (Big-Endian LP64) with zero audit-file overhead and L3+R3 live toggling.
// =============================================================================

#include "ps3_sixty_fps_decl.h"
#include "ps3_coop.h"
#include "ps3_coop_slingshot.h"
#include "ps3_endian.h"
#include "ps3_godhand_hooks.h"

#include "ps2_runtime_macros.h"
#include "ps2_runtime.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <unistd.h>

extern "C" {
volatile uint8_t g_ps3SixtyFpsEnabledFlag = 1u;
}

namespace
{
    constexpr uint32_t kRdramSize            = 0x02000000u; // 32 MiB PS2 EE RAM
    constexpr uint32_t kAddrFrameDivider     = 0x00747A09u; // u8: 2=30fps, 1=60fps
    constexpr uint32_t kAddrGlobalSpeed      = 0x00747A14u; // f32: global speed multiplier
    constexpr uint32_t kAddrGameFlags        = 0x00747A84u; // u32: bit 0x20000000=cutscene, 0x20000=effSlow
    constexpr uint32_t kAddrPlayerPtr        = 0x00747A94u; // u32: Getplayer() -> cPl*
    constexpr uint32_t kAddrPadEdge          = 0x007474A8u; // u32: pad newly-pressed bitmask (0xf0 = face)
    constexpr uint32_t kAddrEffectRate       = 0x00741DC0u; // f32: effect rate (reset to 1.0f by MoveEffect)
    constexpr uint32_t kAddrMotCamEndFlag    = 0x00463964u; // cCamManager + cMotCamera + 0x3e4
    constexpr uint32_t kAddrActiveCamClass   = 0x00464078u; // cCamManager + 0x1028 (bit 0x4 = cMotCamera)
    constexpr uint32_t kAddrEmManageSpeed548 = 0x005864F0u + 0x548u; // cEmManage + 0x548

    constexpr const char *kDisable30FpsSentinel = "/dev_hdd0/game/GHPORT001/USRDIR/.30fps";

    std::atomic<uint8_t> g_lastDiv{2u};

    // EE-thread-only runtime state (zero mutexes, zero syscalls)
    uint64_t g_parityTick        = 0ull;
    int      g_scenarioMoveDepth = 0;
    uint32_t g_enemyCompObj      = 0u;

    constexpr uint32_t kMaxTrackedEnemies = 64u;
    uint32_t g_activeEnemies[kMaxTrackedEnemies]{};
    uint32_t g_activeEnemyCount = 0u;

    struct ActorStepTrack
    {
        uint32_t obj = 0u;
        uint32_t setStepRa = 0u;
        float    emMgrStepVal = 0.0f;
        bool     stepWasHalvedByEmMgr = false;
        uint64_t lastSeenTick = 0ull;
    };
    constexpr uint32_t kMaxActors = 32u;
    ActorStepTrack g_actors[kMaxActors]{};

    static inline __attribute__((always_inline)) bool validRdramRange(uint32_t addr, uint32_t len) noexcept
    {
        return addr >= 0x00001000u && addr <= (kRdramSize - len);
    }

    static inline __attribute__((always_inline)) uint8_t readU8(const uint8_t *rdram, uint32_t addr) noexcept
    {
        return (rdram && validRdramRange(addr, 1u)) ? rdram[addr] : 0u;
    }

    static inline __attribute__((always_inline)) uint16_t readU16(const uint8_t *rdram, uint32_t addr) noexcept
    {
        return (rdram && validRdramRange(addr, 2u)) ? ps3::le_load_u16(rdram + addr) : 0u;
    }

    static inline __attribute__((always_inline)) uint32_t readU32(const uint8_t *rdram, uint32_t addr) noexcept
    {
        return (rdram && validRdramRange(addr, 4u)) ? ps3::le_load_u32(rdram + addr) : 0u;
    }

    static inline __attribute__((always_inline)) int32_t readI32(const uint8_t *rdram, uint32_t addr) noexcept
    {
        return static_cast<int32_t>(readU32(rdram, addr));
    }

    static inline __attribute__((always_inline)) float readF32(const uint8_t *rdram, uint32_t addr) noexcept
    {
        if (!rdram || !validRdramRange(addr, 4u))
            return 0.0f;
        const float v = ps3::le_load_f32(rdram + addr);
        return std::isfinite(v) ? v : 0.0f;
    }

    static inline __attribute__((always_inline)) void writeU16(uint8_t *rdram, uint32_t addr, uint16_t v) noexcept
    {
        if (rdram && validRdramRange(addr, 2u))
            ps3::le_store_u16(rdram + addr, v);
    }

    static inline __attribute__((always_inline)) void writeU32(uint8_t *rdram, uint32_t addr, uint32_t v) noexcept
    {
        if (rdram && validRdramRange(addr, 4u))
            ps3::le_store_u32(rdram + addr, v);
    }

    static inline __attribute__((always_inline)) void writeI32(uint8_t *rdram, uint32_t addr, int32_t v) noexcept
    {
        writeU32(rdram, addr, static_cast<uint32_t>(v));
    }

    static inline __attribute__((always_inline)) void writeF32(uint8_t *rdram, uint32_t addr, float v) noexcept
    {
        if (rdram && validRdramRange(addr, 4u) && std::isfinite(v))
            ps3::le_store_f32(rdram + addr, v);
    }

    static inline __attribute__((always_inline)) bool isSixtyFpsActive(const uint8_t *rdram) noexcept
    {
        return rdram && g_ps3SixtyFpsEnabledFlag != 0u && rdram[kAddrFrameDivider] == 1u;
    }

    static inline __attribute__((always_inline)) bool isOddParityTick() noexcept
    {
        return (g_parityTick & 1ull) != 0ull;
    }

    static inline bool isEmMgrHalvedSetStepRa(uint32_t ra) noexcept
    {
        switch (ra)
        {
        case 0x00290590u: // cEmManage_Main (enemies)
        case 0x0027BBD4u: // cEm* (fallback to 0x292f50(cEmManage))
        case 0x0027E0F4u: // cEm* (0x292f50(cEmManage))
        case 0x0027F1F8u: // cEm* (0x292f50(cEmManage))
        case 0x002819B0u: // cEm* (0x292f50(cEmManage))
        case 0x001A5578u: // cOm* (0x292f50(cEmManage))
        case 0x001AA200u: // cOm* (0x292f50(cEmManage) * globalSpd)
        case 0x001AF0C8u: // cOm* (0x292f50(cEmManage))
        case 0x001B8388u: // cOm* (0x292f50(cEmManage))
        case 0x001CB068u: // cOmWeapon (0x292f50(cEmManage))
        case 0x001CB438u: // cOmWeapon (0x292f50(cEmManage))
        case 0x001CB854u: // cOmWeapon (0x292f50(cEmManage))
        case 0x001CB8ECu: // cOmWeapon (0x292f50(cEmManage))
        case 0x001CB9BCu: // cOmWeapon (0x292f50(cEmManage))
        case 0x001CEF60u: // cOmWeapon (0x292f50(cEmManage))
            return true;
        default:
            return false;
        }
    }

    static void refreshActiveEnemies(const uint8_t *rdram, uint32_t emMgr) noexcept
    {
        if (!rdram || !validRdramRange(emMgr, 0x550u))
        {
            g_activeEnemyCount = 0u;
            return;
        }
        uint32_t count = 0u;
        uint32_t node = readU32(rdram, emMgr + 0x500u);
        for (uint32_t step = 0u; step < kMaxTrackedEnemies && validRdramRange(node, 12u); ++step)
        {
            const uint32_t emObj = readU32(rdram, node + 0x08u);
            if (validRdramRange(emObj, 0x450u))
            {
                bool dup = false;
                for (uint32_t j = 0u; j < count; ++j)
                {
                    if (g_activeEnemies[j] == emObj)
                    {
                        dup = true;
                        break;
                    }
                }
                if (!dup)
                    g_activeEnemies[count++] = emObj;
            }
            const uint32_t next = readU32(rdram, node + 0x04u);
            if (next == node)
                break;
            node = next;
        }
        g_activeEnemyCount = count;
    }

    static inline bool isActiveEnemy(uint32_t obj) noexcept
    {
        if (obj == 0u || g_activeEnemyCount == 0u)
            return false;
        for (uint32_t i = 0u; i < g_activeEnemyCount; ++i)
        {
            if (g_activeEnemies[i] == obj)
                return true;
        }
        return false;
    }

    static ActorStepTrack *findOrAllocActor(uint32_t obj) noexcept
    {
        if (obj == 0u)
            return nullptr;
        int freeIdx = -1;
        int oldestIdx = 0;
        uint64_t oldestTick = g_actors[0].lastSeenTick;
        for (uint32_t i = 0u; i < kMaxActors; ++i)
        {
            if (g_actors[i].obj == obj)
            {
                g_actors[i].lastSeenTick = g_parityTick;
                return &g_actors[i];
            }
            if (g_actors[i].obj == 0u && freeIdx < 0)
                freeIdx = static_cast<int>(i);
            if (g_actors[i].lastSeenTick < oldestTick)
            {
                oldestTick = g_actors[i].lastSeenTick;
                oldestIdx = static_cast<int>(i);
            }
        }
        const int idx = (freeIdx >= 0) ? freeIdx : oldestIdx;
        g_actors[idx] = ActorStepTrack{};
        g_actors[idx].obj = obj;
        g_actors[idx].lastSeenTick = g_parityTick;
        return &g_actors[idx];
    }

    static bool shouldCompensateEnemyMotion(const uint8_t *rdram, uint32_t obj, bool isGene, float stepVal) noexcept
    {
        if (isGene || !rdram || obj == 0u)
            return false;
        if (g_ps3SixtyFpsEnabledFlag == 0u || rdram[kAddrFrameDivider] != 1u)
            return false;
        if (g_enemyCompObj == obj)
            return false;

        const float absStep = std::fabs(stepVal);
        if (absStep <= 0.0001f || absStep > 0.55f)
            return false;

        if (isActiveEnemy(obj))
        {
            for (uint32_t i = 0u; i < kMaxActors; ++i)
            {
                const ActorStepTrack &a = g_actors[i];
                if (a.obj == obj)
                {
                    if (a.stepWasHalvedByEmMgr)
                        return std::fabs(absStep - std::fabs(a.emMgrStepVal)) < 0.002f;
                    if (a.setStepRa != 0u)
                        return false;
                    break;
                }
            }
            return absStep <= 0.505f;
        }

        // Non-enemy interactive objects (cOmWeapon poles/lamps/weapons, levers, doors, props):
        if (!validRdramRange(obj, 0x5B0u))
            return false;
        const float emMgrSpd548 = readF32(rdram, kAddrEmManageSpeed548);
        if (emMgrSpd548 < 0.45f || emMgrSpd548 > 0.55f)
            return false;
        const float globSpd = readF32(rdram, kAddrGlobalSpeed);
        const float expectedHalved = emMgrSpd548 * globSpd;
        const float spd5a8 = readF32(rdram, obj + 0x5A8u);
        if (spd5a8 <= 0.0001f || std::fabs(absStep - spd5a8) >= 0.002f)
            return false;
        if (std::fabs(spd5a8 - expectedHalved) < 0.002f)
            return true;
        if (globSpd < 0.99f && globSpd > 0.01f &&
            std::fabs(spd5a8 - expectedHalved * globSpd) < 0.002f)
            return true;
        return false;
    }

    static void hookRouletteSpinCommon(
        uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
    {
        const uint32_t obj = GPR_U32(ctx, 4);
        const bool fixOdd = isSixtyFpsActive(rdram) && isOddParityTick() && validRdramRange(obj, 0x340u);
        const float prev2a4 = fixOdd ? readF32(rdram, obj + 0x2A4u) : 0.0f;
        const float prev338 = fixOdd ? readF32(rdram, obj + 0x338u) : 0.0f;
        origFn(rdram, ctx, runtime);
        if (fixOdd)
        {
            const float cur2a4 = readF32(rdram, obj + 0x2A4u);
            const float cur338 = readF32(rdram, obj + 0x338u);
            if (prev2a4 > 0.0f && cur2a4 > 0.0f && cur2a4 < prev2a4)
                writeF32(rdram, obj + 0x2A4u, prev2a4);
            if (prev338 > 0.0f && cur338 > 0.0f && cur338 < prev338)
                writeF32(rdram, obj + 0x338u, prev338);
        }
    }

    constexpr uint32_t kMashTimer568  = 1u << 0;
    constexpr uint32_t kMashTimer56a  = 1u << 1;
    constexpr uint32_t kMashTimer15bc = 1u << 2;
    constexpr uint32_t kMashTimer15c0 = 1u << 3;
    constexpr float    kMashPad15c0   = 4.0f;

    static void hookRapidMashCommon(
        uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
        Ps3SixtyFpsGuestFn origFn, uint32_t timerFlags)
    {
        const uint32_t pl = GPR_U32(ctx, 4);
        const bool validPl = rdram && pl != 0u &&
                             (pl == readU32(rdram, kAddrPlayerPtr) || ps3_coop_is_player_obj(pl) != 0u) &&
                             validRdramRange(pl, 0x1600u);
        const bool fixOdd = validPl && isSixtyFpsActive(rdram) && isOddParityTick();
        const bool padPressed = fixOdd && ((readU32(rdram, kAddrPadEdge) & 0xF0u) != 0u);

        struct MashParityGuard
        {
            uint8_t *rdram = nullptr;
            uint32_t pl = 0u;
            uint32_t timerFlags = 0u;
            bool     active = false;
            bool     padPressed = false;
            bool     preDec15b0 = false;
            bool     preZero15b0 = false;
            bool     preInc15b8 = false;
            bool     preInc568 = false;
            bool     preInc56a = false;
            bool     preInc15bc = false;
            bool     prePad15c0 = false;
            int32_t  prev15b0 = 0;
            int32_t  prev15b8 = 0;
            uint16_t prev568 = 0u;
            uint16_t prev56a = 0u;
            int32_t  prev15bc = 0;
            float    prev15c0 = 0.0f;

            MashParityGuard(uint8_t *mem, uint32_t player, uint32_t flags, bool enabled, bool pressed) noexcept
                : rdram(mem), pl(player), timerFlags(flags), active(enabled), padPressed(pressed)
            {
                if (!active)
                    return;

                prev15b0 = readI32(rdram, pl + 0x15B0u);
                if (prev15b0 >= 1 && prev15b0 < 1000)
                {
                    writeI32(rdram, pl + 0x15B0u, prev15b0 - 1);
                    preDec15b0 = true;
                }
                else if (prev15b0 == 0)
                {
                    preZero15b0 = true;
                }

                if (!padPressed)
                {
                    prev15b8 = readI32(rdram, pl + 0x15B8u);
                    if (prev15b8 >= 1 && prev15b8 < 1000)
                    {
                        writeI32(rdram, pl + 0x15B8u, prev15b8 + 1);
                        preInc15b8 = true;
                    }
                }

                if ((timerFlags & kMashTimer568) != 0u)
                {
                    prev568 = readU16(rdram, pl + 0x568u);
                    if (prev568 >= 1u && prev568 < 1000u)
                    {
                        writeU16(rdram, pl + 0x568u, static_cast<uint16_t>(prev568 + 1u));
                        preInc568 = true;
                    }
                }
                if ((timerFlags & kMashTimer56a) != 0u)
                {
                    prev56a = readU16(rdram, pl + 0x56Au);
                    if (prev56a >= 1u && prev56a < 1000u)
                    {
                        writeU16(rdram, pl + 0x56Au, static_cast<uint16_t>(prev56a + 1u));
                        preInc56a = true;
                    }
                }
                if ((timerFlags & kMashTimer15bc) != 0u)
                {
                    prev15bc = readI32(rdram, pl + 0x15BCu);
                    if (prev15bc >= 1 && prev15bc < 1000)
                    {
                        writeI32(rdram, pl + 0x15BCu, prev15bc + 1);
                        preInc15bc = true;
                    }
                }
                if ((timerFlags & kMashTimer15c0) != 0u)
                {
                    prev15c0 = readF32(rdram, pl + 0x15C0u);
                    if (prev15c0 > 0.0f && prev15c0 < 1000.0f)
                    {
                        writeF32(rdram, pl + 0x15C0u, prev15c0 + kMashPad15c0);
                        prePad15c0 = true;
                    }
                }
            }

            ~MashParityGuard() noexcept
            {
                if (!active || !rdram ||
                    (readU32(rdram, kAddrPlayerPtr) != pl && ps3_coop_is_player_obj(pl) == 0u))
                    return;

                if (preDec15b0)
                {
                    const int32_t cur15b0 = readI32(rdram, pl + 0x15B0u);
                    if (cur15b0 == prev15b0 - 1 && (prev15b0 >= 2 || !padPressed))
                        writeI32(rdram, pl + 0x15B0u, prev15b0);
                }
                else if (preZero15b0 && !padPressed)
                {
                    if (readI32(rdram, pl + 0x15B0u) == 1)
                        writeI32(rdram, pl + 0x15B0u, 0);
                }

                if (preInc15b8 && readI32(rdram, pl + 0x15B8u) == prev15b8 + 1)
                    writeI32(rdram, pl + 0x15B8u, prev15b8);

                if (preInc568 && readU16(rdram, pl + 0x568u) == static_cast<uint16_t>(prev568 + 1u))
                    writeU16(rdram, pl + 0x568u, prev568);

                if (preInc56a && readU16(rdram, pl + 0x56Au) == static_cast<uint16_t>(prev56a + 1u))
                    writeU16(rdram, pl + 0x56Au, prev56a);

                if (preInc15bc && readI32(rdram, pl + 0x15BCu) == prev15bc + 1)
                    writeI32(rdram, pl + 0x15BCu, prev15bc);

                if (prePad15c0)
                {
                    const float cur15c0 = readF32(rdram, pl + 0x15C0u);
                    const float cur5a8 = readF32(rdram, pl + 0x5A8u);
                    const float delta = (prev15c0 + kMashPad15c0) - cur15c0;
                    if (std::fabs(delta) < 0.01f ||
                        (cur5a8 > 0.0f && cur5a8 < 10.0f && std::fabs(delta - cur5a8) < 0.05f))
                    {
                        writeF32(rdram, pl + 0x15C0u, prev15c0);
                    }
                }
            }
        } guard(rdram, pl, timerFlags, fixOdd, padPressed);

        origFn(rdram, ctx, runtime);
    }
} // namespace

extern "C" {

void ps3_sixty_fps_init() noexcept
{
    bool enable = true;
    if (const char *env = std::getenv("PS2X_60FPS"))
    {
        if (env[0] == '0')
            enable = false;
        else if (env[0] == '1')
            enable = true;
    }
    if (::access(kDisable30FpsSentinel, F_OK) == 0)
        enable = false;

    g_ps3SixtyFpsEnabledFlag = enable ? 1u : 0u;
    godhand::ps3::ttyLog("[GH-PS3] 60FPS: %s at boot (press L3+R3 in-game to toggle 60/30 FPS live; 37 parity hooks + 7 speed patches)",
                         enable ? "ENABLED" : "DISABLED");
}

void ps3_sixty_fps_set_enabled(bool enabled) noexcept
{
    const uint8_t next = enabled ? 1u : 0u;
    if (g_ps3SixtyFpsEnabledFlag != next)
    {
        g_ps3SixtyFpsEnabledFlag = next;
        godhand::ps3::ttyLog("[GH-PS3] 60FPS: mode switched -> %s", enabled ? "60 FPS" : "30 FPS (stock)");
    }
}

bool ps3_sixty_fps_toggle() noexcept
{
    const bool next = (g_ps3SixtyFpsEnabledFlag == 0u);
    g_ps3SixtyFpsEnabledFlag = next ? 1u : 0u;
    godhand::ps3::ttyLog("[GH-PS3] 60FPS: toggled via L3+R3 -> %s", next ? "60 FPS" : "30 FPS (stock)");
    return next;
}

bool ps3_sixty_fps_is_enabled() noexcept
{
    return g_ps3SixtyFpsEnabledFlag != 0u;
}

uint8_t ps3_sixty_fps_last_div() noexcept
{
    return g_lastDiv.load(std::memory_order_relaxed);
}

void ps3_sixty_fps_on_vblank(uint8_t *rdram) noexcept
{
    if (!rdram)
        return;
    const uint32_t gameFlags = ps3::le_load_u32(rdram + kAddrGameFlags);
    const bool inCutscene = (gameFlags & 0x20000000u) != 0u;
    if (g_ps3SixtyFpsEnabledFlag != 0u)
    {
        if (rdram[kAddrFrameDivider] != 0u)
            rdram[kAddrFrameDivider] = inCutscene ? 2u : 1u;
    }
    else
    {
        if (rdram[kAddrFrameDivider] == 1u)
            rdram[kAddrFrameDivider] = 2u;
    }
    g_lastDiv.store(rdram[kAddrFrameDivider], std::memory_order_relaxed);
}

void ps3_60fps_hook_gameLoop(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    ++g_parityTick;

    // 60 FPS analog stick double-tap sprint parity (func_00108AB0 @ 0x108fb0..0x108ffc):
    // Note: God Roulette timed button parity is handled symmetrically for both P1 & P2 inside
    // ps3_60fps_hook_timedButtonTick (0x1F6F58) & ps3_60fps_hook_actionButtonCheck (0x1F70C8).
    // Stock 30 FPS sets cPl+0x628 = 10 frames (333 ms double-tap forward window) and
    // cPl+0x627 = 2 frames (67 ms buffered sprint trigger read by func_00123938 @ 0x124104).
    // At 60 FPS those frame-counted bytes expire twice as fast (166 ms / 33 ms).
    const bool fixSprint60 = isSixtyFpsActive(rdram);
    const uint32_t plBefore = fixSprint60 ? readU32(rdram, kAddrPlayerPtr) : 0u;
    const bool validPlBefore = fixSprint60 && validRdramRange(plBefore, 0x62Cu);
    const uint8_t prevSprintWin = validPlBefore ? rdram[plBefore + 0x628u] : 0u;

    ps3_coop_on_gameloop_around(rdram, ctx, runtime, origFn);

    if (validPlBefore && isSixtyFpsActive(rdram) && readU32(rdram, kAddrPlayerPtr) == plBefore)
    {
        const uint8_t curSprintWin  = rdram[plBefore + 0x628u];
        const uint8_t curSprintTrig = rdram[plBefore + 0x627u];
        if (prevSprintWin <= 1u && curSprintWin == 10u)
            rdram[plBefore + 0x628u] = 22u; // ~367 ms window (matches 30 FPS 333 ms + 1-tick flick margin)
        if (prevSprintWin >= 2u && curSprintWin == 0u && curSprintTrig == 2u)
            rdram[plBefore + 0x627u] = 4u;  // 67 ms buffered trigger (exact 30 FPS parity)
    }
}

void ps3_60fps_hook_emManageMain(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t emMgr = GPR_U32(ctx, 4);
    const uint32_t entryRa = GPR_U32(ctx, 31);
    if (rdram && validRdramRange(emMgr, 0x550u))
        refreshActiveEnemies(rdram, emMgr);
    origFn(rdram, ctx, runtime);
    if (rdram && validRdramRange(emMgr, 0x550u))
        refreshActiveEnemies(rdram, emMgr);
    // A yield leaves P1's dispatch in progress. MoveObj handles the missed
    // post-hook once the guest resumes and completes that dispatch.
    if (ctx->pc == entryRa)
        ps3_coop_on_emmanage_after(rdram, ctx, runtime);
}

void ps3_60fps_hook_setMotionInfo(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    if (ctx && ctx->pc == 0x00157568u)
        ps3_coop_on_setMotionInfo_before(rdram, ctx);
    const uint32_t obj = GPR_U32(ctx, 4);
    origFn(rdram, ctx, runtime);

    // Fix God Hand's native 60 FPS double-blend bug (halve obj+0x438 & obj+0x43c when div == 1).
    if (rdram && rdram[kAddrFrameDivider] == 1u && validRdramRange(obj, 0x450u))
    {
        const float bldCur = readF32(rdram, obj + 0x438u);
        const float bldMax = readF32(rdram, obj + 0x43Cu);
        if (bldMax > 0.01f && bldMax < 120.0f && bldCur > 0.01f && bldCur <= bldMax + 0.01f)
        {
            writeF32(rdram, obj + 0x438u, bldCur * 0.5f);
            writeF32(rdram, obj + 0x43Cu, bldMax * 0.5f);
        }
    }
}

void ps3_60fps_hook_setMotionStep(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t obj = GPR_U32(ctx, 4);
    const uint32_t ra  = GPR_U32(ctx, 31);
    const float stepArg = ctx->f[12];
    origFn(rdram, ctx, runtime);

    if (obj != 0u && rdram)
    {
        const uint32_t plPtr = readU32(rdram, kAddrPlayerPtr);
        const bool isGene = (plPtr != 0u && obj == plPtr) || (ps3_coop_is_player_obj(obj) != 0u);
        const bool isEmMgrCaller = (!isGene && isEmMgrHalvedSetStepRa(ra));
        if (isGene || ra == 0x00290590u || isActiveEnemy(obj))
        {
            if (ActorStepTrack *a = findOrAllocActor(obj))
            {
                a->setStepRa = ra;
                if (!isGene)
                {
                    if (isEmMgrCaller && std::fabs(stepArg) <= 0.55f && isSixtyFpsActive(rdram))
                    {
                        a->stepWasHalvedByEmMgr = true;
                        a->emMgrStepVal = stepArg;
                    }
                    else
                    {
                        a->stepWasHalvedByEmMgr = false;
                        a->emMgrStepVal = 0.0f;
                    }
                }
            }
        }
    }
}

void ps3_60fps_hook_moveMotion(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t obj = GPR_U32(ctx, 4);
    const uint32_t plPtr = rdram ? readU32(rdram, kAddrPlayerPtr) : 0u;
    const bool isGene = (plPtr != 0u && obj == plPtr) || (ps3_coop_is_player_obj(obj) != 0u);
    const bool validObj = (rdram && validRdramRange(obj, 0x5B0u));
    const float stepVal = validObj ? readF32(rdram, obj + 0x444u) : 0.0f;

    const bool compEnemy = validObj && shouldCompensateEnemyMotion(rdram, obj, isGene, stepVal);
    const uint32_t prevCompObj = g_enemyCompObj;
    float compStep = stepVal;
    if (compEnemy)
    {
        compStep = stepVal * 2.0f;
        writeF32(rdram, obj + 0x444u, compStep);
        g_enemyCompObj = obj;
    }

    origFn(rdram, ctx, runtime);

    if (compEnemy)
    {
        g_enemyCompObj = prevCompObj;
        if (readF32(rdram, obj + 0x444u) == compStep)
            writeF32(rdram, obj + 0x444u, stepVal);
    }
}

void ps3_60fps_hook_motionSeqCtr(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t obj = GPR_U32(ctx, 4);
    const uint32_t plPtr = rdram ? readU32(rdram, kAddrPlayerPtr) : 0u;
    const bool isGene = (plPtr != 0u && obj == plPtr) || (ps3_coop_is_player_obj(obj) != 0u);
    const bool validObj = (rdram && validRdramRange(obj, 0x450u));
    const float stepVal = validObj ? readF32(rdram, obj + 0x444u) : 0.0f;

    const bool compEnemy = validObj && shouldCompensateEnemyMotion(rdram, obj, isGene, stepVal);
    const uint32_t prevCompObj = g_enemyCompObj;
    float compStep = stepVal;
    if (compEnemy)
    {
        compStep = stepVal * 2.0f;
        writeF32(rdram, obj + 0x444u, compStep);
        g_enemyCompObj = obj;
    }

    origFn(rdram, ctx, runtime);

    if (compEnemy)
    {
        g_enemyCompObj = prevCompObj;
        if (readF32(rdram, obj + 0x444u) == compStep)
            writeF32(rdram, obj + 0x444u, stepVal);
    }
}

void ps3_60fps_hook_setHitStop(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint64_t rawA1 = GPR_U64(ctx, 5);
    const int32_t val = static_cast<int32_t>(GPR_U32(ctx, 5));
    const bool scaleHs = isSixtyFpsActive(rdram) && val > 0 && val < 120;
    if (scaleHs)
        SET_GPR_S32(ctx, 5, val * 2);

    origFn(rdram, ctx, runtime);

    if (scaleHs)
        SET_GPR_U64(ctx, 5, rawA1);
}

void ps3_60fps_hook_moveEffect(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const bool scaleEff = isSixtyFpsActive(rdram);
    uint32_t savedFlags = 0u;
    if (scaleEff)
    {
        savedFlags = readU32(rdram, kAddrGameFlags);
        const float curRate = readF32(rdram, kAddrEffectRate);
        const float scaledRate = (curRate > 0.001f && curRate < 10.0f) ? (curRate * 0.5f) : 0.5f;
        writeU32(rdram, kAddrGameFlags, savedFlags | 0x00020000u);
        writeF32(rdram, kAddrEffectRate, scaledRate);
    }

    origFn(rdram, ctx, runtime);

    if (scaleEff)
        writeU32(rdram, kAddrGameFlags, savedFlags);
}

void ps3_60fps_hook_espWobble(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t obj = GPR_U32(ctx, 4);
    const bool scale = isSixtyFpsActive(rdram) && validRdramRange(obj, 0x2E4u);
    float s2c8 = 0.0f, s2cc = 0.0f, s2dc = 0.0f;
    if (scale)
    {
        s2c8 = readF32(rdram, obj + 0x2C8u);
        s2cc = readF32(rdram, obj + 0x2CCu);
        s2dc = readF32(rdram, obj + 0x2DCu);
        writeF32(rdram, obj + 0x2C8u, s2c8 * 0.5f);
        writeF32(rdram, obj + 0x2CCu, s2cc * 0.5f);
        writeF32(rdram, obj + 0x2DCu, s2dc * 0.5f);
    }
    origFn(rdram, ctx, runtime);
    if (scale)
    {
        writeF32(rdram, obj + 0x2C8u, s2c8);
        writeF32(rdram, obj + 0x2CCu, s2cc);
        writeF32(rdram, obj + 0x2DCu, s2dc);
    }
}

void ps3_60fps_hook_timedButtonTick(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t unit = GPR_U32(ctx, 4);
    const bool fixOdd = isSixtyFpsActive(rdram) && isOddParityTick() && validRdramRange(unit, 0x38u);
    const uint16_t prev32 = fixOdd ? readU16(rdram, unit + 0x32u) : 0u;
    origFn(rdram, ctx, runtime);
    if (fixOdd && prev32 > 0u && readU16(rdram, unit + 0x32u) == static_cast<uint16_t>(prev32 - 1u))
        writeU16(rdram, unit + 0x32u, prev32);
}

void ps3_60fps_hook_actionButtonCheck(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t unit = GPR_U32(ctx, 4);
    const bool fixOdd = isSixtyFpsActive(rdram) && isOddParityTick() && validRdramRange(unit, 0x38u);
    const uint16_t prev32 = fixOdd ? readU16(rdram, unit + 0x32u) : 0u;
    origFn(rdram, ctx, runtime);
    if (fixOdd && prev32 > 0u && readU16(rdram, unit + 0x32u) == static_cast<uint16_t>(prev32 - 1u))
        writeU16(rdram, unit + 0x32u, prev32);
}

void ps3_60fps_hook_classFade(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t obj = GPR_U32(ctx, 4);
    const bool fixOdd = isSixtyFpsActive(rdram) && isOddParityTick() && validRdramRange(obj, 0x20u);
    const uint16_t prev1a = fixOdd ? readU16(rdram, obj + 0x1Au) : 0u;
    origFn(rdram, ctx, runtime);
    if (fixOdd && readU16(rdram, obj + 0x1Au) == static_cast<uint16_t>(prev1a + 1u))
        writeU16(rdram, obj + 0x1Au, prev1a);
}

void ps3_60fps_hook_fadeOverlay(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t obj = GPR_U32(ctx, 4);
    const bool fixOdd = isSixtyFpsActive(rdram) && isOddParityTick() && validRdramRange(obj, 0xEE0u);
    const uint8_t prevEd4 = fixOdd ? readU8(rdram, obj + 0xED4u) : 0u;
    const uint32_t prevEd8 = fixOdd ? readU32(rdram, obj + 0xED8u) : 0u;
    origFn(rdram, ctx, runtime);
    if (fixOdd && readU8(rdram, obj + 0xED4u) == prevEd4 && readU32(rdram, obj + 0xED8u) == prevEd8 + 1u)
        writeU32(rdram, obj + 0xED8u, prevEd8);
}

void ps3_60fps_hook_rouletteUpdate(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t obj = GPR_U32(ctx, 4);
    ps3_coop_slingshot_update_wheel(rdram, obj);
    const bool fixOdd = isSixtyFpsActive(rdram) && isOddParityTick() && validRdramRange(obj, 0x4D4u);
    const uint16_t prev41e = fixOdd ? readU16(rdram, obj + 0x41Eu) : 0u;
    const uint16_t prev420 = fixOdd ? readU16(rdram, obj + 0x420u) : 0u;
    const uint16_t prev4d0 = fixOdd ? readU16(rdram, obj + 0x4D0u) : 0u;
    const uint32_t prev364 = fixOdd ? readU32(rdram, obj + 0x364u) : 0u;
    const uint32_t prev368 = fixOdd ? readU32(rdram, obj + 0x368u) : 0u;
    const float prev2a4 = fixOdd ? readF32(rdram, obj + 0x2A4u) : 0.0f;
    const float prev338 = fixOdd ? readF32(rdram, obj + 0x338u) : 0.0f;
    origFn(rdram, ctx, runtime);
    if (fixOdd)
    {
        if (prev4d0 > 0u && readU16(rdram, obj + 0x4D0u) == static_cast<uint16_t>(prev4d0 - 1u))
            writeU16(rdram, obj + 0x4D0u, prev4d0);
        const float cur2a4 = readF32(rdram, obj + 0x2A4u);
        const float cur338 = readF32(rdram, obj + 0x338u);
        if (prev2a4 > 0.0f && cur2a4 > 0.0f && cur2a4 < prev2a4)
            writeF32(rdram, obj + 0x2A4u, prev2a4);
        if (prev338 > 0.0f && cur338 > 0.0f && cur338 < prev338)
            writeF32(rdram, obj + 0x338u, prev338);
        if (prev41e == 3u && readU16(rdram, obj + 0x41Eu) == 3u &&
            readU16(rdram, obj + 0x420u) == prev420)
        {
            if (readU32(rdram, obj + 0x364u) == (prev364 + 0xE0000000u))
                writeU32(rdram, obj + 0x364u, prev364);
            if (readU32(rdram, obj + 0x368u) == (prev368 + 0xF0000000u))
                writeU32(rdram, obj + 0x368u, prev368);
        }
    }
}

void ps3_60fps_hook_rouletteSpin1(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    hookRouletteSpinCommon(rdram, ctx, runtime, origFn);
}

void ps3_60fps_hook_rouletteSpin2(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    hookRouletteSpinCommon(rdram, ctx, runtime, origFn);
}

void ps3_60fps_hook_playerRouletteState(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t pl = GPR_U32(ctx, 4);
    const bool validPl = rdram && pl != 0u &&
                         (pl == readU32(rdram, kAddrPlayerPtr) || ps3_coop_is_player_obj(pl) != 0u) &&
                         validRdramRange(pl, 0x1680u);
    const bool fixOdd = validPl && isSixtyFpsActive(rdram) && isOddParityTick() &&
                        (readU8(rdram, pl + 0x2F6u) == 1u);

    struct PlayerRouletteParityGuard
    {
        uint8_t *rdram = nullptr;
        uint32_t pl = 0u;
        bool     active = false;
        bool     preInc15b0 = false;
        bool     preInc568 = false;
        int32_t  prev15b0 = 0;
        uint16_t prev568 = 0u;

        PlayerRouletteParityGuard(uint8_t *mem, uint32_t player, bool enabled) noexcept
            : rdram(mem), pl(player), active(enabled)
        {
            if (!active)
                return;
            prev15b0 = readI32(rdram, pl + 0x15B0u);
            if (prev15b0 >= 1 && prev15b0 <= 1000)
            {
                writeI32(rdram, pl + 0x15B0u, prev15b0 + 1);
                preInc15b0 = true;
            }
            prev568 = readU16(rdram, pl + 0x568u);
            if (prev568 >= 1u && prev568 <= 100u)
            {
                writeU16(rdram, pl + 0x568u, static_cast<uint16_t>(prev568 + 1u));
                preInc568 = true;
            }
        }

        ~PlayerRouletteParityGuard() noexcept
        {
            if (!active || !rdram ||
                (readU32(rdram, kAddrPlayerPtr) != pl && ps3_coop_is_player_obj(pl) == 0u))
                return;
            if (preInc15b0 && readI32(rdram, pl + 0x15B0u) == prev15b0 + 1)
                writeI32(rdram, pl + 0x15B0u, prev15b0);
            if (preInc568 && readU16(rdram, pl + 0x568u) == static_cast<uint16_t>(prev568 + 1u))
                writeU16(rdram, pl + 0x568u, prev568);
        }
    } guard(rdram, pl, fixOdd);

    origFn(rdram, ctx, runtime);
}

void ps3_60fps_hook_enemyHitStun(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t obj = GPR_U32(ctx, 4);
    const bool active60 = isSixtyFpsActive(rdram) && validRdramRange(obj, 0x614u);
    const uint8_t prev2f5 = active60 ? readU8(rdram, obj + 0x2F5u) : 0u;
    origFn(rdram, ctx, runtime);
    if (active60 && prev2f5 == 0u && readU8(rdram, obj + 0x2F5u) == 1u &&
        readU16(rdram, obj + 0x60Eu) == 2u)
    {
        writeU16(rdram, obj + 0x60Eu, 5u);
    }
}

void ps3_60fps_hook_slotCooldown(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t obj = GPR_U32(ctx, 4);
    const bool fixOdd = isSixtyFpsActive(rdram) && isOddParityTick() && validRdramRange(obj, 0x1660u);
    const uint32_t prev1658 = fixOdd ? readU32(rdram, obj + 0x1658u) : 0u;
    origFn(rdram, ctx, runtime);
    if (fixOdd && prev1658 > 1u && readU32(rdram, obj + 0x1658u) == prev1658 - 1u)
        writeU32(rdram, obj + 0x1658u, prev1658);
}

void ps3_60fps_hook_startStun(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t obj = GPR_U32(ctx, 4);
    const bool active60 = isSixtyFpsActive(rdram) && validRdramRange(obj, 0x970u);
    const float prev964 = active60 ? readF32(rdram, obj + 0x964u) : 0.0f;
    origFn(rdram, ctx, runtime);
    if (active60)
    {
        if (readU16(rdram, obj + 0x644u) == 4u)
            writeU16(rdram, obj + 0x644u, 8u);
        const float cur964 = readF32(rdram, obj + 0x964u);
        if (cur964 > prev964 && (cur964 - prev964) < 0.2f)
            writeF32(rdram, obj + 0x964u, prev964 + (cur964 - prev964) * 0.5f);
    }
}

void ps3_60fps_hook_cameraVib(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    if (isSixtyFpsActive(rdram) && isOddParityTick())
    {
        ctx->pc = GPR_U32(ctx, 31);
        return;
    }
    origFn(rdram, ctx, runtime);
}

void ps3_60fps_hook_enemyBackJump(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t obj = GPR_U32(ctx, 4);
    const bool active60 = isSixtyFpsActive(rdram) && validRdramRange(obj, 0x600u);
    const uint8_t st2f6Before = active60 ? readU8(rdram, obj + 0x2F6u) : 0u;
    const bool scaleAir = active60 && (st2f6Before == 1u);
    const bool holdRecov = active60 && (st2f6Before == 3u) && isOddParityTick();

    float vyBefore = 0.0f;
    uint32_t t5f0Before = 0u;
    if (scaleAir)
    {
        vyBefore = readF32(rdram, obj + 0x5C4u);
        writeF32(rdram, obj + 0x5C4u, vyBefore * 0.5f);
    }
    else if (holdRecov)
    {
        t5f0Before = readU32(rdram, obj + 0x5F0u);
    }

    origFn(rdram, ctx, runtime);

    if (scaleAir && readU8(rdram, obj + 0x2F6u) == 1u)
    {
        const float vyAfter = readF32(rdram, obj + 0x5C4u);
        if (vyAfter != 0.0f)
        {
            constexpr float kHalfGrav = 0.013f;
            writeF32(rdram, obj + 0x5C4u, vyBefore - kHalfGrav);
        }
    }
    else if (holdRecov && t5f0Before > 0u && t5f0Before < 60u &&
             readU8(rdram, obj + 0x2F6u) == 3u &&
             readU32(rdram, obj + 0x5F0u) == t5f0Before - 1u)
    {
        writeU32(rdram, obj + 0x5F0u, t5f0Before);
    }
}

void ps3_60fps_hook_enemySt11(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t obj = GPR_U32(ctx, 4);
    const bool active60 = isSixtyFpsActive(rdram) && validRdramRange(obj, 0x600u);
    const uint8_t st2f6Before = active60 ? readU8(rdram, obj + 0x2F6u) : 0u;

    origFn(rdram, ctx, runtime);

    if (active60 && st2f6Before == 1u &&
        readU8(rdram, obj + 0x2F4u) == 1u &&
        readU8(rdram, obj + 0x2F5u) == 11u &&
        readU8(rdram, obj + 0x2F6u) == 1u)
    {
        const float spd = readF32(rdram, obj + 0x5A8u);
        if (spd >= 0.45f && spd < 1.0f)
        {
            if (readU8(rdram, obj + 0x2F7u) != 0u)
            {
                rdram[obj + 0x2F4u] = 1u;
                rdram[obj + 0x2F5u] = 4u;
                rdram[obj + 0x2F6u] = 0u;
                rdram[obj + 0x2F7u] = 2u;
            }
            else
            {
                rdram[obj + 0x2F6u] = 2u;
            }
        }
    }
}

void ps3_60fps_hook_scenarioMove(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    struct DepthGuard
    {
        int &d;
        explicit DepthGuard(int &ref) noexcept : d(ref) { ++d; }
        ~DepthGuard() noexcept { --d; }
    } guard(g_scenarioMoveDepth);
    ps3_coop_on_scenario_move_around(rdram, ctx, runtime, origFn);
}

void ps3_60fps_hook_taskWorkStep(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    if (g_scenarioMoveDepth > 0 && isSixtyFpsActive(rdram) && isOddParityTick())
    {
        const uint32_t task = GPR_U32(ctx, 4);
        if (validRdramRange(task, 0x10u) && readU16(rdram, task + 0x0Cu) == 1u)
        {
            const uint16_t rem = readU16(rdram, task + 0x0Eu);
            if (rem >= 1u && rem < 0xFFFFu)
                writeU16(rdram, task + 0x0Eu, static_cast<uint16_t>(rem + 1u));
        }
    }
    origFn(rdram, ctx, runtime);
}

void ps3_60fps_hook_scenarioIsCamEnd(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    const uint32_t scen = GPR_U32(ctx, 4);
    origFn(rdram, ctx, runtime);

    if (isSixtyFpsActive(rdram) && validRdramRange(scen, 0x112u) &&
        GPR_U32(ctx, 2) == 0u &&
        readU8(rdram, scen + 0x111u) != 0u &&
        readU32(rdram, kAddrMotCamEndFlag) == 0u)
    {
        const uint32_t activeCamClass = readU32(rdram, kAddrActiveCamClass);
        if (activeCamClass != 0u && (activeCamClass & 0x4u) == 0u)
        {
            rdram[scen + 0x111u] = 0u;
            SET_GPR_U64(ctx, 2, 1ull);
            godhand::ps3::ttyLog("[GH-PS3] 60FPS: CAM_WAIT_UNBLOCK scen=0x%08x activeCam=0x%08x", scen, activeCamClass);
        }
    }
}

void ps3_60fps_hook_mash10f720(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    hookRapidMashCommon(rdram, ctx, runtime, origFn, kMashTimer15bc);
}
void ps3_60fps_hook_mash1162c0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    hookRapidMashCommon(rdram, ctx, runtime, origFn, kMashTimer568 | kMashTimer15c0);
}
void ps3_60fps_hook_mash116a88(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    hookRapidMashCommon(rdram, ctx, runtime, origFn, kMashTimer568);
}
void ps3_60fps_hook_mash1179c8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    hookRapidMashCommon(rdram, ctx, runtime, origFn, kMashTimer568);
}
void ps3_60fps_hook_mash118158(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    hookRapidMashCommon(rdram, ctx, runtime, origFn, kMashTimer568);
}
void ps3_60fps_hook_mash118690(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    hookRapidMashCommon(rdram, ctx, runtime, origFn, kMashTimer568);
}
void ps3_60fps_hook_mash118b68(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    hookRapidMashCommon(rdram, ctx, runtime, origFn, kMashTimer568);
}
void ps3_60fps_hook_mash1191a0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    hookRapidMashCommon(rdram, ctx, runtime, origFn, kMashTimer568);
}
void ps3_60fps_hook_mash119750(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    hookRapidMashCommon(rdram, ctx, runtime, origFn, kMashTimer568);
}
void ps3_60fps_hook_mash119bf0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    hookRapidMashCommon(rdram, ctx, runtime, origFn, kMashTimer568);
}
void ps3_60fps_hook_mash11fd10(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3SixtyFpsGuestFn origFn)
{
    hookRapidMashCommon(rdram, ctx, runtime, origFn, kMashTimer56a);
}

} // extern "C"
