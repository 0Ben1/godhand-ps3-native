// =============================================================================
// God Hand (SLUS-21503) PS3 2-Player Co-op "HUMAN SLINGSHOT" Roulette Move
// =============================================================================
// Binary-verified against retail SLUS-21503 & ps3_coop.cpp:
//   * R1 Roulette Wheel command-list builder: func_00125048 -> cActionButton_setCommandList (0x001F7900)
//   * Command-list entry layout: 12 B { u32 tm2Ptr, u16 reelId, u16 pad, u8 disabledFlag, u8 pad[3] }
//     -> cCockRoulette+0x3FA[i] == 1 renders plaque darkened (0x00303030) and blocks confirm (0x145D0C)!
//   * Confirmed selection dispatch: func_00125F38 reads ent+0x2C (reelId).
//   * Orb spend: cCoreSave_useGodItem (0x001FAC00) on 0x00569B70 (cCoreSave wrapper), orb count via
//     cCoreSave_getGodItemNum (0x001FABB0) / cs+0xA8[0..5].
//   * Dedicated 128x64 8bpp TIM2 ("HUMAN SLINGSHOT") materialized into unused low EE RDRAM
//     [0x0003C000..0x0003E440) (above cMesh overflow slab 0x0003BE00, below ps2x::kernel_memory 0x00040000).
//   * Big-Endian PS3 PPU <-> Little-Endian EE RDRAM via ps3::le_load_* / ps3::le_store_*.
// =============================================================================

#include "ps3_coop_slingshot.h"
#include "ps3_coop.h"
#include "ps3_endian.h"
#include "ps3_godhand_hooks.h"
#include "ps3_pad.h"

#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include "runtime/ee_scheduler.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace
{
    // -------------------------------------------------------------------------
    // Verified SLUS-21503 EE RDRAM addresses & constants
    // -------------------------------------------------------------------------
    constexpr uint32_t kRdramSize               = 0x02000000u;
    constexpr uint32_t kSentinelRa              = 0x00100004u;

    // Dedicated unused low-RAM window for the two 128x64 8bpp TIM2 plaques (9,280 B each)
    //   cMesh overflow slab ends at 0x00039600; ps2x::kernel_memory begins at 0x00040000.
    //   [0x00039800..0x0003BC40): "SKY SPIKE" 128x64 8bpp TIM2 (9,280 B)
    //   [0x0003C000..0x0003E440): "HUMAN SLINGSHOT" 128x64 8bpp TIM2 (9,280 B)
    //   [0x0003E500..0x0003E540): 64-byte ChkLine raycast scratch
    //   [0x0003E540..0x0003E580): 64-byte minimal neutral SEQ header ("SEQ\0" empty sequence)
    //
    // Dedicated on-demand staging slots for retargeted Mr. Gold & Mr. Silver `mtb3` MOTs
    // (loaded from /dev_hdd0/game/GHPORT001/USRDIR/mods/coop_duo_mots.bin on PPU host RAM,
    //  copied on demand into two 8 KiB / 10 KiB verified-unused EE RDRAM slots):
    //   Slot A (Thrower): [0x0003E580..0x00040000) -> 6,784 B (fits all spin/pull/release MOTs; wait: T_Grab is 7,296 B,
    //                     so we place BOTH slots in [0x000FD800..0x00100000) + [0x0003E580..0x00040000)!)
    //   Even cleaner:
    //     * Slot A (Partner): [0x000FD800..0x000FF800) = 8,192 B (max Partner MOT = 7,232 B; above CustomP1 hands 0x000FD800, below SLUS_215.03 0x00100000)
    //     * Slot B (Thrower): [0x0003E580..0x0003FF80) = 6,656 B -> fits 0x1AB0 (4032 B), 0x1AC0 (4032 B), 0x1AD0 (6208 B)!
    //       And when Thrower plays 0x1AA0 (7,296 B, Grab), we can check size <= slotMax; wait:
    //       let's give Slot A [0x000FD800..0x000FFC00) = 9,216 B for Thrower (covers 7,296 B!) AND
    //       Slot B [0x0003E580..0x0003FF80) = 6,656 B for Partner (covers 0x1AB8 3968B, 0x1AC8 3392B, 0x1AD8 3456B, 0x1AE0 2432B, 0x1AE8 5120B!).
    constexpr uint32_t kSkySpikeTm2Addr         = 0x00039800u;
    constexpr uint32_t kSlingshotTm2Addr        = 0x0003C000u;
    constexpr uint32_t kSlingshotTm2Size        = 9280u;       // 64B hdr + 8192B pix + 1024B CLUT
    constexpr uint8_t  kSlingshotTm2SigByte     = 0x48u;       // 'H' marker at TIM2 +0x0F
    constexpr uint8_t  kSkySpikeTm2SigByte      = 0x53u;       // 'S' marker at TIM2 +0x0F
    // 64-byte scratch buffer inside the same unused gap for ChkLine raycasts
    constexpr uint32_t kSlingshotScratchAddr    = 0x0003E500u; // [0x3E500..0x3E540) < 0x00040000
    constexpr uint32_t kDuoMotEmptySeqAddr      = 0x0003E540u; // [0x3E540..0x3E580) 64B empty SEQ
    constexpr uint32_t kDuoMotPartnerSlotAddr   = 0x0003E580u; // [0x3E580..0x3FF80) 6,656 B
    constexpr uint32_t kDuoMotPartnerSlotSize   = 0x00001A00u; // 6,656 B (all active Partner MOTs <= 5,120 B)
    constexpr uint32_t kDuoMotThrowerSlotAddr   = 0x000FD800u; // [0xFD800..0xFFC00) 9,216 B (above CustomP1 hands end 0xFD800)
    constexpr uint32_t kDuoMotThrowerSlotSize   = 0x00002400u; // 9,216 B (all Thrower MOTs <= 7,296 B)

    static_assert(kSkySpikeTm2Addr >= 0x00039600u, "SkySpike TIM2 overlaps cMesh overflow slab");
    static_assert(kSkySpikeTm2Addr + kSlingshotTm2Size <= kSlingshotTm2Addr, "SkySpike TIM2 overlaps Slingshot TIM2");
    static_assert(kSlingshotTm2Addr + kSlingshotTm2Size <= kSlingshotScratchAddr, "TIM2 overlaps scratch");
    static_assert(kSlingshotScratchAddr + 0x40u <= kDuoMotEmptySeqAddr, "Scratch overlaps empty SEQ");
    static_assert(kDuoMotEmptySeqAddr + 0x40u <= kDuoMotPartnerSlotAddr, "Empty SEQ overlaps Partner MOT slot");
    static_assert(kDuoMotPartnerSlotAddr + kDuoMotPartnerSlotSize <= 0x00040000u, "Partner MOT slot overlaps ps2x::kernel_memory");
    static_assert(kDuoMotThrowerSlotAddr >= 0x000EA000u + 0x00013800u, "Thrower MOT slot overlaps CustomP1 hands slab");
    static_assert(kDuoMotThrowerSlotAddr + kDuoMotThrowerSlotSize <= 0x00100000u, "Thrower MOT slot overlaps SLUS_215.03 ELF");

    // Game globals
    constexpr uint32_t kAddrFrameDivider        = 0x00747A09u; // 2=30fps, 1=60fps
    constexpr uint32_t kAddrSysState24          = 0x00747A24u; // 0x8=GameOver, 0x04000000=Retry
    constexpr uint32_t kAddrCurRoomId           = 0x00747A50u; // u16
    constexpr uint32_t kAddrPadActionEdge       = 0x00747640u;
    constexpr uint32_t kAddrControlLayout       = 0x00747A0Cu;
    constexpr uint32_t kAddrGameFlags           = 0x00747A84u; // cutscene/movie/door flags
    constexpr uint32_t kAddrPlayerPtr           = 0x00747A94u; // Getplayer()
    constexpr uint32_t kAddrObjVecPtr           = 0x00754C30u; // cVector<cObj*>*
    constexpr uint32_t kAddrCGameState          = 0x005CAC90u; // u8: 4=gameLoop
    constexpr uint32_t kAddrNowLoadingFlag      = 0x003C2554u; // u8
    constexpr uint32_t kAddrCockpitPtr          = 0x003BD6E8u; // -> cCockpit
    constexpr uint32_t kCockRouletteOff         = 0xEA0u;
    constexpr uint32_t kCockRouletteFlagOff     = kCockRouletteOff + 0x90u;
    constexpr uint32_t kCockRouletteStateOff    = kCockRouletteOff + 0x41Eu;
    constexpr uint32_t kCockRouletteTimerOff    = kCockRouletteOff + 0x420u;
    constexpr uint32_t kCockRouletteCursorOff   = kCockRouletteOff + 0x422u;
    constexpr uint32_t kAddrCoreSaveWrapper     = 0x00569B70u; // *(u32*) -> cCoreSave (0x005686D0)
    constexpr uint32_t kAddrHitStopMgr          = 0x00574380u;
    constexpr uint32_t kAddrEmManage            = 0x005864F0u;
    constexpr uint32_t kAddrSndMgr              = 0x005FEE00u;
    constexpr uint32_t kAddrCamMgr              = 0x00463050u; // P1 cPlCamera
    constexpr uint32_t kP2CamGuestAddr          = 0x00870000u; // P2 cPlCamera
    constexpr uint32_t kAddrActiveCamClass      = 0x00464078u;
    constexpr uint32_t kAddrActiveCamPtr        = 0x005CAFF0u;

    // Verified retail guest function VAs
    constexpr uint32_t kFnPlClearRouletteLink   = 0x00126770u; // (pl*) unlink pl+0x165C & stop roulette SE
    constexpr uint32_t kFnPlClearMotionCam      = 0x00124F60u; // (pl*, a1, a2)
    constexpr uint32_t kFnPlClearTarget640      = 0x00124E58u; // (pl*) clear +0x640/+0x648
    constexpr uint32_t kFnPlSetMotionStep       = 0x00158288u; // (pl*, f12=speed)
    constexpr uint32_t kFnEmManageSetTimeScale  = 0x00292F38u; // (cEmManage*, f12=scale)
    constexpr uint32_t kFnUseGodItem            = 0x001FAC00u; // (cCoreSaveWrapper*) deduct 1 orb
    constexpr uint32_t kFnSetHitStop            = 0x001FE348u; // (0x574380, frames)
    constexpr uint32_t kFnChkLine               = 0x00131E10u; // stage wall/floor raycast
    constexpr uint32_t kFnMatSetTrans           = 0x001476D0u; // (mat*, vec3*)
    constexpr uint32_t kFnMatSetRot             = 0x00147B60u; // (mat*, mat*, rot3*, order)
    constexpr uint32_t kFnSndSeCall             = 0x002CBA48u; // (cSnd*, bank, id, obj*, 0, 0, 0, 0)
    constexpr uint32_t kFnSetEffect             = 0x00306528u; // (a0, id, owner, a3, t0, t1)
    constexpr uint32_t kFnSetMotion             = 0x002A8578u; // (obj*, motPtr, seqPtr, a3, t0, t1, f12)
    constexpr uint32_t kFnMoveMotion            = 0x00157C18u; // (obj*) advance motion animation one tick
    constexpr uint32_t kFnCalcParts             = 0x00149EB8u; // (obj*) rebuild bone matrices from motion tracks
    constexpr uint32_t kFnIkSolve               = 0x00152A20u; // (obj+0x448, obj) solve 2-bone Leg IK (b18..b24)!
    constexpr uint32_t kFnCalcWorldParts        = 0x0014A038u; // (obj*) propagate world bone matrices for render

    // Binary-verified pl00.dat (obj+0x304) motion/sequence offset pairs.
    // Every selected slot was verified against ALL 9 pl00*.dat files in gh_premium_afs.pack:
    //   - 100% identical across all 9 costumes (df=0, uncorrupted by mod),
    //   - Valid b0 pelvis Y + full 2-bone Leg IK tracks (b18/b22 flag=1, b20/b24 >= 0),
    //   - Zero bone-scale distortion (0 scale tracks != 1.0),
    //   - Zero wild root-Y drift (no -4.93m floor drops or missing b0 tracks!).
    constexpr uint32_t kMotGrabStance           = 0x344u; // slot 208 (61f, loop): clean upright combat ready stance
    constexpr uint32_t kSeqGrabStance           = 0x348u;
    constexpr uint32_t kMotSpinWhirl            = 0x5D4u; // slot 372 (74f, sk58): grounded high-speed spinning whirl
    constexpr uint32_t kSeqSpinWhirl            = 0x5D8u;
    constexpr uint32_t kMotThrowFollow          = 0x094u; // slot 36  (45f, sk7):  grounded heavy right-arm throw follow-through
    constexpr uint32_t kSeqThrowFollow          = 0x098u;
    constexpr uint32_t kMotFlyingTorpedo        = 0x61Cu; // slot 390 (52f):       clean horizontal flying kick / aerial lunge
    constexpr uint32_t kSeqFlyingTorpedo        = 0x620u;
    constexpr uint32_t kMotLandingRecover       = 0x3D8u; // slot 245 (21f):       clean crouch-absorb landing & stand up
    constexpr uint32_t kSeqLandingRecover       = 0x3DCu;
    constexpr uint32_t kMotUppercutToss         = 0x93Cu; // slot 590 (51f, sk84): grounded upward uppercut launcher
    constexpr uint32_t kSeqUppercutToss         = 0x940u;
    constexpr uint32_t kMotPartnerLeap          = 0x294u; // slot 164 (59f):       clean vertical jump/leap
    constexpr uint32_t kSeqPartnerLeap          = 0x298u;
    constexpr uint32_t kMotMidairSpike          = 0x420u; // slot 263 (37f, sk44): clean airborne jump kick / downward spike
    constexpr uint32_t kSeqMidairSpike          = 0x424u;

    // Sky Spike (Mr. Gold & Mr. Silver Throw-Up & Midair Smack Combo) tuning
    constexpr float    kSkySpikeGrabRange       = 5.5f;  // max distance from activator to enemy to enable Sky Spike
    constexpr float    kSkySpikePartnerRange    = 6.5f;  // max distance for partner to join Duo Midair Spike
    constexpr float    kSkySpikePeakHeight      = 4.8f;  // peak toss altitude above ground (readable in split-screen!)
    constexpr float    kSkySpikeGrabTicks       = 10.0f; // Phase 1: Snap-in grab & high toss windup
    constexpr float    kSkySpikeAscendTicks     = 18.0f; // Phase 2: Enemy hurled up to apex (partner leaps if duo)
    constexpr float    kSkySpikeHitstopTicks    = 6.0f;  // Phase 3 (Duo): Midair intercept freeze-frame & smack
    constexpr float    kSkySpikeSpikeFallTicks  = 9.0f;  // Phase 4 (Duo): Violent spiked slam straight down
    constexpr float    kSkySpikeSoloFallTicks   = 20.0f; // Phase 3 (Solo): Natural gravity drop to ground
    constexpr float    kSkySpikeRecoverTicks    = 10.0f; // Final ground settle & recovery
    constexpr float    kSkySpikeAoeRadius       = 5.0f;  // Duo ground slam AoE shockwave radius
    constexpr int32_t  kSkySpikeDuoDirectDmg    = 120;   // Massive direct damage on Duo Midair Spike slam
    constexpr int32_t  kSkySpikeDuoAoeDmg       = 70;    // AoE shockwave damage to surrounding enemies
    constexpr int32_t  kSkySpikeSoloFallDmg     = 45;    // Moderate slam/fall damage when solo
    constexpr uint32_t kMaxSkySpikeFrames       = 160u;  // Hard failsafe watchdog (even at 60 FPS)

    // Tuning constants (God Hand world units: 1.0f ~= 1 meter)
    constexpr float    kMaxPartnerProximity     = 4.0f;  // max distance between P1 & P2 to allow selection
    constexpr float    kGrabStartDistZ          = 1.8281f; // Exact Mr. Gold/Silver grab lock Z offset (0x22D014)
    constexpr float    kGrabStartDistX          = 0.0902f; // Exact Mr. Gold/Silver grab lock X offset (0x22D004)
    constexpr float    kSpinHitRadius           = 2.65f; // enemy clip radius during Spin-Up
    constexpr float    kFlightSpeedPer30Tick    = 0.92f; // ~27.6 units/sec homing missile speed
    constexpr float    kFlightImpactRadius      = 1.85f; // direct collision radius with enemy
    constexpr float    kExplosionAoeRadius      = 5.25f; // AoE shockwave radius on detonation
    constexpr float    kTargetSearchMaxDist     = 32.0f; // max homing acquisition distance
    constexpr float    kSpinStartOmega          = 0.34906585f; // 2*pi / 18f (exact 0x1AC0/0x1AC8 1.0x angular velocity!)
    constexpr float    kSpinEndOmega            = 0.69813170f; // 2.0x angular velocity (matches 0x22C950 clamp 2.0f!)
    constexpr float    kPi                      = 3.14159265358979323846f;
    constexpr float    kTwoPi                   = 6.28318530717958647692f;

    // Phase durations in 30 Hz logical ticks (auto-scaled via dt in 60 FPS mode)
    // Authentic Mr. Gold & Mr. Silver Slingshot pacing:
    //   GrabLock (14f: 0x1AA0/0x1AA8) -> SwingPull (18f: 0x1AB0/0x1AB8) ->
    //   SpinUp (28f: 0x1AC0/0x1AC8 ramping 1.0x -> 2.0x) ->
    //   Flight (up to 24f: 0x1AD0 Thrower release, 0x1AE0 Partner missile) ->
    //   ImpactRecover (14f: 0x1AE8 Partner flip & landing)
    // Total <= 98 logical ticks (<= 196 physical frames @ 60 FPS < 220 watchdog).
    constexpr float    kPhase1GrabTicks         = 14.0f; // Pull-in & leap-into-grip (0x1AA0 / 0x1AA8)
    constexpr float    kPhase2PullTicks         = 18.0f; // First full linked swing-up (0x1AB0 / 0x1AB8)
    constexpr float    kPhase3SpinUpTicks       = 28.0f; // Accelerating linked spin loop (0x1AC0 / 0x1AC8)
    constexpr float    kPhase4FlightMaxTicks    = 24.0f; // Homing Missile Flight max duration (0x1AD0 / 0x1AE0)
    constexpr float    kPhase5RecoverTicks      = 14.0f; // Post-Impact landing recovery (0x1AE8)
    constexpr float    kThrowerReleaseTicks     = 14.0f; // Thrower release follow-through (0x1AD0)

    // Damage tuning (matches 1-orb Roulette move impact)
    constexpr int32_t  kSpinClipDamage          = 12;    // chip damage & stagger to enemies clipped in spin
    constexpr int32_t  kDirectImpactDamage      = 95;    // heavy direct hit damage on impact
    constexpr int32_t  kAoeShockwaveDamage      = 65;    // AoE shockwave damage to surrounding enemies
    constexpr uint32_t kMaxWheelEntries         = 32u;   // func_00125048 stack buffer holds 32 slots ($sp+0x30..$sp+0x1B0)
    constexpr uint32_t kMaxSlingshotFrames      = 220u;
    static_assert(2.0f * (kPhase1GrabTicks + kPhase2PullTicks + kPhase3SpinUpTicks +
                          kPhase4FlightMaxTicks + kPhase5RecoverTicks) < kMaxSlingshotFrames,
                  "60 Hz choreography exceeds watchdog");

    // -------------------------------------------------------------------------
    // Endian-safe EE RDRAM helpers (matches ps3_coop.cpp)
    // -------------------------------------------------------------------------
    static inline bool validRange(uint32_t addr, uint32_t size) noexcept
    {
        return addr >= 0x00010000u && addr <= kRdramSize && size <= (kRdramSize - addr);
    }
    static inline uint8_t rdU8(const uint8_t *r, uint32_t a) noexcept
    {
        return validRange(a, 1u) ? r[a] : 0u;
    }
    static inline uint16_t rdU16(const uint8_t *r, uint32_t a) noexcept
    {
        return validRange(a, 2u) ? ps3::le_load_u16(r + a) : 0u;
    }
    static inline int16_t rdS16(const uint8_t *r, uint32_t a) noexcept
    {
        return static_cast<int16_t>(rdU16(r, a));
    }
    static inline uint32_t rdU32(const uint8_t *r, uint32_t a) noexcept
    {
        return validRange(a, 4u) ? ps3::le_load_u32(r + a) : 0u;
    }
    static inline float rdF32(const uint8_t *r, uint32_t a) noexcept
    {
        if (!validRange(a, 4u))
            return 0.0f;
        const float v = ps3::le_load_f32(r + a);
        return std::isfinite(v) ? v : 0.0f;
    }
    static inline void wrU8(uint8_t *r, uint32_t a, uint8_t v) noexcept
    {
        if (validRange(a, 1u))
            r[a] = v;
    }
    static inline void wrU16(uint8_t *r, uint32_t a, uint16_t v) noexcept
    {
        if (validRange(a, 2u))
            ps3::le_store_u16(r + a, v);
    }
    static inline void wrS16(uint8_t *r, uint32_t a, int16_t v) noexcept
    {
        if (validRange(a, 2u))
            ps3::le_store_u16(r + a, static_cast<uint16_t>(v));
    }
    static inline void wrU32(uint8_t *r, uint32_t a, uint32_t v) noexcept
    {
        if (validRange(a, 4u))
            ps3::le_store_u32(r + a, v);
    }
    static inline void wrF32(uint8_t *r, uint32_t a, float v) noexcept
    {
        if (validRange(a, 4u) && std::isfinite(v))
            ps3::le_store_f32(r + a, v);
    }

    // -------------------------------------------------------------------------
    // Safe synchronous nested guest call helpers (identical pattern to ps3_coop.cpp)
    // -------------------------------------------------------------------------
    static_assert(std::is_trivially_copyable_v<R5900Context>,
                  "R5900Context must remain trivially copyable for callGuest snapshot");

    static bool runGuestUntilRa(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                Ps3CoopSlingshotGuestFn firstFn, uint32_t targetRa) noexcept
    {
        if (!runtime || !ctx || !firstFn)
            return false;
        EeScheduler &sched = runtime->eeScheduler();
        if (sched.transferPending() || runtime->isStopRequested())
            return false;

        auto isExceptionVec = [](uint32_t pc) noexcept -> bool {
            return pc == 0x80000080u || pc == 0x80000000u || pc == 0xBFC00180u;
        };

        EeScheduler::NestedGuestCallScope scope(sched);
        const uint32_t firstPc = ctx->pc;
        firstFn(rdram, ctx, runtime);
        if (ctx->pc == firstPc && !sched.transferPending() && !sched.nestedTimedOut() && !runtime->isStopRequested())
            ctx->pc = GPR_U32(ctx, 31);

        uint32_t hops = 0u;
        constexpr uint32_t kMaxHops = 65536u;
        while (ctx->pc != targetRa && ctx->pc != 0u &&
               !isExceptionVec(ctx->pc) &&
               !runtime->isStopRequested() &&
               !sched.transferPending() &&
               !sched.nestedTimedOut() &&
               hops < kMaxHops)
        {
            const uint32_t pc = ctx->pc;
            auto fn = runtime->lookupFunction(pc);
            if (!fn)
                break;
            fn(rdram, ctx, runtime);
            if (ctx->pc == pc)
                break;
            ++hops;
        }
        return ctx->pc == targetRa;
    }

    static uint32_t callGuest(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                              uint32_t va,
                              uint32_t a0 = 0u, uint32_t a1 = 0u, uint32_t a2 = 0u, uint32_t a3 = 0u,
                              uint32_t t0 = 0u, uint32_t t1 = 0u) noexcept
    {
        if (!runtime || !ctx)
            return 0u;
        auto fn = runtime->lookupFunction(va);
        if (!fn)
            return 0u;
        R5900Context saved;
        std::memcpy(&saved, ctx, sizeof(R5900Context));
        SET_GPR_U32(ctx, 4, a0);
        SET_GPR_U32(ctx, 5, a1);
        SET_GPR_U32(ctx, 6, a2);
        SET_GPR_U32(ctx, 7, a3);
        SET_GPR_U32(ctx, 8, t0);
        SET_GPR_U32(ctx, 9, t1);
        SET_GPR_U32(ctx, 31, kSentinelRa);
        ctx->pc = va;
        (void)runGuestUntilRa(rdram, ctx, runtime, fn, kSentinelRa);
        const uint32_t ret = GPR_U32(ctx, 2);
        std::memcpy(ctx, &saved, sizeof(R5900Context));
        return ret;
    }

    static uint32_t callGuest8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                               uint32_t va,
                               uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                               uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) noexcept
    {
        if (!runtime || !ctx)
            return 0u;
        auto fn = runtime->lookupFunction(va);
        if (!fn)
            return 0u;
        R5900Context saved;
        std::memcpy(&saved, ctx, sizeof(R5900Context));
        SET_GPR_U32(ctx, 4, a0);
        SET_GPR_U32(ctx, 5, a1);
        SET_GPR_U32(ctx, 6, a2);
        SET_GPR_U32(ctx, 7, a3);
        SET_GPR_U32(ctx, 8, t0);
        SET_GPR_U32(ctx, 9, t1);
        SET_GPR_U32(ctx, 10, t2);
        SET_GPR_U32(ctx, 11, t3);
        SET_GPR_U32(ctx, 31, kSentinelRa);
        ctx->pc = va;
        (void)runGuestUntilRa(rdram, ctx, runtime, fn, kSentinelRa);
        const uint32_t ret = GPR_U32(ctx, 2);
        std::memcpy(ctx, &saved, sizeof(R5900Context));
        return ret;
    }

    static uint32_t callGuestF1(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                uint32_t va, uint32_t a0, float f12) noexcept
    {
        if (!runtime || !ctx)
            return 0u;
        auto fn = runtime->lookupFunction(va);
        if (!fn)
            return 0u;
        R5900Context saved;
        std::memcpy(&saved, ctx, sizeof(R5900Context));
        SET_GPR_U32(ctx, 4, a0);
        ctx->f[12] = f12;
        SET_GPR_U32(ctx, 31, kSentinelRa);
        ctx->pc = va;
        (void)runGuestUntilRa(rdram, ctx, runtime, fn, kSentinelRa);
        const uint32_t ret = GPR_U32(ctx, 2);
        std::memcpy(ctx, &saved, sizeof(R5900Context));
        return ret;
    }

    static bool callGuestChkLine(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                 float x0, float y0, float z0,
                                 float x1, float y1, float z1,
                                 uint32_t mask,
                                 float &outX, float &outY, float &outZ) noexcept
    {
        if (!rdram || !ctx || !runtime)
            return false;
        auto fn = runtime->lookupFunction(kFnChkLine);
        if (!fn)
            return false;

        constexpr uint32_t p0Addr  = kSlingshotScratchAddr + 0x00u;
        constexpr uint32_t p1Addr  = kSlingshotScratchAddr + 0x10u;
        constexpr uint32_t hitAddr = kSlingshotScratchAddr + 0x20u;
        wrF32(rdram, p0Addr + 0u,  x0);
        wrF32(rdram, p0Addr + 4u,  y0);
        wrF32(rdram, p0Addr + 8u,  z0);
        wrF32(rdram, p0Addr + 12u, 1.0f);
        wrF32(rdram, p1Addr + 0u,  x1);
        wrF32(rdram, p1Addr + 4u,  y1);
        wrF32(rdram, p1Addr + 8u,  z1);
        wrF32(rdram, p1Addr + 12u, 1.0f);
        wrF32(rdram, hitAddr + 0u,  x1);
        wrF32(rdram, hitAddr + 4u,  y1);
        wrF32(rdram, hitAddr + 8u,  z1);
        wrF32(rdram, hitAddr + 12u, 1.0f);

        R5900Context saved;
        std::memcpy(&saved, ctx, sizeof(R5900Context));
        const uint32_t sp = (GPR_U32(ctx, 29) - 0x40u) & ~0xFu;
        if (!validRange(sp, 0x40u))
            return false;
        uint8_t savedStack[0x40u];
        std::memcpy(savedStack, rdram + sp, sizeof(savedStack));
        wrU32(rdram, sp + 0x00u, 0u);
        wrU32(rdram, sp + 0x08u, 0u);
        wrU32(rdram, sp + 0x10u, 0u);
        wrU32(rdram, sp + 0x18u, 0u);
        wrU32(rdram, sp + 0x20u, 1u);

        SET_GPR_U32(ctx, 29, sp);
        SET_GPR_U32(ctx, 4, p0Addr);
        SET_GPR_U32(ctx, 5, p1Addr);
        SET_GPR_U32(ctx, 6, hitAddr);
        SET_GPR_U32(ctx, 7, 0u);
        SET_GPR_U32(ctx, 8, mask);
        SET_GPR_U32(ctx, 9, 0x34u);
        SET_GPR_U32(ctx, 10, 0u);
        SET_GPR_U32(ctx, 11, 0u);
        SET_GPR_U32(ctx, 31, kSentinelRa);
        ctx->pc = kFnChkLine;
        const bool ok  = runGuestUntilRa(rdram, ctx, runtime, fn, kSentinelRa);
        const uint32_t ret = ok ? GPR_U32(ctx, 2) : 0u;

        std::memcpy(rdram + sp, savedStack, sizeof(savedStack));
        std::memcpy(ctx, &saved, sizeof(R5900Context));

        if (ret != 0u) {
            outX = rdF32(rdram, hitAddr + 0u);
            outY = rdF32(rdram, hitAddr + 4u);
            outZ = rdF32(rdram, hitAddr + 8u);
            return true;
        }
        return false;
    }

    // -------------------------------------------------------------------------
    // Embedded 128x64 8bpp TIM2 Plaque ("HUMAN SLINGSHOT", 1-Orb Golden Style)
    //   * Exact Capcom 64-byte TIM2 header (128x64 PSMT8 + 256-color CSM1 CLUT)
    //   * PackBits RLE pixel payload (5,233 B -> 8,192 B)
    //   * Analytical 256-color CSM1-swizzled CLUT generated at materialization
    // -------------------------------------------------------------------------
    static constexpr uint8_t kSlingshotTim2Header[64] = {
        84,73,77,50,4,0,1,0,0,0,0,0,0,0,0,kSlingshotTm2SigByte,
        48,36,0,0, 0,4,0,0, 0,32,0,0, 48,0,0,1,
        0,1,3,5, 128,0, 64,0, 0,128,48,157, 1,0,0,0,
        96,2,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0,
    };

    static constexpr uint32_t kSlingshotRleSize = 5233u;
    static constexpr uint8_t kSlingshotPixelsRle[kSlingshotRleSize] = {
        255,0,255,0,255,0,255,0,255,0,255,0,255,0,175,0,1,3,3,152,0,1,3,3,
        133,0,1,4,1,141,0,1,3,2,147,0,2,9,43,22,129,0,32,37,37,0,24,43,
        8,0,0,5,43,27,0,37,43,18,0,0,1,36,43,19,0,1,0,20,44,28,0,1,
        0,9,43,35,129,0,1,30,37,131,0,9,4,39,56,57,41,6,0,8,43,24,130,0,
        19,1,39,35,0,20,44,25,0,0,1,41,26,0,0,5,39,56,56,38,4,129,0,31,
        15,47,58,53,29,0,0,21,43,10,0,0,8,43,23,0,0,5,39,57,55,32,0,0,
        12,42,41,42,42,41,42,33,136,0,2,13,63,36,129,0,26,59,58,0,38,63,12,0,
        0,8,63,42,0,59,63,37,0,0,7,63,63,30,0,2,0,41,63,54,129,0,7,14,
        63,63,10,0,0,47,59,131,0,0,41,130,63,23,42,0,12,63,39,0,1,0,0,1,
        61,56,0,31,63,53,1,0,2,63,41,0,2,47,130,63,4,43,0,0,6,59,130,63,
        12,21,0,34,63,15,0,0,13,63,37,0,2,47,130,63,2,36,0,20,132,63,0,55,
        136,0,2,12,62,33,129,0,37,55,54,0,36,62,11,0,0,7,62,39,0,55,62,46,
        0,0,15,62,62,28,0,1,0,51,62,59,7,0,0,14,62,63,27,0,0,44,55,130,
        0,69,7,62,56,23,26,59,62,4,9,62,36,0,1,0,0,1,57,52,0,29,62,62,
        12,0,2,60,39,0,23,63,61,38,40,62,63,16,0,27,63,44,21,38,63,46,0,32,
        62,14,0,0,12,62,35,0,23,63,60,37,42,63,63,8,11,49,47,57,62,50,49,39,
        136,0,2,12,63,34,129,0,37,55,55,0,36,63,11,0,0,7,63,40,0,56,62,54,
        3,0,25,63,63,29,0,0,6,61,47,63,17,0,0,14,63,63,46,0,0,45,55,130,
        0,67,15,63,30,0,0,36,62,11,8,63,37,0,1,0,0,1,58,53,0,29,63,63,
        30,0,3,61,39,0,45,63,26,0,0,31,63,37,0,38,63,9,0,0,57,53,0,31,
        63,14,0,0,12,63,36,0,46,63,24,0,0,38,63,31,0,1,0,37,63,9,138,0,
        115,12,63,34,1,2,1,56,55,0,36,63,11,0,0,7,63,40,0,57,53,59,10,0,
        37,57,62,29,0,0,15,63,26,61,30,0,0,14,62,54,60,7,0,45,55,0,0,1,
        0,17,63,25,0,2,7,11,0,10,63,37,0,1,0,0,1,58,53,0,31,62,57,50,
        0,2,61,38,0,59,57,1,0,0,6,40,12,0,40,63,6,1,1,12,7,0,32,63,
        15,1,1,13,63,34,0,60,56,0,1,0,10,63,47,0,1,0,38,63,10,138,0,2,
        12,63,32,129,0,37,55,55,0,36,63,11,0,0,7,63,40,0,59,45,59,20,0,48,
        48,60,30,0,0,27,63,9,56,43,0,0,14,63,36,63,23,0,46,55,130,0,3,14,
        63,49,4,130,0,21,11,63,37,0,1,0,0,1,58,53,0,31,60,39,63,7,0,61,
        36,4,63,43,129,0,0,1,129,0,2,35,63,30,131,0,22,32,63,11,0,0,9,63,
        33,5,63,42,0,1,0,1,56,57,1,0,0,38,63,10,138,0,43,13,63,49,33,35,
        34,60,54,0,36,63,11,0,0,7,63,40,0,60,40,56,30,0,57,38,61,30,0,0,
        41,60,0,46,55,0,0,13,63,23,57,44,0,46,55,130,0,31,4,59,63,54,30,6,
        0,0,11,63,37,0,1,0,0,1,58,53,0,31,62,21,63,24,0,62,36,8,63,35,
        0,1,131,0,30,22,63,63,46,21,1,0,0,32,63,40,34,34,39,63,32,10,63,33,
        0,1,0,0,48,62,5,0,0,38,63,10,138,0,0,13,132,63,36,53,0,36,63,11,
        0,0,7,63,40,0,61,36,49,40,3,62,27,62,30,0,0,54,51,0,35,63,5,0,
        13,63,17,39,61,0,44,56,131,0,0,31,129,63,33,56,18,0,11,63,37,0,1,0,
        0,1,58,53,0,30,63,8,58,45,0,62,35,10,63,32,0,0,15,20,21,17,0,3,
        50,129,63,3,46,6,0,32,132,63,15,32,12,63,30,0,1,0,0,45,63,7,0,0,
        38,63,10,138,0,43,13,63,62,61,62,61,63,53,0,36,63,11,0,0,7,63,40,0,
        62,34,38,50,14,62,17,63,30,0,5,62,36,0,20,63,15,0,14,63,17,19,63,13,
        42,56,132,0,65,27,54,63,63,59,3,9,63,37,0,1,0,0,1,58,53,0,30,63,
        2,39,61,6,60,36,10,63,33,0,0,48,63,63,54,0,0,6,39,60,63,63,41,0,
        33,63,61,62,62,61,63,32,12,63,30,0,1,0,0,45,63,7,0,0,38,63,10,138,
        0,43,13,63,39,11,12,12,57,55,0,36,63,11,0,0,7,63,40,0,62,34,26,56,
        28,57,9,63,30,0,15,63,53,45,49,63,27,0,14,63,19,3,63,33,40,56,131,0,
        66,1,0,3,24,57,63,19,7,63,37,0,1,0,0,1,58,53,0,30,63,2,19,63,
        21,57,37,8,63,36,0,0,44,61,62,51,0,1,0,0,8,36,63,59,0,30,63,22,
        11,11,21,63,32,9,63,34,0,1,0,0,49,61,4,0,0,38,63,10,138,0,2,12,
        63,33,129,0,22,55,55,0,35,63,12,0,0,9,63,39,0,61,35,15,59,45,48,5,
        63,30,0,27,131,63,9,39,0,14,63,21,0,51,52,43,55,135,0,30,22,63,27,6,
        63,37,0,1,0,0,1,58,53,0,30,63,5,3,62,41,55,38,3,63,45,0,0,7,
        10,50,55,129,0,16,1,0,0,44,63,5,29,63,12,0,0,10,63,33,4,63,43,129,
        0,8,1,57,56,1,0,0,38,63,10,138,0,43,12,63,34,0,1,1,55,55,0,30,
        63,18,0,0,16,63,34,0,61,37,4,59,60,36,3,63,30,0,39,63,42,41,41,59,
        51,0,13,63,22,0,30,63,53,53,130,0,30,11,29,4,1,2,9,63,30,6,63,37,
        0,1,0,0,1,58,53,0,30,63,7,0,47,58,58,38,0,58,59,2,129,0,33,46,
        55,0,20,24,0,3,1,31,63,7,29,63,14,0,0,12,63,34,0,59,58,1,0,0,
        10,63,45,0,1,0,38,63,10,138,0,2,12,63,34,129,0,23,55,55,0,21,63,40,
        0,0,39,63,23,0,61,38,0,55,63,24,3,63,29,0,52,57,129,0,25,42,62,1,
        12,63,21,0,12,62,63,52,0,0,1,0,36,63,21,0,0,21,63,25,6,63,36,130,
        0,52,1,58,53,0,30,63,7,0,27,63,63,38,0,43,63,28,0,0,9,57,54,1,
        58,61,4,0,0,44,63,3,29,63,14,0,0,12,63,36,0,44,63,26,0,0,38,63,
        28,0,2,0,38,63,10,138,0,2,12,62,33,129,0,109,55,54,0,8,61,63,40,40,
        63,62,7,0,60,39,0,46,62,14,4,62,27,0,61,45,0,2,0,30,62,10,10,62,
        21,0,1,51,62,50,0,0,1,0,19,63,58,31,30,56,63,13,8,62,56,48,48,49,
        44,5,56,52,0,30,62,7,0,10,61,62,37,0,22,63,61,39,36,57,63,45,0,41,
        63,48,27,37,62,56,0,31,62,14,0,0,12,62,35,0,21,63,61,38,42,63,61,8,
        0,1,0,37,62,9,138,0,2,13,63,36,129,0,4,59,57,0,0,38,130,63,28,36,
        0,2,63,42,0,39,63,5,6,63,27,9,63,34,0,2,0,19,63,24,9,63,22,0,
        0,34,63,54,130,0,1,2,50,130,63,2,49,0,12,132,63,14,7,60,56,0,32,63,
        7,0,0,50,63,38,0,1,47,130,63,4,55,10,0,14,62,130,63,12,28,0,34,63,
        15,0,0,13,63,37,0,1,46,130,63,0,31,130,0,2,40,63,10,138,0,2,9,43,
        22,129,0,37,37,36,0,0,3,37,57,56,34,1,0,1,40,27,0,20,40,0,5,43,
        17,12,44,15,0,1,0,7,43,22,6,43,14,0,0,12,43,34,131,0,33,7,42,57,
        56,41,7,0,8,42,42,41,41,42,38,4,38,35,0,21,43,4,0,0,22,44,24,0,
        0,5,39,56,55,38,8,129,0,21,20,49,57,53,30,0,0,21,43,10,0,0,8,43,
        23,0,0,4,39,57,54,30,131,0,2,25,43,7,150,0,1,3,3,163,0,1,3,3,
        152,0,1,3,3,133,0,1,4,1,141,0,1,3,2,255,0,255,0,255,0,255,0,255,
        0,255,0,255,0,255,0,255,0,145,0,130,69,0,0,132,69,1,70,70,136,69,144,0,
        0,69,133,70,1,69,69,133,0,136,69,130,70,138,71,129,70,1,69,69,130,0,0,69,
        129,70,132,71,130,72,3,71,71,70,70,136,0,0,69,129,70,0,71,129,72,5,73,73,
        72,72,71,71,140,73,132,72,1,71,71,130,72,2,71,72,71,130,70,11,71,71,73,74,
        75,76,75,74,74,73,72,72,131,70,1,72,72,131,73,0,72,130,73,4,74,74,75,76,
        76,129,75,0,74,129,75,18,76,76,75,74,74,73,73,72,71,71,72,72,73,73,74,74,
        75,76,77,134,76,4,75,74,73,72,70,132,0,8,69,70,73,74,75,75,76,77,77,129,
        78,130,77,2,78,78,79,129,80,1,79,79,129,78,2,79,78,78,138,77,129,76,25,75,
        74,73,73,74,76,78,81,83,83,82,81,79,78,77,76,75,73,73,74,75,77,78,79,80,
        80,133,78,28,80,81,83,84,84,83,82,81,80,81,82,83,84,84,82,81,79,79,78,77,
        76,76,77,77,78,78,79,81,83,129,84,129,83,0,84,129,85,5,84,82,79,76,73,70,
        130,0,75,69,72,76,79,81,82,82,83,85,87,88,89,88,87,86,84,84,86,88,89,91,
        92,91,89,88,87,87,89,89,87,86,85,86,86,88,87,86,84,85,86,88,87,86,84,84,
        83,83,81,78,78,79,84,88,93,96,97,95,92,89,87,85,83,81,78,78,80,83,85,88,
        90,91,90,88,87,87,86,129,87,53,89,92,95,99,99,96,93,90,89,91,93,97,98,98,
        95,91,89,88,87,85,84,84,85,86,86,87,89,92,96,99,99,98,95,95,96,97,100,101,
        100,98,94,89,83,77,72,70,0,0,69,72,77,83,89,93,129,94,67,97,101,103,104,104,
        101,98,95,95,98,102,105,108,109,108,105,101,99,101,103,105,101,98,96,97,100,103,102,98,
        95,96,100,103,102,99,97,96,96,94,91,86,85,87,94,103,112,117,119,115,109,104,101,99,
        95,90,85,84,87,93,99,103,106,107,106,104,101,99,99,129,100,22,102,108,115,120,120,116,
        109,104,101,104,111,117,120,119,113,108,104,102,100,97,95,94,96,129,99,127,102,108,115,120,
        121,117,113,111,112,116,121,123,123,120,113,104,93,84,76,71,69,69,71,75,81,91,102,191,
        179,107,107,111,187,187,124,183,191,112,107,108,113,191,180,128,185,192,178,118,115,118,184,192,
        180,113,109,112,119,192,184,114,109,110,116,191,185,117,112,111,184,188,102,96,92,97,107,120,
        185,214,215,189,129,122,118,191,179,101,93,91,96,106,186,189,127,180,192,123,117,114,114,191,
        178,116,120,128,181,213,215,189,130,121,117,122,131,200,217,208,135,128,123,181,191,112,108,108,
        112,192,177,116,9,120,128,180,213,215,184,135,131,133,191,130,190,98,191,186,104,90,79,73,
        70,70,73,78,88,101,190,255,221,121,121,126,246,247,145,231,255,179,121,121,189,255,223,150,
        241,255,226,137,133,136,241,255,224,128,123,128,211,255,242,131,123,124,191,255,248,136,129,126,
        235,247,114,105,100,106,120,198,252,255,255,254,204,141,191,255,221,112,101,98,105,119,243,250,
        148,223,255,224,136,131,179,255,216,135,139,195,249,255,255,253,209,140,135,140,226,129,255,115,
        243,177,142,226,255,186,122,122,195,255,215,134,139,192,249,255,255,251,199,150,197,255,254,255,
        255,254,255,241,113,95,82,75,70,71,74,80,92,108,189,255,220,133,132,139,246,246,159,230,
        255,179,131,132,188,255,222,159,241,255,237,154,149,154,248,255,224,142,136,142,227,255,251,178,
        137,138,191,255,255,197,146,141,234,247,125,113,108,115,132,243,255,247,248,255,245,154,189,255,
        220,121,108,104,113,129,243,249,159,223,255,243,154,147,179,255,216,151,156,247,130,255,21,253,
        183,151,194,255,255,245,253,255,217,157,226,255,185,134,134,195,255,214,151,156,245,130,255,2,
        249,159,196,132,255,127,244,116,96,83,75,70,72,75,83,95,114,189,255,220,142,142,150,246,
        246,159,230,255,179,139,139,188,255,222,159,241,255,246,159,159,188,254,255,224,153,146,153,240,
        252,255,195,148,148,191,255,255,221,159,153,234,247,132,119,114,122,184,255,239,159,179,243,255,
        183,185,255,220,127,113,109,118,136,243,250,159,224,255,254,189,159,179,255,217,159,208,255,248,
        203,197,243,255,219,159,220,255,213,159,204,255,242,159,225,255,185,143,143,195,255,215,159,206,
        255,248,202,199,246,255,208,176,216,212,239,255,220,213,97,206,112,94,82,75,70,73,76,84,
        98,117,189,255,220,152,152,159,246,246,159,230,255,179,143,144,188,255,222,159,242,251,250,185,
        159,203,253,254,225,159,154,159,252,233,253,212,156,156,191,255,255,242,159,159,235,247,136,123,
        118,127,194,255,211,159,159,212,243,184,185,255,220,131,116,112,121,141,243,250,159,224,255,255,
        214,159,180,255,217,159,232,255,204,159,159,190,255,231,159,229,255,129,159,19,239,231,159,225,
        255,185,153,153,195,255,215,159,230,255,205,159,159,199,255,235,129,159,17,223,255,179,144,123,
        104,90,80,74,70,74,77,85,100,120,189,255,220,129,159,124,246,246,159,230,255,179,146,146,
        188,255,222,159,244,243,251,200,159,218,248,249,227,159,159,189,255,210,248,228,159,159,192,254,
        240,254,186,159,235,247,139,125,120,128,195,255,213,159,158,152,150,153,190,255,220,133,118,114,
        124,143,243,250,159,226,250,248,239,159,179,255,216,159,246,251,159,152,146,144,208,152,159,229,
        255,177,159,159,155,157,159,225,255,185,159,159,195,255,214,159,245,251,159,156,155,159,248,249,
        159,158,159,226,255,187,133,113,97,85,78,73,70,74,78,86,101,122,189,255,220,129,159,127,
        246,246,159,230,255,179,148,148,188,255,222,159,245,238,247,215,159,232,240,248,227,159,159,205,
        255,188,239,242,159,159,191,255,220,255,212,159,235,247,141,126,120,128,189,255,244,183,159,155,
        150,152,189,255,220,134,119,115,125,144,243,250,159,227,247,229,254,159,176,255,214,159,254,239,
        157,145,138,137,140,146,156,222,255,222,159,159,157,157,159,225,255,185,159,159,194,255,213,159,
        254,239,157,146,145,153,234,255,181,153,155,225,255,185,126,106,91,82,75,72,0,74,78,87,
        103,125,191,255,248,240,241,240,83,253,244,159,230,255,179,149,149,188,255,222,159,246,235,240,
        229,159,243,229,247,228,159,159,222,255,159,227,253,159,159,191,255,206,247,237,159,235,247,143,
        126,119,125,142,249,255,250,222,183,159,157,189,255,220,136,121,117,126,145,243,250,159,227,248,
        204,255,198,159,255,213,159,255,231,156,145,140,140,144,147,155,203,255,255,241,208,129,159,35,
        225,255,242,240,240,243,255,212,159,255,231,152,140,139,148,226,255,188,152,153,225,255,185,122,
        102,88,79,75,71,0,74,79,88,103,126,191,132,255,42,243,159,230,255,179,150,151,188,255,
        222,159,247,232,229,240,159,251,215,247,228,159,159,237,250,159,214,255,187,159,191,255,198,226,
        254,159,233,247,143,126,116,120,134,214,129,255,33,251,202,159,191,255,220,137,122,118,128,146,
        243,250,159,226,251,178,254,225,159,255,213,159,255,228,158,150,190,202,202,199,156,159,241,129,
        255,3,238,177,159,225,132,255,127,212,159,255,228,150,138,136,145,222,255,190,151,152,225,255,
        185,120,100,86,78,74,70,0,74,79,87,103,125,191,255,251,247,248,247,254,243,159,230,255,
        179,151,152,188,255,222,159,247,232,215,248,183,254,200,248,227,159,159,250,234,159,192,255,203,
        159,191,255,197,200,255,190,230,247,145,125,114,114,126,142,213,248,255,255,251,159,188,255,220,
        139,124,120,128,147,243,250,159,226,253,159,239,247,179,255,213,159,255,228,159,155,230,255,255,
        252,159,157,179,230,254,255,255,226,159,226,255,248,248,247,249,255,127,212,159,255,228,150,138,
        136,145,222,255,189,149,150,225,255,185,119,99,85,77,73,70,0,74,78,87,102,124,189,255,
        223,159,176,159,247,246,159,230,255,179,153,153,188,255,222,159,247,232,199,253,207,253,185,250,
        227,159,183,255,240,215,222,255,219,159,191,255,201,159,255,218,229,248,146,126,114,112,121,133,
        148,176,215,251,255,198,183,255,220,141,127,122,130,148,243,250,159,226,253,159,214,255,199,255,
        214,159,255,232,159,158,228,255,255,248,159,155,155,159,189,231,255,249,159,224,255,192,159,159,
        200,255,30,212,159,255,232,152,140,138,147,226,255,187,147,149,225,255,185,117,98,84,76,73,
        69,0,74,78,86,100,121,189,255,220,129,159,22,245,246,159,230,255,180,158,158,191,255,221,
        159,246,234,183,252,229,247,159,251,228,159,200,131,255,127,233,159,191,255,204,159,244,241,232,
        247,147,126,115,114,120,131,141,153,159,209,255,212,182,255,220,145,132,127,134,150,243,250,159,
        226,253,159,187,255,221,252,216,159,254,240,159,159,185,192,235,252,159,157,153,155,159,159,239,
        255,159,222,255,184,159,159,194,255,213,159,253,241,156,145,144,151,235,255,179,145,146,225,255,
        185,117,97,83,76,72,69,0,73,77,85,99,119,189,255,221,155,156,159,246,246,159,226,255,
        188,159,159,200,255,215,159,246,236,159,248,249,236,159,253,228,159,215,255,251,251,250,255,43,
        245,159,190,255,205,159,221,254,241,245,148,127,117,118,185,216,176,152,159,185,255,217,181,255,
        221,154,141,136,141,155,243,250,159,226,252,159,159,248,243,252,217,159,245,252,130,159,124,225,
        253,159,201,208,157,159,159,220,255,179,222,255,186,159,158,195,255,214,159,244,253,159,154,153,
        158,249,248,149,142,143,225,255,185,115,96,82,75,71,0,0,73,76,84,97,117,189,255,220,
        147,147,155,246,246,159,216,255,209,159,159,224,255,203,159,246,237,159,241,255,224,159,253,227,
        159,230,255,192,182,181,232,254,159,187,255,205,159,196,255,254,243,146,126,117,122,224,255,197,
        159,159,191,255,213,181,255,218,159,156,149,152,159,243,250,159,226,252,159,159,227,255,255,216,
        159,230,255,207,129,159,4,236,251,176,252,250,129,159,67,228,255,159,222,255,185,150,150,195,
        255,215,159,228,255,208,159,159,199,255,232,144,137,139,225,255,185,114,95,81,74,71,0,0,
        72,75,82,95,113,189,255,220,140,140,147,246,246,159,198,255,247,197,206,252,254,183,159,245,
        238,159,230,255,210,159,253,226,159,244,248,129,159,105,213,255,189,185,255,204,159,159,247,255,
        242,141,123,115,122,205,254,240,189,185,235,255,199,183,255,236,212,214,214,210,159,242,250,159,
        226,252,159,159,203,255,255,216,159,206,255,248,203,193,228,255,249,159,234,254,219,182,199,250,
        250,159,224,255,185,142,142,195,255,215,159,203,255,249,202,199,246,255,206,136,130,134,225,255,
        185,111,93,80,74,70,0,0,71,74,80,92,107,189,255,220,131,131,138,246,245,157,159,247,
        130,255,41,234,157,155,245,238,159,218,255,196,159,253,225,159,254,235,146,141,142,198,255,206,
        182,255,204,146,150,229,255,241,134,117,110,117,176,250,255,253,252,255,252,159,189,131,255,15,
        251,159,242,250,159,226,252,149,149,178,250,255,215,159,159,246,131,255,20,216,159,208,255,255,
        251,254,255,229,159,226,255,185,134,134,195,255,214,150,154,243,130,255,106,246,140,126,121,126,
        225,255,185,106,90,79,73,70,0,0,70,73,78,87,101,190,255,221,119,120,125,246,246,139,
        143,200,253,255,255,246,184,141,139,245,239,146,206,255,181,145,254,223,183,255,220,128,123,124,
        182,255,224,184,255,204,130,133,206,255,242,122,108,103,109,124,205,253,255,255,253,209,153,193,
        255,255,254,254,255,248,153,242,250,147,226,253,133,132,138,235,255,215,141,142,194,249,255,255,
        253,221,147,144,147,232,129,255,94,244,182,146,226,255,186,122,122,195,255,215,134,138,191,248,
        255,255,249,193,126,114,111,115,225,255,186,99,86,77,72,69,0,0,69,70,75,81,91,101,
        191,179,106,106,110,187,187,120,123,131,188,216,211,176,128,121,120,187,185,125,125,190,124,125,
        190,180,127,192,176,111,107,108,114,190,184,124,191,116,113,115,118,191,186,108,98,94,98,110,
        123,188,215,215,189,136,132,135,130,190,58,191,188,134,186,189,128,181,189,116,115,119,179,192,
        177,121,122,130,181,213,215,189,134,126,123,127,135,201,217,208,138,131,126,181,191,112,108,108,
        112,192,177,116,119,127,180,213,214,181,123,110,102,99,103,181,191,100,90,81,74,70,130,0,
        5,69,72,76,82,89,92,129,93,16,96,99,101,102,104,110,116,120,119,115,108,104,103,104,
        105,106,106,129,105,48,106,107,107,104,101,97,94,94,98,102,104,105,102,100,98,98,100,101,
        100,94,88,86,89,96,104,113,120,121,118,114,112,113,117,121,123,123,120,116,113,111,109,108,
        105,103,100,99,101,104,105,129,104,42,109,116,122,122,119,112,106,105,107,113,119,122,120,115,
        110,106,103,101,98,95,94,96,98,99,99,102,107,114,118,118,113,104,96,90,89,91,92,92,
        88,82,76,72,69,131,0,18,69,72,76,79,81,82,82,83,84,86,87,89,90,93,96,99,
        98,96,92,129,89,133,90,12,91,90,89,87,85,84,84,85,87,89,89,88,87,129,86,15,
        87,86,83,81,79,81,85,90,94,98,100,98,96,95,96,97,129,100,49,99,98,95,94,93,
        91,90,88,88,87,88,89,90,90,89,90,93,96,100,100,98,94,92,91,91,95,98,100,99,
        96,93,90,89,87,86,84,84,85,85,86,87,88,91,95,97,97,94,89,85,82,129,81,4,
        80,79,75,72,69,133,0,19,69,70,73,74,75,75,76,77,77,78,79,80,82,83,84,83,
        83,81,80,80,134,79,40,80,79,79,78,77,76,76,77,77,78,79,78,78,77,78,77,77,
        76,76,74,75,75,77,80,82,84,85,84,83,83,84,84,85,86,85,85,84,83,82,81,81,
        129,79,129,78,5,79,79,80,80,82,83,129,84,21,83,82,81,82,83,84,85,84,83,82,
        80,79,78,77,76,76,77,77,78,78,79,81,130,82,1,79,77,129,75,3,74,74,72,70,
        137,0,0,69,129,70,8,71,72,72,73,74,74,75,75,76,129,75,129,74,137,73,129,71,
        129,72,129,73,1,72,73,129,72,130,71,2,72,74,74,134,76,0,77,129,76,129,75,1,
        74,74,132,73,129,74,3,75,75,76,76,132,75,18,76,77,76,75,75,74,74,73,72,71,
        71,72,72,73,73,74,74,75,75,129,74,2,72,71,71,129,70,145,0,1,69,69,129,70,
        130,71,137,70,130,69,132,0,131,69,133,0,2,69,70,70,131,71,131,72,130,71,129,70,
        132,69,129,70,140,71,129,70,1,69,69,130,0,0,69,134,70,0,69,255,0,255,0,137,
        0,
    };

    // -------------------------------------------------------------------------
    // Embedded 128x64 8bpp TIM2 Plaque ("SKY SPIKE", 1-Orb Golden Style)
    // -------------------------------------------------------------------------
    static constexpr uint8_t kSkySpikeTim2Header[64] = {
        84,73,77,50,4,0,1,0,0,0,0,0,0,0,0,kSkySpikeTm2SigByte,
        48,36,0,0, 0,4,0,0, 0,32,0,0, 48,0,0,1,
        0,1,3,5, 128,0, 64,0, 0,128,48,157, 1,0,0,0,
        96,2,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0,
    };

    static constexpr uint32_t kSkySpikeRleSize = 3273u;
    static constexpr uint8_t kSkySpikePixelsRle[kSkySpikeRleSize] = {
        255,0,255,0,255,0,255,0,255,0,255,0,255,0,255,0,255,0,255,0,255,0,255,0,
        255,0,255,0,129,0,0,50,131,63,5,9,0,26,63,60,3,129,0,4,29,53,61,58,
        44,130,0,0,50,131,63,0,10,130,63,0,33,129,0,14,26,63,60,3,0,0,63,63,
        25,0,0,5,62,63,25,131,0,2,12,63,21,130,0,16,29,56,60,51,18,0,4,37,
        57,61,53,27,0,0,4,63,39,129,0,5,4,37,57,61,53,27,162,0,19,13,16,47,
        63,17,16,3,0,47,55,63,22,0,0,38,63,39,18,25,30,130,0,11,13,16,47,63,
        17,16,4,63,47,16,16,9,129,0,14,47,55,63,22,0,0,63,62,44,0,0,24,62,
        63,25,131,0,1,35,59,130,0,17,15,63,39,19,35,10,0,47,62,31,19,42,63,27,
        0,4,63,39,129,0,6,47,62,31,19,42,63,27,163,0,1,42,63,129,0,8,7,62,
        33,56,44,0,8,62,45,136,0,1,42,63,129,0,1,63,42,131,0,15,7,62,33,56,
        44,0,0,63,49,61,3,0,44,47,63,25,131,0,1,56,37,130,0,2,22,63,30,129,
        0,2,12,63,40,129,0,10,58,54,0,4,63,39,0,0,12,63,40,129,0,1,58,54,
        163,0,1,42,63,129,0,8,28,63,16,39,61,5,20,63,26,136,0,1,42,63,129,0,
        130,63,18,20,0,0,28,63,16,39,61,5,0,63,34,62,20,3,61,29,63,25,130,0,
        2,18,63,15,130,0,8,5,56,63,49,14,0,22,63,27,129,0,10,46,63,3,4,63,
        39,0,0,22,63,27,129,0,2,46,63,3,162,0,1,42,63,129,0,9,50,59,8,26,
        63,25,18,63,27,0,129,63,0,5,131,0,1,42,63,129,0,22,63,46,14,14,5,0,
        0,50,59,8,26,63,25,0,63,29,48,39,22,59,13,63,25,130,0,1,41,54,132,0,
        7,7,39,62,61,15,22,63,27,129,0,10,46,63,0,4,63,39,0,0,22,63,27,129,
        0,1,46,63,163,0,4,42,63,0,0,9,131,63,15,46,9,63,41,0,14,41,63,5,
        43,63,63,13,0,42,63,129,0,1,63,41,130,0,0,9,131,63,10,46,0,63,30,29,
        57,42,41,11,63,25,129,0,2,4,60,31,134,0,5,16,63,35,11,63,40,129,0,10,
        57,54,0,4,63,39,0,0,11,63,40,129,0,1,57,54,163,0,25,42,63,0,0,31,
        63,31,18,18,49,62,6,44,63,31,17,43,63,5,10,14,14,3,0,42,63,129,0,22,
        63,47,16,16,9,0,31,63,31,18,18,49,62,7,63,30,10,63,62,21,11,63,25,129,
        0,2,24,62,9,131,0,27,26,33,20,27,63,27,0,46,62,31,19,42,63,27,0,4,
        63,48,24,24,19,46,62,31,19,42,63,27,163,0,18,42,63,0,0,52,60,3,0,0,
        24,63,27,5,39,58,62,58,47,3,131,0,1,42,63,129,0,130,63,18,33,0,52,60,
        3,0,0,24,63,28,63,30,0,53,60,3,11,63,25,129,0,1,46,48,132,0,15,21,
        54,61,57,35,0,0,4,37,57,61,53,26,0,0,4,130,63,6,50,4,37,57,61,53,
        26,255,0,255,0,255,0,255,0,255,0,255,0,255,0,255,0,151,0,0,69,129,70,0,
        69,142,0,129,69,148,0,0,69,129,70,0,69,131,0,1,69,70,129,71,129,70,131,0,
        0,69,131,70,0,69,141,0,0,69,129,70,129,71,2,70,70,69,150,0,3,69,71,72,
        73,130,74,0,73,129,72,135,71,1,72,72,131,73,2,72,72,71,130,70,129,71,1,70,
        69,132,0,3,69,71,72,73,130,74,0,73,129,72,15,73,74,75,76,77,77,76,75,74,
        73,73,72,72,73,74,74,129,75,2,74,73,73,130,72,132,71,7,72,72,73,73,74,74,
        75,76,129,77,4,76,75,73,71,70,147,0,4,70,73,75,78,80,129,81,2,80,79,78,
        132,77,130,76,2,77,78,78,131,79,5,78,77,76,75,74,74,130,75,11,74,73,71,69,
        0,0,69,71,73,75,78,80,129,81,1,80,79,129,78,2,79,80,82,130,84,8,83,81,
        80,79,78,78,79,80,81,129,82,4,81,80,79,78,78,130,77,129,76,8,77,77,78,79,
        79,80,81,82,83,129,84,5,83,81,79,76,73,70,145,0,13,71,74,78,82,85,88,89,
        90,89,87,85,83,83,82,135,83,2,84,85,85,130,86,3,85,84,83,82,129,81,19,82,
        82,81,79,77,74,72,71,71,72,75,78,82,85,88,89,90,89,87,85,129,84,3,86,89,
        91,93,129,94,14,92,90,88,86,85,85,86,88,90,91,91,90,89,87,85,131,84,131,83,
        17,84,85,85,86,87,89,91,92,93,94,93,91,89,85,81,77,73,70,143,0,16,70,74,
        79,84,89,94,97,98,98,96,94,92,90,89,89,90,91,130,92,129,91,1,92,92,131,93,
        3,92,92,91,90,129,89,44,90,89,87,85,81,78,75,73,73,76,80,84,89,94,97,98,
        98,96,94,92,91,90,92,94,97,100,103,105,105,104,103,99,97,95,94,94,95,96,98,100,
        100,99,97,95,93,133,92,129,91,17,92,92,93,94,95,97,99,102,103,104,103,100,96,91,
        86,81,75,71,143,0,15,73,78,84,91,97,123,192,238,252,240,203,144,96,95,95,97,129,
        255,14,109,102,101,101,100,146,255,255,245,93,185,255,255,224,99,130,98,23,84,252,255,255,
        137,81,77,75,77,80,85,91,97,123,192,238,252,240,203,144,96,96,98,83,131,255,7,246,
        222,169,105,104,102,102,109,132,255,0,220,129,99,129,255,10,109,102,101,100,100,146,255,255,
        245,93,106,135,255,3,84,78,73,69,141,0,5,70,75,82,89,97,190,133,255,3,234,100,
        101,104,129,255,4,109,112,111,109,119,129,255,6,115,103,90,252,255,255,123,130,107,12,157,
        255,255,225,89,83,79,78,79,83,90,97,190,133,255,3,234,102,104,83,135,255,3,150,110,
        109,105,132,255,3,214,106,105,106,129,255,4,109,112,111,109,119,129,255,2,115,109,113,135,
        255,3,86,80,74,70,141,0,16,71,77,84,93,133,255,255,253,168,142,164,220,255,140,104,
        106,110,129,255,7,109,122,121,97,248,255,255,141,129,105,31,156,255,255,221,115,116,116,82,
        250,255,255,117,91,84,80,79,81,86,94,133,255,255,253,168,142,164,220,255,140,106,109,83,
        129,255,3,155,138,152,232,129,255,12,106,115,116,94,184,255,255,250,131,72,110,110,113,129,
        255,10,109,122,121,97,248,255,255,141,112,114,118,129,255,0,163,131,137,3,89,81,75,70,
        141,0,16,72,78,86,95,190,255,255,151,125,123,119,114,97,75,108,110,116,129,255,42,109,
        131,81,232,255,255,175,107,105,104,105,78,243,255,255,121,123,123,154,255,255,200,98,91,84,
        80,79,82,88,96,190,255,255,151,125,123,119,115,97,75,109,113,83,129,255,19,99,137,136,
        76,236,255,255,156,119,119,121,121,255,255,240,119,116,114,115,117,129,255,10,109,131,81,232,
        255,255,175,114,114,117,121,129,255,9,109,130,124,116,107,98,89,81,75,70,141,0,16,72,
        79,87,96,198,255,255,158,127,125,121,116,113,110,110,114,120,129,255,42,109,139,208,255,255,
        210,112,106,103,102,103,107,138,255,255,218,129,81,249,255,255,97,97,89,82,79,78,81,88,
        97,198,255,255,158,127,126,121,117,113,111,112,116,83,129,255,19,99,140,139,136,180,255,255,
        181,119,120,121,121,255,255,240,120,117,115,117,121,129,255,10,109,139,208,255,255,210,117,115,
        115,118,122,129,255,9,109,132,126,117,107,98,89,81,75,70,141,0,4,72,78,86,95,151,
        129,255,8,162,83,123,119,115,113,114,117,123,129,255,30,109,166,255,255,236,83,112,105,99,
        98,99,104,110,228,255,255,118,152,255,255,168,105,95,87,80,77,77,80,87,96,151,129,255,
        8,162,83,123,119,116,114,115,119,83,129,255,19,99,141,139,136,212,255,255,157,118,118,120,
        121,255,255,240,120,117,116,118,122,129,255,10,109,166,255,255,236,83,118,115,115,118,123,129,
        255,0,163,130,137,4,109,88,80,74,70,141,0,5,71,77,84,94,77,227,129,255,7,251,
        163,88,118,116,117,120,127,129,255,0,177,129,255,27,111,122,111,103,97,94,95,101,108,121,
        255,255,221,248,255,248,83,102,92,84,78,75,75,79,85,94,77,227,129,255,7,251,163,88,
        119,117,118,121,83,129,255,3,99,140,85,153,129,255,12,112,115,116,119,121,255,255,240,119,
        116,116,118,123,129,255,0,177,129,255,6,111,125,119,115,115,118,123,134,255,4,160,87,79,
        74,70,141,0,6,71,75,83,91,100,85,202,130,255,5,251,143,120,120,123,129,133,255,10,
        164,122,111,103,95,92,92,97,104,114,207,130,255,13,144,109,99,89,81,75,73,73,77,83,
        91,100,85,202,130,255,5,251,143,121,121,125,83,135,255,13,190,111,111,113,117,121,255,255,
        240,119,116,116,118,124,133,255,6,164,126,119,115,115,118,123,134,255,4,160,86,79,73,69,
        141,0,8,70,74,81,89,97,106,115,115,209,130,255,3,146,123,125,130,130,255,0,231,129,
        255,9,109,112,103,95,91,90,94,101,110,103,129,255,16,233,71,106,95,85,78,73,71,72,
        75,81,89,97,106,115,115,209,130,255,3,146,124,126,83,133,255,15,249,155,107,105,106,109,
        114,121,255,255,240,119,116,116,118,123,130,255,0,231,129,255,5,109,120,116,116,119,123,129,
        255,9,109,129,121,112,103,93,85,78,73,69,141,0,16,70,74,80,87,95,104,112,119,125,
        109,224,255,255,249,73,126,129,129,255,42,153,144,196,255,255,230,74,103,95,91,89,92,98,
        106,115,214,255,255,153,112,102,92,82,75,71,70,71,74,80,87,95,104,112,119,125,109,224,
        255,255,249,73,127,83,129,255,19,155,136,126,111,73,103,100,99,102,106,113,121,255,255,240,
        119,116,116,118,122,129,255,10,153,144,196,255,255,230,74,117,117,119,124,129,255,9,109,127,
        120,111,102,93,85,78,73,69,141,0,10,70,74,79,86,94,103,110,118,123,127,87,129,255,
        2,94,125,127,129,255,36,109,138,87,247,255,255,160,104,96,91,89,90,95,103,111,208,255,
        255,151,108,98,88,80,73,70,0,70,74,80,86,94,103,110,118,123,127,87,129,255,2,94,
        126,83,129,255,19,99,120,114,106,100,95,93,94,97,104,110,121,255,255,240,119,116,115,116,
        120,129,255,10,109,138,87,247,255,255,160,118,118,120,124,129,255,9,109,126,118,110,101,92,
        84,78,73,69,141,0,10,70,74,79,86,141,88,109,116,121,125,91,129,255,2,84,121,123,
        129,255,3,109,130,128,134,129,255,29,107,97,91,88,89,92,99,106,208,255,255,151,103,94,
        85,77,72,0,0,70,74,79,86,141,88,109,116,121,125,91,129,255,2,84,123,83,129,255,
        19,99,112,105,98,92,88,87,89,94,101,108,121,255,255,240,118,115,114,114,117,129,255,3,
        109,130,128,134,129,255,3,107,118,119,123,129,255,9,109,123,117,109,101,92,85,78,73,69,
        141,0,16,70,73,79,85,252,255,211,154,141,150,232,255,255,207,116,116,117,129,255,42,109,
        120,119,118,203,255,255,228,72,91,87,87,90,95,101,208,255,255,151,98,90,82,75,70,0,
        0,70,73,79,85,252,255,211,154,141,150,232,255,255,207,117,117,83,129,255,19,99,104,97,
        90,85,82,82,85,90,97,86,176,255,255,250,123,113,110,110,112,129,255,10,109,120,119,118,
        203,255,255,228,72,117,120,129,255,0,163,131,137,3,85,78,73,69,141,0,4,69,73,78,
        84,252,133,255,4,231,89,109,108,109,129,255,30,109,110,109,109,90,250,255,255,157,89,85,
        84,86,90,95,208,255,255,151,93,85,79,73,69,0,0,70,73,78,84,252,133,255,4,231,
        89,110,109,83,129,255,10,99,95,89,83,79,77,78,81,86,102,254,131,255,3,207,106,105,
        106,129,255,10,109,110,109,109,90,250,255,255,157,112,115,135,255,3,84,78,73,69,142,0,
        15,72,77,82,109,156,211,234,251,240,202,139,74,102,101,100,100,129,255,1,109,100,129,99,
        0,140,129,255,13,106,83,82,83,85,90,208,255,255,151,87,81,76,71,129,0,16,69,72,
        77,82,109,156,211,234,251,240,202,139,74,103,101,101,83,129,255,9,99,88,83,78,74,73,
        74,78,83,109,132,255,3,220,99,98,99,129,255,5,109,100,99,99,101,140,129,255,1,106,
        107,135,255,2,82,77,72,143,0,17,71,74,79,84,89,93,96,98,99,98,97,95,93,92,
        91,91,92,92,129,91,0,90,129,91,16,90,87,85,82,79,78,79,81,84,86,87,87,85,
        81,77,73,69,130,0,12,71,74,79,84,89,93,96,98,99,98,97,95,93,129,92,24,91,
        91,89,85,81,77,73,71,70,71,74,79,84,90,95,98,99,98,97,94,92,92,91,91,92,
        129,91,20,90,91,92,93,94,95,96,97,99,101,102,103,103,101,98,95,90,85,80,75,71,
        143,0,12,69,72,75,79,83,86,89,90,90,89,87,86,84,133,83,129,82,129,83,14,81,
        80,78,75,74,74,76,78,80,81,81,79,77,73,70,131,0,13,69,72,75,79,83,86,89,
        90,90,89,87,86,85,84,130,83,12,81,79,76,73,70,0,0,69,72,75,80,83,87,129,
        90,2,89,86,85,129,84,129,83,129,82,8,83,84,85,86,87,89,90,91,92,129,93,6,
        91,88,84,80,77,73,70,144,0,18,70,72,74,77,79,81,82,82,81,80,78,77,77,76,
        76,77,77,76,76,129,75,16,76,77,77,75,74,73,72,71,71,72,73,74,75,75,74,72,
        70,133,0,10,70,72,74,77,79,81,82,82,81,80,79,130,77,5,76,76,75,73,71,69,
        130,0,4,69,72,74,77,80,129,82,3,81,80,79,78,130,77,0,76,129,75,8,77,77,
        78,79,80,81,82,83,83,129,84,5,83,81,79,76,73,70,147,0,8,71,72,73,74,75,
        75,74,73,72,134,71,1,70,70,131,71,1,70,70,130,0,131,70,137,0,9,71,72,73,
        74,75,75,74,73,72,72,131,71,1,70,69,134,0,2,71,72,74,129,75,2,74,73,73,
        129,72,130,71,5,70,71,71,72,72,73,129,74,1,75,76,129,77,4,76,74,73,71,70,
        150,0,0,69,129,70,0,69,167,0,0,69,129,70,0,69,146,0,0,69,130,70,0,69,
        140,0,1,69,69,129,70,129,71,2,70,70,69,255,0,255,0,255,0,255,0,255,0,255,
        0,255,0,255,0,255,0,130,0,
    };

    // Materialize a 128x64 8bpp 1-Orb golden TIM2 plaque into EE RDRAM.
    // Idempotent: skips work if signature byte at +0x0F is already stamped.
    static void ensurePlaqueTim2InRdram(uint8_t *rdram, uint32_t dstAddr, uint8_t sigByte,
                                        const uint8_t *hdr64, const uint8_t *rleData, uint32_t rleSize) noexcept
    {
        if (!rdram || !validRange(dstAddr, kSlingshotTm2Size))
            return;
        uint8_t *dst = rdram + dstAddr;
        if (dst[0] == 'T' && dst[1] == 'I' && dst[2] == 'M' && dst[3] == '2' &&
            dst[15] == sigByte)
        {
            return;
        }

        // 1) 64-byte TIM2 header
        std::memcpy(dst, hdr64, 64u);

        // 2) Decode 8,192-byte PackBits RLE pixel buffer
        uint8_t *pix = dst + 64u;
        uint32_t outPos = 0u;
        uint32_t inPos  = 0u;
        while (inPos < rleSize && outPos < 8192u) {
            const uint8_t hdr = rleData[inPos++];
            if (hdr < 128u) {
                const uint32_t cnt = static_cast<uint32_t>(hdr) + 1u;
                const uint32_t safe = std::min<uint32_t>(cnt, std::min<uint32_t>(8192u - outPos, rleSize - inPos));
                std::memcpy(pix + outPos, rleData + inPos, safe);
                outPos += safe;
                inPos  += cnt;
            } else {
                const uint32_t cnt = static_cast<uint32_t>(hdr) - 126u;
                if (inPos >= rleSize)
                    break;
                const uint8_t val = rleData[inPos++];
                const uint32_t safe = std::min<uint32_t>(cnt, 8192u - outPos);
                std::memset(pix + outPos, val, safe);
                outPos += safe;
            }
        }
        if (outPos < 8192u)
            std::memset(pix + outPos, 0, 8192u - outPos);

        // 3) Build 256-color unswizzled 1-Orb golden/amber CLUT (PS2 alpha 0..128)
        uint8_t unswiz[256][4];
        std::memset(unswiz, 0, sizeof(unswiz));
        for (uint32_t i = 1u; i < 64u; ++i) {
            const float t = static_cast<float>(i) / 63.0f;
            const uint8_t a = static_cast<uint8_t>(std::clamp(static_cast<int>(t * 128.0f + 0.5f), 1, 128));
            unswiz[i][0] = 255u; unswiz[i][1] = 214u; unswiz[i][2] = 96u; unswiz[i][3] = a;
        }
        for (uint32_t i = 64u; i < 160u; ++i) {
            const float t = static_cast<float>(i - 63u) / 96.0f;
            const uint8_t a = static_cast<uint8_t>(std::clamp(static_cast<int>(t * 128.0f + 0.5f), 1, 128));
            unswiz[i][0] = 255u; unswiz[i][1] = 142u; unswiz[i][2] = 12u; unswiz[i][3] = a;
        }
        for (uint32_t i = 160u; i < 256u; ++i) {
            const float t = static_cast<float>(i - 160u) / 95.0f;
            unswiz[i][0] = 255u;
            unswiz[i][1] = static_cast<uint8_t>(142.0f + (255.0f - 142.0f) * t + 0.5f);
            unswiz[i][2] = static_cast<uint8_t>(12.0f  + (255.0f - 12.0f)  * t + 0.5f);
            unswiz[i][3] = 128u;
        }

        // 4) Apply PS2 CSM1 256-entry CLUT swizzle (swap [8..15] <-> [16..23] per 32-entry block)
        uint8_t *clutDst = dst + 64u + 8192u;
        for (uint32_t blk = 0u; blk < 256u; blk += 32u) {
            for (uint32_t j = 0u; j < 32u; ++j) {
                uint32_t srcIdx = blk + j;
                if (j >= 8u && j < 16u)
                    srcIdx = blk + j + 8u;
                else if (j >= 16u && j < 24u)
                    srcIdx = blk + j - 8u;
                std::memcpy(clutDst + (blk + j) * 4u, unswiz[srcIdx], 4u);
            }
        }
    }

    static void ensureSlingshotTim2InRdram(uint8_t *rdram) noexcept
    {
        ensurePlaqueTim2InRdram(rdram, kSlingshotTm2Addr, kSlingshotTm2SigByte,
                                kSlingshotTim2Header, kSlingshotPixelsRle, kSlingshotRleSize);
    }

    static void ensureSkySpikeTim2InRdram(uint8_t *rdram) noexcept
    {
        ensurePlaqueTim2InRdram(rdram, kSkySpikeTm2Addr, kSkySpikeTm2SigByte,
                                kSkySpikeTim2Header, kSkySpikePixelsRle, kSkySpikeRleSize);
    }

    // -------------------------------------------------------------------------
    // Retargeted Mr. Gold & Mr. Silver (`em04.dat` -> `pl00`) Motion Pack Loader
    //   Loaded once on demand from `/dev_hdd0/game/GHPORT001/USRDIR/mods/coop_duo_mots.bin`
    //   into PPU host memory and staged on demand into two verified-unused EE RDRAM
    //   slots: Thrower [0x000FD800..0x000FFC00) and Partner [0x0003E580..0x0003FF80).
    // -------------------------------------------------------------------------
    enum class CoopDuoMotId : uint32_t
    {
        ThrowerGrab    = 0u, // em04 0x1AA0 (24f)
        PartnerGrab    = 1u, // em04 0x1AA8 (22f)
        ThrowerPull    = 2u, // em04 0x1AB0 (19f)
        PartnerPull    = 3u, // em04 0x1AB8 (19f)
        ThrowerSpin    = 4u, // em04 0x1AC0 (18f loop)
        PartnerSpin    = 5u, // em04 0x1AC8 (18f loop)
        ThrowerRelease = 6u, // em04 0x1AD0 (43f)
        PartnerLaunch  = 7u, // em04 0x1AD8 (11f)
        PartnerFly     = 8u, // em04 0x1AE0 (11f loop)
        PartnerLand    = 9u, // em04 0x1AE8 (31f)
        Count          = 10u,
    };

    struct DuoMotEntry
    {
        uint32_t offset = 0u;
        uint32_t size   = 0u;
        uint16_t frames = 0u;
        uint16_t flags  = 0u;
        bool     valid  = false;
    };

    struct DuoMotPack
    {
        bool                 attempted = false;
        bool                 loaded    = false;
        std::vector<uint8_t> blob;
        DuoMotEntry          entries[static_cast<size_t>(CoopDuoMotId::Count)]{};
    };

    DuoMotPack g_duoMots{};

    // Minimal valid Capcom 64-byte empty SEQ ("SEQ\0", identical to pl00.dat[0x348] & em04.dat[0x1AA4])
    static constexpr uint8_t kEmptySeq64[64] = {
        0x53,0x45,0x51,0x00, 0x00,0x00,0x00,0x00,
        0x20,0x00,0x00,0x00, 0x20,0x00,0x00,0x00,
        0x20,0x00,0x00,0x00, 0x20,0x00,0x00,0x00,
        0x01,0x01,0x01,0x01, 0x01,0xEF,0xEF,0xEF,
    };

    static bool ensureDuoMotPackLoaded() noexcept
    {
        if (g_duoMots.attempted)
            return g_duoMots.loaded;
        g_duoMots.attempted = true;

        static const char *const kPaths[] = {
            "/dev_hdd0/game/GHPORT001/USRDIR/mods/coop_duo_mots.bin",
            "/app_home/mods/coop_duo_mots.bin",
            "/dev_usb000/coop_duo_mots.bin",
        };
        std::string chosenPath;
        for (const char *path : kPaths) {
            std::FILE *fp = std::fopen(path, "rb");
            if (!fp)
                continue;
            if (std::fseek(fp, 0, SEEK_END) == 0) {
                const long sz = std::ftell(fp);
                if (sz >= 64L && sz <= 512L * 1024L && std::fseek(fp, 0, SEEK_SET) == 0) {
                    g_duoMots.blob.resize(static_cast<size_t>(sz));
                    if (std::fread(g_duoMots.blob.data(), 1u, static_cast<size_t>(sz), fp) == static_cast<size_t>(sz))
                        chosenPath = path;
                    else
                        g_duoMots.blob.clear();
                }
            }
            std::fclose(fp);
            if (!chosenPath.empty())
                break;
        }
        if (g_duoMots.blob.size() < 16u || std::memcmp(g_duoMots.blob.data(), "GHCM", 4u) != 0) {
            godhand::ps3::ttyLog("[GH-COOP][MOT] coop_duo_mots.bin not found/invalid; falling back to pl00.dat");
            return false;
        }
        const uint8_t *buf = g_duoMots.blob.data();
        const uint32_t ver       = ps3::le_load_u32(buf + 4u);
        const uint32_t count     = ps3::le_load_u32(buf + 8u);
        const uint32_t totalSize = ps3::le_load_u32(buf + 12u);
        if (ver != 1u || count == 0u || count > 32u || totalSize > g_duoMots.blob.size() ||
            16u + count * 24u > g_duoMots.blob.size())
        {
            g_duoMots.blob.clear();
            godhand::ps3::ttyLog("[GH-COOP][MOT] coop_duo_mots.bin bad header (ver=%u cnt=%u sz=%u)", ver, count, totalSize);
            return false;
        }

        uint32_t validCount = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint8_t *rec = buf + 16u + i * 24u;
            const uint32_t id  = ps3::le_load_u32(rec + 0u);
            const uint32_t off = ps3::le_load_u32(rec + 4u);
            const uint32_t sz  = ps3::le_load_u32(rec + 8u);
            const uint16_t fr  = ps3::le_load_u16(rec + 12u);
            const uint16_t fl  = ps3::le_load_u16(rec + 14u);
            if (id < static_cast<uint32_t>(CoopDuoMotId::Count) &&
                sz >= 16u && off <= g_duoMots.blob.size() && sz <= g_duoMots.blob.size() - off &&
                std::memcmp(buf + off, "mtb3", 4u) == 0)
            {
                g_duoMots.entries[id] = {off, sz, fr, fl, true};
                ++validCount;
            }
        }
        g_duoMots.loaded = (validCount == static_cast<uint32_t>(CoopDuoMotId::Count));
        godhand::ps3::ttyLog("[GH-COOP][MOT] Loaded %u/%u Mr.Gold/Silver retargeted MOTs from %s (%u B)",
                             validCount, static_cast<unsigned>(CoopDuoMotId::Count),
                             chosenPath.c_str(), static_cast<unsigned>(g_duoMots.blob.size()));
        return g_duoMots.loaded;
    }

    // -------------------------------------------------------------------------
    // State machine & helpers
    // -------------------------------------------------------------------------
    enum class SlingshotPhase : uint8_t
    {
        Idle = 0,
        PullIn,        // Phase 1: Grab / Leap into grip (0x1AA0 / 0x1AA8)
        SwingPull,     // Phase 2: Linked brace & first full swing-up (0x1AB0 / 0x1AB8)
        SpinUp,        // Phase 3: Accelerating linked spin loop (0x1AC0 / 0x1AC8)
        Flight,        // Phase 4: Thrower release (0x1AD0) + Partner homing missile (0x1AE0)
        ImpactRecover, // Phase 5: Impact AoE detonation + Partner landing recovery (0x1AE8)
    };

    struct SlingshotState
    {
        SlingshotPhase phase            = SlingshotPhase::Idle;
        uint32_t       thrower          = 0u;
        uint32_t       thrown           = 0u;
        uint32_t       throwerSlot      = 0u; // 0=P1, 1=P2
        uint32_t       thrownSlot       = 1u;
        uint16_t       startRoomId      = 0u;

        float          phaseTicks       = 0.0f; // elapsed in current phase (30Hz logical ticks)
        uint32_t       totalFrames      = 0u;
        float          midX             = 0.0f;
        float          midY             = 0.0f;
        float          midZ             = 0.0f;
        float          throwerStartX    = 0.0f;
        float          throwerStartY    = 0.0f;
        float          throwerStartZ    = 0.0f;
        float          thrownStartX     = 0.0f;
        float          thrownStartY     = 0.0f;
        float          thrownStartZ     = 0.0f;

        float          spinAngle        = 0.0f;
        float          throwerYaw       = 0.0f;
        float          thrownYaw        = 0.0f;
        float          spinHitCooldown  = 0.0f;
        float          spinSfxCooldown  = 0.0f;

        // Flight kinematics
        uint32_t       targetEnemy      = 0u;
        float          flightX          = 0.0f;
        float          flightY          = 0.0f;
        float          flightZ          = 0.0f;
        float          dirX             = 0.0f;
        float          dirY             = 0.0f;
        float          dirZ             = 1.0f;
        float          thrownRollAngle  = 0.0f;
        float          throwerReleaseT  = 0.0f;
        bool           throwerReleased  = false;
        bool           impactTriggered  = false;

        // Saved player state for clean restoration
        uint32_t       savedThrower5A0  = 0u;
        uint32_t       savedThrown5A0   = 0u;
    };

    SlingshotState g_ss{};

    // -------------------------------------------------------------------------
    // Sky Spike ("SKY SPIKE" — Mr. Gold & Mr. Silver Throw-Up & Midair Smack)
    // -------------------------------------------------------------------------
    enum class SkySpikePhase : uint8_t
    {
        Idle = 0,
        GrabToss,      // Phase 1: Activator snaps to enemy, grabs & hurls them high
        Ascend,        // Phase 2: Enemy rises to apex; if duo, partner leaps to intercept
        MidairHitstop, // Phase 3 (Duo): Dramatic freeze-frame + spark FX + downward smack
        SpikeFall,     // Phase 4 (Duo): Enemy violently spiked straight into ground -> AoE slam
        SoloFall,      // Phase 3 (Solo): Natural gravity drop -> moderate fall damage
        Recover,       // Final settle & restore
    };

    struct SkySpikeState
    {
        SkySpikePhase phase            = SkySpikePhase::Idle;
        bool          isDuo            = false;
        uint32_t      activator        = 0u;
        uint32_t      partner          = 0u;
        uint32_t      targetEnemy      = 0u;
        uint32_t      activatorSlot    = 0u;
        uint32_t      partnerSlot      = 1u;
        uint16_t      startRoomId      = 0u;
        float         phaseTicks       = 0.0f;
        uint32_t      totalFrames      = 0u;

        // Positions & kinematics
        float         actStartX        = 0.0f;
        float         actStartY        = 0.0f;
        float         actStartZ        = 0.0f;
        float         partStartX       = 0.0f;
        float         partStartY       = 0.0f;
        float         partStartZ       = 0.0f;
        float         enemyStartX      = 0.0f;
        float         enemyStartY      = 0.0f;
        float         enemyStartZ      = 0.0f;
        float         groundY          = 0.0f;
        float         apexX            = 0.0f;
        float         apexY            = 0.0f;
        float         apexZ            = 0.0f;
        float         tossYaw          = 0.0f;
        float         enemySpin        = 0.0f;

        bool          activatorReleased = false;
        bool          impactTriggered   = false;
        uint32_t      savedAct5A0       = 0u;
        uint32_t      savedPart5A0      = 0u;
        uint32_t      savedEnemy5A0     = 0u;
    };

    SkySpikeState g_sk{};

    // The cockpit accepts input at the end of Move. The action manager copies
    // the result on the next frame, after the pad has already been polled.
    struct WheelConfirm {
        uint32_t player = 0u;
        uint32_t entry = 0u;
        uint16_t reelId = 0u;
        bool expired = false;
    };
    WheelConfirm g_confirm{};

    static bool isMainPlayer(const uint8_t *rdram, uint32_t pl) noexcept
    {
        if (!validRange(pl, 0x1660u))
            return false;
        if (ps3_coop_is_active())
            return pl == ps3_coop_get_p1_ptr() || pl == ps3_coop_get_p2_ptr();
        return rdram && pl == rdU32(rdram, kAddrPlayerPtr);
    }

    static bool isLinkedWheel(const uint8_t *rdram, uint32_t pl, uint32_t ent) noexcept
    {
        return isMainPlayer(rdram, pl) && validRange(ent, 0x44u) && rdU32(rdram, pl + 0x165Cu) == ent &&
               (rdU32(rdram, ent) & 1u) && rdU32(rdram, ent + 0x24u) == 3u && rdU8(rdram, ent + 0x35u) == 1u;
    }

    static const char *phaseName(SlingshotPhase phase) noexcept
    {
        switch (phase) {
        case SlingshotPhase::PullIn:        return "PullIn";
        case SlingshotPhase::SwingPull:     return "SwingPull";
        case SlingshotPhase::SpinUp:        return "SpinUp";
        case SlingshotPhase::Flight:        return "Flight";
        case SlingshotPhase::ImpactRecover: return "Impact";
        case SlingshotPhase::Idle:          return "Done";
        default:                            return "Unknown";
        }
    }

    static void logPhaseTransition(SlingshotPhase from, SlingshotPhase to) noexcept
    {
        godhand::ps3::ttyLog("[GH-COOP][SLINGSHOT] %s -> %s", phaseName(from), phaseName(to));
    }

    static inline float wrapAngle(float a) noexcept
    {
        if (!std::isfinite(a))
            return 0.0f;
        if (std::fabs(a) > kTwoPi)
            a = std::fmod(a, kTwoPi);
        if (a > kPi) a -= kTwoPi;
        if (a < -kPi) a += kTwoPi;
        return a;
    }

    static inline float getLogicalDt(const uint8_t *rdram) noexcept
    {
        // Stock game runs at 30Hz (frameDivider == 2 -> dt = 1.0); 60 FPS uses frameDivider == 1 -> dt = 0.5
        return (rdram && rdU8(rdram, kAddrFrameDivider) == 1u) ? 0.5f : 1.0f;
    }

    static bool getObjPos(const uint8_t *rdram, uint32_t obj, float &x, float &y, float &z) noexcept
    {
        if (!rdram || !validRange(obj, 0x110u))
            return false;
        const uint32_t pAddr = rdU32(rdram, obj + 0xF0u);
        if (!validRange(pAddr, 12u))
            return false;
        x = ps3::le_load_f32(rdram + pAddr);
        y = ps3::le_load_f32(rdram + pAddr + 4u);
        z = ps3::le_load_f32(rdram + pAddr + 8u);
        return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
    }

    // Update an object's world position, orientation, AND rebuild its entire bone
    // skeleton hierarchy using Capcom's EXACT 3-step pipeline (verified in pl00::Move
    // @ 0x1097BC..0x1097D8 and cEm00::Move @ 0x209AAC..0x209AC8):
    //   1) cModel_calcParts(obj)                  [0x00149EB8]
    //   2) IK_InverseKinematics(obj + 0x448, obj) [0x00152A20] — CRITICAL! Solves 2-bone Leg IK (b18..b24);
    //      without this, shins detach/stretch away from ankles on every player motion!
    //   3) cModel_calcWorldParts(obj)             [0x0014A038]
    // Also keeps obj+0x490 (prevPos read by IK_InverseKinematics for foot-ground delta) synced!
    static void setObjPosAndYaw(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                uint32_t obj, float x, float y, float z, float yaw,
                                float pitch = 0.0f, float roll = 0.0f,
                                bool rebuildSkeleton = true) noexcept
    {
        if (!rdram || !validRange(obj, 0x4A0u))
            return;
        const uint32_t pAddr = rdU32(rdram, obj + 0xF0u);
        if (!validRange(pAddr, 12u))
            return;
        wrF32(rdram, pAddr + 0u, x);
        wrF32(rdram, pAddr + 4u, y);
        wrF32(rdram, pAddr + 8u, z);
        // Sync prevPos (+0x490) before IK so IK_InverseKinematics computes zero stale displacement
        wrF32(rdram, obj + 0x490u, x);
        wrF32(rdram, obj + 0x494u, y);
        wrF32(rdram, obj + 0x498u, z);
        wrF32(rdram, obj + 0x100u, pitch);
        wrF32(rdram, obj + 0x104u, wrapAngle(yaw));
        wrF32(rdram, obj + 0x108u, roll);

        if (ctx && runtime) {
            if (rebuildSkeleton) {
                // Rebuild root matrix + all child bone local/world matrices + 2-bone Leg IK.
                // Clear root-override bit 0x800 temporarily if set so calcParts builds obj+0x80 from +0xF0/+0x100.
                const uint32_t fl250 = rdU32(rdram, obj + 0x250u);
                if ((fl250 & 0x800u) != 0u)
                    wrU32(rdram, obj + 0x250u, fl250 & ~0x800u);
                callGuest(rdram, ctx, runtime, kFnCalcParts, obj);
                callGuest(rdram, ctx, runtime, kFnIkSolve, obj + 0x448u, obj);
                callGuest(rdram, ctx, runtime, kFnCalcWorldParts, obj);
                if ((fl250 & 0x800u) != 0u)
                    wrU32(rdram, obj + 0x250u, rdU32(rdram, obj + 0x250u) | 0x800u);
            } else {
                callGuest(rdram, ctx, runtime, kFnMatSetTrans, obj + 0x80u, pAddr);
                callGuest(rdram, ctx, runtime, kFnMatSetRot, obj + 0x80u, obj + 0x80u,
                          obj + 0x100u, rdU8(rdram, obj + 0x140u));
            }
        }
        // Keep the torpedo/tumble pose on the model matrix. cPlCamera reads the
        // logical pitch at 0x13B130 and would aim into the sky during flight/leap.
        wrF32(rdram, obj + 0x100u, 0.0f);
        wrF32(rdram, obj + 0x108u, 0.0f);
        // Retain each view's heading during Human Slingshot grab/pull/spin instead of rotating both
        // cameras at the orbital rate. Flight resumes normal directional follow.
        if (g_ss.phase == SlingshotPhase::PullIn ||
            g_ss.phase == SlingshotPhase::SwingPull ||
            g_ss.phase == SlingshotPhase::SpinUp)
            wrF32(rdram, obj + 0x104u, obj == g_ss.thrower ? g_ss.throwerYaw : g_ss.thrownYaw);
    }

    static bool isWorldLiveForSlingshot(const uint8_t *rdram) noexcept
    {
        if (!rdram)
            return false;
        if (rdU8(rdram, kAddrCGameState) != 4u || rdU8(rdram, kAddrNowLoadingFlag) != 0u)
            return false;
        const uint32_t s24 = rdU32(rdram, kAddrSysState24);
        if ((s24 & 0x04000008u) != 0u) // GameOver or RetryCheckpoint
            return false;
        const uint32_t gfl = rdU32(rdram, kAddrGameFlags);
        if ((gfl & 0x70002000u) != 0u) // cutscene / event / movie
            return false;
        if ((gfl & 0x02000000u) != 0u) // door transition
            return false;
        return true;
    }

    // Checks if a player object (cPl00) is alive, on-field, and ready to participate
    static bool isPlayerReadyForSlingshot(const uint8_t *rdram, uint32_t pl, bool isActivator) noexcept
    {
        if (!rdram || pl == 0u || !validRange(pl, 0x1660u))
            return false;
        if (rdU16(rdram, pl + 0x2FEu) != 0x0100u)
            return false;
        // Destroyed / hidden / disabled flag
        if ((rdU32(rdram, pl + 0x250u) & 0x80008000u) != 0u)
            return false;
        // Must be alive (HP > 0)
        if (rdS16(rdram, pl + 0x54Au) <= 0)
            return false;
        // Cannot be chihuahua/puppy (bit 0x1000 in +0x15F4)
        if ((rdU32(rdram, pl + 0x15F4u) & 0x00001000u) != 0u)
            return false;

        const uint8_t mode    = rdU8(rdram, pl + 0x2F4u);
        const uint8_t subMode = rdU8(rdram, pl + 0x2F5u);

        // Mode 6 = CannonGameMode; non-zero major mode = dying/dead/event-locked/grabbed
        if (mode != 0u)
            return false;

        // 0x2B is the wheel itself. +0x3AC contains transient motion sequence
        // flags (including the wheel's own 0x100), not a stable player state.
        if (!isActivator && ((subMode >= 0x16u && subMode <= 0x2Bu) || subMode >= 0x38u ||
                             rdU32(rdram, pl + 0x694u) != 0u || rdU32(rdram, pl + 0x6A0u) != 0u))
            return false;
        return true;
    }

    static bool checkPlayersProximityAndReady(const uint8_t *rdram, uint32_t activatorPl) noexcept
    {
        if (!rdram || !ps3_coop_is_active())
            return false;
        if (g_ss.phase != SlingshotPhase::Idle)
            return false;
        if (!isWorldLiveForSlingshot(rdram))
            return false;

        const uint32_t p1 = ps3_coop_get_p1_ptr();
        const uint32_t p2 = ps3_coop_get_p2_ptr();
        if (p1 == 0u || p2 == 0u || p1 == p2 || (activatorPl != p1 && activatorPl != p2))
            return false;

        const bool p1IsAct = (activatorPl == p1);
        const bool p2IsAct = (activatorPl == p2);
        if (!isPlayerReadyForSlingshot(rdram, p1, p1IsAct))
            return false;
        if (!isPlayerReadyForSlingshot(rdram, p2, p2IsAct))
            return false;

        float x1 = 0.0f, y1 = 0.0f, z1 = 0.0f;
        float x2 = 0.0f, y2 = 0.0f, z2 = 0.0f;
        if (!getObjPos(rdram, p1, x1, y1, z1) || !getObjPos(rdram, p2, x2, y2, z2))
            return false;

        const float dx = x2 - x1;
        const float dy = y2 - y1;
        const float dz = z2 - z1;
        const float distSq = dx * dx + dy * dy + dz * dz;
        return distSq <= kMaxPartnerProximity * kMaxPartnerProximity;
    }

    static uint32_t getCurrentPlayerOrbCount(const uint8_t *rdram) noexcept
    {
        if (!rdram)
            return 0u;
        const uint32_t cs = rdU32(rdram, kAddrCoreSaveWrapper);
        if (!validRange(cs, 0x157u))
            return 0u;
        // Match 0x1FABB0, including the number of unlocked slots.
        const uint32_t slots = std::min<uint32_t>(rdU8(rdram, cs + 0x156u), 6u);
        uint32_t count = 0u;
        for (uint32_t i = 0u; i < slots; ++i) {
            if (rdU8(rdram, cs + 0xA8u + i) != 0u)
                ++count;
        }
        return count;
    }

    static bool isAliveHostileEnemy(const uint8_t *rdram, uint32_t obj) noexcept
    {
        if (!rdram || !validRange(obj, 0x6A0u))
            return false;
        const uint16_t oid = rdU16(rdram, obj + 0x2FEu);
        if ((oid & 0xFF00u) != 0x0200u) // cEm00..cEmFF (all enemies & bosses)
            return false;
        if ((rdU32(rdram, obj + 0x250u) & 0x80008000u) != 0u)
            return false;
        if (rdS16(rdram, obj + 0x54Au) <= 0)
            return false;
        // Skip non-combat/dying enemies (mode != 0 when dead)
        if (rdU8(rdram, obj + 0x2F4u) >= 2u)
            return false;
        return true;
    }

    template <typename Fn>
    static void forEachObj(const uint8_t *rdram, Fn &&fn) noexcept
    {
        if (!rdram)
            return;
        const uint32_t vec = rdU32(rdram, kAddrObjVecPtr);
        if (!validRange(vec, 12u))
            return;
        const uint32_t begin = rdU32(rdram, vec + 0x04u);
        const uint32_t end   = rdU32(rdram, vec + 0x08u);
        if (begin == 0u || end <= begin || (end - begin) > 2048u * 4u ||
            !validRange(begin, end - begin))
        {
            return;
        }
        for (uint32_t it = begin; it < end; it += 4u) {
            const uint32_t obj = rdU32(rdram, it);
            if (!fn(obj))
                break;
        }
    }

    static uint32_t findClosestAliveEnemy(const uint8_t *rdram, float refX, float refY, float refZ,
                                          float maxDist) noexcept
    {
        if (!rdram)
            return 0u;

        uint32_t bestObj    = 0u;
        float    bestDistSq = maxDist * maxDist;
        forEachObj(rdram, [&](uint32_t obj) noexcept -> bool {
            if (!isAliveHostileEnemy(rdram, obj))
                return true;
            float ex = 0.0f, ey = 0.0f, ez = 0.0f;
            if (!getObjPos(rdram, obj, ex, ey, ez))
                return true;
            const float dx = ex - refX;
            const float dy = (ey - refY) * 0.5f;
            const float dz = ez - refZ;
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < bestDistSq) {
                bestDistSq = d2;
                bestObj    = obj;
            }
            return true;
        });
        return bestObj;
    }

    // Apply damage cleanly to a cEm00 enemy via its native cDamageReceive struct (+0x698)
    // with safe HP-floor fallback if the enemy has no active cDamageReceive struct.
    static bool applyDamageToEnemy(uint8_t *rdram, uint32_t enemy, uint32_t attackerPl,
                                   int32_t dmg, int16_t hitType,
                                   float dirX, float dirY, float dirZ,
                                   float hitX, float hitY, float hitZ) noexcept
    {
        if (!rdram || !isAliveHostileEnemy(rdram, enemy))
            return false;

        // Normalize knockback direction
        const float len = std::sqrt(dirX * dirX + dirY * dirY + dirZ * dirZ);
        if (len > 1e-4f) {
            dirX /= len;
            dirY /= len;
            dirZ /= len;
        } else {
            dirX = 0.0f; dirY = 0.25f; dirZ = 1.0f;
        }

        // Retail clears a 256-entry receiver pool, stride 0x70, at 0x1FE038.
        // Never write through a stale pointer into another object's receiver.
        const uint32_t dmgRecv = rdU32(rdram, enemy + 0x698u);
        constexpr uint32_t pool = kAddrHitStopMgr + 0x3C00u;
        if (dmgRecv >= pool && dmgRecv < pool + 256u * 0x70u && (dmgRecv - pool) % 0x70u == 0u &&
            rdU32(rdram, dmgRecv + 0x30u) == enemy && rdU8(rdram, dmgRecv + 0x4Au) != 0u) {
            wrF32(rdram, enemy + 0x54Cu, 0.0f);
            // Native cDamageReceive delivery (identical to cDamageGive::Check @ 0x1FD0FC..0x1FD220):
            //   +0x10 vec3 knockbackDir, +0x20 vec3 hitPos, +0x34 attackerObj,
            //   +0x40 u32 hitFlags, +0x44 s16 subType, +0x46 s16 hitType, +0x4C s32 damage,
            //   +0x60 |= 0x3 (pending hit bit consumed by func_0020A178 on next enemy tick!)
            wrF32(rdram, dmgRecv + 0x10u, dirX);
            wrF32(rdram, dmgRecv + 0x14u, dirY);
            wrF32(rdram, dmgRecv + 0x18u, dirZ);
            wrF32(rdram, dmgRecv + 0x20u, hitX);
            wrF32(rdram, dmgRecv + 0x24u, hitY + 0.9f);
            wrF32(rdram, dmgRecv + 0x28u, hitZ);
            wrU32(rdram, dmgRecv + 0x34u, attackerPl);
            wrU32(rdram, dmgRecv + 0x40u, 0x00000001u);
            wrS16(rdram, dmgRecv + 0x44u, 0);
            wrS16(rdram, dmgRecv + 0x46u, hitType);
            wrU32(rdram, dmgRecv + 0x4Cu, static_cast<uint32_t>(std::max<int32_t>(1, dmg)));
            wrU32(rdram, dmgRecv + 0x60u, rdU32(rdram, dmgRecv + 0x60u) | 0x00000003u);
            return true;
        }

        // Safe direct fallback if enemy has no cDamageReceive pointer
        const int16_t curHp = rdS16(rdram, enemy + 0x54Au);
        const int16_t newHp = static_cast<int16_t>(std::max<int32_t>(0, static_cast<int32_t>(curHp) - dmg));
        wrS16(rdram, enemy + 0x54Au, newHp);
        return true;
    }

    static void triggerCameraShake(uint8_t *rdram, float amp, float freq, float decay, uint8_t frames) noexcept
    {
        if (!rdram)
            return;
        auto applyToCam = [&](uint32_t cam) noexcept {
            if (!validRange(cam, 0x280u))
                return;
            // cCamera_stepVib (0x138558): +0x268 amp, +0x26C freq, +0x270 decay, +0x274 phase, +0x278 ticks
            wrF32(rdram, cam + 0x268u, amp);
            wrF32(rdram, cam + 0x26Cu, freq);
            wrF32(rdram, cam + 0x270u, decay);
            wrF32(rdram, cam + 0x274u, 0.0f);
            wrU8(rdram,  cam + 0x278u, frames);
        };
        applyToCam(kAddrCamMgr);
        applyToCam(kP2CamGuestAddr);
    }

    static void triggerBothPadsRumble(uint8_t smallMotor, uint8_t largeMotor) noexcept
    {
        for (uint32_t port = 0u; port < 2u; ++port) {
            if (ps3_coop_is_vibration_enabled(port))
                ps3::pad::setVibration(port, smallMotor, largeMotor);
        }
    }

    static void stopBothPadsRumble() noexcept
    {
        ps3::pad::setVibration(0u, 0u, 0u);
        ps3::pad::setVibration(1u, 0u, 0u);
    }

    static void playSfx(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                        uint32_t bank, uint32_t seId, uint32_t obj) noexcept
    {
        if (!rdram || !ctx || !runtime)
            return;
        callGuest8(rdram, ctx, runtime, kFnSndSeCall, kAddrSndMgr, bank, seId, obj, 0u, 0u, 0u, 0u);
    }

    static void spawnEffect(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                            uint32_t effId, uint32_t ownerObj) noexcept
    {
        if (!rdram || !ctx || !runtime || ownerObj == 0u)
            return;
        callGuest(rdram, ctx, runtime, kFnSetEffect, 0u, effId, ownerObj, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu);
    }

    // Low-level helper: call cObj::setMotion (0x002A8578) with explicit EE RDRAM motPtr & seqPtr
    static bool callSetMotionDirect(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                    uint32_t pl, uint32_t motPtr, uint32_t seqPtr,
                                    uint32_t blendFrames = 2u) noexcept
    {
        if (!rdram || !ctx || !runtime || !validRange(pl, 0x310u) ||
            !validRange(motPtr, 0x20u) || !validRange(seqPtr, 0x10u))
        {
            return false;
        }
        R5900Context saved;
        std::memcpy(&saved, ctx, sizeof(R5900Context));
        auto fn = runtime->lookupFunction(kFnSetMotion);
        if (!fn)
            return false;
        SET_GPR_U32(ctx, 4, pl);
        SET_GPR_U32(ctx, 5, motPtr);
        SET_GPR_U32(ctx, 6, seqPtr);
        SET_GPR_U32(ctx, 7, blendFrames);
        SET_GPR_U32(ctx, 8, 0u);
        SET_GPR_U32(ctx, 9, 0u);
        ctx->f[12] = 0.0f;
        SET_GPR_U32(ctx, 31, kSentinelRa);
        ctx->pc = kFnSetMotion;
        const bool ok = runGuestUntilRa(rdram, ctx, runtime, fn, kSentinelRa);
        std::memcpy(ctx, &saved, sizeof(R5900Context));
        return ok;
    }

    // Play a motion from pl00.dat safely using func_002A8578 (cObj::setMotion),
    // immediately advancing one tick and rebuilding bone matrices so it is visible on frame 0.
    static bool playPlayerMotionByDatOffset(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                            uint32_t pl, uint32_t motOff, uint32_t seqOff,
                                            uint32_t blendFrames = 3u, const char *tag = nullptr) noexcept
    {
        if (!rdram || !ctx || !runtime || !validRange(pl, 0x310u))
            return false;
        const uint32_t datBase = rdU32(rdram, pl + 0x304u);
        if (!validRange(datBase, std::max(motOff, seqOff) + 4u))
            return false;
        const uint32_t relMot = rdU32(rdram, datBase + motOff);
        const uint32_t relSeq = rdU32(rdram, datBase + seqOff);
        if (relMot == 0u || relSeq == 0u)
            return false;
        const uint32_t motPtr = datBase + relMot;
        const uint32_t seqPtr = datBase + relSeq;
        const bool ok = callSetMotionDirect(rdram, ctx, runtime, pl, motPtr, seqPtr, blendFrames);
        if (tag) {
            godhand::ps3::ttyLog("[GH-COOP][ANIM] %s pl=0x%08X motOff=0x%03X seqOff=0x%03X ok=%u",
                                 tag, pl, motOff, seqOff, ok ? 1u : 0u);
        }
        return ok;
    }

    // Stage a retargeted Mr. Gold & Mr. Silver `mtb3` motion from `coop_duo_mots.bin`
    // into the Thrower or Partner verified-unused EE RDRAM staging slot and play it via
    // `cObj::setMotion` (0x002A8578). Falls back cleanly to a pl00.dat motion if pack absent.
    static bool playRetargetedDuoMotion(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                        uint32_t pl, CoopDuoMotId motId, bool isThrowerSlot,
                                        uint32_t fallbackMotOff, uint32_t fallbackSeqOff,
                                        uint32_t blendFrames = 2u, const char *tag = nullptr) noexcept
    {
        if (!rdram || !ctx || !runtime)
            return false;
        if (ensureDuoMotPackLoaded()) {
            const uint32_t idx = static_cast<uint32_t>(motId);
            if (idx < static_cast<uint32_t>(CoopDuoMotId::Count) && g_duoMots.entries[idx].valid) {
                const DuoMotEntry &ent = g_duoMots.entries[idx];
                const uint32_t dstAddr = isThrowerSlot ? kDuoMotThrowerSlotAddr : kDuoMotPartnerSlotAddr;
                const uint32_t maxSize = isThrowerSlot ? kDuoMotThrowerSlotSize : kDuoMotPartnerSlotSize;
                if (ent.size <= maxSize && validRange(dstAddr, ent.size) &&
                    validRange(kDuoMotEmptySeqAddr, sizeof(kEmptySeq64)))
                {
                    if (std::memcmp(rdram + kDuoMotEmptySeqAddr, "SEQ\0", 4u) != 0)
                        std::memcpy(rdram + kDuoMotEmptySeqAddr, kEmptySeq64, sizeof(kEmptySeq64));
                    std::memcpy(rdram + dstAddr, g_duoMots.blob.data() + ent.offset, ent.size);
                    const bool ok = callSetMotionDirect(rdram, ctx, runtime, pl, dstAddr, kDuoMotEmptySeqAddr, blendFrames);
                    if (tag) {
                        godhand::ps3::ttyLog("[GH-COOP][DUO-MOT] %s pl=0x%08X id=%u @0x%06X (%uB, %uf) ok=%u",
                                             tag, pl, idx, dstAddr, ent.size, ent.frames, ok ? 1u : 0u);
                    }
                    if (ok)
                        return true;
                }
            }
        }
        return playPlayerMotionByDatOffset(rdram, ctx, runtime, pl, fallbackMotOff, fallbackSeqOff, blendFrames, tag);
    }

    static void restorePlayerToNormalControl(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                             uint32_t pl, uint32_t saved5A0) noexcept
    {
        if (!rdram || !isMainPlayer(rdram, pl) || rdU16(rdram, pl + 0x2FEu) != 0x0100u)
            return;
        // Restore upright pitch/roll (keep current yaw) and resync obj+0x80 rotation matrix immediately
        wrF32(rdram, pl + 0x100u, 0.0f);
        wrF32(rdram, pl + 0x108u, 0.0f);
        // Drop buffered R1/face presses held over from the wheel.
        std::memset(rdram + pl + 0x621u, 0, 6u);
        float px = 0.0f, py = 0.0f, pz = 0.0f;
        if (getObjPos(rdram, pl, px, py, pz)) {
            const float curYaw = rdF32(rdram, pl + 0x104u);
            setObjPosAndYaw(rdram, ctx, runtime, pl, px, py, pz, curYaw, 0.0f, 0.0f);
        }
        // Restore solid collision bits (+0x5A0 bits 2/3 cleared unless originally set)
        const uint32_t cur5A0 = rdU32(rdram, pl + 0x5A0u);
        wrU32(rdram, pl + 0x5A0u, (cur5A0 & ~0x0000000Cu) | (saved5A0 & 0x0000000Cu));
        // Normal playback speed (also reset cObj::setMotionStep back to 1.0f!)
        wrF32(rdram, pl + 0x5A8u, 1.0f);
        if (ctx && runtime)
            callGuestF1(rdram, ctx, runtime, kFnPlSetMotionStep, pl, 1.0f);
        // Switch back to a clean pl00.dat idle motion so the player never references our
        // transient duo MOT staging slot after returning to normal gameplay!
        if (ctx && runtime)
            playPlayerMotionByDatOffset(rdram, ctx, runtime, pl, kMotGrabStance, kSeqGrabStance, 2u, nullptr);
        // Brief post-move grace i-frames (12 frames) so neither player eats an unfair instant hit
        if (rdF32(rdram, pl + 0x54Cu) < 12.0f)
            wrF32(rdram, pl + 0x54Cu, 12.0f);
        // Clear Roulette lock bit (0x200) and return to idle neutral state (0, 0, 0, 0)
        wrU32(rdram, pl + 0x15F4u, rdU32(rdram, pl + 0x15F4u) & ~0x00000200u);
        if (rdS16(rdram, pl + 0x54Au) > 0 && rdU8(rdram, pl + 0x2F4u) == 0u &&
            rdU8(rdram, pl + 0x2F5u) == 0x45u) {
            wrU8(rdram, pl + 0x2F4u, 0u);
            wrU8(rdram, pl + 0x2F5u, 0u);
            wrU8(rdram, pl + 0x2F6u, 0u);
            wrU8(rdram, pl + 0x2F7u, 0u);
        }
    }

    static void closeRoulette(uint8_t *rdram, uint32_t pl) noexcept
    {
        const uint32_t ck = rdU32(rdram, kAddrCockpitPtr);
        if (validRange(ck, kCockRouletteCursorOff + 2u)) {
            const uint32_t r = ck + kCockRouletteOff;
            wrU32(rdram, ck + kCockRouletteFlagOff,
                  rdU32(rdram, ck + kCockRouletteFlagOff) & ~0x70000000u);
            wrU16(rdram, ck + kCockRouletteStateOff, 0u);
            wrU16(rdram, ck + kCockRouletteTimerOff, 0u);
            wrU16(rdram, ck + kCockRouletteCursorOff, 0u);
            wrU8(rdram, r + 0x77u, 0u);
            wrU8(rdram, r + 0x78u, 0u);
        }

        // The owner's camera is in kAddrCamMgr even during P2 dispatch.
        // Leave the swapped-out body untouched. camPostMove advances both views.
        const uint32_t cls = rdU32(rdram, kAddrActiveCamClass);
        if ((cls == 1u || cls == 4u) && isWorldLiveForSlingshot(rdram)) {
            wrU32(rdram, kAddrCamMgr + 0x3F0u, pl);
            wrU32(rdram, kAddrCamMgr + 0x430u, pl);
            wrU32(rdram, kAddrActiveCamClass, 1u);
            wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
        }
    }

    static void abortSlingshotClean(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                    const char *reason) noexcept
    {
        if (g_ss.phase == SlingshotPhase::Idle)
            return;

        if (rdram) {
            if (!g_ss.throwerReleased && g_ss.thrower != 0u)
                restorePlayerToNormalControl(rdram, ctx, runtime, g_ss.thrower, g_ss.savedThrower5A0);
            if (g_ss.thrown != 0u)
                restorePlayerToNormalControl(rdram, ctx, runtime, g_ss.thrown, g_ss.savedThrown5A0);
        }
        stopBothPadsRumble();

        const bool completed = reason && std::strcmp(reason, "completed") == 0;
        godhand::ps3::ttyLog("[GH-COOP][SLINGSHOT] %s (%s)",
                             completed ? "Done" : "Aborted", reason ? reason : "unknown");
        g_ss = SlingshotState{};
    }

    // Trigger AoE shockwave impact at (ix, iy, iz)
    static void detonateSlingshotImpact(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                        float ix, float iy, float iz, uint32_t directHitEnemy) noexcept
    {
        if (g_ss.impactTriggered || !rdram)
            return;
        g_ss.impactTriggered = true;

        // Place thrown partner cleanly at impact spot on ground level & play landing recovery anim
        float gx = ix, gy = iy, gz = iz;
        float hitX = 0.0f, hitY = 0.0f, hitZ = 0.0f;
        if (callGuestChkLine(rdram, ctx, runtime, ix, iy + 1.2f, iz, ix, iy - 3.0f, iz, 0x7u, hitX, hitY, hitZ))
            gy = hitY;
        const float impactYaw = std::atan2(g_ss.dirX, g_ss.dirZ);
        callGuestF1(rdram, ctx, runtime, kFnPlSetMotionStep, g_ss.thrown, 1.0f);
        playRetargetedDuoMotion(rdram, ctx, runtime, g_ss.thrown, CoopDuoMotId::PartnerLand, false,
                                kMotLandingRecover, kSeqLandingRecover, 2u, "SS-Impact-Thrown");
        callGuest(rdram, ctx, runtime, kFnMoveMotion, g_ss.thrown);
        setObjPosAndYaw(rdram, ctx, runtime, g_ss.thrown, gx, gy, gz, impactYaw, 0.0f, 0.0f);

        // Deal heavy direct + AoE shockwave damage to all alive enemies within kExplosionAoeRadius
        uint32_t hitCount = 0u;
        const float aoeSq = kExplosionAoeRadius * kExplosionAoeRadius;
        forEachObj(rdram, [&](uint32_t em) noexcept -> bool {
            if (!isAliveHostileEnemy(rdram, em))
                return true;
            float ex = 0.0f, ey = 0.0f, ez = 0.0f;
            if (!getObjPos(rdram, em, ex, ey, ez))
                return true;
            const float dx = ex - gx;
            const float dy = ey - gy;
            const float dz = ez - gz;
            const float d2 = dx * dx + dz * dz;
            if (em != directHitEnemy && (d2 > aoeSq || std::fabs(dy) > 3.2f))
                return true;

            const bool isDirect = (em == directHitEnemy) || (d2 < (kFlightImpactRadius * kFlightImpactRadius));
            const int32_t dmg   = isDirect ? kDirectImpactDamage : kAoeShockwaveDamage;
            // Hit type 0x0F (heavy launch/blowback) for direct hit, 0x0E (knockback) for AoE
            const int16_t hType = isDirect ? 0x0F : 0x0E;
            const float kx = (d2 > 0.01f) ? dx : g_ss.dirX;
            const float kz = (d2 > 0.01f) ? dz : g_ss.dirZ;
            if (applyDamageToEnemy(rdram, em, g_ss.thrower, dmg, hType,
                                   kx, 0.55f, kz, gx, gy, gz))
            {
                ++hitCount;
            }
            return true;
        });

        // Hitstop, camera shake, DualShock 3 impact rumble, explosion SFX & visual spark burst
        callGuest(rdram, ctx, runtime, kFnSetHitStop, kAddrHitStopMgr, 7u);
        triggerCameraShake(rdram, 0.38f, 1.35f, 0.86f, 14u);
        triggerBothPadsRumble(1u, 255u);
        playSfx(rdram, ctx, runtime, 0u, 0x1Eu, g_ss.thrown);
        spawnEffect(rdram, ctx, runtime, 0x0Eu, g_ss.thrown);

        // Transition to Phase 4 (Impact Recovery)
        logPhaseTransition(SlingshotPhase::Flight, SlingshotPhase::ImpactRecover);
        g_ss.phase      = SlingshotPhase::ImpactRecover;
        g_ss.phaseTicks = 0.0f;

        godhand::ps3::ttyLog("[GH-COOP][SLINGSHOT] IMPACT at (%.2f, %.2f, %.2f) hitCount=%u",
                             gx, gy, gz, hitCount);
    }

    // Begin the Human Slingshot choreography
    static bool startHumanSlingshot(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                    uint32_t activatorPl) noexcept
    {
        if (!checkPlayersProximityAndReady(rdram, activatorPl))
            return false;

        const uint32_t p1 = ps3_coop_get_p1_ptr();
        const uint32_t p2 = ps3_coop_get_p2_ptr();
        const uint32_t partnerPl = (activatorPl == p1) ? p2 : p1;

        float tx = 0.0f, ty = 0.0f, tz = 0.0f;
        float px = 0.0f, py = 0.0f, pz = 0.0f;
        if (!getObjPos(rdram, activatorPl, tx, ty, tz) || !getObjPos(rdram, partnerPl, px, py, pz))
            return false;

        g_ss = SlingshotState{};
        g_ss.phase          = SlingshotPhase::PullIn;
        g_ss.thrower        = activatorPl;
        g_ss.thrown         = partnerPl;
        g_ss.throwerSlot    = (activatorPl == p1) ? 0u : 1u;
        g_ss.thrownSlot     = (partnerPl == p1) ? 0u : 1u;
        g_ss.startRoomId    = rdU16(rdram, kAddrCurRoomId);
        g_ss.throwerStartX  = tx;
        g_ss.throwerStartY  = ty;
        g_ss.throwerStartZ  = tz;
        g_ss.thrownStartX   = px;
        g_ss.thrownStartY   = py;
        g_ss.thrownStartZ   = pz;
        g_ss.midX           = 0.5f * (tx + px);
        // Ground midpoint cleanly to the floor surface (never float at max(ty, py)!)
        float floorY = std::min(ty, py);
        {
            float hx = 0.0f, hy = 0.0f, hz = 0.0f;
            if (callGuestChkLine(rdram, ctx, runtime, g_ss.midX, floorY + 1.5f, g_ss.midZ,
                                 g_ss.midX, floorY - 3.0f, g_ss.midZ, 0x7u, hx, hy, hz))
            {
                floorY = hy;
            }
        }
        g_ss.midY           = floorY;
        g_ss.midZ           = 0.5f * (tz + pz);
        g_ss.spinAngle      = std::atan2(px - tx, pz - tz);
        g_ss.throwerYaw     = rdF32(rdram, activatorPl + 0x104u);
        g_ss.thrownYaw      = rdF32(rdram, partnerPl + 0x104u);
        g_ss.savedThrower5A0 = rdU32(rdram, activatorPl + 0x5A0u);
        g_ss.savedThrown5A0  = rdU32(rdram, partnerPl + 0x5A0u);

        // Lock both players into clean invulnerable wait state so normal AI/input/damage cannot interrupt
        auto lockPlayer = [&](uint32_t pl) noexcept {
            wrU32(rdram, pl + 0x5A0u, rdU32(rdram, pl + 0x5A0u) | 0x0000000Cu); // disable inter-player solid push
            wrF32(rdram, pl + 0x54Cu, 90.0f);                                   // full i-frames
            wrU32(rdram, pl + 0x15F4u, rdU32(rdram, pl + 0x15F4u) | 0x00000200u);
            wrU8(rdram,  pl + 0x2F4u, 0u);
            wrU8(rdram,  pl + 0x2F5u, 0x45u); // eventWait (benign non-input state)
            wrU8(rdram,  pl + 0x2F6u, 0u);
            wrU8(rdram,  pl + 0x2F7u, 0u);
            wrF32(rdram, pl + 0x5A8u, 1.0f);
        };
        lockPlayer(g_ss.thrower);
        lockPlayer(g_ss.thrown);

        // Play REAL Mr. Gold & Mr. Silver grab/lock-in motions (em04 0x1AA0 / 0x1AA8)!
        callGuestF1(rdram, ctx, runtime, kFnPlSetMotionStep, g_ss.thrower, 1.0f);
        callGuestF1(rdram, ctx, runtime, kFnPlSetMotionStep, g_ss.thrown,  1.0f);
        playRetargetedDuoMotion(rdram, ctx, runtime, g_ss.thrower, CoopDuoMotId::ThrowerGrab, true,
                                kMotGrabStance, kSeqGrabStance, 2u, "SS-Grab-Thrower");
        playRetargetedDuoMotion(rdram, ctx, runtime, g_ss.thrown,  CoopDuoMotId::PartnerGrab, false,
                                kMotGrabStance, kSeqGrabStance, 2u, "SS-Grab-Thrown");
        callGuest(rdram, ctx, runtime, kFnMoveMotion, g_ss.thrower);
        callGuest(rdram, ctx, runtime, kFnMoveMotion, g_ss.thrown);
        setObjPosAndYaw(rdram, ctx, runtime, g_ss.thrower, tx, ty, tz, g_ss.throwerYaw);
        setObjPosAndYaw(rdram, ctx, runtime, g_ss.thrown,  px, py, pz, g_ss.thrownYaw);
        playSfx(rdram, ctx, runtime, 0u, 0x04u, g_ss.thrower);
        triggerBothPadsRumble(0u, 96u);

        godhand::ps3::ttyLog("[GH-COOP][SLINGSHOT] PullIn (P%u throws P%u, dist=%.2f)",
                             g_ss.throwerSlot + 1u, g_ss.thrownSlot + 1u,
                             std::sqrt((px - tx) * (px - tx) + (pz - tz) * (pz - tz)));
        return true;
    }

    // =========================================================================
    // SKY SPIKE (Mr. Gold & Mr. Silver Throw-Up & Midair Smack Combo)
    // =========================================================================
    static const char *skySpikePhaseName(SkySpikePhase phase) noexcept
    {
        switch (phase) {
        case SkySpikePhase::GrabToss:      return "GrabToss";
        case SkySpikePhase::Ascend:        return "Ascend";
        case SkySpikePhase::MidairHitstop: return "MidairHitstop";
        case SkySpikePhase::SpikeFall:     return "SpikeFall";
        case SkySpikePhase::SoloFall:      return "SoloFall";
        case SkySpikePhase::Recover:       return "Recover";
        case SkySpikePhase::Idle:          return "Done";
        default:                           return "Unknown";
        }
    }

    static bool checkSkySpikeReady(const uint8_t *rdram, uint32_t activatorPl,
                                   uint32_t *outEnemy = nullptr) noexcept
    {
        if (!rdram || g_ss.phase != SlingshotPhase::Idle || g_sk.phase != SkySpikePhase::Idle)
            return false;
        if (!isWorldLiveForSlingshot(rdram))
            return false;
        if (!isMainPlayer(rdram, activatorPl) || !isPlayerReadyForSlingshot(rdram, activatorPl, true))
            return false;
        float ax = 0.0f, ay = 0.0f, az = 0.0f;
        if (!getObjPos(rdram, activatorPl, ax, ay, az))
            return false;
        const uint32_t em = findClosestAliveEnemy(rdram, ax, ay, az, kSkySpikeGrabRange);
        if (em == 0u)
            return false;
        if (outEnemy)
            *outEnemy = em;
        return true;
    }

    static uint32_t findReadySkySpikePartner(const uint8_t *rdram, uint32_t activatorPl,
                                             float refX, float refY, float refZ) noexcept
    {
        if (!rdram || !ps3_coop_is_active())
            return 0u;
        const uint32_t p1 = ps3_coop_get_p1_ptr();
        const uint32_t p2 = ps3_coop_get_p2_ptr();
        if (p1 == 0u || p2 == 0u || p1 == p2)
            return 0u;
        const uint32_t partner = (activatorPl == p1) ? p2 : p1;
        if (!isPlayerReadyForSlingshot(rdram, partner, false))
            return 0u;
        float px = 0.0f, py = 0.0f, pz = 0.0f;
        if (!getObjPos(rdram, partner, px, py, pz))
            return 0u;
        const float dx = px - refX;
        const float dy = py - refY;
        const float dz = pz - refZ;
        if (dx * dx + dy * dy + dz * dz > kSkySpikePartnerRange * kSkySpikePartnerRange)
            return 0u;
        return partner;
    }

    static void restoreEnemyAfterSkySpike(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                          uint32_t em, uint32_t saved5A0, float groundY) noexcept
    {
        if (!rdram || em == 0u || !validRange(em, 0x5B0u))
            return;
        const uint32_t cur5A0 = rdU32(rdram, em + 0x5A0u);
        wrU32(rdram, em + 0x5A0u, (cur5A0 & ~0x0000000Cu) | (saved5A0 & 0x0000000Cu));
        wrF32(rdram, em + 0x100u, 0.0f);
        wrF32(rdram, em + 0x108u, 0.0f);
        float ex = 0.0f, ey = 0.0f, ez = 0.0f;
        if (getObjPos(rdram, em, ex, ey, ez)) {
            const float yaw = rdF32(rdram, em + 0x104u);
            setObjPosAndYaw(rdram, ctx, runtime, em, ex, groundY, ez, yaw, 0.0f, 0.0f, true);
        }
    }

    static void abortSkySpikeClean(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                   const char *reason) noexcept
    {
        if (g_sk.phase == SkySpikePhase::Idle)
            return;
        if (rdram) {
            if (!g_sk.activatorReleased && g_sk.activator != 0u)
                restorePlayerToNormalControl(rdram, ctx, runtime, g_sk.activator, g_sk.savedAct5A0);
            if (g_sk.isDuo && g_sk.partner != 0u) {
                float px = 0.0f, py = 0.0f, pz = 0.0f;
                if (getObjPos(rdram, g_sk.partner, px, py, pz)) {
                    const float yaw = rdF32(rdram, g_sk.partner + 0x104u);
                    setObjPosAndYaw(rdram, ctx, runtime, g_sk.partner, px, g_sk.groundY, pz, yaw, 0.0f, 0.0f, true);
                }
                restorePlayerToNormalControl(rdram, ctx, runtime, g_sk.partner, g_sk.savedPart5A0);
            }
            if (g_sk.targetEnemy != 0u)
                restoreEnemyAfterSkySpike(rdram, ctx, runtime, g_sk.targetEnemy, g_sk.savedEnemy5A0, g_sk.groundY);
        }
        stopBothPadsRumble();
        const bool completed = reason && std::strcmp(reason, "completed") == 0;
        godhand::ps3::ttyLog("[GH-COOP][SKYSPIKE] %s (%s, mode=%s)",
                             completed ? "Done" : "Aborted", reason ? reason : "unknown",
                             g_sk.isDuo ? "DUO" : "SOLO");
        g_sk = SkySpikeState{};
    }

    static bool startSkySpike(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                              uint32_t activatorPl) noexcept
    {
        uint32_t targetEm = 0u;
        if (!checkSkySpikeReady(rdram, activatorPl, &targetEm) || targetEm == 0u)
            return false;

        float ax = 0.0f, ay = 0.0f, az = 0.0f;
        float ex = 0.0f, ey = 0.0f, ez = 0.0f;
        if (!getObjPos(rdram, activatorPl, ax, ay, az) || !getObjPos(rdram, targetEm, ex, ey, ez))
            return false;

        // Check if a live, ready co-op partner is nearby to perform the full Duo Midair Spike!
        const uint32_t partnerPl = findReadySkySpikePartner(rdram, activatorPl, ax, ay, az);
        float px = ax, py = ay, pz = az;
        const bool isDuo = (partnerPl != 0u) && getObjPos(rdram, partnerPl, px, py, pz);

        g_sk = SkySpikeState{};
        g_sk.phase         = SkySpikePhase::GrabToss;
        g_sk.isDuo         = isDuo;
        g_sk.activator     = activatorPl;
        g_sk.partner       = isDuo ? partnerPl : 0u;
        g_sk.targetEnemy   = targetEm;
        g_sk.activatorSlot = (ps3_coop_is_active() && activatorPl == ps3_coop_get_p2_ptr()) ? 1u : 0u;
        g_sk.partnerSlot   = g_sk.activatorSlot ^ 1u;
        g_sk.startRoomId   = rdU16(rdram, kAddrCurRoomId);
        g_sk.actStartX     = ax;
        g_sk.actStartY     = ay;
        g_sk.actStartZ     = az;
        g_sk.partStartX    = px;
        g_sk.partStartY    = py;
        g_sk.partStartZ    = pz;
        g_sk.enemyStartX   = ex;
        g_sk.enemyStartY   = ey;
        g_sk.enemyStartZ   = ez;
        float floorY = std::min(ay, ey);
        {
            float hx = 0.0f, hy = 0.0f, hz = 0.0f;
            if (callGuestChkLine(rdram, ctx, runtime, ex, floorY + 1.5f, ez,
                                 ex, floorY - 3.0f, ez, 0x7u, hx, hy, hz))
            {
                floorY = hy;
            }
        }
        g_sk.groundY       = floorY;
        g_sk.tossYaw       = std::atan2(ex - ax, ez - az);
        g_sk.apexX         = ex + std::sin(g_sk.tossYaw) * 0.65f;
        g_sk.apexY         = g_sk.groundY + kSkySpikePeakHeight;
        g_sk.apexZ         = ez + std::cos(g_sk.tossYaw) * 0.65f;
        g_sk.savedAct5A0   = rdU32(rdram, activatorPl + 0x5A0u);
        g_sk.savedPart5A0  = isDuo ? rdU32(rdram, partnerPl + 0x5A0u) : 0u;
        g_sk.savedEnemy5A0 = rdU32(rdram, targetEm + 0x5A0u);

        auto lockPlayer = [&](uint32_t pl) noexcept {
            wrU32(rdram, pl + 0x5A0u, rdU32(rdram, pl + 0x5A0u) | 0x0000000Cu);
            wrF32(rdram, pl + 0x54Cu, 90.0f);
            wrU32(rdram, pl + 0x15F4u, rdU32(rdram, pl + 0x15F4u) | 0x00000200u);
            wrU8(rdram,  pl + 0x2F4u, 0u);
            wrU8(rdram,  pl + 0x2F5u, 0x45u);
            wrU8(rdram,  pl + 0x2F6u, 0u);
            wrU8(rdram,  pl + 0x2F7u, 0u);
            wrF32(rdram, pl + 0x5A8u, 1.0f);
        };
        lockPlayer(g_sk.activator);
        if (g_sk.isDuo)
            lockPlayer(g_sk.partner);
        // Disable solid push on grabbed enemy while airborne
        wrU32(rdram, targetEm + 0x5A0u, rdU32(rdram, targetEm + 0x5A0u) | 0x0000000Cu);

        // Start launching uppercut/toss motion on activator (and ready brace on partner if duo)
        playPlayerMotionByDatOffset(rdram, ctx, runtime, g_sk.activator, kMotUppercutToss, kSeqUppercutToss, 2u, "SK-GrabToss-Act");
        callGuest(rdram, ctx, runtime, kFnMoveMotion, g_sk.activator);
        setObjPosAndYaw(rdram, ctx, runtime, g_sk.activator, ax, ay, az, g_sk.tossYaw);
        if (g_sk.isDuo) {
            const float partYaw = std::atan2(ex - px, ez - pz);
            playPlayerMotionByDatOffset(rdram, ctx, runtime, g_sk.partner, kMotGrabStance, kSeqGrabStance, 2u, "SK-GrabToss-Part");
            callGuest(rdram, ctx, runtime, kFnMoveMotion, g_sk.partner);
            setObjPosAndYaw(rdram, ctx, runtime, g_sk.partner, px, py, pz, partYaw);
        }
        playSfx(rdram, ctx, runtime, 0u, 0x04u, g_sk.activator);
        triggerBothPadsRumble(0u, 110u);

        godhand::ps3::ttyLog("[GH-COOP][SKYSPIKE] GrabToss (P%u, mode=%s, target=0x%08X)",
                             g_sk.activatorSlot + 1u, g_sk.isDuo ? "DUO" : "SOLO", targetEm);
        return true;
    }

    static void detonateSkySpikeGroundSlam(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                           bool isDuoSlam) noexcept
    {
        if (g_sk.impactTriggered || !rdram)
            return;
        g_sk.impactTriggered = true;

        float gx = g_sk.apexX;
        float gy = g_sk.groundY;
        float gz = g_sk.apexZ;
        float hitX = 0.0f, hitY = 0.0f, hitZ = 0.0f;
        if (callGuestChkLine(rdram, ctx, runtime, gx, gy + 2.0f, gz, gx, gy - 3.0f, gz, 0x7u, hitX, hitY, hitZ))
            gy = hitY;
        g_sk.groundY = gy;

        // Place enemy cleanly at ground impact point and restore solid bits before applying damage
        if (g_sk.targetEnemy != 0u && validRange(g_sk.targetEnemy, 0x5B0u)) {
            restoreEnemyAfterSkySpike(rdram, ctx, runtime, g_sk.targetEnemy, g_sk.savedEnemy5A0, gy);
        }

        const uint32_t attacker = isDuoSlam && g_sk.partner != 0u ? g_sk.partner : g_sk.activator;
        uint32_t hitCount = 0u;
        if (isDuoSlam) {
            const float aoeSq = kSkySpikeAoeRadius * kSkySpikeAoeRadius;
            forEachObj(rdram, [&](uint32_t em) noexcept -> bool {
                if (!isAliveHostileEnemy(rdram, em))
                    return true;
                float ex = 0.0f, ey = 0.0f, ez = 0.0f;
                if (!getObjPos(rdram, em, ex, ey, ez))
                    return true;
                const float dx = ex - gx;
                const float dy = ey - gy;
                const float dz = ez - gz;
                const float d2 = dx * dx + dz * dz;
                if (em != g_sk.targetEnemy && (d2 > aoeSq || std::fabs(dy) > 3.2f))
                    return true;
                const bool isDirect = (em == g_sk.targetEnemy);
                const int32_t dmg   = isDirect ? kSkySpikeDuoDirectDmg : kSkySpikeDuoAoeDmg;
                const int16_t hType = isDirect ? 0x0F : 0x0E;
                const float kx = (d2 > 0.01f) ? dx : std::sin(g_sk.tossYaw);
                const float kz = (d2 > 0.01f) ? dz : std::cos(g_sk.tossYaw);
                if (applyDamageToEnemy(rdram, em, attacker, dmg, hType, kx, 0.45f, kz, gx, gy, gz))
                    ++hitCount;
                return true;
            });
            callGuest(rdram, ctx, runtime, kFnSetHitStop, kAddrHitStopMgr, 8u);
            triggerCameraShake(rdram, 0.44f, 1.45f, 0.85f, 16u);
            triggerBothPadsRumble(1u, 255u);
            playSfx(rdram, ctx, runtime, 0u, 0x1Eu, g_sk.partner != 0u ? g_sk.partner : g_sk.activator);
            spawnEffect(rdram, ctx, runtime, 0x0Eu, g_sk.targetEnemy);
        } else {
            // Solo: moderate fall slam damage to the tossed enemy only
            if (isAliveHostileEnemy(rdram, g_sk.targetEnemy)) {
                if (applyDamageToEnemy(rdram, g_sk.targetEnemy, attacker, kSkySpikeSoloFallDmg, 0x0E,
                                       std::sin(g_sk.tossYaw), 0.25f, std::cos(g_sk.tossYaw), gx, gy, gz))
                {
                    ++hitCount;
                }
            }
            triggerCameraShake(rdram, 0.18f, 1.1f, 0.88f, 8u);
            triggerBothPadsRumble(0u, 140u);
            playSfx(rdram, ctx, runtime, 0u, 0x16u, g_sk.activator);
        }

        // Land partner cleanly if duo
        if (g_sk.isDuo && g_sk.partner != 0u) {
            const float landX = gx - std::sin(g_sk.tossYaw) * 1.4f;
            const float landZ = gz - std::cos(g_sk.tossYaw) * 1.4f;
            playPlayerMotionByDatOffset(rdram, ctx, runtime, g_sk.partner, kMotLandingRecover, kSeqLandingRecover, 2u, "SK-Land-Part");
            callGuest(rdram, ctx, runtime, kFnMoveMotion, g_sk.partner);
            setObjPosAndYaw(rdram, ctx, runtime, g_sk.partner, landX, gy, landZ, g_sk.tossYaw, 0.0f, 0.0f);
        }

        godhand::ps3::ttyLog("[GH-COOP][SKYSPIKE] %s -> Recover (mode=%s, hitCount=%u)",
                             skySpikePhaseName(g_sk.phase), isDuoSlam ? "DUO" : "SOLO", hitCount);
        g_sk.phase      = SkySpikePhase::Recover;
        g_sk.phaseTicks = 0.0f;
    }

    static void tickSkySpike(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
    {
        if (g_sk.phase == SkySpikePhase::Idle)
            return;
        if (!isWorldLiveForSlingshot(rdram) || rdU16(rdram, kAddrCurRoomId) != g_sk.startRoomId) {
            abortSkySpikeClean(rdram, ctx, runtime, "transition before MoveObj");
            return;
        }
        const float dt = getLogicalDt(rdram);
        g_sk.phaseTicks += dt;

        if (!g_sk.activatorReleased && g_sk.activator != 0u)
            wrF32(rdram, g_sk.activator + 0x54Cu, 30.0f);
        if (g_sk.isDuo && g_sk.partner != 0u)
            wrF32(rdram, g_sk.partner + 0x54Cu, 30.0f);

        switch (g_sk.phase) {
        case SkySpikePhase::GrabToss: {
            const float t = std::clamp(g_sk.phaseTicks / kSkySpikeGrabTicks, 0.0f, 1.0f);
            const float s = t * t * (3.0f - 2.0f * t);
            const float sinY = std::sin(g_sk.tossYaw);
            const float cosY = std::cos(g_sk.tossYaw);
            // Snap activator smoothly to clean uppercut range (0.95 units) in front of enemy on floorY
            const float grabActX = g_sk.enemyStartX - sinY * 0.95f;
            const float grabActZ = g_sk.enemyStartZ - cosY * 0.95f;
            const float curAx = g_sk.actStartX + (grabActX - g_sk.actStartX) * s;
            const float curAz = g_sk.actStartZ + (grabActZ - g_sk.actStartZ) * s;

            callGuest(rdram, ctx, runtime, kFnMoveMotion, g_sk.activator);
            setObjPosAndYaw(rdram, ctx, runtime, g_sk.activator, curAx, g_sk.groundY, curAz, g_sk.tossYaw);

            // Lift enemy cleanly off floorY as the uppercut connects (no awkward head-down pitch)
            const float liftY = g_sk.groundY + 0.75f * s;
            setObjPosAndYaw(rdram, ctx, runtime, g_sk.targetEnemy,
                            g_sk.enemyStartX, liftY, g_sk.enemyStartZ,
                            wrapAngle(g_sk.tossYaw + kPi), -0.25f * s, 0.0f, true);

            if (g_sk.isDuo && g_sk.partner != 0u) {
                const float partYaw = std::atan2(g_sk.apexX - g_sk.partStartX, g_sk.apexZ - g_sk.partStartZ);
                callGuest(rdram, ctx, runtime, kFnMoveMotion, g_sk.partner);
                setObjPosAndYaw(rdram, ctx, runtime, g_sk.partner, g_sk.partStartX, g_sk.groundY, g_sk.partStartZ, partYaw);
            }

            if (g_sk.phaseTicks >= kSkySpikeGrabTicks) {
                godhand::ps3::ttyLog("[GH-COOP][SKYSPIKE] GrabToss -> Ascend (mode=%s)", g_sk.isDuo ? "DUO" : "SOLO");
                g_sk.phase      = SkySpikePhase::Ascend;
                g_sk.phaseTicks = 0.0f;
                g_sk.enemySpin  = 0.0f;
                playSfx(rdram, ctx, runtime, 0u, 0x16u, g_sk.activator);
                spawnEffect(rdram, ctx, runtime, 0x0Eu, g_sk.activator);
                triggerCameraShake(rdram, 0.16f, 1.1f, 0.88f, 6u);
                if (g_sk.isDuo && g_sk.partner != 0u) {
                    playPlayerMotionByDatOffset(rdram, ctx, runtime, g_sk.partner, kMotPartnerLeap, kSeqPartnerLeap, 2u, "SK-Ascend-PartLeap");
                    playSfx(rdram, ctx, runtime, 0u, 0x0Eu, g_sk.partner);
                }
            }
            break;
        }

        case SkySpikePhase::Ascend: {
            const float t = std::clamp(g_sk.phaseTicks / kSkySpikeAscendTicks, 0.0f, 1.0f);
            // Decelerating upward parabola: h(t) = 1 - (1 - t)^2
            const float up = 1.0f - (1.0f - t) * (1.0f - t);
            const float curEx = g_sk.enemyStartX + (g_sk.apexX - g_sk.enemyStartX) * t;
            const float curEy = g_sk.groundY + 0.75f + (kSkySpikePeakHeight - 0.75f) * up;
            const float curEz = g_sk.enemyStartZ + (g_sk.apexZ - g_sk.enemyStartZ) * t;
            g_sk.enemySpin = wrapAngle(g_sk.enemySpin + 0.30f * dt);

            setObjPosAndYaw(rdram, ctx, runtime, g_sk.targetEnemy,
                            curEx, curEy, curEz,
                            wrapAngle(g_sk.tossYaw + kPi), -0.45f * up, g_sk.enemySpin * 0.25f, true);

            // Continue activator's uppercut follow-through planted on floorY
            if (!g_sk.activatorReleased) {
                callGuest(rdram, ctx, runtime, kFnMoveMotion, g_sk.activator);
                float curAx = 0.0f, curAy = 0.0f, curAz = 0.0f;
                if (getObjPos(rdram, g_sk.activator, curAx, curAy, curAz))
                    setObjPosAndYaw(rdram, ctx, runtime, g_sk.activator, curAx, g_sk.groundY, curAz, g_sk.tossYaw);
                if (g_sk.phaseTicks >= 10.0f) {
                    restorePlayerToNormalControl(rdram, ctx, runtime, g_sk.activator, g_sk.savedAct5A0);
                    g_sk.activatorReleased = true;
                }
            }

            // If duo, partner leaps smoothly from floorY to intercept beside/above enemy (0.85u horizontal, +0.40u Y)
            // Compensate kMotPartnerLeap's ~0.70m internal pelvis rise so partner never double-adds Y height!
            if (g_sk.isDuo && g_sk.partner != 0u) {
                const float sinY = std::sin(g_sk.tossYaw);
                const float cosY = std::cos(g_sk.tossYaw);
                const float dstPx = g_sk.apexX - sinY * 0.85f;
                const float dstPy = g_sk.apexY + 0.40f - 0.65f; // compensate b0Y rise (+0.65m) inside slot 164
                const float dstPz = g_sk.apexZ - cosY * 0.85f;
                const float curPx = g_sk.partStartX + (dstPx - g_sk.partStartX) * t;
                const float curPy = g_sk.groundY    + (dstPy - g_sk.groundY) * up;
                const float curPz = g_sk.partStartZ + (dstPz - g_sk.partStartZ) * t;
                const float pYaw  = std::atan2(curEx - curPx, curEz - curPz);
                callGuest(rdram, ctx, runtime, kFnMoveMotion, g_sk.partner);
                setObjPosAndYaw(rdram, ctx, runtime, g_sk.partner, curPx, curPy, curPz, pYaw);
            }

            if (g_sk.phaseTicks >= kSkySpikeAscendTicks) {
                if (g_sk.isDuo && g_sk.partner != 0u) {
                    godhand::ps3::ttyLog("[GH-COOP][SKYSPIKE] Ascend -> MidairHitstop (DUO intercept)");
                    g_sk.phase      = SkySpikePhase::MidairHitstop;
                    g_sk.phaseTicks = 0.0f;
                    playPlayerMotionByDatOffset(rdram, ctx, runtime, g_sk.partner, kMotMidairSpike, kSeqMidairSpike, 1u, "SK-MidairSpike-Part");
                    playSfx(rdram, ctx, runtime, 0u, 0x1Eu, g_sk.partner);
                    spawnEffect(rdram, ctx, runtime, 0x0Eu, g_sk.targetEnemy);
                    triggerCameraShake(rdram, 0.28f, 1.3f, 0.85f, 8u);
                    triggerBothPadsRumble(1u, 240u);
                } else {
                    godhand::ps3::ttyLog("[GH-COOP][SKYSPIKE] Ascend -> SoloFall (no partner)");
                    g_sk.phase      = SkySpikePhase::SoloFall;
                    g_sk.phaseTicks = 0.0f;
                }
            }
            break;
        }

        case SkySpikePhase::MidairHitstop: {
            // Brief dramatic midair freeze-frame while partner strikes enemy downward (0.85u offset, +0.40u Y)
            if (g_sk.partner != 0u) {
                const float sinY = std::sin(g_sk.tossYaw);
                const float cosY = std::cos(g_sk.tossYaw);
                const float px = g_sk.apexX - sinY * 0.85f;
                const float py = g_sk.apexY + 0.40f;
                const float pz = g_sk.apexZ - cosY * 0.85f;
                callGuest(rdram, ctx, runtime, kFnMoveMotion, g_sk.partner);
                setObjPosAndYaw(rdram, ctx, runtime, g_sk.partner, px, py, pz, g_sk.tossYaw);
            }
            setObjPosAndYaw(rdram, ctx, runtime, g_sk.targetEnemy,
                            g_sk.apexX, g_sk.apexY, g_sk.apexZ,
                            wrapAngle(g_sk.tossYaw + kPi), -0.45f, 0.0f, true);

            if (g_sk.phaseTicks >= kSkySpikeHitstopTicks) {
                godhand::ps3::ttyLog("[GH-COOP][SKYSPIKE] MidairHitstop -> SpikeFall");
                g_sk.phase      = SkySpikePhase::SpikeFall;
                g_sk.phaseTicks = 0.0f;
                playSfx(rdram, ctx, runtime, 0u, 0x16u, g_sk.partner);
            }
            break;
        }

        case SkySpikePhase::SpikeFall: {
            const float t = std::clamp(g_sk.phaseTicks / kSkySpikeSpikeFallTicks, 0.0f, 1.0f);
            // Violent accelerating downward meteor spike (t^1.5) straight to floorY
            const float drop = t * std::sqrt(t);
            const float curEy = g_sk.apexY + (g_sk.groundY - g_sk.apexY) * drop;
            setObjPosAndYaw(rdram, ctx, runtime, g_sk.targetEnemy,
                            g_sk.apexX, curEy, g_sk.apexZ,
                            wrapAngle(g_sk.tossYaw + kPi), 0.75f * t, 0.0f, true);

            if (g_sk.partner != 0u) {
                const float sinY = std::sin(g_sk.tossYaw);
                const float cosY = std::cos(g_sk.tossYaw);
                const float px = g_sk.apexX - sinY * (0.85f + 0.45f * t);
                const float py = (g_sk.apexY + 0.40f) + (g_sk.groundY - (g_sk.apexY + 0.40f)) * (t * t);
                const float pz = g_sk.apexZ - cosY * (0.85f + 0.45f * t);
                callGuest(rdram, ctx, runtime, kFnMoveMotion, g_sk.partner);
                setObjPosAndYaw(rdram, ctx, runtime, g_sk.partner, px, py, pz, g_sk.tossYaw);
            }

            if (g_sk.phaseTicks >= kSkySpikeSpikeFallTicks) {
                detonateSkySpikeGroundSlam(rdram, ctx, runtime, true);
            }
            break;
        }

        case SkySpikePhase::SoloFall: {
            const float t = std::clamp(g_sk.phaseTicks / kSkySpikeSoloFallTicks, 0.0f, 1.0f);
            // Natural gravity drop: y(t) = apex - height * t^2
            const float curEy = g_sk.apexY + (g_sk.groundY - g_sk.apexY) * (t * t);
            setObjPosAndYaw(rdram, ctx, runtime, g_sk.targetEnemy,
                            g_sk.apexX, curEy, g_sk.apexZ,
                            wrapAngle(g_sk.tossYaw + kPi), -0.45f * (1.0f - t), 0.0f, true);

            if (g_sk.phaseTicks >= kSkySpikeSoloFallTicks) {
                detonateSkySpikeGroundSlam(rdram, ctx, runtime, false);
            }
            break;
        }

        case SkySpikePhase::Recover: {
            if (!g_sk.activatorReleased && g_sk.activator != 0u) {
                restorePlayerToNormalControl(rdram, ctx, runtime, g_sk.activator, g_sk.savedAct5A0);
                g_sk.activatorReleased = true;
            }
            if (g_sk.isDuo && g_sk.partner != 0u) {
                callGuest(rdram, ctx, runtime, kFnMoveMotion, g_sk.partner);
                float px = 0.0f, py = 0.0f, pz = 0.0f;
                if (getObjPos(rdram, g_sk.partner, px, py, pz))
                    setObjPosAndYaw(rdram, ctx, runtime, g_sk.partner, px, g_sk.groundY, pz, g_sk.tossYaw);
            }
            if (g_sk.phaseTicks >= 6.0f)
                stopBothPadsRumble();
            if (g_sk.phaseTicks >= kSkySpikeRecoverTicks)
                abortSkySpikeClean(rdram, ctx, runtime, "completed");
            break;
        }

        case SkySpikePhase::Idle:
        default:
            break;
        }
    }

} // namespace

// =============================================================================
// Public C Interface (Phase 2 Integration Hooks)
// =============================================================================
extern "C" {

uint8_t ps3_coop_slingshot_is_active(void) noexcept
{
    return (g_ss.phase != SlingshotPhase::Idle || g_sk.phase != SkySpikePhase::Idle) ? 1u : 0u;
}

uint8_t ps3_coop_slingshot_is_available(const uint8_t *rdram) noexcept
{
    if (!rdram || !ps3_coop_is_active())
        return 0u;
    const uint32_t curPl = rdU32(rdram, kAddrPlayerPtr);
    return getCurrentPlayerOrbCount(rdram) > 0u && checkPlayersProximityAndReady(rdram, curPl) ? 1u : 0u;
}

uint8_t ps3_coop_slingshot_should_override_move(uint32_t objAddr) noexcept
{
    if (objAddr == 0u)
        return 0u;
    if (g_ss.phase != SlingshotPhase::Idle) {
        if (objAddr == g_ss.thrown)
            return 1u;
        if (objAddr == g_ss.thrower && !g_ss.throwerReleased)
            return 1u;
    }
    if (g_sk.phase != SkySpikePhase::Idle) {
        if (objAddr == g_sk.targetEnemy && g_sk.phase != SkySpikePhase::Recover)
            return 1u;
        if (objAddr == g_sk.activator && !g_sk.activatorReleased)
            return 1u;
        if (g_sk.isDuo && objAddr == g_sk.partner)
            return 1u;
    }
    return 0u;
}

void ps3_coop_slingshot_reset(uint8_t *rdram) noexcept
{
    g_confirm = {};
    abortSlingshotClean(rdram, nullptr, nullptr, "reset");
    abortSkySpikeClean(rdram, nullptr, nullptr, "reset");
}

// 0x123B2C tests the first orb as a boolean before entering state 0x2B.
// This leaf may be called without setting ctx->pc. Change only the result
// at this call site, leaving both inventories and the real orb count intact.
void ps3_coop_slingshot_hook_rouletteOpenGate(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                             Ps3CoopSlingshotGuestFn origFn)
{
    origFn(rdram, ctx, runtime);
    if (!rdram || !ctx || GPR_U32(ctx, 31) != 0x00123B34u || !isWorldLiveForSlingshot(rdram))
        return;
    const uint32_t pl = rdU32(rdram, kAddrPlayerPtr);
    if (!isMainPlayer(rdram, pl))
        return;
    if (!ps3_coop_is_active() || !ps3_coop_get_p2_ptr()) {
        // In 1P mode, keep retail orb gate behavior except block reopening while Sky Spike is active
        if (ps3_coop_slingshot_is_active())
            SET_GPR_U32(ctx, 2, 0u);
        return;
    }
    const uint32_t other = pl == ps3_coop_get_p1_ptr() ? ps3_coop_get_p2_ptr() : ps3_coop_get_p1_ptr();
    // Only one player can enter the shared cockpit even on simultaneous R1.
    const bool busy = ps3_coop_slingshot_is_active() || rdU8(rdram, pl + 0x2F5u) == 0x2Bu ||
                      (isMainPlayer(rdram, other) && rdU8(rdram, other + 0x2F5u) == 0x2Bu);
    SET_GPR_U32(ctx, 2, busy ? 0u : 1u);
    wrU8(rdram, pl + 0x624u, 0u);
}

void ps3_coop_slingshot_hook_setCommandList(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                            Ps3CoopSlingshotGuestFn origFn)
{
    if (rdram && ctx && ctx->pc == 0x001F7900u && GPR_U32(ctx, 31) == 0x00125F04u &&
        isWorldLiveForSlingshot(rdram))
    {
        const uint32_t entries = GPR_U32(ctx, 7);
        uint32_t count = GPR_U32(ctx, 8);
        g_confirm = {};
        const bool isCoop2p = ps3_coop_is_active() && ps3_coop_get_p2_ptr() != 0u;
        const uint32_t needed = isCoop2p ? 2u : 1u;
        if (count + needed <= kMaxWheelEntries && validRange(entries, (count + needed) * 12u)) {
            const uint32_t curPl = rdU32(rdram, kAddrPlayerPtr);
            const bool empty = getCurrentPlayerOrbCount(rdram) == 0u;
            uint32_t rowSs = kMaxWheelEntries;
            uint32_t rowSk = kMaxWheelEntries;
            for (uint32_t i = 0; i < count; ++i) {
                if (empty)
                    wrU8(rdram, entries + i * 12u + 8u, 1u);
                const uint16_t rid = rdU16(rdram, entries + i * 12u + 4u);
                if (rid == kPs3CoopSlingshotReelId)
                    rowSs = i;
                else if (rid == kPs3CoopSkySpikeReelId)
                    rowSk = i;
            }
            if (isCoop2p) {
                if (rowSs == kMaxWheelEntries)
                    rowSs = count++;
                ensureSlingshotTim2InRdram(rdram);
                const uint32_t dstSs = entries + rowSs * 12u;
                wrU32(rdram, dstSs, kSlingshotTm2Addr);
                wrU32(rdram, dstSs + 4u, kPs3CoopSlingshotReelId);
                wrU32(rdram, dstSs + 8u, ps3_coop_slingshot_is_available(rdram) ? 0u : 1u);
            }
            // SKY SPIKE is available in BOTH 1P and 2P whenever activator has >= 1 orb and enemy within grab range!
            if (rowSk == kMaxWheelEntries)
                rowSk = count++;
            ensureSkySpikeTim2InRdram(rdram);
            const uint32_t dstSk = entries + rowSk * 12u;
            const bool skAvail = !empty && checkSkySpikeReady(rdram, curPl);
            wrU32(rdram, dstSk, kSkySpikeTm2Addr);
            wrU32(rdram, dstSk + 4u, kPs3CoopSkySpikeReelId);
            wrU32(rdram, dstSk + 8u, skAvail ? 0u : 1u);
            SET_GPR_U32(ctx, 8, count);
        }
    }
    origFn(rdram, ctx, runtime);
}

void ps3_coop_slingshot_update_wheel(uint8_t *rdram, uint32_t wheel) noexcept
{
    if (!rdram || !validRange(wheel, 0x424u) ||
        wheel != rdU32(rdram, kAddrCockpitPtr) + kCockRouletteOff)
        return;
    const uint16_t state = rdU16(rdram, wheel + 0x41Eu);
    if (state == 3u || (state == 4u && g_confirm.expired)) // wait for owner dispatch
        return;
    g_confirm = {};
    const uint32_t count = rdU16(rdram, wheel + 0x3B2u);
    if (count == 0u || count > kMaxWheelEntries || state > 2u)
        return;
    const uint32_t pl = rdU32(rdram, kAddrPlayerPtr);
    if (!isMainPlayer(rdram, pl))
        return;
    const uint32_t ent = rdU32(rdram, pl + 0x165Cu);
    if (!isLinkedWheel(rdram, pl, ent))
        return;
    const uint32_t flags = rdU32(rdram, wheel + 0x90u);
    if (state == 0u && (flags & 0x40000000u)) {
        // A prior close/timeout must not be inherited by a fresh open.
        wrU32(rdram, wheel + 0x90u, flags & ~0x30000000u);
        wrU32(rdram, ent + 0x2Cu, 0x1Fu);
    }
    const bool empty   = getCurrentPlayerOrbCount(rdram) == 0u;
    const bool ssAvail = !empty && checkPlayersProximityAndReady(rdram, pl);
    const bool skAvail = !empty && checkSkySpikeReady(rdram, pl);
    for (uint32_t i = 0; i < count; ++i) {
        const uint16_t rid = rdU16(rdram, wheel + 0x36Cu + 2u * i);
        if (rid == kPs3CoopSlingshotReelId)
            wrU8(rdram, wheel + 0x3FAu + i, ssAvail ? 0u : 1u);
        else if (rid == kPs3CoopSkySpikeReelId)
            wrU8(rdram, wheel + 0x3FAu + i, skAvail ? 0u : 1u);
        else if (empty)
            wrU8(rdram, wheel + 0x3FAu + i, 1u);
    }
    if (state != 2u || (flags & 0x20000000u))
        return;

    // 0x145894 scrolls before 0x145CAC tests cursor+1, wrapping at count.
    // The owner's remapped confirm edge at 0x145CF0 uses bits 35/33.
    const uint64_t edge = ps3::le_load_u64(rdram + kAddrPadActionEdge);
    const uint64_t mask = (rdU32(rdram, kAddrControlLayout) ? 0xA000ull : 0x8000ull) << 20;
    const bool scroll = (edge & (0xC040ull << 34)) != 0u;
    const uint32_t row = (rdU16(rdram, wheel + 0x422u) + (scroll ? 2u : 1u)) % count;
    const uint16_t curReel = rdU16(rdram, wheel + 0x36Cu + 2u * row);
    const bool isCustom = (curReel == kPs3CoopSlingshotReelId || curReel == kPs3CoopSkySpikeReelId);
    const bool curAvail = (curReel == kPs3CoopSlingshotReelId) ? ssAvail
                        : (curReel == kPs3CoopSkySpikeReelId)  ? skAvail : false;
    if ((flags & 0x10000000u) && (isCustom || empty)) {
        // Request a clean cancel on the next owner dispatch. Even an entirely
        // disabled wheel must close when the player's master timer expires.
        wrU32(rdram, wheel + 0x90u, (flags & ~0x10000000u) | 0x20000000u);
        g_confirm = {pl, ent, curReel, true};
    } else if (isCustom && curAvail && (edge & mask) != 0u) {
        g_confirm = {pl, ent, curReel, false};
    }
}

// -----------------------------------------------------------------------------
// Hook 2: func_00125F38 (0x00125F38 — cPl Roulette selection dispatch)
//   Signature: (a0=cPl00*)
//   When ent = *(a0+0x165C) has selected reelId *(ent+0x2C) == 32 (Human Slingshot)
//   or 33 (Sky Spike), intercepts before the retail 0..30 jump table, deducts 1 Orb,
//   restores normal world time-scale/sound/camera, and launches the custom move!
// -----------------------------------------------------------------------------
void ps3_coop_slingshot_hook_rouletteDispatch(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                              Ps3CoopSlingshotGuestFn origFn)
{
    if (!ctx || ctx->pc != 0x00125F38u || !rdram) {
        origFn(rdram, ctx, runtime);
        return;
    }

    const uint32_t pl = GPR_U32(ctx, 4);
    if (!validRange(pl, 0x1660u)) {
        origFn(rdram, ctx, runtime);
        return;
    }

    const uint32_t ent = rdU32(rdram, pl + 0x165Cu);
    if (!validRange(ent, 0x38u)) {
        origFn(rdram, ctx, runtime);
        return;
    }

    // 0x1F7190 writes the result and marks +0x36 done. TimedButton_tick
    // can already have decremented +0x32 from 2 to 1 before dispatch.
    const bool sameWheel = g_confirm.player == pl && g_confirm.entry == ent;
    const bool expired   = sameWheel && g_confirm.expired;
    const uint32_t selId = rdU32(rdram, ent + 0x2Cu);
    const bool isSs      = (selId == kPs3CoopSlingshotReelId);
    const bool isSk      = (selId == kPs3CoopSkySpikeReelId);
    const bool selected  = rdU8(rdram, ent + 0x36u) == 1u && (isSs || isSk);
    if (pl != rdU32(rdram, kAddrPlayerPtr) || !isLinkedWheel(rdram, pl, ent) || (!selected && !expired)) {
        origFn(rdram, ctx, runtime);
        return;
    }
    const uint16_t confirmedReel = g_confirm.reelId;
    g_confirm = {};
    const uint32_t orbs = getCurrentPlayerOrbCount(rdram);
    const bool confirmedMatch = sameWheel && !expired && (confirmedReel == selId);
    const bool okToStart = selected && confirmedMatch && orbs != 0u &&
                           rdU8(rdram, pl + 0x2F5u) == 0x2Bu &&
                           (isSs ? checkPlayersProximityAndReady(rdram, pl)
                                 : checkSkySpikeReady(rdram, pl));

    // Clean up Roulette wheel link, Roulette slow-mo, motion camera & sound identically to retail
    callGuest(rdram, ctx, runtime, kFnPlClearRouletteLink, pl);
    callGuest(rdram, ctx, runtime, kFnPlClearMotionCam, pl, 1u, 0u);
    callGuest(rdram, ctx, runtime, kFnPlClearTarget640, pl);
    callGuestF1(rdram, ctx, runtime, kFnEmManageSetTimeScale, kAddrEmManage, 1.0f);
    callGuestF1(rdram, ctx, runtime, kFnPlSetMotionStep, pl, 1.0f);
    wrF32(rdram, pl + 0x5A8u, 1.0f);
    wrU32(rdram, pl + 0x15F4u, rdU32(rdram, pl + 0x15F4u) & ~0x00800000u);
    wrU32(rdram, pl + 0x165Cu, 0u);
    closeRoulette(rdram, pl);

    bool started = false;
    if (okToStart) {
        started = isSs ? startHumanSlingshot(rdram, ctx, runtime, pl)
                       : startSkySpike(rdram, ctx, runtime, pl);
    }
    if (started) {
        // Deduct 1 Roulette Orb from the activating player's currently bound cCoreSave!
        callGuest(rdram, ctx, runtime, kFnUseGodItem, kAddrCoreSaveWrapper);
    } else {
        // Safe fallback: return activating player cleanly to neutral idle without spending an orb
        if (rdU8(rdram, pl + 0x2F4u) == 0u && rdU8(rdram, pl + 0x2F5u) == 0x2Bu && rdS16(rdram, pl + 0x54Au) > 0)
            wrU32(rdram, pl + 0x2F4u, 0u);
        godhand::ps3::ttyLog("[GH-COOP][ROULETTE] Confirm aborted safely (reel=%u orbs=%u)", selId, orbs);
    }

    // Return directly to caller (skipping retail 0..30 jump table)
    ctx->pc = GPR_U32(ctx, 31);
}

// -----------------------------------------------------------------------------
// Per-frame Human Slingshot & Sky Spike Choreography Watchdog
// -----------------------------------------------------------------------------
void ps3_coop_slingshot_on_frame(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
{
    if (g_ss.phase != SlingshotPhase::Idle) {
        if (++g_ss.totalFrames >= kMaxSlingshotFrames) {
            abortSlingshotClean(rdram, ctx, runtime, "frame failsafe");
        } else if (!rdram || !ps3_coop_is_active() || !isWorldLiveForSlingshot(rdram)) {
            abortSlingshotClean(rdram, ctx, runtime, "world/cutscene/coop ended");
        } else if (rdU16(rdram, kAddrCurRoomId) != g_ss.startRoomId) {
            abortSlingshotClean(rdram, ctx, runtime, "room changed");
        } else {
            const uint32_t p1 = ps3_coop_get_p1_ptr();
            const uint32_t p2 = ps3_coop_get_p2_ptr();
            if ((g_ss.thrower != p1 && g_ss.thrower != p2) || (g_ss.thrown != p1 && g_ss.thrown != p2) ||
                !validRange(g_ss.thrower, 0x1600u) || !validRange(g_ss.thrown, 0x1600u) ||
                rdS16(rdram, g_ss.thrower + 0x54Au) <= 0 || rdS16(rdram, g_ss.thrown + 0x54Au) <= 0)
            {
                abortSlingshotClean(rdram, ctx, runtime, "player invalid/dead");
            }
        }
    }

    if (g_sk.phase != SkySpikePhase::Idle) {
        if (++g_sk.totalFrames >= kMaxSkySpikeFrames) {
            abortSkySpikeClean(rdram, ctx, runtime, "frame failsafe");
        } else if (!rdram || !isWorldLiveForSlingshot(rdram)) {
            abortSkySpikeClean(rdram, ctx, runtime, "world/cutscene ended");
        } else if (rdU16(rdram, kAddrCurRoomId) != g_sk.startRoomId) {
            abortSkySpikeClean(rdram, ctx, runtime, "room changed");
        } else if (!isMainPlayer(rdram, g_sk.activator) || rdS16(rdram, g_sk.activator + 0x54Au) <= 0) {
            abortSkySpikeClean(rdram, ctx, runtime, "activator invalid/dead");
        } else if (g_sk.isDuo && (!isMainPlayer(rdram, g_sk.partner) || rdS16(rdram, g_sk.partner + 0x54Au) <= 0)) {
            abortSkySpikeClean(rdram, ctx, runtime, "partner invalid/dead");
        } else if (g_sk.phase != SkySpikePhase::Recover && !isAliveHostileEnemy(rdram, g_sk.targetEnemy)) {
            abortSkySpikeClean(rdram, ctx, runtime, "target enemy gone/dead");
        }
    }
}

void ps3_coop_slingshot_tick(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
{
    if (g_sk.phase != SkySpikePhase::Idle) {
        tickSkySpike(rdram, ctx, runtime);
        return;
    }
    if (g_ss.phase == SlingshotPhase::Idle)
        return;
    if (!isWorldLiveForSlingshot(rdram) || rdU16(rdram, kAddrCurRoomId) != g_ss.startRoomId) {
        abortSlingshotClean(rdram, ctx, runtime, "transition before MoveObj");
        return;
    }
    const float dt = getLogicalDt(rdram);
    g_ss.phaseTicks += dt;

    // Keep both active participants invulnerable throughout the move
    if (!g_ss.throwerReleased)
        wrF32(rdram, g_ss.thrower + 0x54Cu, 30.0f);
    wrF32(rdram, g_ss.thrown + 0x54Cu, 30.0f);

    switch (g_ss.phase) {
    // =========================================================================
    // PHASE 1: Grab / Leap into Grip (14 logical ticks @ 30Hz, em04 0x1AA0 / 0x1AA8)
    //   Thrower moves smoothly to midpoint on floorY; Partner leaps from the exact
    //   Mr. Gold/Silver grab offset (+0.0902, 0, +1.8281) in to lock ankles into
    //   Thrower's waiting hands (matching func_0022C3F8 / func_0022CBC8)!
    // =========================================================================
    case SlingshotPhase::PullIn: {
        const float t = std::clamp(g_ss.phaseTicks / kPhase1GrabTicks, 0.0f, 1.0f);
        const float s = t * t * (3.0f - 2.0f * t);

        const float sinA = std::sin(g_ss.spinAngle);
        const float cosA = std::cos(g_ss.spinAngle);

        // Thrower plants at midpoint; Partner closes smoothly from start -> grab offset -> shared pivot
        const float curTx = g_ss.throwerStartX + (g_ss.midX - g_ss.throwerStartX) * s;
        const float curTy = g_ss.throwerStartY + (g_ss.midY - g_ss.throwerStartY) * s;
        const float curTz = g_ss.throwerStartZ + (g_ss.midZ - g_ss.throwerStartZ) * s;

        // During first 40%, align to exact Mr. Gold/Silver grab distance (1.8281m);
        // during final 60%, Partner's leap brings their ankles right into Thrower's hands at (midX, midY, midZ).
        const float grabX = g_ss.midX + cosA * kGrabStartDistX + sinA * kGrabStartDistZ;
        const float grabZ = g_ss.midZ - sinA * kGrabStartDistX + cosA * kGrabStartDistZ;
        float curPx = g_ss.thrownStartX;
        float curPy = g_ss.midY;
        float curPz = g_ss.thrownStartZ;
        if (t < 0.40f) {
            const float u = t / 0.40f;
            const float su = u * u * (3.0f - 2.0f * u);
            curPx = g_ss.thrownStartX + (grabX - g_ss.thrownStartX) * su;
            curPy = g_ss.thrownStartY + (g_ss.midY - g_ss.thrownStartY) * su;
            curPz = g_ss.thrownStartZ + (grabZ - g_ss.thrownStartZ) * su;
        } else {
            const float u = (t - 0.40f) / 0.60f;
            const float su = u * u * (3.0f - 2.0f * u);
            curPx = grabX + (g_ss.midX - grabX) * su;
            curPy = g_ss.midY;
            curPz = grabZ + (g_ss.midZ - grabZ) * su;
        }

        const float yawThrower = g_ss.spinAngle;
        const float yawThrown  = wrapAngle(g_ss.spinAngle + kPi);
        callGuest(rdram, ctx, runtime, kFnMoveMotion, g_ss.thrower);
        callGuest(rdram, ctx, runtime, kFnMoveMotion, g_ss.thrown);
        setObjPosAndYaw(rdram, ctx, runtime, g_ss.thrower, curTx, curTy, curTz, yawThrower);
        setObjPosAndYaw(rdram, ctx, runtime, g_ss.thrown,  curPx, curPy, curPz, yawThrown);

        if (g_ss.phaseTicks >= kPhase1GrabTicks) {
            logPhaseTransition(SlingshotPhase::PullIn, SlingshotPhase::SwingPull);
            g_ss.phase      = SlingshotPhase::SwingPull;
            g_ss.phaseTicks = 0.0f;
            // Transition into real Mr. Gold & Mr. Silver linked Pull/Hoist (0x1AB0 / 0x1AB8)!
            // Both entities share the exact same world pivot (midX, midY, midZ) while Partner's
            // bone tracks orbit horizontally around Thrower's hands!
            playRetargetedDuoMotion(rdram, ctx, runtime, g_ss.thrower, CoopDuoMotId::ThrowerPull, true,
                                    kMotSpinWhirl, kSeqSpinWhirl, 2u, "SS-Pull-Thrower");
            playRetargetedDuoMotion(rdram, ctx, runtime, g_ss.thrown,  CoopDuoMotId::PartnerPull, false,
                                    kMotSpinWhirl, kSeqSpinWhirl, 2u, "SS-Pull-Thrown");
            playSfx(rdram, ctx, runtime, 0u, 0x0Eu, g_ss.thrower);
            triggerBothPadsRumble(0u, 140u);
        }
        break;
    }

    // =========================================================================
    // PHASE 2: Linked Swing-Pull (18 logical ticks @ 30Hz, em04 0x1AB0 / 0x1AB8)
    //   Thrower hoists Partner horizontal by the ankles and whips through the first
    //   full 360-degree revolution. Thrower's yaw advances by -2*pi across 18f
    //   while Partner stays at fixed yaw (0x1AB8's b0 pelvis orbits 360 deg around
    //   the shared pivot in sync with Thrower's hands!).
    // =========================================================================
    case SlingshotPhase::SwingPull: {
        const float t = std::clamp(g_ss.phaseTicks / kPhase2PullTicks, 0.0f, 1.0f);
        // 0x1AB0 rotates Thrower's yaw -2*pi across 18 ticks while 0x1AB8 orbits Partner around the same pivot
        const float throwerYawNow = wrapAngle(g_ss.spinAngle - kTwoPi * t);
        const float partnerYawNow = g_ss.spinAngle;

        callGuest(rdram, ctx, runtime, kFnMoveMotion, g_ss.thrower);
        callGuest(rdram, ctx, runtime, kFnMoveMotion, g_ss.thrown);
        setObjPosAndYaw(rdram, ctx, runtime, g_ss.thrower, g_ss.midX, g_ss.midY, g_ss.midZ, throwerYawNow, 0.0f, 0.0f);
        setObjPosAndYaw(rdram, ctx, runtime, g_ss.thrown,  g_ss.midX, g_ss.midY, g_ss.midZ, partnerYawNow, 0.0f, 0.0f);

        if (g_ss.phaseTicks >= kPhase2PullTicks) {
            logPhaseTransition(SlingshotPhase::SwingPull, SlingshotPhase::SpinUp);
            g_ss.phase           = SlingshotPhase::SpinUp;
            g_ss.phaseTicks      = 0.0f;
            g_ss.spinHitCooldown = 0.0f;
            g_ss.spinSfxCooldown = 0.0f;
            // Transition into REAL Mr. Gold & Mr. Silver linked Spin Loop (0x1AC0 / 0x1AC8)!
            // Both entities share (midX, midY, midZ) AND identical yaw = g_ss.spinAngle so
            // Thrower's hands stay locked onto Partner's ankles as both whip faster & faster!
            playRetargetedDuoMotion(rdram, ctx, runtime, g_ss.thrower, CoopDuoMotId::ThrowerSpin, true,
                                    kMotSpinWhirl, kSeqSpinWhirl, 2u, "SS-SpinUp-Thrower");
            playRetargetedDuoMotion(rdram, ctx, runtime, g_ss.thrown,  CoopDuoMotId::PartnerSpin, false,
                                    kMotSpinWhirl, kSeqSpinWhirl, 2u, "SS-SpinUp-Thrown");
            playSfx(rdram, ctx, runtime, 0u, 0x0Eu, g_ss.thrower);
        }
        break;
    }

    // =========================================================================
    // PHASE 3: Accelerating Linked Spin-Up (28 logical ticks @ 30Hz, em04 0x1AC0 / 0x1AC8)
    //   Exact Mr. Gold & Mr. Silver spin loop: Thrower and Partner share the exact
    //   pivot (midX, midY, midZ) and identical yaw `g_ss.spinAngle`, ramping speed
    //   from 1.0x -> 2.0x (matching 0x22C938..0x22C988) while clipping nearby enemies!
    // =========================================================================
    case SlingshotPhase::SpinUp: {
        const float t = std::clamp(g_ss.phaseTicks / kPhase3SpinUpTicks, 0.0f, 1.0f);
        const float speedScale = 1.0f + 1.0f * t; // 1.0x -> 2.0x (matches retail 0x22C950)
        const float omega = kSpinStartOmega + (kSpinEndOmega - kSpinStartOmega) * t;
        // Negative yaw direction matches Capcom's em04 b-1 ch4 (-2*pi per 18f)
        g_ss.spinAngle = wrapAngle(g_ss.spinAngle - omega * dt);

        // Sync motion playback speed with spin velocity (1.0x -> 2.0x)
        callGuestF1(rdram, ctx, runtime, kFnPlSetMotionStep, g_ss.thrower, speedScale);
        callGuestF1(rdram, ctx, runtime, kFnPlSetMotionStep, g_ss.thrown,  speedScale);

        callGuest(rdram, ctx, runtime, kFnMoveMotion, g_ss.thrower);
        callGuest(rdram, ctx, runtime, kFnMoveMotion, g_ss.thrown);
        // CRITICAL: Both Thrower & Partner share the EXACT world pivot & yaw so
        // Thrower's hands (local ~0,1.03,0.12) stay locked onto Partner's ankles (local ~0,1.22,0.16)
        // while Partner's torso/head whip horizontally outward at local Z = -0.90..-1.33m!
        setObjPosAndYaw(rdram, ctx, runtime, g_ss.thrower, g_ss.midX, g_ss.midY, g_ss.midZ, g_ss.spinAngle, 0.0f, 0.0f);
        setObjPosAndYaw(rdram, ctx, runtime, g_ss.thrown,  g_ss.midX, g_ss.midY, g_ss.midZ, g_ss.spinAngle, 0.0f, 0.0f);

        // Partner's swept body position (for spin-clip hit FX) is ~1.1m behind spinAngle
        const float px = g_ss.midX - std::sin(g_ss.spinAngle) * 1.10f;
        const float py = g_ss.midY + 1.15f;
        const float pz = g_ss.midZ - std::cos(g_ss.spinAngle) * 1.10f;

        // Escalating controller rumble
        const uint8_t rumbleLarge = static_cast<uint8_t>(std::clamp(static_cast<int>(90.0f + 160.0f * t), 90, 250));
        triggerBothPadsRumble((t > 0.55f) ? 1u : 0u, rumbleLarge);

        // Periodic whoosh SFX during spin
        g_ss.spinSfxCooldown -= dt;
        if (g_ss.spinSfxCooldown <= 0.0f) {
            playSfx(rdram, ctx, runtime, 0u, 0x0Eu, g_ss.thrown);
            g_ss.spinSfxCooldown = std::max(4.5f, 10.0f - 5.5f * t);
        }

        // Clip any enemy who gets caught inside the spin radius
        g_ss.spinHitCooldown -= dt;
        if (g_ss.spinHitCooldown <= 0.0f) {
            const float hitR2 = kSpinHitRadius * kSpinHitRadius;
            bool clippedAny = false;
            forEachObj(rdram, [&](uint32_t em) noexcept -> bool {
                if (!isAliveHostileEnemy(rdram, em))
                    return true;
                float ex = 0.0f, ey = 0.0f, ez = 0.0f;
                if (!getObjPos(rdram, em, ex, ey, ez))
                    return true;
                const float dx = ex - g_ss.midX;
                const float dy = ey - g_ss.midY;
                const float dz = ez - g_ss.midZ;
                if (dx * dx + dz * dz <= hitR2 && std::fabs(dy) <= 2.4f) {
                    if (applyDamageToEnemy(rdram, em, g_ss.thrower, kSpinClipDamage, 0x04,
                                           dx, 0.15f, dz, px, py, pz))
                    {
                        clippedAny = true;
                    }
                }
                return true;
            });
            if (clippedAny) {
                playSfx(rdram, ctx, runtime, 0u, 0x10u, g_ss.thrown);
                g_ss.spinHitCooldown = 8.0f;
            }
        }

        // Transition to Phase 4 (Throw Release 0x1AD0 + Homing Missile Flight 0x1AE0!)
        if (g_ss.phaseTicks >= kPhase3SpinUpTicks) {
            g_ss.targetEnemy = findClosestAliveEnemy(rdram, g_ss.midX, g_ss.midY, g_ss.midZ, kTargetSearchMaxDist);

            float launchDirX = std::sin(g_ss.spinAngle);
            float launchDirY = 0.0f;
            float launchDirZ = std::cos(g_ss.spinAngle);

            if (g_ss.targetEnemy != 0u) {
                float ex = 0.0f, ey = 0.0f, ez = 0.0f;
                if (getObjPos(rdram, g_ss.targetEnemy, ex, ey, ez)) {
                    const float dx = ex - g_ss.midX;
                    const float dy = (ey + 0.85f) - (g_ss.midY + 0.85f);
                    const float dz = ez - g_ss.midZ;
                    const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
                    if (len > 1e-3f) {
                        launchDirX = dx / len;
                        launchDirY = std::clamp(dy / len, -0.35f, 0.35f);
                        launchDirZ = dz / len;
                    }
                }
            }

            const float launchYaw = std::atan2(launchDirX, launchDirZ);
            // Reset playback speed to 1.0x and switch to REAL Mr. Gold/Silver release (0x1AD0)
            // & flying torpedo missile (0x1AE0)!
            callGuestF1(rdram, ctx, runtime, kFnPlSetMotionStep, g_ss.thrower, 1.0f);
            callGuestF1(rdram, ctx, runtime, kFnPlSetMotionStep, g_ss.thrown,  1.0f);
            // Retail func_0022C3F8 @ 0x22CAB8 turns Thrower 180 deg before playing 0x1AD0
            g_ss.throwerYaw = wrapAngle(launchYaw + kPi);
            playRetargetedDuoMotion(rdram, ctx, runtime, g_ss.thrower, CoopDuoMotId::ThrowerRelease, true,
                                    kMotThrowFollow, kSeqThrowFollow, 2u, "SS-Release-Thrower");
            playRetargetedDuoMotion(rdram, ctx, runtime, g_ss.thrown,  CoopDuoMotId::PartnerFly, false,
                                    kMotFlyingTorpedo, kSeqFlyingTorpedo, 2u, "SS-Fly-Thrown");
            callGuest(rdram, ctx, runtime, kFnMoveMotion, g_ss.thrower);
            callGuest(rdram, ctx, runtime, kFnMoveMotion, g_ss.thrown);
            setObjPosAndYaw(rdram, ctx, runtime, g_ss.thrower, g_ss.midX, g_ss.midY, g_ss.midZ, g_ss.throwerYaw);

            // Launch Thrown Partner from just in front of Thrower at floorY (0x1AE0 has built-in b0 Y=1.04m!)
            g_ss.flightX         = g_ss.midX + launchDirX * 1.15f;
            g_ss.flightY         = g_ss.midY + 0.15f;
            g_ss.flightZ         = g_ss.midZ + launchDirZ * 1.15f;
            g_ss.dirX            = launchDirX;
            g_ss.dirY            = launchDirY;
            g_ss.dirZ            = launchDirZ;
            g_ss.thrownRollAngle = 0.0f;
            g_ss.throwerReleaseT = 0.0f;
            g_ss.throwerReleased = false;
            g_ss.impactTriggered = false;
            logPhaseTransition(SlingshotPhase::SpinUp, SlingshotPhase::Flight);
            g_ss.phase           = SlingshotPhase::Flight;
            g_ss.phaseTicks      = 0.0f;

            // Launch punch feedback
            triggerCameraShake(rdram, 0.22f, 1.1f, 0.88f, 8u);
            triggerBothPadsRumble(1u, 220u);
            playSfx(rdram, ctx, runtime, 0u, 0x16u, g_ss.thrower);
            spawnEffect(rdram, ctx, runtime, 0x0Eu, g_ss.thrower);
        }
        break;
    }

    // =========================================================================
    // PHASE 3: Throw & Homing Missile Flight (up to 24 logical ticks @ 30Hz)
    //   Thrower regains normal control after kThrowerReleaseTicks.
    //   Thrown Partner rockets horizontally toward the closest alive enemy with
    //   light homing, spinning like a torpedo, and detonates on contact/wall/timeout!
    // =========================================================================
    case SlingshotPhase::Flight: {
        // Release Thrower cleanly after short follow-through (advance follow-through animation & rebuild bones until release)
        if (!g_ss.throwerReleased) {
            callGuest(rdram, ctx, runtime, kFnMoveMotion, g_ss.thrower);
            setObjPosAndYaw(rdram, ctx, runtime, g_ss.thrower, g_ss.midX, g_ss.midY, g_ss.midZ, g_ss.throwerYaw);
            g_ss.throwerReleaseT += dt;
            if (g_ss.throwerReleaseT >= kThrowerReleaseTicks) {
                restorePlayerToNormalControl(rdram, ctx, runtime, g_ss.thrower, g_ss.savedThrower5A0);
                g_ss.throwerReleased = true;
            }
        }

        // Re-acquire if primary target died mid-flight
        if (g_ss.targetEnemy != 0u && !isAliveHostileEnemy(rdram, g_ss.targetEnemy)) {
            g_ss.targetEnemy = findClosestAliveEnemy(rdram, g_ss.flightX, g_ss.flightY, g_ss.flightZ, 12.0f);
        }

        // Light homing steering toward live target
        if (g_ss.targetEnemy != 0u) {
            float ex = 0.0f, ey = 0.0f, ez = 0.0f;
            if (getObjPos(rdram, g_ss.targetEnemy, ex, ey, ez)) {
                const float dx = ex - g_ss.flightX;
                const float dy = (ey + 0.15f) - g_ss.flightY;
                const float dz = ez - g_ss.flightZ;
                const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (len > 0.05f) {
                    const float steer = 0.22f * dt;
                    g_ss.dirX += (dx / len - g_ss.dirX) * steer;
                    g_ss.dirY += (std::clamp(dy / len, -0.45f, 0.45f) - g_ss.dirY) * steer;
                    g_ss.dirZ += (dz / len - g_ss.dirZ) * steer;
                    const float nLen = std::sqrt(g_ss.dirX * g_ss.dirX + g_ss.dirY * g_ss.dirY + g_ss.dirZ * g_ss.dirZ);
                    if (nLen > 1e-4f) {
                        g_ss.dirX /= nLen;
                        g_ss.dirY /= nLen;
                        g_ss.dirZ /= nLen;
                    }
                }
            }
        }

        const float step  = kFlightSpeedPer30Tick * dt;
        const float nextX = g_ss.flightX + g_ss.dirX * step;
        const float nextY = g_ss.flightY + g_ss.dirY * step;
        const float nextZ = g_ss.flightZ + g_ss.dirZ * step;

        // Check stage wall collision along flight segment (test at torso height +1.0m)
        float wallX = 0.0f, wallY = 0.0f, wallZ = 0.0f;
        const bool hitWall = callGuestChkLine(rdram, ctx, runtime,
                                              g_ss.flightX, g_ss.flightY + 1.0f, g_ss.flightZ,
                                              nextX,        nextY        + 1.0f, nextZ,
                                              0x7u, wallX, wallY, wallZ);
        if (hitWall) {
            // Pull back slightly from wall surface before detonating so partner never clips through geometry
            const float safeX = wallX - g_ss.dirX * 0.65f;
            const float safeY = std::max(g_ss.midY, wallY - 1.0f);
            const float safeZ = wallZ - g_ss.dirZ * 0.65f;
            detonateSlingshotImpact(rdram, ctx, runtime, safeX, safeY, safeZ, 0u);
            break;
        }

        g_ss.flightX = nextX;
        g_ss.flightY = nextY;
        g_ss.flightZ = nextZ;

        // Real Mr. Gold/Silver flying torpedo missile (0x1AE0 already holds horizontal feet-forward flying pose!)
        const float flightYaw = std::atan2(g_ss.dirX, g_ss.dirZ);
        callGuest(rdram, ctx, runtime, kFnMoveMotion, g_ss.thrown);
        setObjPosAndYaw(rdram, ctx, runtime, g_ss.thrown,
                        g_ss.flightX, g_ss.flightY, g_ss.flightZ,
                        flightYaw, 0.0f, 0.0f);

        // Check direct collision against ANY alive hostile enemy
        uint32_t collidedEnemy = 0u;
        const float impR2 = kFlightImpactRadius * kFlightImpactRadius;
        forEachObj(rdram, [&](uint32_t em) noexcept -> bool {
            if (!isAliveHostileEnemy(rdram, em))
                return true;
            float ex = 0.0f, ey = 0.0f, ez = 0.0f;
            if (!getObjPos(rdram, em, ex, ey, ez))
                return true;
            const float dx = ex - g_ss.flightX;
            const float dy = ey - g_ss.flightY;
            const float dz = ez - g_ss.flightZ;
            if (dx * dx + dz * dz <= impR2 && std::fabs(dy) <= 2.2f) {
                collidedEnemy = em;
                return false;
            }
            return true;
        });

        if (collidedEnemy != 0u || g_ss.phaseTicks >= kPhase4FlightMaxTicks) {
            detonateSlingshotImpact(rdram, ctx, runtime,
                                    g_ss.flightX, g_ss.flightY, g_ss.flightZ, collidedEnemy);
        }
        break;
    }

    // =========================================================================
    // PHASE 5: Post-Impact Recovery (14 logical ticks @ 30Hz, em04 0x1AE8)
    //   Partner plays real Mr. Gold/Silver landing flip & stand-up recovery.
    // =========================================================================
    case SlingshotPhase::ImpactRecover: {
        if (!g_ss.throwerReleased) {
            restorePlayerToNormalControl(rdram, ctx, runtime, g_ss.thrower, g_ss.savedThrower5A0);
            g_ss.throwerReleased = true;
        }
        // Keep advancing Thrown Partner's landing recovery animation & bones
        callGuest(rdram, ctx, runtime, kFnMoveMotion, g_ss.thrown);
        float rx = 0.0f, ry = 0.0f, rz = 0.0f;
        if (getObjPos(rdram, g_ss.thrown, rx, ry, rz)) {
            const float impactYaw = std::atan2(g_ss.dirX, g_ss.dirZ);
            setObjPosAndYaw(rdram, ctx, runtime, g_ss.thrown, rx, ry, rz, impactYaw, 0.0f, 0.0f);
        }
        if (g_ss.phaseTicks >= 6.0f)
            stopBothPadsRumble();

        if (g_ss.phaseTicks >= kPhase5RecoverTicks) {
            abortSlingshotClean(rdram, ctx, runtime, "completed");
        }
        break;
    }

    case SlingshotPhase::Idle:
    default:
        break;
    }
}

} // extern "C"
