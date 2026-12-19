// =============================================================================
// God Hand (SLUS-21503) Native PS3 2-Player Split-Screen Co-op Module
// =============================================================================
// Architecture highlights (100% binary-verified against retail SLUS-21503):
//   * Top half (1280x360) = P1 (Port 0), Bottom half (1280x360) = P2 (Port 1).
//   * P2 presses START during live 1P gameplay -> activates 2P mode and reloads
//     at the latest stage checkpoint (0x5CAC90 = 5, 0x747A24 |= 0x04000000).
//   * 1x shared world simulation + 1x shared skeletal animation/skinning per
//     frame; P1 kicks on parity p to SPE 0 while PPU builds P2's OT on parity
//     p^1 concurrently (zero tag aliasing, zero 384 KiB arena overflow).
//   * P2 uses built-in Gene costumes loaded straight from godhand_usa.iso
//     (_DATA.AFS) into unused EE RAM hole 0x007E0000..0x00870000 (TM3+MD only;
//     all 615 MOT/SEQ animations are byte-identical and shared with P1!).
//   * Default P2 outfit: DEVILHAND (pl05+pl06); auto-swaps to KARATE (pl07+pl08)
//     if P1 wears DEVILHAND. P2 can cycle outfits with R3 in P2 Pause menu.
//   * P2 default loadout: starts with the exact same default combos,
//     techniques, and roulettes as P1 (shared unlock pool; every new
//     chest/scroll/shop discovery unlocks for BOTH, while each player can
//     independently customize combos & roulettes in Pause/Shop!).
//   * Shared: Gold, dynamic difficulty (Lv 1-3/DIE), move/reel discoveries.
//   * Separate: HP, MaxHP, Tension/God Hand (cHeatSys), Roulette Orbs, combos,
//     Roulette wheel, shop upgrade stocks, inventory/keys/cards/Kick Me Sign,
//     status timers, vibration, hide-enemy-HP option, camera invert-X option,
//     cActionButtonManage (O prompts), cEmManage grab/sorry timers, HUD bars.
//   * Friendly fire OFF (native team-0 mask + temporary ignoreOwner for props).
//   * Double-grab lock via cPl+0x640/+0x644 check in cActionButton_set.
//   * 1-down survival: dead player's half spectates survivor with zero-cost
//     darkened RSX blit until next area/stage teleport or checkpoint respawn.
//   * Game Over only triggers when BOTH players are dead.
//   * Each player opens Roulette in their half. Cutscenes, menus, the shop,
//     map, and minigames run full-screen.
//   * Sidecar save: <mcRoot>/coop_p2.bin (vanilla PS2 memory card untouched).
// =============================================================================

#include "ps3_audio.h"
#include "ps3_azel_fix.h"
#include "ps3_coop.h"
#include "ps3_coop_slingshot.h"
#include "ps3_endian.h"
#include "ps3_godhand_hooks.h"
#include "ps3_pad.h"
#include "ps3_sixty_fps_decl.h"
#include "gs_rsx_backend.h"

#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include "runtime/ee_scheduler.h"
#include "runtime/ps2_async_vif.h"
#include "runtime/ps2_memory.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
#include <sys/file.h>
#include <sys/systime.h>
#endif

namespace
{
    // -------------------------------------------------------------------------
    // Verified SLUS-21503 EE RDRAM addresses & constants
    // -------------------------------------------------------------------------
    constexpr uint32_t kRdramSize            = 0x02000000u;
    constexpr uint32_t kSentinelRa           = 0x00100004u;

    // System / Game globals
    constexpr uint32_t kAddrFadeObj          = 0x00747470u; // classFADE (+0x10 startCol, +0x14 endCol, +0x1C status)
    constexpr uint32_t kAddrPad0Decoded      = 0x007474A0u; // stride 0x7C
    constexpr uint32_t kAddrPad1Decoded      = 0x0074751Cu;
    constexpr uint32_t kPadDecodedSize       = 0x7Cu;
    constexpr uint32_t kAddrPad0Action       = 0x00747618u; // remapped 64-bit action masks + sticks
    constexpr uint32_t kPadActionSize        = 0x90u;       // covers +0x00..+0x7B (+margin)
    constexpr uint32_t kAddrPad0ActEdge64    = 0x00747640u; // +0x28 inside kAddrPad0Action
    constexpr uint32_t kAddrParityCounter    = 0x007476B0u; // double-buffer parity (& 1)
    constexpr uint32_t kAddrDBuffDc          = 0x007476C0u; // sceGsDBuffDc (draw0 FRAME_1 @ +0x60, draw1 @ +0x1D0)
    constexpr uint32_t kAddrFrameDivider     = 0x00747A09u; // 2=30fps, 1=60fps
    constexpr uint32_t kAddrSysState24       = 0x00747A24u; // 0x8=GameOver, 0x04000000=RetryCheckpoint
    constexpr uint32_t kAddrCheckPointPos    = 0x00755880u; // func_0031C350 {pos[3], rot[3]} copied to mgr+0xB0D0
    constexpr uint32_t kCheckPointMgrPosOff  = 0x0000B0D0u;
    constexpr uint32_t kAddrTransient2C      = 0x00747A2Cu; // <0 hides HUD & SubScr
    constexpr uint32_t kAddrSysFlags30       = 0x00747A30u; // bit 0 blocks cActionButtonManage
    constexpr uint32_t kAddrDebugFlags34     = 0x00747A34u;
    constexpr uint32_t kAddrRoomJumpTblPtr   = 0x00747A44u; // RoomJmpTbl.dat loaded pointer
    constexpr uint32_t kAddrCurRoomId        = 0x00747A50u; // u16
    constexpr uint32_t kAddrNextRoomId       = 0x00747A54u; // u16
    constexpr uint32_t kAddrNextRoomJumpIdx  = 0x00747A5Au; // u8
    constexpr uint32_t kAddrSpawnPos         = 0x00747A60u; // f32[3]
    constexpr uint32_t kAddrSpawnYaw         = 0x00747A70u; // f32
    constexpr uint32_t kAddrStopFlags        = 0x00747A78u; // freeze/stop flags
    constexpr uint32_t kAddrSysFlags         = 0x00747A80u; // 0x02000000 hides HUD
    constexpr uint32_t kAddrGameFlags        = 0x00747A84u; // 0x20000000 cutscene, 0x2000 movie, 0x02000000 doorJump
    constexpr uint32_t kAddrPlayerPtr        = 0x00747A94u; // gpPlayer -> pl00*
    constexpr uint32_t kAddrJacketPtr        = 0x00747A98u; // gpJacket -> pl01*
    constexpr uint32_t kAddrChihuahuaPtr     = 0x00586A88u; // singleton pl03 (objId 0x0103) chihuahua*
    constexpr uint32_t kAddrHideModelMgr     = 0x00747B20u; // 32 x u32 hidden cScroll* list (0x80 B)
    constexpr uint32_t kAddrPlDatBufPtr      = 0x00752C38u; // pinned plXX.dat
    constexpr uint32_t kAddrObjVecPtr        = 0x00754C30u; // cVector<cObj*>*
    constexpr uint32_t kAddrScrArray         = 0x00754C38u;
    constexpr uint32_t kAddrGameObjVecPtr    = 0x00754C58u; // cVector<cGameObj*>* (used by HideModelMgr)
    constexpr uint32_t kAddrOtMgr            = 0x00754C80u; // 10 double-buffered OTs
    constexpr uint32_t kAddrTexMgr           = 0x004664A0u; // cTexMgr (double-buffered TexObj & 640 DMA tags)
    constexpr uint32_t kAddrFontMgrPtr       = 0x003C2380u; // -> cMessDrawFont (double-buffered 0x15000 B arena)
    constexpr uint32_t kAddrObjVisMgr        = 0x005FEA60u; // group bitmask @ +0x68
    constexpr uint32_t kAddrSndMgr           = 0x005FEE00u; // cSnd singleton (SeStop @ 0x2CBBA0)
    constexpr uint32_t kAddrPadWork          = 0x005E8140u; // cPadWork
    constexpr uint32_t kAddrVibGlobal        = 0x005E85F8u; // u32 vibration enable
    constexpr uint32_t kAddrSoundGlobal      = 0x0076A7A4u; // u32 sound mode
    constexpr uint32_t kAddrCGameState       = 0x005CAC90u; // u8: 0..5 (4=gameLoop, 5=roomExit/reload)
    constexpr uint32_t kAddrPauseCooldown    = 0x005CAE40u; // s16
    constexpr uint32_t kAddrActiveCamPtr     = 0x005CAFF0u; // cCamera**
    constexpr uint32_t kAddrHeatSys          = 0x005CB000u; // cHeatSys (0x18 B data, +0x18 vtbl)
    constexpr uint32_t kAddrSolidMgr         = 0x00462FC0u; // cCollisionSolidManage (+0x00 head, +0x04 count)
    constexpr uint32_t kAddrCamMgr           = 0x00463050u; // cPlCamera embedded @ +0x000 (0x530 B)
    constexpr uint32_t kAddrEspPool          = 0x0061B7C0u; // 0x400 espWork slots, stride 0x400 (TransEsp 0x2FB310)
    constexpr uint32_t kAddrEspActiveMask    = 0x0071B7C0u; // 32 x u32 MSB-first active bitmask
    constexpr uint32_t kAddrEspHideMask1     = 0x0071B840u; // 32 x u32 MSB-first skip bitmask 1
    constexpr uint32_t kAddrEspHideMask2     = 0x0071B8C0u; // 32 x u32 MSB-first skip bitmask 2
    constexpr uint32_t kAddrEmitterPool      = 0x0071B940u; // 0x100 espEmitter slots, stride 0x260 (0x300628)
    constexpr uint32_t kAddrEmitterActMask   = 0x00741940u; // 8 x u32 MSB-first active emitter bitmask
    constexpr uint32_t kAddrActiveCamClass   = 0x00464078u; // 0x01=cPlCamera, 0x04=cMot, 0x40=cParts, 0x80=cSubScr
    constexpr uint32_t kAddrCockpitPtr       = 0x003BD6E8u; // -> 0x00464080
    constexpr uint32_t kAddrSubScrPtr        = 0x003BD930u; // -> 0x00566E50
    constexpr uint32_t kAddrScenarioPtr      = 0x003C2F84u;
    constexpr uint32_t kAddrMessagePtr       = 0x003C23A4u;
    constexpr uint32_t kAddrNowLoadingFlag   = 0x003C2554u; // u8
    constexpr uint32_t kAddrScrSpritePtr     = 0x003C2FB0u;
    constexpr uint32_t kAddrActionBtnMgr     = 0x00568288u; // 16 buckets + 8 entries (0x324) + cmd-list arrays 0x5685B0..0x5686C8
    constexpr uint32_t kActionBtnMgrSize     = 0x440u;
    constexpr uint32_t kAddrCoreSaveWrapper  = 0x00569B70u; // *(u32*) == 0x005686D0
    constexpr uint32_t kAddrDoorMgr          = 0x00583EC0u; // cDoor (+0x14 roomId, +0x38 sub, +0x39 subScrSt)
    constexpr uint32_t kAddrEmManage         = 0x005864F0u;
    constexpr uint32_t kAddrAspectDiv        = 0x00586B88u; // f32 pixel aspect ratio (default 0.93333334f)
    constexpr uint32_t kAddrFilterObj        = 0x00586C00u;
    constexpr uint32_t kAddrRenderWidthU32   = 0x003C1180u;
    constexpr uint32_t kAddrRenderHeightU32  = 0x003C118Cu;

    // cCockpit sub-object offsets & sizes (verified from RTTI table)
    constexpr uint32_t kCockPlBarOff         = 0x460u;
    constexpr uint32_t kCockPlBarSize        = 0x280u;
    constexpr uint32_t kCockRaderOff         = 0x6E0u;
    constexpr uint32_t kCockRaderSize        = 0x5E0u;
    constexpr uint32_t kCockEmBarHideTransOff = 0xCC0u + 0x78u; // cCockEmBar trans hide (0x141570)
    constexpr uint32_t kCockRouletteOff          = 0xEA0u;
    constexpr uint32_t kCockRouletteHideMoveOff  = 0xEA0u + 0x77u; // checked at 0x140EF8 (cCockpit::move)
    constexpr uint32_t kCockRouletteHideTransOff = 0xEA0u + 0x78u; // checked at 0x141570 (cCockpit::trans)
    constexpr uint32_t kCockRouletteFlagOff      = 0xEA0u + 0x90u; // 0x40000000=open req, 0x20000000=close req
    constexpr uint32_t kCockRouletteStateOff     = 0xEA0u + 0x41Eu; // 0x46533E (s16)
    constexpr uint32_t kCockActBtnOff            = 0x1380u;
    constexpr uint32_t kCockActBtnSize           = 0xF0u;
    constexpr uint32_t kCockGameOverStateOff     = 0x23BCu;         // 0x46643C (u8)

    // cCamManager sub-object layout (0x00463050, verified from 0x138BE8/0x138E38)
    constexpr uint32_t kPlCameraSize         = 0x530u;
    constexpr uint32_t kPartsCameraOff       = 0x920u; // cPartsCamera (class 0x40: grabs/pummels/death)
    constexpr uint32_t kPartsCameraSize      = 0x370u;
    constexpr uint32_t kCamAreaOff           = 0xFF4u; // cCamArea controller (ticked by 0x137F38)
    constexpr uint32_t kCamAreaSize          = 0x34u;

    // Pass 64: Zero-Heap-2 low-RAM layout for CustomP1 + expanded cParts/cMesh overflow slabs!
    // Restores 100% of retail Heap 2 (0x00E3B000 = 14.23 MiB, +624 KiB recovered for BOTH solo & 2P!)
    // so heavy boss cutscenes like Mini Devils (r301) never exhaust Heap 2 inside cModel_setupModel,
    // backed by an emergency Heap 2 -> Heap 3 (+704 KiB) spillover allocator in ps3_coop_hook_heapAlloc.
    // Verified unused zeroed EE RDRAM windows:
    //   * [0x00014000..0x00040000) (176 KiB): above EE syscall mirror (0x11F80) & below ps2x::kernel_memory (0x40000)
    //   * [0x00074000..0x00100000) (560 KiB): above ps2x::kernel_memory end (0x74000) & below SLUS_215.03 ELF (0x100000)
    //   * [0x00872000..0x008A0000) (184 KiB): above P2 cam/pad/scratch & below Heap 0 (0x008A0000)
    constexpr uint32_t kAddrHeap2Struct      = 0x00754220u;
    constexpr uint32_t kAddrHeap3Struct      = 0x00754230u;
    constexpr uint32_t kHeap2Base            = 0x011C0000u;
    constexpr uint32_t kHeap2OrigSize        = 0x00E3B000u;
    constexpr uint32_t kHeap3Base            = 0x01110000u;
    constexpr uint32_t kHeap3End             = 0x011C0000u;

    // Low-RAM P2 Moveset Ping-Pong Staging [0x00002000..0x00011000) (60 KiB, 0 B Heap 2 cost!):
    // Verified unused below EE syscall mirror (0x00011F80) and cParts overflow slab (0x00014000).
    // All 8 modded plXX.dat mtb3 MOTs <= 28,392 B (fit in 28,672 B = 0x7000 slot),
    // all SEQ\0 blobs <= 768 B (fit in 2,048 B = 0x0800 slot).
    constexpr uint32_t kP2MotSlot0           = 0x00002000u; // [0x00002000..0x00009000) 28,672 B
    constexpr uint32_t kP2MotSlot1           = 0x00009000u; // [0x00009000..0x00010000) 28,672 B
    constexpr uint32_t kP2MotSlotSize        = 0x00007000u; // 28,672 B
    constexpr uint32_t kP2SeqSlot0           = 0x00010000u; // [0x00010000..0x00010800) 2,048 B
    constexpr uint32_t kP2SeqSlot1           = 0x00010800u; // [0x00010800..0x00011000) 2,048 B
    constexpr uint32_t kP2SeqSlotSize        = 0x00000800u; // 2,048 B
    constexpr uint32_t kP2MovesetEnd         = kP2SeqSlot1 + kP2SeqSlotSize;

    // Low-RAM Slab A [0x00014000..0x00040000): cParts (+200 bones) & cMesh (+40 meshes) overflow slabs
    constexpr uint32_t kAddrPartsPool        = 0x00466470u; // cParts cFixPool (elem=0x220, align=0x10, stride=0x230)
    constexpr uint32_t kAddrMeshPool         = 0x00466448u; // cMesh  cFixPool (elem=0x480, align=0x80, stride=0x500)
    constexpr uint32_t kPartsElemSize        = 0x220u;
    constexpr uint32_t kPartsAlign           = 0x10u;
    constexpr uint32_t kPartsStride          = 0x230u;      // (0x220 + 7 + 0x10) & ~0xF
    constexpr uint32_t kPartsOverflowBase    = 0x00014000u; // 200 * 0x230 = 0x1B580 [0x00014000..0x0002F580)
    constexpr uint32_t kPartsOverflowCount   = 200u;        // +200 bones (r301: 800 -> 1000 bones!)
    constexpr uint32_t kMeshElemSize         = 0x480u;
    constexpr uint32_t kMeshAlign            = 0x80u;
    constexpr uint32_t kMeshStride           = 0x500u;      // (0x480 + 7 + 0x80) & ~0x7F
    constexpr uint32_t kMeshOverflowBase     = 0x0002F600u; // 128B-aligned: 32 * 0x500 = 0xA000 [0x0002F600..0x00039600)
    constexpr uint32_t kMeshOverflowCount    = 32u;         // +32 meshes (leaves [0x39600..0x40000) for Co-op Roulette plaques)

    // Low-RAM Slab B [0x00074000..0x00100000) (560 KiB): CustomP1 TM3 + pl/el_head union + el_hands + 3x empty
    // Static Hole    [0x00872000..0x008A0000) (184 KiB): CustomP1 permanently-resident el_body_scr (188,096 B)
    constexpr uint32_t kCustomP1Tm3Base       = 0x00074000u;
    constexpr uint32_t kCustomP1Tm3Max        = 0x00031000u; // 196 KiB (custom_p1_tm3.bin = 199,936 B)
    constexpr uint32_t kCustomP1UnionBase     = 0x000A5000u;
    constexpr uint32_t kCustomP1UnionMax      = 0x00045000u; // 276 KiB (pl_scr=279,104 B vs el_head_scr=213,568 B)
    constexpr uint32_t kCustomP1HandsBase     = 0x000EA000u;
    constexpr uint32_t kCustomP1HandsMax      = 0x00013800u; //  78 KiB (el_hands+3x empty = 78,592 B, ends 0x000FD800; leaves [0xFD800..0x100000) for Co-op Duo MOT slot B)
    constexpr uint32_t kCustomP1ElBodyBase    = 0x00872000u;
    constexpr uint32_t kCustomP1ElBodyMax     = 0x0002E000u; // 184 KiB (el_body_scr = 188,096 B, ends 0x008A0000)

    static_assert(kP2MotSlot0 >= 0x00002000u, "P2 MOT slot 0 overlaps low exception/BIOS vectors");
    static_assert((kP2MotSlot0 & 0xFu) == 0u && (kP2MotSlot1 & 0xFu) == 0u, "P2 MOT slot alignment");
    static_assert(kP2MotSlot0 + kP2MotSlotSize <= kP2MotSlot1, "P2 MOT slots overlap");
    static_assert(kP2MotSlot1 + kP2MotSlotSize <= kP2SeqSlot0, "P2 MOT slot 1 overlaps SEQ slot 0");
    static_assert((kP2SeqSlot0 & 0xFu) == 0u && (kP2SeqSlot1 & 0xFu) == 0u, "P2 SEQ slot alignment");
    static_assert(kP2SeqSlot0 + kP2SeqSlotSize <= kP2SeqSlot1, "P2 SEQ slots overlap");
    static_assert(kP2MovesetEnd <= 0x00011000u, "P2 moveset staging exceeds 0x00011000 bound");
    static_assert(kP2MovesetEnd <= kPartsOverflowBase, "P2 moveset staging overlaps cParts slab");
    static_assert((kPartsOverflowBase & (kPartsAlign - 1u)) == 0u, "cParts overflow slab alignment");
    static_assert(kPartsOverflowBase + kPartsOverflowCount * kPartsStride <= kMeshOverflowBase, "cParts slab overlaps cMesh slab");
    static_assert((kMeshOverflowBase & (kMeshAlign - 1u)) == 0u, "cMesh overflow slab alignment");
    static_assert(kMeshOverflowBase + kMeshOverflowCount * kMeshStride <= 0x00040000u, "cMesh slab overlaps ps2x::kernel_memory");
    static_assert(kCustomP1Tm3Base >= 0x00074000u, "CustomP1 TM3 overlaps ps2x::kernel_memory");
    static_assert(kCustomP1Tm3Base + kCustomP1Tm3Max <= kCustomP1UnionBase, "CustomP1 TM3 overlaps union");
    static_assert(kCustomP1UnionBase + kCustomP1UnionMax <= kCustomP1HandsBase, "CustomP1 union overlaps hands");
    static_assert(kCustomP1HandsBase + kCustomP1HandsMax <= 0x00100000u, "CustomP1 hands overlaps SLUS_215.03 ELF");
    static_assert(kCustomP1ElBodyBase + kCustomP1ElBodyMax <= 0x008A0000u, "CustomP1 el_body overlaps Heap 0");

    // Unused EE RDRAM hole: 0x007E0000..0x008A0000 (768 KiB contiguous, after mcport @ 0x7C0000+0x20000)
    constexpr uint32_t kP2CostumePrimaryBase = 0x007E0000u;
    constexpr uint32_t kP2CostumePrimaryMax  = 0x00076000u; // 472 KiB (pl05=450, pl07=447, pl0e=454)
    constexpr uint32_t kP2CostumeCompBase    = 0x00856000u;
    constexpr uint32_t kP2CostumeCompMax     = 0x0001A000u; // 104 KiB (pl06=85, pl08=35, pl12=26, pl01=102)
    constexpr uint32_t kP2CamGuestAddr       = 0x00870000u; // sizeof(cPlCamera) = 0x530
    constexpr uint32_t kP2PadActionGuestAddr = 0x00871000u; // remapped P2 action pad (0x90 B)
    constexpr uint32_t kCamProbeScratchAddr  = 0x00871100u; // 3x vec4 scratch (0x30 B) for ChkLine & solid unit probes

    // Verified retail guest function VAs
    constexpr uint32_t kFnPadDecodePort      = 0x0031B560u; // (padWork, dstDecoded, portSel 1|2)
    constexpr uint32_t kFnPadRemapAction     = 0x0031AFE0u; // (padWork, dstAction, srcDecoded)
    constexpr uint32_t kFnCreateObj          = 0x0030FA98u; // (objId, arg1=0xFFFF) -> obj*
    constexpr uint32_t kFnPlReset            = 0x0012C418u; // (pl*)
    constexpr uint32_t kFnPlSetChihuahua     = 0x0012C540u; // (pl*, enable 0|1)
    constexpr uint32_t kFnPlClearRouletteLink = 0x00126770u; // (pl*) unlink pl+0x165C Roulette type-3 entry
    constexpr uint32_t kFnPlCkSubScreen      = 0x0012BAB8u; // (pl*) -> 1 if can pause
    constexpr uint32_t kFnPlGrabTick         = 0x00125F38u; // (pl*)
    constexpr uint32_t kFnSubScrEnd          = 0x0015FF10u; // (subScr*) full retail Pause/SubScr teardown
    constexpr uint32_t kFnSubScrOn           = 0x00160020u; // (subScr*, id, a2, a3)
    constexpr uint32_t kFnChkLine            = 0x00131E10u; // stage collision raycast -> 1 on hit
    constexpr uint32_t kFnCamAreaMove        = 0x00137F38u; // (cCamArea*, cPlCamera*)
    constexpr uint32_t kFnCamMove            = 0x00138600u; // (cCamera*)
    constexpr uint32_t kFnCamSetUpdate       = 0x0013B9B8u; // (cPlCamera*, copyFromActive)
    constexpr uint32_t kFnActionBtnEntReset  = 0x001F7228u; // (ent*) unlink & reset single cActionButton entry
    constexpr uint32_t kFnActionBtnResetAll  = 0x001F72C0u; // (cActionButtonManage*) rebuild bucket chain & reset 8 entries
    constexpr uint32_t kFnActionBtnMove      = 0x001F7360u; // (cActionButtonManage*) processes O/tri/stick/R1
    constexpr uint32_t kFnActionBtnHideHud   = 0x001F75B0u; // () hide cCockActButton icon for current bound HUD
    constexpr uint32_t kFnActionBtnClearNonCmd = 0x001F75D0u; // (cActionButtonManage*) drain non-command entries
    constexpr uint32_t kFnActionBtnSet       = 0x001F7858u; // (mgr, prio, icon, param, cbFn, objArg, type)
    constexpr uint32_t kFnDoorExec           = 0x002000F8u; // (cDoor*)
    constexpr uint32_t kFnFadeStart          = 0x00307208u; // (classFADE*, a1, a2, a3, startCol, endCol, dur)
    constexpr uint32_t kFnSceAtResetFlags    = 0x002C1540u; // (0x5FEA60) resets scenario area trigger flags
    constexpr uint32_t kFnScenarioMove       = 0x002C3678u; // cScenario::move (calls clearCursor 0x2C14F8)
    constexpr uint32_t kFnGameLoop           = 0x002A6690u; // cGame::gameLoop entry VA
    constexpr uint32_t kFnScenMoveObjPos     = 0x002C4440u; // (scen*, obj*, f12=x, f13=y, f14=z, f15=yaw)
    constexpr uint32_t kFnScrArrayMove       = 0x002C53C8u; // (0x754C38)
    constexpr uint32_t kFnModelGetMeshPtr    = 0x0014B6F8u; // (cModel*, idx) -> mesh node head
    constexpr uint32_t kFnHideModelMove      = 0x00307B28u; // (0x747B20) camera-to-player wall/prop occlusion
    constexpr uint32_t kFnHideModelUnhide    = 0x00308BC0u; // (0x747B20) unhide scroll walls & obj+0x5A0 bit 1
    constexpr uint32_t kFnTransClipMatSet    = 0x001538F0u; // ()
    constexpr uint32_t kFnScrSpriteDrawInit  = 0x002C54E8u; // (scrSprite*)
    constexpr uint32_t kFnMessageTrans       = 0x002AF028u; // (msg*)
    [[maybe_unused]] constexpr uint32_t kFnTransEsp           = 0x002FB310u; // ()
    constexpr uint32_t kFnCockpitTrans       = 0x001410A8u; // (cockpit*)
    constexpr uint32_t kFnKickOtDma          = 0x0031A538u; // (0x754C80)
    constexpr uint32_t kFnResetPktArena      = 0x0015B0C0u; // ()
    constexpr uint32_t kFnResetOt            = 0x0031A338u; // (0x754C80)
    [[maybe_unused]] constexpr uint32_t kFnResetTexMgr        = 0x00150AA8u; // (0x4664A0) cTexMgr::ResetFrame
    constexpr uint32_t kFnResetFontArena     = 0x002A4ED8u; // (fontMgr*) double-buffered 0x15000 B arena
    constexpr uint32_t kFnOtLinkPacket       = 0x0031A600u; // (0x754C80, otIdx, bucket, pkt)
    constexpr uint32_t kFnGsSyncPath         = 0x003950F8u; // (mode, timeout) -> 0 ready
    constexpr uint32_t kFnFilterInit         = 0x00299368u; // (0x586C00)
    constexpr uint32_t kFnFilterMain         = 0x002A0940u; // (0x586C00)
    constexpr uint32_t kFnHeatUpdateMax      = 0x002A9BF0u; // (0x5CB000)
    constexpr uint32_t kFnSetHitStop         = 0x001FE348u; // SetField_ACD0(0x574380, frames)
    constexpr uint32_t kAddrHitStopMgr       = 0x00574380u;
    constexpr uint32_t kAddrVictimHitStopVal = 0x003BF194u;
    constexpr uint32_t kAddrSndWork          = 0x005FEE00u; // cSnd global (+0xC0..+0x10F = 0x50 B listener)
    constexpr uint32_t kFnCockPlBarMove      = 0x00142060u; // (cCockPlBar*)
    constexpr uint32_t kFnCockRaderMove      = 0x00143D20u; // (cCockRader*)
    constexpr uint32_t kFnCockRouletteMove   = 0x00145238u; // (cCockRoulette*)
    constexpr uint32_t kFnCockActBtnMove     = 0x0013BD40u; // (cCockActButton*)
    constexpr uint32_t kFnMatSetTrans        = 0x001476D0u; // (mat*, vec*)
    constexpr uint32_t kFnMatSetRot          = 0x00147B60u; // (mat*, mat*, rot*, order)
    constexpr uint32_t kFnSolidCreateUnit    = 0x001346F8u; // (0x462FC0, obj*, priority, f12=weight)
    constexpr uint32_t kFnSolidCreateSphere  = 0x00134880u; // (0x462FC0, obj*, mtx*, vec4*, f12=radius)
    constexpr uint32_t kFnSolidSetActive     = 0x001351D8u; // (0x462FC0, obj*, active)
    constexpr uint32_t kFnSndSeStop          = 0x002CBBA0u; // (0x5FEE00, handle) cSnd::SeStop

    // Pad button bitmasks in kAddrPad0Decoded (+0x00 held, +0x08 pressedEdge)
    constexpr uint32_t kBtnL2       = 0x0001u;
    constexpr uint32_t kBtnR2       = 0x0002u;
    constexpr uint32_t kBtnL1       = 0x0004u;
    constexpr uint32_t kBtnR1       = 0x0008u;
    constexpr uint32_t kBtnTriangle = 0x0010u;
    constexpr uint32_t kBtnCircle   = 0x0020u;
    constexpr uint32_t kBtnCross    = 0x0040u;
    constexpr uint32_t kBtnSquare   = 0x0080u;
    constexpr uint32_t kBtnSelect   = 0x0100u;
    constexpr uint32_t kBtnL3       = 0x0200u;
    constexpr uint32_t kBtnR3       = 0x0400u;
    constexpr uint32_t kBtnStart    = 0x0800u;
    constexpr uint32_t kBtnUp       = 0x1000u;
    constexpr uint32_t kBtnRight    = 0x2000u;
    constexpr uint32_t kBtnDown     = 0x4000u;
    constexpr uint32_t kBtnLeft     = 0x8000u;

    // -------------------------------------------------------------------------
    // Complete verified God Hand (SLUS-21503) playable Stage Warp table
    // Every room ID is verified against RoomJmpTbl.dat, _DATA.AFS, and compiled
    // PS3 overlay modules (57 playable stages + Shop r000 = 58 entries).
    // -------------------------------------------------------------------------
    struct StageWarpEntry
    {
        uint8_t     chapter; // 0 = Shop, 1..8 = Stage 1..8
        uint16_t    roomId;
        const char *label;   // <= 26 chars for crisp 41-char OSD row formatting
    };

    constexpr StageWarpEntry kStageWarpTable[] = {
        // SHOP (0)
        { 0u, 0x0000u, "SHOP / CASINO" },
        // STAGE 1 (6 playable areas)
        { 1u, 0x0100u, "1-1 CANYON START" },
        { 1u, 0x0105u, "1-2 CLIFFSIDE" },
        { 1u, 0x0102u, "1-3 WESTERN TOWN" },
        { 1u, 0x0103u, "1-4 SALOON" },
        { 1u, 0x0101u, "1-5 ELVIS MANSION" },
        { 1u, 0x0104u, "1-6 ELVIS BOSS" },
        // STAGE 2 (8 playable areas)
        { 2u, 0x0200u, "2-1 TOWN ENTRANCE" },
        { 2u, 0x0204u, "2-2 TOWN SQUARE" },
        { 2u, 0x0201u, "2-3 ALLEYWAY" },
        { 2u, 0x0207u, "2-4 BACK STREET" },
        { 2u, 0x0205u, "2-5 DOWNTOWN" },
        { 2u, 0x0203u, "2-6 WAREHOUSE" },
        { 2u, 0x0206u, "2-7 FACTORY GATE" },
        { 2u, 0x0202u, "2-8 FOUR DEVAS" },
        // STAGE 3 (6 playable areas)
        { 3u, 0x0300u, "3-1 CIRCUS PLAZA" },
        { 3u, 0x0303u, "3-2 CARNIVAL" },
        { 3u, 0x0304u, "3-3 BIG TOP" },
        { 3u, 0x0301u, "3-4 MINI DEVILS" },
        { 3u, 0x0305u, "3-5 FUNHOUSE" },
        { 3u, 0x0302u, "3-6 MAD MIDGET 5" },
        // STAGE 4 (10 playable areas)
        { 4u, 0x0400u, "4-1 DRILL HALL" },
        { 4u, 0x0402u, "4-2 CORRIDOR" },
        { 4u, 0x0408u, "4-3 CRATE ROOM" },
        { 4u, 0x0403u, "4-4 MID-BOSS" },
        { 4u, 0x0404u, "4-5 PRESS ROOM" },
        { 4u, 0x0405u, "4-6 IRON BRIDGE" },
        { 4u, 0x0409u, "4-7 CAGE HALL" },
        { 4u, 0x0406u, "4-8 DEVIL HAND" },
        { 4u, 0x0407u, "4-9 ELEVATOR" },
        { 4u, 0x0401u, "4-10 SHANNON" },
        // STAGE 5 (9 playable areas; r502 has no .dat in retail AFS)
        { 5u, 0x0500u, "5-1 WATER CITY" },
        { 5u, 0x0507u, "5-2 BACK ALLEY" },
        { 5u, 0x0508u, "5-3 CANAL STREET" },
        { 5u, 0x0501u, "5-4 PLAZA" },
        { 5u, 0x0503u, "5-5 HARBOR GATE" },
        { 5u, 0x0509u, "5-6 PORT TOWN" },
        { 5u, 0x0506u, "5-7 MARCHING BAND" },
        { 5u, 0x0505u, "5-8 CHURCH ROAD" },
        { 5u, 0x0504u, "5-9 CHURCH BOSS" },
        // STAGE 6 (9 playable areas)
        { 6u, 0x0600u, "6-1 STEPPING STONES" },
        { 6u, 0x0606u, "6-2 CAVERN 1" },
        { 6u, 0x0607u, "6-3 CAVERN 2" },
        { 6u, 0x0608u, "6-4 DRAWBRIDGE" },
        { 6u, 0x0603u, "6-5 FIVE REMATCH" },
        { 6u, 0x0601u, "6-6 DROP SHAFT" },
        { 6u, 0x0605u, "6-7 PSYCHO MIDGET" },
        { 6u, 0x0604u, "6-8 LIFT HALL" },
        { 6u, 0x0602u, "6-9 ELVIS 2 BOSS" },
        // STAGE 7 (5 playable areas)
        { 7u, 0x0700u, "7-1 DESERT" },
        { 7u, 0x0702u, "7-2 PYRAMID" },
        { 7u, 0x0703u, "7-3 TEMPLE UPPER" },
        { 7u, 0x0701u, "7-4 MIRAGE TOWN" },
        { 7u, 0x0704u, "7-5 SHANNON BOSS" },
        // STAGE 8 (7 playable areas; r800 Tower hub JMP order: r804 -> r805 -> r803 -> r806)
        { 8u, 0x0802u, "8-1 MIRAGE PATH" },
        { 8u, 0x0800u, "8-2 TOWER ENTRY" },
        { 8u, 0x0804u, "8-3 TRIAL ROOM 1 (r804)" },
        { 8u, 0x0805u, "8-4 TRIAL ROOM 2 (r805)" },
        { 8u, 0x0803u, "8-5 TRIAL ROOM 3 (r803)" },
        { 8u, 0x0806u, "8-6 AZEL" },
        { 8u, 0x0801u, "8-7 ANGRA FINAL" },
    };
    constexpr int kStageWarpCount = static_cast<int>(sizeof(kStageWarpTable) / sizeof(kStageWarpTable[0]));
    constexpr const char *kStageWarpChapterNames[9] = {
        "SHOP", "STAGE 1", "STAGE 2", "STAGE 3", "STAGE 4",
        "STAGE 5", "STAGE 6", "STAGE 7", "STAGE 8"
    };
    constexpr int kStageWarpMenuSlotBase = 5;
    constexpr int kStageWarpMenuSlotCount = 12;
    constexpr int kStageWarpVisibleRows = 8;

    // cWorldLight singleton (0x00604700): active interpolated fog lives at +0x16150 (0x0061A850)
    constexpr uint32_t kAddrWorldLight       = 0x00604700u;
    constexpr uint32_t kAddrWorldFog         = 0x0061A850u; // f32 near, far, R, G, B (0..255)

    // Everything Unlocked constants (SLUS-21503 binary-verified)
    constexpr uint32_t kAddrDebugFlags3C     = 0x00747A3Cu;
    constexpr uint32_t kFlagForceClearNum    = 0x00040000u; // cCoreSave_getClearNum returns >= 1
    constexpr uint32_t kAllValidReelsMask    = 0x7FFFFFFFu; // bits 0..30 (31 valid roulettes)

    // All 8 retail SLUS-21503 costume slots (0..7) in _DATA.AFS (routed via PS2CdImage + ps3_premium_mod)
    struct CostumeAfsInfo
    {
        uint8_t     costumeNo;
        const char *name;
        const char *primaryAfsName;
        const char *compAfsName;
        uint32_t    primaryAfsIdx;
        uint32_t    compAfsIdx;
    };
    constexpr CostumeAfsInfo kCostumeTable[] = {
        { 0u, "ORIGINAL",     "pl00.dat", "pl01.dat", 1053u, 1055u }, // P1=CustomP1, P2=Cat
        { 1u, "ORIGINAL 2X",  "pl02.dat", "pl01.dat", 1056u, 1055u },
        { 2u, "DEMON",        "pl05.dat", "pl06.dat", 1058u, 1059u }, // Modded Demon / Devil Hand (1x)
        { 3u, "DEMON 2X",     "pl0f.dat", "pl06.dat", 1065u, 1059u }, // Modded Demon / Devil Hand (2x)
        { 4u, "TIGER JOE",    "pl07.dat", "pl08.dat", 1060u, 1061u }, // Modded Tiger Joe / Karate (1x)
        { 5u, "TIGER JOE 2X", "pl10.dat", "pl08.dat", 1066u, 1061u }, // Modded Tiger Joe / Karate (2x)
        { 6u, "AZEL",         "pl0e.dat", "pl12.dat", 1064u, 1068u }, // Modded Azel / Carnival (1x)
        { 7u, "AZEL 2X",      "pl11.dat", "pl12.dat", 1067u, 1068u }, // Modded Azel / Carnival (2x)
    };

    // P2 starts with the exact same default combos, techniques, and roulettes
    // as P1 (copied from P1's cCoreSave baseline in initFreshP2Profile).

    // Split-screen horizontal aspect divisor (0x00586B88).
    // Retail 4:3 = 0.93333334f. A 1280x359 half is ~32:9 (2.674x wider than 4:3 -> 2.496f exact 1:1).
    // 2.35f gives virtually exact (~1.06x) natural proportions with wide panoramic combat vision.
    constexpr float kSplitAspectDivisor = 2.35f;
    constexpr float kDefaultAspectDiv   = 0.93333334f;

    static inline float splitAspectDivisor() noexcept
    {
        // Exact 2.35f on 16:9 TVs; scales smoothly to ~1.76f on 4:3 CRTs so split viewports stay un-squished.
        const float asp = ps3RsxGetDisplayAspect();
        return std::clamp(kSplitAspectDivisor * (asp / (16.0f / 9.0f)), 1.60f, 2.50f);
    }

    // -------------------------------------------------------------------------
    // Endian-safe EE RDRAM helpers
    // -------------------------------------------------------------------------
    static inline bool validRange(uint32_t addr, uint32_t len) noexcept
    {
        return addr >= 0x00001000u && addr <= (kRdramSize - len);
    }
    static inline uint8_t rdU8(const uint8_t *r, uint32_t a) noexcept
    {
        return validRange(a, 1u) ? r[a] : 0u;
    }
    static inline int8_t rdS8(const uint8_t *r, uint32_t a) noexcept
    {
        return static_cast<int8_t>(rdU8(r, a));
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
    static inline int32_t rdS32(const uint8_t *r, uint32_t a) noexcept
    {
        return static_cast<int32_t>(rdU32(r, a));
    }
    static inline uint64_t rdU64(const uint8_t *r, uint32_t a) noexcept
    {
        return validRange(a, 8u) ? ps3::le_load_u64(r + a) : 0ull;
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
    static inline void wrS16(uint8_t *r, uint32_t a, int16_t v) noexcept
    {
        if (validRange(a, 2u))
            ps3::le_store_u16(r + a, static_cast<uint16_t>(v));
    }
    static inline void wrU16(uint8_t *r, uint32_t a, uint16_t v) noexcept
    {
        if (validRange(a, 2u))
            ps3::le_store_u16(r + a, v);
    }
    static inline void wrU32(uint8_t *r, uint32_t a, uint32_t v) noexcept
    {
        if (validRange(a, 4u))
            ps3::le_store_u32(r + a, v);
    }
    static inline void wrS32(uint8_t *r, uint32_t a, int32_t v) noexcept
    {
        wrU32(r, a, static_cast<uint32_t>(v));
    }
    static inline void wrU64(uint8_t *r, uint32_t a, uint64_t v) noexcept
    {
        if (validRange(a, 8u))
            ps3::le_store_u64(r + a, v);
    }
    static inline void wrF32(uint8_t *r, uint32_t a, float v) noexcept
    {
        if (validRange(a, 4u) && std::isfinite(v))
            ps3::le_store_f32(r + a, v);
    }

    // -------------------------------------------------------------------------
    // Safe synchronous nested guest call helpers
    //   * Preserves complete R5900Context (GPR, FPR, COP2/VU0, HI/LO, FCR31, PC).
    //   * Suppresses async eeCheckpointDue() unwinds via NestedGuestCallScope
    //     so nested calls NEVER abort mid-function when VSync/IOP events arrive.
    //   * Trampolines across tail-calls (J/JR) & mid-function resume labels until
    //     ctx->pc reaches the target return address.
    // -------------------------------------------------------------------------
    static_assert(std::is_trivially_copyable_v<R5900Context>,
                  "R5900Context must remain trivially copyable for callGuest snapshot");

    static uint32_t g_nestedWarnCount = 0u;

    static bool runGuestUntilRa(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                Ps3CoopGuestFn firstFn, uint32_t targetRa, uint32_t diagVa) noexcept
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
        constexpr uint32_t kMaxHops = 131072u;
        while (ctx->pc != targetRa && ctx->pc != 0u &&
               !isExceptionVec(ctx->pc) &&
               !runtime->isStopRequested() &&
               !sched.transferPending() &&
               !sched.nestedTimedOut() &&
               hops < kMaxHops)
        {
            const uint32_t stepPc = ctx->pc;
            if (!runtime->hasFunction(stepPc)) {
                if (g_nestedWarnCount < 16u) {
                    ++g_nestedWarnCount;
                    godhand::ps3::ttyLog("[GH-COOP] WARN: nested call 0x%08X missing pc=0x%08X (ra=0x%08X hop=%u)",
                                         diagVa, stepPc, targetRa, hops);
                }
                return false;
            }
            auto stepFn = runtime->lookupFunction(stepPc);
            stepFn(rdram, ctx, runtime);
            if (ctx->pc == stepPc && !sched.transferPending() && !sched.nestedTimedOut() && !runtime->isStopRequested())
                ctx->pc = GPR_U32(ctx, 31);
            ++hops;
        }
        if (ctx->pc != targetRa && !runtime->isStopRequested() && g_nestedWarnCount < 16u) {
            ++g_nestedWarnCount;
            godhand::ps3::ttyLog("[GH-COOP] WARN: nested call 0x%08X ended early pc=0x%08X (want=0x%08X v0=0x%08X hops=%u xfer=%d tmo=%d)",
                                 diagVa, ctx->pc, targetRa, GPR_U32(ctx, 2), hops,
                                 sched.transferPending() ? 1 : 0,
                                 sched.nestedTimedOut() ? 1 : 0);
        }
        return ctx->pc == targetRa;
    }

    static inline bool runOrigSync(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                   Ps3CoopGuestFn origFn) noexcept
    {
        const uint32_t entryPc = ctx ? ctx->pc : 0u;
        const uint32_t entryRa = ctx ? GPR_U32(ctx, 31) : 0u;
        return runGuestUntilRa(rdram, ctx, runtime, origFn, entryRa, entryPc);
    }

    static uint32_t callOrigIsolated(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                     Ps3CoopGuestFn origFn, uint32_t entryPc,
                                     uint32_t a0 = 0u, uint32_t a1 = 0u,
                                     uint32_t a2 = 0u, uint32_t a3 = 0u) noexcept
    {
        if (!runtime || !ctx || !origFn)
            return 0u;
        if (runtime->eeScheduler().transferPending() || runtime->isStopRequested())
            return 0u;
        alignas(16) R5900Context saved;
        std::memcpy(&saved, ctx, sizeof(R5900Context));
        const uint32_t sp = (GPR_U32(ctx, 29) - 0x40u) & ~0xFu;
        SET_GPR_U32(ctx, 29, sp);
        SET_GPR_U32(ctx, 4, a0);
        SET_GPR_U32(ctx, 5, a1);
        SET_GPR_U32(ctx, 6, a2);
        SET_GPR_U32(ctx, 7, a3);
        SET_GPR_U32(ctx, 31, kSentinelRa);
        ctx->pc            = entryPc;
        ctx->in_delay_slot = false;
        ctx->branch_pc     = 0u;
        const bool ok  = runGuestUntilRa(rdram, ctx, runtime, origFn, kSentinelRa, entryPc);
        const uint32_t ret = ok ? GPR_U32(ctx, 2) : 0u;
        std::memcpy(ctx, &saved, sizeof(R5900Context));
        return ret;
    }

    static uint32_t callGuest(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                              uint32_t va,
                              uint32_t a0 = 0u, uint32_t a1 = 0u,
                              uint32_t a2 = 0u, uint32_t a3 = 0u,
                              bool *completedOut = nullptr) noexcept
    {
        if (completedOut)
            *completedOut = false;
        if (!runtime || !ctx || va == 0u || !runtime->hasFunction(va))
            return 0u;
        if (runtime->eeScheduler().transferPending() || runtime->isStopRequested())
            return 0u;
        auto fn = runtime->lookupFunction(va);
        if (!fn)
            return 0u;
        alignas(16) R5900Context saved;
        std::memcpy(&saved, ctx, sizeof(R5900Context));
        const uint32_t sp = (GPR_U32(ctx, 29) - 0x40u) & ~0xFu;
        SET_GPR_U32(ctx, 29, sp);
        SET_GPR_U32(ctx, 4, a0);
        SET_GPR_U32(ctx, 5, a1);
        SET_GPR_U32(ctx, 6, a2);
        SET_GPR_U32(ctx, 7, a3);
        SET_GPR_U32(ctx, 31, kSentinelRa);
        ctx->pc            = va;
        ctx->in_delay_slot = false;
        ctx->branch_pc     = 0u;
        const bool ok  = runGuestUntilRa(rdram, ctx, runtime, fn, kSentinelRa, va);
        const uint32_t ret = ok ? GPR_U32(ctx, 2) : 0u;
        std::memcpy(ctx, &saved, sizeof(R5900Context));
        if (completedOut)
            *completedOut = ok;
        return ret;
    }

    static uint32_t callGuest7(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                               uint32_t va,
                               uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                               uint32_t t0, uint32_t t1, uint32_t t2,
                               bool *completedOut = nullptr) noexcept
    {
        if (completedOut)
            *completedOut = false;
        if (!runtime || !ctx || va == 0u || !runtime->hasFunction(va))
            return 0u;
        if (runtime->eeScheduler().transferPending() || runtime->isStopRequested())
            return 0u;
        auto fn = runtime->lookupFunction(va);
        if (!fn)
            return 0u;
        alignas(16) R5900Context saved;
        std::memcpy(&saved, ctx, sizeof(R5900Context));
        const uint32_t sp = (GPR_U32(ctx, 29) - 0x40u) & ~0xFu;
        SET_GPR_U32(ctx, 29, sp);
        SET_GPR_U32(ctx, 4, a0);
        SET_GPR_U32(ctx, 5, a1);
        SET_GPR_U32(ctx, 6, a2);
        SET_GPR_U32(ctx, 7, a3);
        SET_GPR_U32(ctx, 8, t0);
        SET_GPR_U32(ctx, 9, t1);
        SET_GPR_U32(ctx, 10, t2);
        SET_GPR_U32(ctx, 31, kSentinelRa);
        ctx->pc            = va;
        ctx->in_delay_slot = false;
        ctx->branch_pc     = 0u;
        const bool ok  = runGuestUntilRa(rdram, ctx, runtime, fn, kSentinelRa, va);
        const uint32_t ret = ok ? GPR_U32(ctx, 2) : 0u;
        std::memcpy(ctx, &saved, sizeof(R5900Context));
        if (completedOut)
            *completedOut = ok;
        return ret;
    }

    // Pass 56: Amortizes ~1.4 KiB x2 R5900Context save/restore, NestedGuestCallScope, and
    // function-table lookup across hot object-list Move/Trans loops (~300-450 calls/frame in 2P).
    struct ScopedGuestBatch
    {
        R5900Context  *ctx_    = nullptr;
        PS2Runtime    *rt_     = nullptr;
        alignas(16) R5900Context saved_;
        uint32_t       batchSp_ = 0u;
        uint32_t       lastVa_  = 0u;
        Ps3CoopGuestFn lastFn_  = nullptr;
        EeScheduler::NestedGuestCallScope scope_;
        bool           active_  = false;

        ScopedGuestBatch(R5900Context *ctx, PS2Runtime *runtime) noexcept
            : ctx_(ctx), rt_(runtime), scope_(runtime->eeScheduler())
        {
            if (ctx_ && rt_ && !rt_->eeScheduler().transferPending() && !rt_->isStopRequested()) {
                std::memcpy(&saved_, ctx_, sizeof(R5900Context));
                batchSp_ = (GPR_U32(ctx_, 29) - 0x40u) & ~0xFu;
                active_  = true;
            }
        }

        ~ScopedGuestBatch() noexcept
        {
            if (active_ && ctx_)
                std::memcpy(ctx_, &saved_, sizeof(R5900Context));
        }

        inline void call1(uint8_t *rdram, uint32_t va, uint32_t a0) noexcept
        {
            if (__builtin_expect(!active_ || va == 0u, 0))
                return;
            EeScheduler &sched = rt_->eeScheduler();
            if (__builtin_expect(sched.transferPending() || rt_->isStopRequested(), 0))
                return;
            Ps3CoopGuestFn fn = nullptr;
            if (va == lastVa_) {
                fn = lastFn_;
            } else {
                if (__builtin_expect(!rt_->hasFunction(va), 0))
                    return;
                fn = rt_->lookupFunction(va);
                if (__builtin_expect(!fn, 0))
                    return;
                lastVa_ = va;
                lastFn_ = fn;
            }
            SET_GPR_U32(ctx_, 29, batchSp_);
            SET_GPR_U32(ctx_, 4, a0);
            SET_GPR_U32(ctx_, 31, kSentinelRa);
            ctx_->pc            = va;
            ctx_->in_delay_slot = false;
            ctx_->branch_pc     = 0u;
            fn(rdram, ctx_, rt_);
            if (__builtin_expect(ctx_->pc == kSentinelRa, 1))
                return;
            if (ctx_->pc == va && !sched.transferPending() && !sched.nestedTimedOut() && !rt_->isStopRequested()) {
                ctx_->pc = GPR_U32(ctx_, 31);
                if (ctx_->pc == kSentinelRa)
                    return;
            }
            auto isExceptionVec = [](uint32_t pc) noexcept -> bool {
                return pc == 0x80000080u || pc == 0x80000000u || pc == 0xBFC00180u;
            };
            uint32_t hops = 0u;
            constexpr uint32_t kMaxHops = 131072u;
            while (ctx_->pc != kSentinelRa && ctx_->pc != 0u &&
                   !isExceptionVec(ctx_->pc) &&
                   !rt_->isStopRequested() &&
                   !sched.transferPending() &&
                   !sched.nestedTimedOut() &&
                   hops < kMaxHops)
            {
                const uint32_t stepPc = ctx_->pc;
                if (!rt_->hasFunction(stepPc))
                    break;
                auto stepFn = rt_->lookupFunction(stepPc);
                if (!stepFn)
                    break;
                stepFn(rdram, ctx_, rt_);
                if (ctx_->pc == stepPc && !sched.transferPending() && !sched.nestedTimedOut() && !rt_->isStopRequested())
                    ctx_->pc = GPR_U32(ctx_, 31);
                ++hops;
            }
            if (ctx_->pc != kSentinelRa)
                std::memcpy(ctx_, &saved_, sizeof(R5900Context));
        }
    };

    // Stop any looping player SE handles (+0x161C aura/pummel loop, +0x1620 sprint/run footstep loop)
    // whenever co-op freezes, suspends, revives, or tears down a player object without running pl00's
    // normal exit-state cleanup (prevents stuck running/walking footsteps).
    static void stopPlayerLoopingSe(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t pl) noexcept
    {
        if (!rdram || !ctx || !runtime || !validRange(pl, 0x1624u))
            return;
        const uint32_t vtbl = rdU32(rdram, pl + 0x214u);
        if (!validRange(vtbl, 0x20u))
            return;
        static uint32_t s_seStopLogs = 0u;
        for (uint32_t off : {0x161Cu, 0x1620u}) {
            const uint32_t h = rdU32(rdram, pl + off);
            if (h != 0u) {
                if (s_seStopLogs < 8u) {
                    ++s_seStopLogs;
                    godhand::ps3::ttyLog("[GH-COOP] SeStop #%u pl=0x%08X off=0x%X h=0x%08X",
                                         s_seStopLogs, pl, off, h);
                }
                callGuest(rdram, ctx, runtime, kFnSndSeStop, kAddrSndMgr, h);
                wrU32(rdram, pl + off, 0u);
            }
        }
    }

    static uint32_t callGuestF4(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                uint32_t va, uint32_t a0, uint32_t a1,
                                float f12, float f13, float f14, float f15) noexcept
    {
        if (!runtime || !ctx || va == 0u || !runtime->hasFunction(va))
            return 0u;
        if (runtime->eeScheduler().transferPending() || runtime->isStopRequested())
            return 0u;
        auto fn = runtime->lookupFunction(va);
        if (!fn)
            return 0u;
        alignas(16) R5900Context saved;
        std::memcpy(&saved, ctx, sizeof(R5900Context));
        const uint32_t sp = (GPR_U32(ctx, 29) - 0x40u) & ~0xFu;
        SET_GPR_U32(ctx, 29, sp);
        SET_GPR_U32(ctx, 4, a0);
        SET_GPR_U32(ctx, 5, a1);
        ctx->f[12] = f12;
        ctx->f[13] = f13;
        ctx->f[14] = f14;
        ctx->f[15] = f15;
        SET_GPR_U32(ctx, 31, kSentinelRa);
        ctx->pc            = va;
        ctx->in_delay_slot = false;
        ctx->branch_pc     = 0u;
        const bool ok  = runGuestUntilRa(rdram, ctx, runtime, fn, kSentinelRa, va);
        const uint32_t ret = ok ? GPR_U32(ctx, 2) : 0u;
        std::memcpy(ctx, &saved, sizeof(R5900Context));
        return ret;
    }

    static uint32_t callGuestA4F1(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                  uint32_t va, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                  float f12) noexcept
    {
        if (!runtime || !ctx || va == 0u || !runtime->hasFunction(va))
            return 0u;
        if (runtime->eeScheduler().transferPending() || runtime->isStopRequested())
            return 0u;
        auto fn = runtime->lookupFunction(va);
        if (!fn)
            return 0u;
        alignas(16) R5900Context saved;
        std::memcpy(&saved, ctx, sizeof(R5900Context));
        const uint32_t sp = (GPR_U32(ctx, 29) - 0x40u) & ~0xFu;
        SET_GPR_U32(ctx, 29, sp);
        SET_GPR_U32(ctx, 4, a0);
        SET_GPR_U32(ctx, 5, a1);
        SET_GPR_U32(ctx, 6, a2);
        SET_GPR_U32(ctx, 7, a3);
        ctx->f[12] = f12;
        SET_GPR_U32(ctx, 31, kSentinelRa);
        ctx->pc            = va;
        ctx->in_delay_slot = false;
        ctx->branch_pc     = 0u;
        const bool ok  = runGuestUntilRa(rdram, ctx, runtime, fn, kSentinelRa, va);
        const uint32_t ret = ok ? GPR_U32(ctx, 2) : 0u;
        std::memcpy(ctx, &saved, sizeof(R5900Context));
        return ret;
    }

    static bool callGuestChkLine(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                 float x0, float y0, float z0,
                                 float x1, float y1, float z1,
                                 uint32_t mask,
                                 float &hx, float &hy, float &hz) noexcept
    {
        if (!rdram || !runtime || !ctx || !runtime->hasFunction(kFnChkLine))
            return false;
        if (runtime->eeScheduler().transferPending() || runtime->isStopRequested())
            return false;
        auto fn = runtime->lookupFunction(kFnChkLine);
        if (!fn)
            return false;

        constexpr uint32_t p0Addr  = kCamProbeScratchAddr + 0x00u;
        constexpr uint32_t p1Addr  = kCamProbeScratchAddr + 0x10u;
        constexpr uint32_t hitAddr = kCamProbeScratchAddr + 0x20u;
        wrF32(rdram, p0Addr + 0u,  x0);
        wrF32(rdram, p0Addr + 4u,  y0);
        wrF32(rdram, p0Addr + 8u,  z0);
        wrF32(rdram, p0Addr + 12u, 1.0f);
        wrF32(rdram, p1Addr + 0u,  x1);
        wrF32(rdram, p1Addr + 4u,  y1);
        wrF32(rdram, p1Addr + 8u,  z1);
        wrF32(rdram, p1Addr + 12u, 1.0f);
        std::memset(rdram + hitAddr, 0, 16u);

        alignas(16) R5900Context saved;
        std::memcpy(&saved, ctx, sizeof(R5900Context));
        const uint32_t sp = (GPR_U32(ctx, 29) - 0x40u) & ~0xFu;
        if (!validRange(sp, 0x30u)) {
            std::memcpy(ctx, &saved, sizeof(R5900Context));
            return false;
        }
        SET_GPR_U32(ctx, 29, sp);
        wrU32(rdram, sp + 0x00u, 0u);
        wrU32(rdram, sp + 0x08u, 0u);
        wrU32(rdram, sp + 0x10u, 0u);
        wrU32(rdram, sp + 0x18u, 0u);
        wrU32(rdram, sp + 0x20u, 1u); // useWorldCol (verified from 0x13A1B8/0x13AFB4)
        SET_GPR_U32(ctx, 4, p0Addr);  // $a0
        SET_GPR_U32(ctx, 5, p1Addr);  // $a1
        SET_GPR_U32(ctx, 6, hitAddr); // $a2
        SET_GPR_U32(ctx, 7, 0u);      // $a3
        SET_GPR_U32(ctx, 8, mask);    // $t0 (0x7 = floor|wall|ceil)
        SET_GPR_U32(ctx, 9, 0u);      // $t1
        SET_GPR_U32(ctx, 10, 0u);     // $t2
        SET_GPR_U32(ctx, 11, 0u);     // $t3
        SET_GPR_U32(ctx, 31, kSentinelRa);
        ctx->pc            = kFnChkLine;
        ctx->in_delay_slot = false;
        ctx->branch_pc     = 0u;
        const bool ok      = runGuestUntilRa(rdram, ctx, runtime, fn, kSentinelRa, kFnChkLine);
        const uint32_t ret = ok ? GPR_U32(ctx, 2) : 0u;
        std::memcpy(ctx, &saved, sizeof(R5900Context));
        if (!ok || ret != 1u)
            return false;
        const float rx = ps3::le_load_f32(rdram + hitAddr + 0u);
        const float ry = ps3::le_load_f32(rdram + hitAddr + 4u);
        const float rz = ps3::le_load_f32(rdram + hitAddr + 8u);
        if (!std::isfinite(rx) || !std::isfinite(ry) || !std::isfinite(rz))
            return false;
        hx = rx;
        hy = ry;
        hz = rz;
        return true;
    }

    // -------------------------------------------------------------------------
    // Per-Player Isolated Profile (copied in/out of cCoreSave & cHeatSys)
    // -------------------------------------------------------------------------
    struct PlayerProfile
    {
        bool     initialized = false;

        // Vitals & upgrades
        int32_t  vitalMax    = 100;
        int32_t  vital       = 100;
        uint8_t  vitalItem   = 0u;
        uint8_t  tensionItem = 0u;
        uint8_t  reelItemNum = 2u;
        uint8_t  godItem[6]  = {1u, 1u, 0u, 0u, 0u, 0u};
        uint8_t  comboST     = 4u;
        uint8_t  stock[32]{};

        // Loadout (raw little-endian copy of cCoreSave+0x1B0..0x287, 6 * 0x24 = 216 B)
        uint8_t  equippedCombos[6u * 0x24u]{};
        uint8_t  equippedReels[10]{};

        // Unlock tables (private starter moves stay private; NEW discoveries merge to both!)
        int8_t   unlockedSkills[128]{};
        uint32_t unlockedReelsMask = 0x0080C88Eu;

        // Separate inventory / NPC quest items (e.g., medicine / keys / cards / Kick Me Sign)
        int32_t  keyCardNum    = 0;
        int32_t  keyNum        = 0;
        int32_t  upgradeLv[4]{};
        uint8_t  paper         = 0u;
        int32_t  casinoTickets = 0;

        // Costume
        uint8_t  costumeNo     = 0u;
        uint8_t  prevCostumeNo = 0u;

        // Per-player settings & movement/camera options
        uint32_t soundMode     = 1u; // Stereo
        uint32_t vibration     = 1u; // ON
        uint16_t hideEnemyHp   = 0u; // bit 0 of cCoreSave+0xBBA
        uint8_t  invertCamX    = 0u; // toggled via L3 in Option screen
        uint8_t  invertMoveY   = 0u; // reserved

        // Tension / God Hand gauge (cHeatSys @ 0x005CB000, raw 0x18 LE bytes before vtable)
        uint8_t  heatSysBytes[0x18u]{};
        bool     heatValid = false;
    };

    struct EmMgrPlayerSlice
    {
        uint32_t slotWait  = 0u; // +0x514
        uint8_t  plBombHit = 0u; // +0x53B
        uint8_t  plCatched = 0u; // +0x53C
        uint8_t  plSorry   = 0u; // +0x53D
    };

    struct HudPlayerShadow
    {
        bool    valid = false;
        uint8_t plBar[kCockPlBarSize]{};
        uint8_t rader[kCockRaderSize]{};
        uint8_t actBtn[kCockActBtnSize]{};
    };

    struct SidecarFileV1
    {
        uint32_t magic;       // 'GHP2'
        uint32_t version;     // 1
        uint32_t checksum;    // FNV-1a over payload
        uint8_t  preferredCostume;
        uint8_t  invertCamX[2];
        uint8_t  pad0;
        PlayerProfile p2;
    };
    constexpr uint32_t kSidecarMagic   = 0x47485032u;
    constexpr uint32_t kSidecarVersion = 2u; // v2: P2 starts with P1 defaults (ignores legacy v1 custom-combo sidecars)

    static uint32_t fnv1a(const uint8_t *data, size_t len) noexcept
    {
        uint32_t h = 2166136261u;
        for (size_t i = 0u; i < len; ++i) {
            h ^= data[i];
            h *= 16777619u;
        }
        return h;
    }

    // Cached costume binary in host XDR so stage reloads don't re-seek ISO
    struct CostumeHostCache
    {
        uint8_t              loadedCostumeNo = 0xFFu;
        std::vector<uint8_t> tm3;
        std::vector<uint8_t> md;
        std::vector<uint8_t> compDat;
        uint32_t             guestTm3Addr = 0u;
        uint32_t             guestMdAddr  = 0u;
        bool                 valid        = false;
    };

    // -------------------------------------------------------------------------
    // Global Co-op State (EE GameThread owned except atomics for RSX/Pad/HB)
    // -------------------------------------------------------------------------
    std::string          g_isoPath;
    std::string          g_sidecarPath;

    std::atomic<bool>    g_coopActive{false};
    std::atomic<bool>    g_splitRendering{false};
    std::atomic<uint32_t> g_atomicP1{0u};
    std::atomic<uint32_t> g_atomicP2{0u};
    std::atomic<uint32_t> g_atomicP1Jacket{0u};
    std::atomic<uint32_t> g_atomicP2Jacket{0u};
    std::atomic<uint8_t> g_atomicVib[2]{{1u}, {1u}};
    std::atomic<uint64_t> g_splitFrames{0ull};
    std::atomic<uint64_t> g_specFrames{0ull};

    bool                 g_pendingJoinCheckpoint = false;
    bool                 g_pendingRespawnOnSpawn = false;
    bool                 g_needSpawnP2           = false;
    uint32_t             g_spawnAttempts         = 0u;
    bool                 g_firstSplitFrame       = true;
    bool                 g_loggedFirstSplit      = false;
    bool                 g_prevLoggedSplit       = false;
    uint32_t             g_splitTransLogCount    = 0u;
    bool                 g_p2StartPrev1P         = false;

    struct OverlaySlotCache
    {
        bool     active = false;
        uint32_t color  = 0u;
        uint32_t bg     = 0u;
        char     text[64]{};
    };
    OverlaySlotCache     g_ovCache[17]{};

    static inline void setOverlayCached(int slot, const char *text, uint32_t argbColor, uint32_t bgArgb) noexcept
    {
        if (slot < 0 || slot >= 17)
            return;
        const char *safe = text ? text : "";
        OverlaySlotCache &c = g_ovCache[slot];
        if (safe[0] == '\0') {
            if (!c.active)
                return;
            c.active  = false;
            c.text[0] = '\0';
            ps3RsxCoopSetOverlayText(slot, "", 0u, 0u);
            return;
        }
        if (c.active && c.color == argbColor && c.bg == bgArgb &&
            std::strncmp(c.text, safe, sizeof(c.text) - 1u) == 0)
        {
            return;
        }
        const size_t copyLen = std::min<size_t>(std::strlen(safe), sizeof(c.text) - 1u);
        std::memcpy(c.text, safe, copyLen);
        c.text[copyLen] = '\0';
        c.color  = argbColor;
        c.bg     = bgArgb;
        c.active = true;
        ps3RsxCoopSetOverlayText(slot, c.text, argbColor, bgArgb);
    }

    // Stage Warp quick menu state (accessible from top-level Pause via L1+R1 in both 1P and 2P)
    bool                 g_stageWarpOpen         = false;
    int                  g_stageWarpIdx          = 1;     // defaults to 1-1 (r100)
    uint32_t             g_stageWarpPrevBtns     = 0u;
    int                  g_stageWarpRepeatDir    = 0;     // -1=up, +1=down
    uint32_t             g_stageWarpRepeatFrames = 0u;
    uint32_t             g_stageWarpSuppressMask = 0u;    // held mask to suppress after closing overlay
    bool                 g_pendingStageWarp      = false;
    StageWarpEntry       g_pendingStageWarpTarget{};

    static inline void clearStageWarpOverlay() noexcept
    {
        for (int i = 0; i < kStageWarpMenuSlotCount; ++i)
            setOverlayCached(kStageWarpMenuSlotBase + i, "", 0u, 0u);
    }

    uint32_t             g_p1       = 0u;
    uint32_t             g_p1Jacket = 0u;
    uint32_t             g_p2       = 0u;
    uint32_t             g_p2Jacket = 0u;
    bool                 g_p2CamReady = false;
    bool                 g_dead[2]    = {false, false};
    bool                 g_dying[2]   = {false, false};
    uint32_t             g_dyingTimer[2]   = {0u, 0u};
    uint32_t             g_dyingElapsed[2] = {0u, 0u};
    bool                 g_bothDeadTriggered = false;

    // Per-player cPartsCamera (class 0x40: enemy grabs, player pummels, 1-down death) & cCamArea shadows
    uint8_t              g_partsCamShadow[2][kPartsCameraSize]{};
    bool                 g_partsCamActive[2]     = {false, false};
    uint32_t             g_partsCamIdleFrames[2] = {0u, 0u};
    int                  g_lastPartsCamOwner     = -1;
    uint8_t              g_savedP1CamBeforeEvt[kPlCameraSize]{};
    bool                 g_evtBorrowedCam        = false;
    uint8_t              g_camAreaShadow[2][kCamAreaSize]{};
    bool                 g_camAreaInit           = false;

    // Per-player cSceAtManager (0x005FEA60) full 20-byte cursor slice (+0x60..+0x73: +0x60, +0x64,
    // +0x68, +0x6C, +0x70) and per-player unit+0x50 CUR_HIT shadows (prevents spurious 15 Hz
    // ENTER/EXIT triggers & building flicker when P1 and P2 straddle visibility/scenario zones).
    constexpr uint32_t kMaxSceAtShadow = 256u;
    struct SceAtUnitShadow
    {
        uint32_t addr      = 0u;
        uint8_t  type35    = 0u;
        bool     curHit[2] = {false, false};
    };
    SceAtUnitShadow      g_sceAtShadow[kMaxSceAtShadow]{};
    uint32_t             g_sceAtShadowCount      = 0u;
    int                  g_sceAtPendingSlot      = -1; // slot currently inside unfrozen cScenario_move
    int                  g_scenBoundSlot         = -1; // slot bound at cScenario_move entry (even if frozen)
    bool                 g_scenFullEvtBefore     = false;
    uint32_t             g_visSlice[2][5]{};
    bool                 g_visPtrValid[2]        = {false, false};
    int                  g_lastEventSlot         = 0;
    uint32_t             g_lastEventTick         = 0u;

    // Rate-limited Pass 39/40 diagnostics
    uint32_t             g_lastVisLogged[2][5]{};
    bool                 g_lastVisLoggedValid[2] = {false, false};
    uint32_t             g_visLogCount           = 0u;
    uint32_t             g_solidLogCount         = 0u;
    uint32_t             g_scrEspTagLogCount     = 0u;
    uint32_t             g_scrEspUnownLogCount   = 0u;
    uint32_t             g_objFlickLogCount      = 0u;
    uint32_t             g_objFlickFrame         = 0u;
    struct ObjFlickSlot
    {
        uint32_t objAddr     = 0u;
        uint32_t lastKey     = 0u; // bit 0..2: fl & 0x00088002, bit 3: alpha <= 0.30f
        uint16_t flipHist    = 0u; // 16-frame rolling toggle bitmask
        uint32_t lastLogFrm  = 0u;
        bool     used        = false;
    };
    constexpr uint32_t   kObjFlickCap            = 512u; // power of 2
    ObjFlickSlot         g_objFlickTbl[kObjFlickCap]{};

    int                  g_boundSlot      = 0;  // 0=P1, 1=P2 currently loaded into cCoreSave/cHeatSys
    int                  g_boundPadSlot   = 0;  // 0=P1, 1=P2 currently loaded into 0x7474A0/0x747618
    int                  g_boundActSlot   = 0;  // 0=P1, 1=P2 currently loaded into 0x568288
    int                  g_boundEmSlot    = 0;  // 0=P1, 1=P2 currently loaded into cEmManage slice
    int                  g_boundHudSlot   = 0;  // 0=P1, 1=P2 currently loaded into cCockpit bars
    int                  g_menuOwner      = 0;  // 0=P1, 1=P2 who opened START/SubScr
    int                  g_rouletteOwner  = -1; // -1=none, 0=P1, 1=P2 active God Reel owner
    bool                 g_rlOpenBeforeP1ActBtn = false;
    uint8_t              g_maskedType3Mask[2]   = {0u, 0u};
    struct ModelFadeSlot
    {
        uint32_t obj      = 0u;
        uint32_t nodesPtr = 0u;
        uint32_t epoch    = 0u;
        uint16_t oid      = 0u;
        uint8_t  b7[2]    = {0xFFu, 0xFFu}; // per-viewport cModel +0x2B7 (far-distance fade)
        uint8_t  bc[2]    = {0xFFu, 0xFFu}; // per-viewport cModel +0x2BC (near-camera fade)
        uint8_t  savedB7  = 0xFFu;          // last +0x2B7 value left in guest RAM
        uint8_t  savedBC  = 0xFFu;          // last +0x2BC value left in guest RAM
    };
    constexpr uint32_t   kModelFadeCap          = 1024u; // power of 2
    ModelFadeSlot        g_modelFadeTbl[kModelFadeCap]{};
    uint32_t             g_modelFadeEpoch       = 1u;
    uint32_t             g_modelFadeLogCount    = 0u;
    uint32_t             g_guardBandLogCount    = 0u;
    std::atomic<uint32_t> g_curRenderSlot{0u};

    uint32_t             g_actBtnRepairLogCount = 0u;
    uint32_t             g_p2HideWallLogCount   = 0u;
    bool                 g_inSameRoomDoorWarp   = false;
    float                g_doorWarpX            = 0.0f;
    float                g_doorWarpY            = 0.0f;
    float                g_doorWarpZ            = 0.0f;
    float                g_doorWarpYaw          = 0.0f;

    // Pass 59b: Shared upgrade capacity trackers (keys/quest items and max/upgrade capacities are shared
    // directly in cCoreSave so any upgrade bought applies to both players, while live HP, live TP, and
    // live Roulette Orbs stay independent per player with 1-down survival!)
    int32_t              g_trackedVitalMax      = 0;
    uint8_t              g_trackedTensionItem   = 0xFFu;
    uint8_t              g_trackedReelCap       = 0u;
    uint8_t              g_trackedComboSt       = 0u;

    // Pass 59: Anti-flicker scenario O-button prompt cache (replayed for the non-evaluated player on alternate frames)
    struct ScenActBtnRec
    {
        uint32_t mgr    = 0u;
        uint32_t prio   = 0u;
        uint32_t icon   = 0u;
        uint32_t param  = 0u;
        uint32_t cbFn   = 0u;
        uint32_t objArg = 0u;
        uint32_t type   = 0u;
    };
    constexpr uint32_t   kMaxScenActRecs        = 8u;
    ScenActBtnRec        g_scenActCache[2][kMaxScenActRecs]{};
    uint32_t             g_scenActCount[2]      = {0u, 0u};
    float                g_scenActPos[2][3]{};
    bool                 g_scenActPosValid[2]   = {false, false};
    bool                 g_inScenarioActCapture = false;
    int                  g_scenActCaptureSlot   = -1;
    int                  g_scenLastAltSlot      = -1;
    bool                 g_scenReplayNeeded     = false;
    uint32_t             g_scenReplayLogCount   = 0u;
    int                  g_pendingScenTriggerSlot   = -1;
    uint32_t             g_pendingScenTriggerFrames = 0u;
    uint32_t             g_p1EdgeBeforeActBtn       = 0u;
    bool                 g_fullEvtBeforeActBtn      = false;

    // Pass 59: Soft-lock watchdogs & yield-safe doorExec tracking
    uint32_t             g_globalPartsCamStuckFrames = 0u;
    uint32_t             g_whiteFadeStallFrames      = 0u;
    bool                 g_whiteFadeLogged           = false;
    bool                 g_doorExecPending           = false;
    uint32_t             g_doorExecDoor              = 0u;
    bool                 g_doorExecSameRoom          = false;
    int8_t               g_doorExecSub               = -1;
    float                g_doorExecP1Pos0[3]{};
    int                  g_doorExecPrevAct           = 0;
    bool                 g_doorExecWarpArmed         = false;

    // Pass 59: Orphaned pummel-victim enemy/boss recovery table
    struct StuckPummelRec
    {
        uint32_t em     = 0u;
        uint16_t frames = 0u;
        uint16_t seen   = 0u;
    };
    constexpr uint32_t   kMaxStuckPummelRecs    = 16u;
    StuckPummelRec       g_stuckPummelTbl[kMaxStuckPummelRecs]{};
    uint16_t             g_stuckPummelEpoch     = 1u;

    // Pass 59: Per-viewport camera-proximity alpha fade (0x2A87E8 / 0x276478 / 0x123160)
    struct VpObjFadeRec
    {
        uint32_t obj      = 0u;
        float    alpha[2] = {1.0f, 1.0f};
        uint32_t fl10[2]  = {0u, 0u};
    };
    constexpr uint32_t   kMaxVpObjFade          = 128u;
    VpObjFadeRec         g_vpObjFadeList[kMaxVpObjFade]{};
    uint32_t             g_vpObjFadeCount       = 0u;
    bool                 g_inMoveObjLoop        = false;

    // Pass 65/66: Native 2P teleports, cutscenes, barriers, rumble, dual-listener 3D audio, Ring & pickups
    bool                 g_inCoopPlace               = false;
    uint32_t             g_pendingRegroupFrames      = 0u;
    int                  g_pendingRegroupSlot        = 0;
    const char          *g_pendingRegroupReason      = "none";
    bool                 g_pendingEventRevive        = false;
    uint32_t             g_pendingBarrierCheckFrames = 0u;
    uint32_t             g_barrierLosProofFrames     = 0u;
    int                  g_pendingBarrierAnchorSlot  = 0;
    bool                 g_barrierAllowEnemyProof    = false;
    uint32_t             g_barrierCallerVa           = 0u;
    bool                 g_cEventEndPending          = false;
    bool                 g_eventHiddenP2             = false;
    bool                 g_preCEventValid            = false;
    int                  g_preCEventTriggerSlot      = 0;
    bool                 g_barrierLockedDuringCEvent = false;
    float                g_preCEventPos[2][3]{};
    float                g_preCEventYaw[2]{};
    bool                 g_preSoftEvtValid           = false;
    int                  g_preSoftEvtTriggerSlot     = 0;
    bool                 g_barrierLockedDuringSoftEvt = false;
    bool                 g_lastBarrierLockValid      = false;
    uint16_t             g_lastBarrierLockRoom       = 0u;
    uint32_t             g_lastBarrierLockTick       = 0u;
    uint32_t             g_liveGameplayTick          = 0u;
    int                  g_chihuahuaOwnerSlot        = -1;
    float                g_preSoftEvtPos[2][3]{};
    float                g_preSoftEvtYaw[2]{};
    struct PendingP1RestoreState
    {
        bool        active     = false;
        uint32_t    framesLeft = 0u;
        float       prePos[3]{};
        float       preYaw     = 0.0f;
        float       exitPos[3]{};
        float       exitYaw    = 0.0f;
        float       d0         = 0.0f;
        float       d0ToPreP2  = 0.0f;
        const char *tag        = "EVENT";
    };
    PendingP1RestoreState g_pendingP1Restore{};
    bool                  g_lastP2RestoreValid       = false;
    uint32_t              g_lastP2RestoreTick        = 0u;
    uint32_t              g_lastNullCpMgr            = 0u;
    uint16_t              g_lastNullCpRoom           = 0u;
    uint32_t              g_lastNullCpTick           = 0u;
    uint32_t              g_lastNullCpLiveTick       = 0u;
    int                   g_lastNullCpSlot           = 0;
    uint32_t              g_lastNullCpPosBits[3]{};
    uint32_t             g_softEvtType               = 0u;
    int                  g_softEvtSuspendedSlot      = -1;
    bool                 g_softEvtEndPending         = false;
    uint32_t             g_softEvtEndType            = 0u;

    uint8_t              g_p2ActQueue[0x200u]{};
    uint32_t             g_rumble60Tick             = 0u;

    uint8_t              g_p1Listener[0x50u]{};
    uint8_t              g_p2Listener[0x50u]{};
    bool                 g_p2ListenerValid          = false;

    struct RingP2Backup
    {
        bool     valid = false;
        int32_t  vitalMax = 100;
        int32_t  vital    = 100;
        uint8_t  godItem[6]{};
        uint8_t  heatSysBytes[sizeof(PlayerProfile::heatSysBytes)]{};
        bool     heatValid = false;
    };
    RingP2Backup         g_ringSavedP2{};

    struct RecentOwnerRec
    {
        uint32_t obj   = 0u;
        uint32_t frame = 0u;
        int8_t   slot  = -1;
    };
    constexpr uint32_t   kMaxRecentHits   = 32u;
    constexpr uint32_t   kMaxRecentProps  = 32u;
    constexpr uint32_t   kMaxItemPickers  = 16u;
    RecentOwnerRec       g_recentHitTbl[kMaxRecentHits]{};
    uint32_t             g_recentHitCursor  = 0u;
    RecentOwnerRec       g_recentPropTbl[kMaxRecentProps]{};
    uint32_t             g_recentPropCursor = 0u;
    RecentOwnerRec       g_itemPickerTbl[kMaxItemPickers]{};
    uint32_t             g_itemPickerCursor = 0u;
    int                  g_moveObjCurCamSlot    = 0;
    bool                 g_inCamFadeHook        = false;
    bool                 g_inSetSkillHook = false;
    bool                 g_inSetReelHook  = false;
    bool                 g_inP2Init       = false; // True unconditionally during P2 Initialize (even ORIGINAL)
    bool                 g_spawningP2     = false;
    uint32_t             g_spawningP2Ptr  = 0u;
    uint8_t              g_p2PreferredCostume = 0u; // 0 = ORIGINAL (Cat Fighter default for P2)
    uint8_t              g_p2ActiveCostume    = 0u;
    std::string          g_modsDir;

    uint32_t             g_inlineDlgLogCount    = 0u;
    constexpr uint32_t   kMaxHeap2Spill         = 1024u;
    struct Heap2SpillRec
    {
        uint32_t ptr       = 0u;
        uint32_t ownerHeap = 0u;
    };
    Heap2SpillRec        g_heap2SpillPtrs[kMaxHeap2Spill]{};
    uint32_t             g_heap2SpillCount      = 0u;
    uint32_t             g_heap2SpillLogCount   = 0u;
    uint32_t             g_setupFailLogCount    = 0u;

    struct CustomP1HostAssets
    {
        bool                 attempted           = false;
        bool                 loaded              = false;
        bool                 partitionReserved   = false;
        std::vector<uint8_t> tm3;
        std::vector<uint8_t> plScr;
        std::vector<uint8_t> elBodyScr;
        std::vector<uint8_t> elHeadScr;
        std::vector<uint8_t> elHandsScr;
        std::vector<uint8_t> emptyScr;
        uint32_t             elBodyMdbOff        = 0u;
        uint32_t             emptyMdbOff         = 0u;
        uint32_t             guestTm3Addr        = 0u;
        uint32_t             guestPlAddr         = 0u;
        uint32_t             guestElBodyAddr     = 0u;
        uint32_t             guestElHeadAddr     = 0u;
        uint32_t             guestElHandsAddr    = 0u;
        uint32_t             guestEmptyPlAddr    = 0u;
        uint32_t             guestEmptyEl41Addr  = 0u;
        uint32_t             guestEmptyElVarAddr = 0u;
        uint32_t             totalStagedBytes    = 0u;
        uint32_t             holeStagedBytes     = 0u;
        uint8_t              unionMode           = 0u; // 0=none, 1=gameplay(plScr), 2=cutscene(elBody+elHead)
        uint16_t             elBodyCurBones      = 32u;
        uint32_t             csObjs[4]{};
        uint16_t             csObjIds[4]{};
        uint32_t             unionLogCount       = 0u;
        uint32_t             swappedObjs[12]{};
        uint32_t             swapLogCount        = 0u;
    };
    CustomP1HostAssets    g_custom_p1{};

    struct CatTailPhysics
    {
        bool     init          = false;
        bool     logged        = false;
        uint32_t prevObj       = 0u;
        uint32_t lastStepFrame = 0xFFFFFFFFu;
        uint64_t prevUs        = 0u;
        float    prevX      = 0.0f;
        float    prevY      = 0.0f;
        float    prevZ      = 0.0f;
        float    prevYaw    = 0.0f;
        float    phase      = 0.0f;
        float    rx[3]{};
        float    ry[3]{};
        float    vrx[3]{};
        float    vry[3]{};
    };

    struct CatHostAssets
    {
        static constexpr uint32_t kVoiceSlots = 52u;
        bool                 attempted        = false;
        bool                 loaded           = false;
        std::vector<uint8_t> tm3;
        std::vector<uint8_t> plScr;
        std::vector<uint8_t> emptyScr;
        uint32_t             emptyMdbOff      = 0u;
        uint32_t             guestTm3Addr     = 0u;
        uint32_t             guestPlAddr      = 0u;
        uint32_t             guestEmptyAddr   = 0u;
        uint32_t             totalPrimary     = 0u;
        uint32_t             swapLogCount     = 0u;
        bool                 voiceAttempted   = false;
        bool                 voiceLoaded      = false;
        uint32_t             voiceClipOff[kVoiceSlots]{};
        uint32_t             voiceClipLen[kVoiceSlots]{};
        std::vector<int16_t> voicePcm;
        uint32_t             voiceRng         = 0xC47F1647u;
        uint32_t             lastProvokeIdx   = 99u;
        uint32_t             lastAfsIdx       = 99u;
        uint32_t             voiceLogCount    = 0u;
        CatTailPhysics       tail{};
    };
    CatHostAssets        g_cat{};

    uint32_t             g_toastFrames    = 0u;
    uint32_t             g_lastToastParity = 0xFFFFFFFFu;
    char                 g_toastText[48]{};
    uint32_t             g_toastColor     = 0xFFFFE066u;
    uint32_t             g_scenarioAltern = 0u;
    uint32_t             g_cachedDrawFbp  = 0u;
    uint32_t             g_cachedDrawZbp  = 0xFFFFu; // auto-clear active depth targets (God Hand ZBP=0xF8)

    struct AsyncP2Params
    {
        uint32_t drawFbp          = 0u;
        uint32_t w                = 512u;
        uint32_t h                = 448u;
        uint32_t token            = 0u;
        int      halfIdx          = 1;     // 0=top (P1), 1=bottom (P2)
        int      commitMode       = 1;     // 1=both split, 2=P1 dead spec P2, 3=P2 dead spec P1
        bool     isSpec           = false;
        bool     singleHalfCommit = false; // true in alternating-half mode: flip only halfIdx
    };
    AsyncP2Params         g_asyncP2Params{};
    std::atomic<uint32_t> g_asyncP2Token{0u};
    std::atomic<bool>     g_asyncP2CallbackDone{true};
    std::atomic<uint64_t> g_asyncVifDoneUs{0ull};
    std::atomic<uint64_t> g_asyncVifRunUs{0ull};
    std::atomic<uint64_t> g_syncVifDoneUs{0ull};
    std::atomic<uint64_t> g_syncVifRunUs{0ull};
    std::atomic<uint8_t>  g_halfCapturedMask{0u}; // bit0=P1 half valid, bit1=P2 half valid
    bool                  g_asyncP2Armed          = false;

    // Pass 39 adaptive Johnson-rule split-screen Trans order & Pass 45 split-screen pacing
    // (keeps BOTH top/bottom split-screen viewports always visible; NO single shared camera!).
    //   g_splitPaceMode:
    //     0 = DUAL (default: always true 30/30 Hz dual-viewport, ZERO switching / ZERO 15 Hz drops!)
    //     1 = AUTO (true 30/30 Hz; only drops to ALT on extreme <20 FPS brawls, or on div=1 60 FPS)
    //     2 = ALT  (always alternating-half; pairs with L3+R3 60 FPS for ~55-60 sim / ~28-30 Hz each)
    // Toggle live via L3 in top-level Pause menu!
    uint8_t               g_splitPaceMode         = 0u;
    // Pass 62: Split-screen atmospheric fog + far-plane OBB culling preset (cycle via L2 on Pause):
    //   0 = OFF   (stock retail fog & far plane)
    //   1 = MED   (default ON: fog 18..46 m, far-clip 48 m)
    //   2 = CLOSE (fog 11..32 m, far-clip 34 m — strongest VU1/EE culling boost)
    //   3 = FAR   (fog 28..62 m, far-clip 64 m — subtle mist & culling)
    uint8_t               g_splitFogMode          = 1u;
    uint16_t              g_fogLogRoom            = 0xFFFFu;
    uint8_t               g_fogLogMode            = 0xFFu;
    std::atomic<uint32_t> g_splitFogClearRgba{0x00000000u};
    bool                  g_altHalfActive         = false;
    bool                  g_frameAltHalf          = false;
    int                   g_frameAltSlot          = 0;
    int                   g_altHalfNextSlot       = 0;
    uint32_t              g_splitDualWarmup       = 0u;
    uint32_t              g_altEnterStreak        = 0u;
    uint32_t              g_altExitStreak         = 0u;
    uint32_t              g_altSwitches           = 0u;
    uint32_t              g_altLogCount           = 0u;
    uint64_t              g_prevSplitEndUs        = 0ull;
    float                 g_emaFrameWallMs        = 33.3f;

    bool                  g_preferP2First         = false;
    int                   g_frameTransSlot        = 0;
    bool                  g_p1HudDeferred         = false;
    uint32_t              g_orderSwitchStreak     = 0u;
    uint32_t              g_orderRelaxStreak      = 0u;
    uint32_t              g_orderSwitches         = 0u;
    uint32_t              g_orderLogCount         = 0u;
    uint64_t              g_frameStartUs          = 0ull;
    uint64_t              g_frameTransStartUs     = 0ull;
    uint64_t              g_frameTransUs          = 0ull;
    int                   g_prevAsyncSlot         = -1;
    bool                  g_emaInit               = false;
    float                 g_emaEeMoveMs           = 12.0f;
    float                 g_emaEeTransMs[2]       = {9.0f, 9.0f};
    float                 g_emaVuMs[2]            = {14.0f, 14.0f};

    struct PerfWindowAccum
    {
        uint64_t startUs      = 0ull;
        uint32_t frames       = 0u;
        uint32_t p2FirstFrms  = 0u;
        uint32_t altFrms      = 0u;
        double   sumMoveMs    = 0.0;
        double   sumTr1Ms     = 0.0;
        double   sumTr2Ms     = 0.0;
        double   sumDrPrevMs  = 0.0;
        double   sumDr1Ms     = 0.0;
        double   sumVuMs[2]   = {0.0, 0.0};
        uint32_t vuCnt[2]     = {0u, 0u};
        uint32_t swStart      = 0u;
        uint32_t altSwStart   = 0u;
        uint32_t fcCullStart  = 0u;
        uint32_t fcTestStart  = 0u;
    };
    PerfWindowAccum       g_perfWin{};
    uint32_t              g_p2ActBtnLogCount      = 0u;
    uint32_t              g_lastP2ActSig          = 0u;
    uint32_t              g_aiParityCounter       = 0u;
    bool                  g_preCoopSixtyFps       = true;
    int                   g_lastObservedSixtyFps  = -1;
    bool                  g_subScrYielded         = false;
    uint32_t              g_subScrYieldRa         = 0u;
    uint32_t              g_subScrYieldSub        = 0u;
    int                   g_subScrYieldOwner      = 0;

    PlayerProfile        g_prof[2]{};
    PlayerProfile        g_checkpointP2{};
    bool                 g_hasCheckpointP2 = false;
    EmMgrPlayerSlice     g_emSlice[2]{};
    HudPlayerShadow      g_hudShadow[2]{};
    uint8_t              g_actBtnShadow[2][kActionBtnMgrSize]{};
    bool                 g_actBtnInit = false;

    // Live pad snapshots (raw un-inverted for clean prevHeld edge tracking + effective per-player copy)
    uint8_t              g_padRawDecoded[2][kPadDecodedSize]{};
    uint8_t              g_padDecoded[2][kPadDecodedSize]{};
    uint8_t              g_padAction[2][kPadActionSize]{};
    bool                 g_padSnapValid = false;

    // Re-entrancy guard around MoveObj / split render
    bool                 g_inSplitPass = false;
    bool                 g_p2ActBtnTickedThisFrame = false;

    CostumeHostCache     g_costumeCache{};

    // -------------------------------------------------------------------------
    // Independent P2 Moveset Host Cache (full plXX.dat in PS3 XDR RAM, 0 B Heap 2!)
    // -------------------------------------------------------------------------
    struct PlDatSubEntry
    {
        uint32_t off  = 0u;
        uint32_t len  = 0u;
        uint8_t  type = 0u; // 1 = MOT (mtb3), 2 = SEQ (SEQ\0), 0 = other
    };
    struct PlDatOffIdx
    {
        uint32_t off    = 0u;
        uint16_t subIdx = 0u;
    };
    struct P2MovesetHostCache
    {
        bool                       valid           = false;
        uint8_t                    loadedCostumeNo = 0xFFu;
        std::vector<uint8_t>       dat;
        std::vector<PlDatSubEntry> subs;
    };
    P2MovesetHostCache         g_p2Moveset{};
    uint32_t                   g_p1DatCacheBase   = 0u;
    uint32_t                   g_p1DatCacheSpan   = 0u;
    std::vector<PlDatOffIdx>   g_p1DatSortedOffs;
    int32_t                    g_p2StagedMotIdx   = -1;
    uint32_t                   g_p2StagedMotSlot  = 0u;
    int32_t                    g_p2StagedSeqIdx   = -1;
    uint32_t                   g_p2StagedSeqSlot  = 0u;
    uint8_t                    g_p1ActiveCostume  = 0u;

    static void resetP2MovesetStaging() noexcept
    {
        g_p2StagedMotIdx  = -1;
        g_p2StagedMotSlot = 0u;
        g_p2StagedSeqIdx  = -1;
        g_p2StagedSeqSlot = 0u;
        g_p1DatCacheBase  = 0u;
        g_p1DatCacheSpan  = 0u;
        g_p1DatSortedOffs.clear();
    }

    static bool loadP2MovesetIntoHostCache(uint8_t costumeNo) noexcept
    {
        if (costumeNo > 7u)
            return false;
        if (g_p2Moveset.valid && g_p2Moveset.loadedCostumeNo == costumeNo)
            return true;

        const CostumeAfsInfo *info = nullptr;
        for (const auto &e : kCostumeTable) {
            if (e.costumeNo == costumeNo) {
                info = &e;
                break;
            }
        }
        if (!info)
            return false;

        std::vector<uint8_t> dat;
        const bool ok = godhand::ps3::readDataAfsEntryByIndex(info->primaryAfsIdx, dat) ||
                        godhand::ps3::readDataAfsFile(info->primaryAfsName, dat);
        if (!ok || dat.size() < 0x10000u) {
            godhand::ps3::ttyLog("[GH-COOP][P2-MOVESET] WARN: failed reading %s (idx=%u)",
                                 info->primaryAfsName, info->primaryAfsIdx);
            godhand::ps3::flushTtyLogs();
            return false;
        }

        const uint32_t datSize = static_cast<uint32_t>(dat.size());
        const uint32_t nSub    = ps3::le_load_u32(dat.data());
        if (nSub < 4u || nSub > 2048u || (4u + nSub * 8u) > datSize) {
            godhand::ps3::ttyLog("[GH-COOP][P2-MOVESET] WARN: bad DAT header in %s (nSub=%u size=%u)",
                                 info->primaryAfsName, nSub, datSize);
            godhand::ps3::flushTtyLogs();
            return false;
        }

        std::vector<PlDatSubEntry> subs(nSub);
        uint32_t motCnt = 0u, seqCnt = 0u;
        for (uint32_t i = 0u; i < nSub; ++i) {
            const uint32_t off = ps3::le_load_u32(dat.data() + 4u + i * 4u);
            if (off == 0u || off + 4u > datSize)
                continue;
            uint32_t nxt = datSize;
            for (uint32_t j = i + 1u; j < nSub; ++j) {
                const uint32_t o2 = ps3::le_load_u32(dat.data() + 4u + j * 4u);
                if (o2 > off && o2 <= datSize) {
                    nxt = o2;
                    break;
                }
            }
            uint32_t len = nxt - off;
            uint8_t  tp  = 0u;
            const uint8_t *p = dat.data() + off;
            if (p[0] == 'm' && p[1] == 't' && p[2] == 'b' && p[3] == '3') {
                tp = 1u;
                ++motCnt;
            } else if (p[0] == 'S' && p[1] == 'E' && p[2] == 'Q' && p[3] == '\0') {
                tp = 2u;
                ++seqCnt;
                // Trim trailing zero padding on the final sub-entry so SEQ always fits in kP2SeqSlotSize
                if (len > kP2SeqSlotSize) {
                    uint32_t nz = len;
                    while (nz > 16u && p[nz - 1u] == 0u)
                        --nz;
                    len = std::min<uint32_t>(len, (nz + 15u) & ~15u);
                }
            }
            subs[i].off  = off;
            subs[i].len  = len;
            subs[i].type = tp;
        }

        g_p2Moveset.dat             = std::move(dat);
        g_p2Moveset.subs            = std::move(subs);
        g_p2Moveset.loadedCostumeNo = costumeNo;
        g_p2Moveset.valid           = true;
        g_p2StagedMotIdx            = -1;
        g_p2StagedSeqIdx            = -1;

        godhand::ps3::ttyLog("[GH-COOP][P2-MOVESET] Loaded %s (cost=%u, %u B, nSub=%u, MOT=%u, SEQ=%u)",
                             info->name, static_cast<unsigned>(costumeNo), datSize, nSub, motCnt, seqCnt);
        godhand::ps3::flushTtyLogs();
        return true;
    }

    static bool ensureP1DatOffTable(const uint8_t *rdram, uint32_t datBase) noexcept
    {
        if (!rdram || !validRange(datBase, 0x100u))
            return false;
        if (g_p1DatCacheBase == datBase && !g_p1DatSortedOffs.empty())
            return true;

        const uint32_t nSub = rdU32(rdram, datBase);
        if (nSub < 4u || nSub > 2048u || !validRange(datBase, 4u + nSub * 4u))
            return false;

        g_p1DatSortedOffs.clear();
        g_p1DatSortedOffs.reserve(nSub);
        uint32_t maxOff = 0u;
        for (uint32_t i = 0u; i < nSub; ++i) {
            const uint32_t off = rdU32(rdram, datBase + 4u + i * 4u);
            if (off == 0u || off > 0x00400000u)
                continue;
            g_p1DatSortedOffs.push_back(PlDatOffIdx{ off, static_cast<uint16_t>(i) });
            if (off > maxOff)
                maxOff = off;
        }
        if (g_p1DatSortedOffs.empty())
            return false;
        std::sort(g_p1DatSortedOffs.begin(), g_p1DatSortedOffs.end(),
                  [](const PlDatOffIdx &a, const PlDatOffIdx &b) {
                      return (a.off != b.off) ? (a.off < b.off) : (a.subIdx < b.subIdx);
                  });
        g_p1DatCacheBase = datBase;
        // Include last entry span (+0x40000u headroom, clamped to RDRAM end)
        const uint32_t maxSpan = (datBase < kRdramSize) ? (kRdramSize - datBase) : 0u;
        g_p1DatCacheSpan = std::min<uint32_t>(maxOff + 0x00040000u, maxSpan);
        return true;
    }

    static int32_t lookupP1DatSubIdx(uint32_t relOff) noexcept
    {
        size_t lo = 0u;
        size_t hi = g_p1DatSortedOffs.size();
        while (lo < hi) {
            const size_t mid = lo + ((hi - lo) >> 1u);
            if (g_p1DatSortedOffs[mid].off < relOff)
                lo = mid + 1u;
            else
                hi = mid;
        }
        if (lo < g_p1DatSortedOffs.size() && g_p1DatSortedOffs[lo].off == relOff)
            return static_cast<int32_t>(g_p1DatSortedOffs[lo].subIdx);
        return -1;
    }

    static void showToast(const char *msg, uint32_t frames = 150u, uint32_t argb = 0xFFFFE066u) noexcept
    {
        if (!msg)
            return;
        std::strncpy(g_toastText, msg, sizeof(g_toastText) - 1u);
        g_toastText[sizeof(g_toastText) - 1u] = '\0';
        // updateOverlayBadges decrements once per game frame (60 Hz in 60 FPS, 30 Hz in 30 FPS)
        g_toastFrames = ps3_sixty_fps_is_enabled() ? (frames * 2u) : frames;
        g_toastColor  = argb;
    }

    static const char *costumeName(uint8_t cno) noexcept
    {
        for (const auto &c : kCostumeTable) {
            if (c.costumeNo == cno)
                return c.name;
        }
        return "ALT";
    }

    // -------------------------------------------------------------------------
    // _DATA.AFS Costume Loader (routed via PS2CdImage + ps3_premium_mod overlay!)
    // -------------------------------------------------------------------------
    static bool loadCostumeIntoHostCache(uint8_t costumeNo) noexcept
    {
        if (costumeNo <= 1u) {
            g_costumeCache.valid = false;
            g_costumeCache.loadedCostumeNo = costumeNo;
            return false; // ORIGINAL / ORIGINAL 2X -> Cat Fighter for P2
        }
        if (g_costumeCache.valid && g_costumeCache.loadedCostumeNo == costumeNo)
            return true;

        const CostumeAfsInfo *info = nullptr;
        for (const auto &e : kCostumeTable) {
            if (e.costumeNo == costumeNo) {
                info = &e;
                break;
            }
        }
        if (!info)
            return false;

        std::vector<uint8_t> priDat;
        std::vector<uint8_t> compDat;
        const bool priOk = godhand::ps3::readDataAfsFile(info->primaryAfsName, priDat) ||
                           godhand::ps3::readDataAfsEntryByIndex(info->primaryAfsIdx, priDat);
        const bool compOk = godhand::ps3::readDataAfsFile(info->compAfsName, compDat) ||
                            godhand::ps3::readDataAfsEntryByIndex(info->compAfsIdx, compDat);

        if (!priOk || !compOk) {
            godhand::ps3::ttyLog("[GH-COOP] WARN: costume %s _DATA.AFS read failed (pri=%d/%s cmp=%d/%s)",
                                 info->name, priOk ? 1 : 0, info->primaryAfsName,
                                 compOk ? 1 : 0, info->compAfsName);
            godhand::ps3::flushTtyLogs();
            return false;
        }

        const uint32_t priSize = static_cast<uint32_t>(priDat.size());
        const uint32_t cmpSize = static_cast<uint32_t>(compDat.size());
        if (priSize < 0x10000u || cmpSize < 0x100u || cmpSize > kP2CostumeCompMax) {
            godhand::ps3::ttyLog("[GH-COOP] WARN: costume %s unexpected sizes pri=%u cmp=%u",
                                 info->name, priSize, cmpSize);
            godhand::ps3::flushTtyLogs();
            return false;
        }

        const uint32_t nSub = ps3::le_load_u32(priDat.data() + 0u);
        const uint32_t o0   = ps3::le_load_u32(priDat.data() + 4u);  // [0] TM3
        const uint32_t o1   = ps3::le_load_u32(priDat.data() + 8u);  // [1] MD
        const uint32_t o2   = ps3::le_load_u32(priDat.data() + 12u); // [2] TXE
        if (nSub < 4u || o0 >= o1 || o1 >= o2 || o2 > priSize) {
            godhand::ps3::ttyLog("[GH-COOP] WARN: costume %s bad DAT hdr n=%u o=%u/%u/%u pri=%u",
                                 info->name, nSub, o0, o1, o2, priSize);
            godhand::ps3::flushTtyLogs();
            return false;
        }

        const uint32_t tm3Sz      = o1 - o0;
        const uint32_t mdSz       = o2 - o1;
        const uint32_t tm3Aligned = (tm3Sz + 63u) & ~63u;
        const uint32_t mdAligned  = (mdSz + 63u) & ~63u;
        if (tm3Aligned + mdAligned > kP2CostumePrimaryMax) {
            godhand::ps3::ttyLog("[GH-COOP] WARN: costume %s TM3+MD (%u B) exceeds hole (%u B)",
                                 info->name, tm3Aligned + mdAligned, kP2CostumePrimaryMax);
            godhand::ps3::flushTtyLogs();
            return false;
        }

        g_costumeCache.tm3.assign(priDat.begin() + o0, priDat.begin() + o1);
        g_costumeCache.md.assign(priDat.begin() + o1, priDat.begin() + o2);
        g_costumeCache.compDat         = std::move(compDat);
        g_costumeCache.loadedCostumeNo = costumeNo;
        g_costumeCache.guestTm3Addr    = kP2CostumePrimaryBase;
        g_costumeCache.guestMdAddr     = kP2CostumePrimaryBase + tm3Aligned;
        g_costumeCache.valid           = true;

        godhand::ps3::ttyLog("[GH-COOP] Loaded P2 costume %s (no=%u): TM3=%u B MD=%u B COMP=%u B",
                             info->name, static_cast<unsigned>(costumeNo),
                             static_cast<unsigned>(g_costumeCache.tm3.size()),
                             static_cast<unsigned>(g_costumeCache.md.size()),
                             static_cast<unsigned>(g_costumeCache.compDat.size()));
        godhand::ps3::flushTtyLogs();
        return true;
    }

    static bool readModBinaryFile(const std::string &path, std::vector<uint8_t> &out,
                                  uint64_t maxBytes = 0x00100000u) noexcept
    {
        out.clear();
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
        s32 fd = -1;
        if (sysLv2FsOpen(path.c_str(), SYS_O_RDONLY, &fd, 0, nullptr, 0) != 0 || fd < 0)
            return false;
        u64 fsize = 0u, zero = 0u;
        const bool seekOk = (sysLv2FsLSeek64(fd, 0u, SEEK_END, &fsize) == 0) &&
                            (sysLv2FsLSeek64(fd, 0u, SEEK_SET, &zero) == 0) &&
                            fsize >= 64u && fsize <= maxBytes;
        if (!seekOk) {
            (void)sysLv2FsClose(fd);
            return false;
        }
        out.resize(static_cast<size_t>(fsize));
        size_t got = 0u;
        while (got < out.size()) {
            u64 nread = 0u;
            if (sysLv2FsRead(fd, out.data() + got, static_cast<u64>(out.size() - got), &nread) != 0 || nread == 0u) {
                (void)sysLv2FsClose(fd);
                out.clear();
                return false;
            }
            got += static_cast<size_t>(nread);
        }
        (void)sysLv2FsClose(fd);
        return true;
#else
        FILE *fp = std::fopen(path.c_str(), "rb");
        if (!fp)
            return false;
        if (std::fseek(fp, 0, SEEK_END) != 0) {
            std::fclose(fp);
            return false;
        }
        const long sz = std::ftell(fp);
        if (sz < 64 || static_cast<uint64_t>(sz) > maxBytes || std::fseek(fp, 0, SEEK_SET) != 0) {
            std::fclose(fp);
            return false;
        }
        out.resize(static_cast<size_t>(sz));
        const size_t got = std::fread(out.data(), 1u, out.size(), fp);
        std::fclose(fp);
        if (got != out.size()) {
            out.clear();
            return false;
        }
        return true;
#endif
    }

    static bool readScrHeaderBuf(const uint8_t *buf, size_t sz, uint32_t &outMdbOff, uint16_t &outBones) noexcept
    {
        if (!buf || sz < 0x30u || std::memcmp(buf, "scr\0", 4u) != 0)
            return false;
        const uint32_t n0 = ps3::le_load_u32(buf + 0x10u);
        if (n0 > sz - 0x10u)
            return false;
        const int32_t mrel = static_cast<int32_t>(ps3::le_load_u32(buf + n0));
        const int64_t moff64 = static_cast<int64_t>(n0) + static_cast<int64_t>(mrel);
        if (moff64 < 0 || static_cast<uint64_t>(moff64) + 0x20u > sz)
            return false;
        const uint32_t moff = static_cast<uint32_t>(moff64);
        if (std::memcmp(buf + moff, "mdb\0", 4u) != 0)
            return false;
        outMdbOff = moff;
        outBones = ps3::le_load_u16(buf + moff + 8u);
        return true;
    }

    static bool readScrBoneCountRdram(const uint8_t *rdram, uint32_t mdPtr, uint16_t &outBones) noexcept
    {
        if (!rdram || !validRange(mdPtr, 0x30u) || std::memcmp(rdram + mdPtr, "scr\0", 4u) != 0)
            return false;
        const uint32_t n0 = rdU32(rdram, mdPtr + 0x10u);
        if (n0 >= 0x01000000u || !validRange(mdPtr + n0, 0x10u))
            return false;
        const int32_t mrel = static_cast<int32_t>(rdU32(rdram, mdPtr + n0));
        if (mrel <= -0x01000000 || mrel >= 0x01000000)
            return false;
        const uint32_t mAddr = static_cast<uint32_t>(static_cast<int32_t>(mdPtr + n0) + mrel);
        if (!validRange(mAddr, 0x20u) || std::memcmp(rdram + mAddr, "mdb\0", 4u) != 0)
            return false;
        outBones = rdU16(rdram, mAddr + 8u);
        return true;
    }

    static bool isCustomP1CutsceneGeneHeadScr(const uint8_t *rdram, uint32_t mdPtr) noexcept
    {
        if (!rdram || !validRange(mdPtr, 0x30u) || std::memcmp(rdram + mdPtr, "scr\0", 4u) != 0)
            return false;
        const uint16_t count = rdU16(rdram, mdPtr + 8u);
        if (count < 14u || count > 24u)
            return false;
        bool hasEyl = false, hasZ11 = false, hasEyeR = false;
        for (uint16_t i = 0u; i < count; ++i) {
            if (!validRange(mdPtr + 0x10u + i * 4u, 4u))
                continue;
            const uint32_t nOff = rdU32(rdram, mdPtr + 0x10u + i * 4u);
            if (!validRange(mdPtr + nOff, 0x14u))
                continue;
            const char *nm = reinterpret_cast<const char *>(rdram + mdPtr + nOff + 8u);
            if (std::strncmp(nm, "z_Eyl01", 7u) == 0) hasEyl = true;
            else if (std::strncmp(nm, "z_11", 4u) == 0) hasZ11 = true;
            else if (std::strncmp(nm, "eye_R", 5u) == 0) hasEyeR = true;
        }
        return hasEyl && hasZ11 && hasEyeR;
    }

    static inline bool isCustomP1GameplayCoatId(uint16_t id) noexcept
    {
        // Pass 70: 0x0103 is the playable Chihuahua (pl03, vtable 0x0041B730, 23 bones), not a coat.
        // All gameplay outfit coats instantiate under runtime objId 0x0101 in func_0030FE68.
        return id == 0x0101u;
    }

    static inline bool isCustomP1CutsceneBodyId(uint16_t id) noexcept
    {
        return id == 0x0600u || id == 0x0605u ||
               id == 0x0690u || id == 0x0693u || id == 0x0696u ||
               id == 0x06F0u || id == 0x06F2u || id == 0x06F6u;
    }

    static inline bool isCustomP1CutsceneHeadId(uint16_t id) noexcept
    {
        return id == 0x0601u || id == 0x0606u;
    }

    static inline bool isCustomP1CutsceneHandsId(uint16_t id) noexcept
    {
        return id == 0x0602u || id == 0x0607u ||
               id == 0x0691u || id == 0x0694u || id == 0x0697u ||
               id == 0x06F1u || id == 0x06F3u || id == 0x06F7u;
    }

    static inline bool isCustomP1CutsceneHideAddonId(uint16_t id) noexcept
    {
        return id == 0x0603u ||
               id == 0x0692u || id == 0x0695u || id == 0x0698u ||
               id == 0x069Au || id == 0x069Bu || id == 0x069Cu;
    }

    static inline void trackCustomP1SwappedObj(uint32_t obj, bool swapped) noexcept
    {
        if (obj == 0u)
            return;
        size_t freeIdx = sizeof(g_custom_p1.swappedObjs) / sizeof(g_custom_p1.swappedObjs[0]);
        for (size_t i = 0u; i < sizeof(g_custom_p1.swappedObjs) / sizeof(g_custom_p1.swappedObjs[0]); ++i) {
            if (g_custom_p1.swappedObjs[i] == obj) {
                if (!swapped)
                    g_custom_p1.swappedObjs[i] = 0u;
                return;
            }
            if (g_custom_p1.swappedObjs[i] == 0u && freeIdx == sizeof(g_custom_p1.swappedObjs) / sizeof(g_custom_p1.swappedObjs[0]))
                freeIdx = i;
        }
        if (swapped) {
            const size_t dst = (freeIdx < sizeof(g_custom_p1.swappedObjs) / sizeof(g_custom_p1.swappedObjs[0])) ? freeIdx : 0u;
            g_custom_p1.swappedObjs[dst] = obj;
        }
    }

    static inline bool isCustomP1SwappedObj(uint32_t obj) noexcept
    {
        if (obj == 0u)
            return false;
        for (uint32_t s : g_custom_p1.swappedObjs) {
            if (s == obj)
                return true;
        }
        return false;
    }

    static bool ensureCustomP1StagedInRdram(uint8_t *rdram) noexcept
    {
        if (!rdram)
            return false;

        if (!g_custom_p1.attempted) {
            g_custom_p1.attempted = true;
            const std::string candidates[2] = {
                g_modsDir.empty() ? std::string("/dev_hdd0/game/GHPORT001/USRDIR/mods") : g_modsDir,
                std::string("/dev_hdd0/game/GHPORT001/USRDIR/mods"),
            };
            std::string chosenDir;
            for (const std::string &dir : candidates) {
                if (readModBinaryFile(dir + "/custom_p1_tm3.bin", g_custom_p1.tm3)) {
                    chosenDir = dir;
                    break;
                }
            }
            const bool rdOk = !chosenDir.empty() &&
                              readModBinaryFile(chosenDir + "/custom_p1_pl_scr.bin", g_custom_p1.plScr) &&
                              readModBinaryFile(chosenDir + "/custom_p1_el_body_scr.bin", g_custom_p1.elBodyScr) &&
                              readModBinaryFile(chosenDir + "/custom_p1_el_head_scr.bin", g_custom_p1.elHeadScr) &&
                              readModBinaryFile(chosenDir + "/custom_p1_el_hands_scr.bin", g_custom_p1.elHandsScr) &&
                              readModBinaryFile(chosenDir + "/custom_p1_empty_scr.bin", g_custom_p1.emptyScr);
            if (!rdOk) {
                godhand::ps3::ttyLog("[GH-CUSTOM_P1] WARN: mod binaries missing under %s; keeping retail Gene",
                                     candidates[0].c_str());
                godhand::ps3::flushTtyLogs();
                return false;
            }
            uint32_t mPl = 0u, mHd = 0u, mHn = 0u;
            uint16_t bPl = 0u, bEb = 0u, bHd = 0u, bHn = 0u, bEm = 0u;
            const bool hdrOk = g_custom_p1.tm3.size() >= 0x40u &&
                               std::memcmp(g_custom_p1.tm3.data(), "TM3\0", 4u) == 0 &&
                               readScrHeaderBuf(g_custom_p1.plScr.data(), g_custom_p1.plScr.size(), mPl, bPl) && bPl == 32u &&
                               readScrHeaderBuf(g_custom_p1.elBodyScr.data(), g_custom_p1.elBodyScr.size(), g_custom_p1.elBodyMdbOff, bEb) && bEb == 32u &&
                               readScrHeaderBuf(g_custom_p1.elHeadScr.data(), g_custom_p1.elHeadScr.size(), mHd, bHd) && bHd == 33u &&
                               readScrHeaderBuf(g_custom_p1.elHandsScr.data(), g_custom_p1.elHandsScr.size(), mHn, bHn) && bHn == 34u &&
                               readScrHeaderBuf(g_custom_p1.emptyScr.data(), g_custom_p1.emptyScr.size(), g_custom_p1.emptyMdbOff, bEm) && bEm == 41u;
            auto align64 = [](uint32_t v) noexcept -> uint32_t { return (v + 63u) & ~63u; };
            const uint32_t tm3Sz   = align64(static_cast<uint32_t>(g_custom_p1.tm3.size()));
            const uint32_t plSz    = align64(static_cast<uint32_t>(g_custom_p1.plScr.size()));
            const uint32_t elBSz   = align64(static_cast<uint32_t>(g_custom_p1.elBodyScr.size()));
            const uint32_t elHSz   = align64(static_cast<uint32_t>(g_custom_p1.elHeadScr.size()));
            const uint32_t elNSz   = align64(static_cast<uint32_t>(g_custom_p1.elHandsScr.size()));
            const uint32_t emptySz = align64(static_cast<uint32_t>(g_custom_p1.emptyScr.size()));
            g_custom_p1.guestTm3Addr        = kCustomP1Tm3Base;
            g_custom_p1.guestPlAddr         = kCustomP1UnionBase;
            g_custom_p1.guestElHeadAddr     = kCustomP1UnionBase;
            g_custom_p1.guestElBodyAddr     = kCustomP1ElBodyBase;
            g_custom_p1.totalStagedBytes    = tm3Sz + std::max(plSz, elHSz);
            uint32_t hcur = kCustomP1HandsBase;
            g_custom_p1.guestElHandsAddr    = hcur; hcur += elNSz;
            g_custom_p1.guestEmptyPlAddr    = hcur; hcur += emptySz;
            g_custom_p1.guestEmptyEl41Addr  = hcur; hcur += emptySz;
            g_custom_p1.guestEmptyElVarAddr = hcur; hcur += emptySz;
            g_custom_p1.holeStagedBytes     = hcur - kCustomP1HandsBase;
            const bool fitOk = (tm3Sz <= kCustomP1Tm3Max) &&
                               (std::max(plSz, elHSz) <= kCustomP1UnionMax) &&
                               (elBSz <= kCustomP1ElBodyMax) &&
                               (g_custom_p1.holeStagedBytes <= kCustomP1HandsMax);
            if (!hdrOk || !fitOk) {
                godhand::ps3::ttyLog("[GH-CUSTOM_P1] WARN: invalid headers (ok=%d) or oversize (tm3=%u/%u union=%u/%u elB=%u/%u hnd=%u/%u)",
                                     hdrOk ? 1 : 0, tm3Sz, kCustomP1Tm3Max, std::max(plSz, elHSz), kCustomP1UnionMax,
                                     elBSz, kCustomP1ElBodyMax, g_custom_p1.holeStagedBytes, kCustomP1HandsMax);
                godhand::ps3::flushTtyLogs();
                return false;
            }
            g_custom_p1.loaded = true;
            godhand::ps3::ttyLog("[GH-CUSTOM_P1] Loaded low-RAM assets from %s (0 B Heap2: tm3=%u@0x%X union=%u@0x%X elB=%u@0x%X hnd=%u@0x%X)",
                                 chosenDir.c_str(),
                                 static_cast<unsigned>(g_custom_p1.tm3.size()), g_custom_p1.guestTm3Addr,
                                 std::max(plSz, elHSz), g_custom_p1.guestPlAddr,
                                 static_cast<unsigned>(g_custom_p1.elBodyScr.size()), g_custom_p1.guestElBodyAddr,
                                 g_custom_p1.holeStagedBytes, g_custom_p1.guestElHandsAddr);
            godhand::ps3::flushTtyLogs();
        }
        if (!g_custom_p1.loaded)
            return false;

        // Keep permanently resident TM3 (0x74000), el_body (0x872000), and el_hands + 3 empty slots (0xEA000) intact
        if (std::memcmp(rdram + g_custom_p1.guestTm3Addr, g_custom_p1.tm3.data(), 64u) != 0)
            std::memcpy(rdram + g_custom_p1.guestTm3Addr, g_custom_p1.tm3.data(), g_custom_p1.tm3.size());
        if (std::memcmp(rdram + g_custom_p1.guestElBodyAddr, g_custom_p1.elBodyScr.data(), 64u) != 0)
            std::memcpy(rdram + g_custom_p1.guestElBodyAddr, g_custom_p1.elBodyScr.data(), g_custom_p1.elBodyScr.size());
        if (std::memcmp(rdram + g_custom_p1.guestElHandsAddr, g_custom_p1.elHandsScr.data(), 64u) != 0 ||
            std::memcmp(rdram + g_custom_p1.guestEmptyPlAddr, "scr\0", 4u) != 0) {
            std::memcpy(rdram + g_custom_p1.guestElHandsAddr,    g_custom_p1.elHandsScr.data(), g_custom_p1.elHandsScr.size());
            std::memcpy(rdram + g_custom_p1.guestEmptyPlAddr,    g_custom_p1.emptyScr.data(),   g_custom_p1.emptyScr.size());
            std::memcpy(rdram + g_custom_p1.guestEmptyEl41Addr,  g_custom_p1.emptyScr.data(),   g_custom_p1.emptyScr.size());
            std::memcpy(rdram + g_custom_p1.guestEmptyElVarAddr, g_custom_p1.emptyScr.data(),   g_custom_p1.emptyScr.size());
        }
        return true;
    }

    static void setCustomP1UnionMode(uint8_t *rdram, PS2Runtime *runtime, uint8_t mode) noexcept
    {
        if (!rdram || !g_custom_p1.loaded || (mode != 1u && mode != 2u))
            return;
        if (mode == 1u) {
            if (g_custom_p1.unionMode == 1u && std::memcmp(rdram + g_custom_p1.guestPlAddr, g_custom_p1.plScr.data(), 64u) == 0)
                return;
            if (runtime)
                ps2x::asyncvif::sync(runtime->memory());
            std::memcpy(rdram + g_custom_p1.guestPlAddr, g_custom_p1.plScr.data(), g_custom_p1.plScr.size());
            g_custom_p1.unionMode = 1u;
        } else {
            // el_body is permanently resident at 0x00872000; union swaps only pl_scr vs el_head_scr at 0x000A5000!
            wrU16(rdram, g_custom_p1.guestElBodyAddr + g_custom_p1.elBodyMdbOff + 8u, g_custom_p1.elBodyCurBones);
            if (g_custom_p1.unionMode == 2u &&
                std::memcmp(rdram + g_custom_p1.guestElHeadAddr, g_custom_p1.elHeadScr.data(), 64u) == 0) {
                return;
            }
            if (runtime)
                ps2x::asyncvif::sync(runtime->memory());
            std::memcpy(rdram + g_custom_p1.guestElHeadAddr, g_custom_p1.elHeadScr.data(), g_custom_p1.elHeadScr.size());
            g_custom_p1.unionMode = 2u;
        }
        if (g_custom_p1.unionLogCount < 24u) {
            ++g_custom_p1.unionLogCount;
            godhand::ps3::ttyLog("[GH-CUSTOM_P1] Union -> %s (base=0x%08X)",
                                 (mode == 1u) ? "GAMEPLAY(pl)" : "CUTSCENE(elH)", g_custom_p1.guestPlAddr);
            godhand::ps3::flushTtyLogs();
        }
    }

    static inline void trackCustomP1CsObj(uint32_t obj, uint16_t objId) noexcept
    {
        for (size_t i = 0u; i < 4u; ++i) {
            if (g_custom_p1.csObjs[i] == obj) {
                g_custom_p1.csObjIds[i] = objId;
                return;
            }
        }
        for (size_t i = 0u; i < 4u; ++i) {
            if (g_custom_p1.csObjs[i] == 0u) {
                g_custom_p1.csObjs[i]   = obj;
                g_custom_p1.csObjIds[i] = objId;
                return;
            }
        }
        g_custom_p1.csObjs[0]   = obj;
        g_custom_p1.csObjIds[0] = objId;
    }

    static inline bool isP1CustomP1Active(const uint8_t *rdram) noexcept;

    static inline void syncCustomP1UnionModeForFrame(uint8_t *rdram, PS2Runtime *runtime) noexcept
    {
        if (__builtin_expect(!rdram || !g_custom_p1.loaded || !isP1CustomP1Active(rdram), 1))
            return;
        bool csActive = false;
        for (size_t i = 0u; i < 4u; ++i) {
            const uint32_t o = g_custom_p1.csObjs[i];
            if (o == 0u)
                continue;
            if (!validRange(o, 0x304u) || rdU16(rdram, o + 0x2FEu) != g_custom_p1.csObjIds[i]) {
                g_custom_p1.csObjs[i] = 0u;
                continue;
            }
            const uint32_t fl = rdU32(rdram, o + 0x250u);
            if ((fl & 0x80000000u) != 0u) {
                g_custom_p1.csObjs[i] = 0u;
                continue;
            }
            if ((fl & 0x00008000u) == 0u)
                csActive = true;
        }
        if (csActive) {
            if (g_custom_p1.unionMode != 2u)
                setCustomP1UnionMode(rdram, runtime, 2u);
            return;
        }
        if (g_custom_p1.unionMode != 1u) {
            const uint32_t p1 = rdU32(rdram, kAddrPlayerPtr);
            if (validRange(p1, 0x304u) && rdU16(rdram, p1 + 0x2FEu) == 0x0100u &&
                (rdU32(rdram, p1 + 0x250u) & 0x80008002u) == 0u) {
                setCustomP1UnionMode(rdram, runtime, 1u);
            }
        }
    }

    static bool ensureCatStagedInRdram(uint8_t *rdram) noexcept
    {
        if (!rdram)
            return false;
        if (!g_cat.attempted) {
            g_cat.attempted = true;
            const std::string candidates[2] = {
                g_modsDir.empty() ? std::string("/dev_hdd0/game/GHPORT001/USRDIR/mods") : g_modsDir,
                std::string("/dev_hdd0/game/GHPORT001/USRDIR/mods"),
            };
            std::string chosenDir;
            for (const std::string &dir : candidates) {
                if (readModBinaryFile(dir + "/cat_tm3.bin", g_cat.tm3)) {
                    chosenDir = dir;
                    break;
                }
            }
            const bool rdOk = !chosenDir.empty() &&
                              readModBinaryFile(chosenDir + "/cat_pl_scr.bin", g_cat.plScr) &&
                              readModBinaryFile(chosenDir + "/custom_p1_empty_scr.bin", g_cat.emptyScr);
            if (!rdOk) {
                godhand::ps3::ttyLog("[GH-CAT] WARN: P2 cat binaries missing under %s; keeping built-in P2 costume",
                                     candidates[0].c_str());
                godhand::ps3::flushTtyLogs();
                return false;
            }
            uint32_t mPl = 0u;
            uint16_t bPl = 0u, bEm = 0u;
            const bool hdrOk = g_cat.tm3.size() >= 0x40u &&
                               std::memcmp(g_cat.tm3.data(), "TM3\0", 4u) == 0 &&
                               g_cat.plScr.size() >= 0x40u &&
                               readScrHeaderBuf(g_cat.plScr.data(), g_cat.plScr.size(), mPl, bPl) && bPl == 32u &&
                               readScrHeaderBuf(g_cat.emptyScr.data(), g_cat.emptyScr.size(), g_cat.emptyMdbOff, bEm) && bEm == 41u;
            auto align64 = [](uint32_t v) noexcept -> uint32_t { return (v + 63u) & ~63u; };
            const uint32_t tm3Sz   = align64(static_cast<uint32_t>(g_cat.tm3.size()));
            const uint32_t plSz    = align64(static_cast<uint32_t>(g_cat.plScr.size()));
            const uint32_t emptySz = align64(static_cast<uint32_t>(g_cat.emptyScr.size()));
            g_cat.guestTm3Addr     = kP2CostumePrimaryBase;
            g_cat.guestPlAddr      = kP2CostumePrimaryBase + tm3Sz;
            g_cat.guestEmptyAddr   = kP2CostumeCompBase;
            g_cat.totalPrimary     = tm3Sz + plSz;
            if (!hdrOk || g_cat.totalPrimary > kP2CostumePrimaryMax || emptySz > kP2CostumeCompMax) {
                godhand::ps3::ttyLog("[GH-CAT] WARN: invalid headers (ok=%d) or oversize (pri=%u/%u cmp=%u/%u)",
                                     hdrOk ? 1 : 0, g_cat.totalPrimary, kP2CostumePrimaryMax, emptySz, kP2CostumeCompMax);
                godhand::ps3::flushTtyLogs();
                return false;
            }
            g_cat.loaded = true;
            godhand::ps3::ttyLog("[GH-CAT] Loaded P2 cat assets from %s (%u / %u B: tm3=%u pl=%u empty=%u)",
                                 chosenDir.c_str(), g_cat.totalPrimary, kP2CostumePrimaryMax,
                                 static_cast<unsigned>(g_cat.tm3.size()),
                                 static_cast<unsigned>(g_cat.plScr.size()),
                                 static_cast<unsigned>(g_cat.emptyScr.size()));
            if (!g_cat.voiceAttempted) {
                g_cat.voiceAttempted = true;
                std::vector<uint8_t> vraw;
                if (readModBinaryFile(chosenDir + "/cat_voice.bin", vraw, 4u * 1024u * 1024u) &&
                    vraw.size() >= 16u + CatHostAssets::kVoiceSlots * 8u &&
                    std::memcmp(vraw.data(), "CATV", 4u) == 0) {
                    const uint32_t ver   = ps3::le_load_u32(vraw.data() + 4u);
                    const uint32_t sr    = ps3::le_load_u32(vraw.data() + 8u);
                    const uint32_t count = ps3::le_load_u32(vraw.data() + 12u);
                    if (ver == 1u && sr == 24000u && count == CatHostAssets::kVoiceSlots) {
                        uint32_t totalSamples = 0u;
                        uint32_t activeSlots = 0u;
                        bool ok = true;
                        for (uint32_t i = 0u; i < count; ++i) {
                            const uint32_t off = ps3::le_load_u32(vraw.data() + 16u + i * 8u);
                            const uint32_t len = ps3::le_load_u32(vraw.data() + 20u + i * 8u);
                            if (len == 0u)
                                continue;
                            if (static_cast<uint64_t>(off) + static_cast<uint64_t>(len) * 2ull > vraw.size()) {
                                ok = false;
                                break;
                            }
                            totalSamples += len;
                            ++activeSlots;
                        }
                        if (ok && totalSamples > 0u) {
                            g_cat.voicePcm.clear();
                            g_cat.voicePcm.reserve(totalSamples);
                            for (uint32_t i = 0u; i < count; ++i) {
                                const uint32_t off = ps3::le_load_u32(vraw.data() + 16u + i * 8u);
                                const uint32_t len = ps3::le_load_u32(vraw.data() + 20u + i * 8u);
                                g_cat.voiceClipOff[i] = static_cast<uint32_t>(g_cat.voicePcm.size());
                                g_cat.voiceClipLen[i] = len;
                                const uint8_t *src = vraw.data() + off;
                                for (uint32_t s = 0u; s < len; ++s) {
                                    g_cat.voicePcm.push_back(static_cast<int16_t>(ps3::le_load_u16(src + s * 2u)));
                                }
                            }
                            g_cat.voiceLoaded = true;
                            godhand::ps3::ttyLog("[GH-CAT] Loaded P2 cat voice bank (%u slots, %u samples @ 24kHz)",
                                                 activeSlots, totalSamples);
                        }
                    }
                }
                if (!g_cat.voiceLoaded) {
                    godhand::ps3::ttyLog("[GH-CAT] WARN: cat_voice.bin missing/invalid under %s; using default voice",
                                         chosenDir.c_str());
                }
            }
            godhand::ps3::flushTtyLogs();
        }
        if (!g_cat.loaded)
            return false;

        // Compare full 64-byte headers so built-in DEVILHAND TM3/SCR bytes in 0x007E0000 can never alias Cat
        if (std::memcmp(rdram + g_cat.guestTm3Addr, g_cat.tm3.data(), 64u) != 0 ||
            std::memcmp(rdram + g_cat.guestPlAddr, g_cat.plScr.data(), 64u) != 0 ||
            std::memcmp(rdram + g_cat.guestEmptyAddr, "scr\0", 4u) != 0) {
            std::memcpy(rdram + g_cat.guestTm3Addr,   g_cat.tm3.data(),      g_cat.tm3.size());
            std::memcpy(rdram + g_cat.guestPlAddr,    g_cat.plScr.data(),    g_cat.plScr.size());
            std::memcpy(rdram + g_cat.guestEmptyAddr, g_cat.emptyScr.data(), g_cat.emptyScr.size());
        }
        return true;
    }

    static inline uint32_t nextCatRand() noexcept
    {
        uint32_t x = g_cat.voiceRng;
        x ^= x << 13u;
        x ^= x >> 17u;
        x ^= x << 5u;
        g_cat.voiceRng = (x != 0u) ? x : 0x9E3779B9u;
        return g_cat.voiceRng;
    }

    static inline uint32_t getCoreSaveBase(const uint8_t *rdram) noexcept;

    static inline bool isP1CustomP1Active(const uint8_t *rdram) noexcept
    {
        if (g_boundSlot == 0 || !g_coopActive.load(std::memory_order_relaxed)) {
            const uint32_t cs = getCoreSaveBase(rdram);
            if (cs != 0u)
                return rdU8(rdram, cs + 0xAEu) <= 1u;
        }
        if (g_prof[0].initialized)
            return g_prof[0].costumeNo <= 1u;
        const uint32_t cs = getCoreSaveBase(rdram);
        return cs == 0u || rdU8(rdram, cs + 0xAEu) <= 1u;
    }

    static inline bool isP2CatActive() noexcept
    {
        return g_p2 != 0u && g_p2ActiveCostume <= 1u && g_cat.loaded;
    }

    static void ensureEverythingUnlocked(uint8_t *rdram) noexcept
    {
        if (!rdram)
            return;

        // 1. Unlock Clear-Game features (CHANGE CHARACTER in Shop, post-clear tabs) immediately on Stage 1
        wrU32(rdram, kAddrDebugFlags3C, rdU32(rdram, kAddrDebugFlags3C) | kFlagForceClearNum);

        // 2. Unlock all 114 Techniques (0..113) & all 31 Roulettes (0..30) in live cCoreSave
        const uint32_t cs = getCoreSaveBase(rdram);
        if (cs != 0u) {
            if (rdU16(rdram, cs + 0x10u) == 0u)
                wrU16(rdram, cs + 0x10u, 1u);
            for (uint32_t i = 0u; i < 114u; ++i) {
                if (static_cast<int8_t>(rdram[cs + 0xB0u + i]) < 0)
                    rdram[cs + 0xB0u + i] = 0u;
            }
            wrU32(rdram, cs + 0x130u, rdU32(rdram, cs + 0x130u) | kAllValidReelsMask);
        }

        // 3. Mirror into both P1 & P2 in-memory profiles (never touches equippedCombos or equippedReels!)
        for (int s = 0; s < 2; ++s) {
            if (!g_prof[s].initialized)
                continue;
            for (uint32_t i = 0u; i < 114u; ++i) {
                if (g_prof[s].unlockedSkills[i] < 0)
                    g_prof[s].unlockedSkills[i] = 0;
            }
            g_prof[s].unlockedReelsMask |= kAllValidReelsMask;
        }
    }

    static inline uint64_t nowUs() noexcept;
    static inline bool getObjPos(const uint8_t *rdram, uint32_t obj, float &x, float &y, float &z) noexcept;

    static void stepP2CatTailPhysics(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
    {
        if (!rdram || !ctx || !runtime || !isP2CatActive() || !validRange(g_p2, 0x2B8u))
            return;
        const uint32_t fl250 = rdU32(rdram, g_p2 + 0x250u);
        if ((fl250 & 0x80008002u) != 0u || rdU8(rdram, g_p2 + 0x2B4u) < 32u)
            return;

        uint32_t cur = rdU32(rdram, g_p2 + 0x144u);
        uint32_t p17 = 0u, pTail[3]{};
        for (uint32_t i = 0u; i < 32u && cur != 0u; ++i) {
            if (!validRange(cur, 0x158u))
                return;
            if (i == 17u) p17 = cur;
            else if (i >= 29u) pTail[i - 29u] = cur;
            cur = rdU32(rdram, cur + 0x144u);
        }
        // Only animate when cat_pl_scr.bin's re-parented tail chain (b17 -> b29 -> b30 -> b31) is active.
        if (p17 == 0u || pTail[0] == 0u || pTail[1] == 0u || pTail[2] == 0u ||
            rdU32(rdram, pTail[0] + 0x148u) != p17 ||
            rdU32(rdram, pTail[1] + 0x148u) != pTail[0] ||
            rdU32(rdram, pTail[2] + 0x148u) != pTail[1]) {
            return;
        }

        float px = 0.0f, py = 0.0f, pz = 0.0f;
        if (!getObjPos(rdram, g_p2, px, py, pz))
            return;
        const float yaw = rdF32(rdram, g_p2 + 0x104u);
        const uint64_t now = nowUs();
        CatTailPhysics &st = g_cat.tail;

        const float dx = px - st.prevX;
        const float dy = py - st.prevY;
        const float dz = pz - st.prevZ;
        const float dist2 = dx * dx + dy * dy + dz * dz;
        if (!st.init || st.prevObj != g_p2 || dist2 > 6.25f) {
            st.init = true;
            st.prevObj = g_p2;
            st.lastStepFrame = g_aiParityCounter;
            st.prevUs = now;
            st.prevX = px;
            st.prevY = py;
            st.prevZ = pz;
            st.prevYaw = yaw;
            for (int k = 0; k < 3; ++k)
                st.rx[k] = st.ry[k] = st.vrx[k] = st.vry[k] = 0.0f;
            if (!st.logged) {
                st.logged = true;
                godhand::ps3::ttyLog("[GH-CAT] Tail physics active (p17=0x%08X p29=0x%08X p30=0x%08X p31=0x%08X)",
                                     p17, pTail[0], pTail[1], pTail[2]);
                godhand::ps3::flushTtyLogs();
            }
        } else if (st.lastStepFrame != g_aiParityCounter) {
            st.lastStepFrame = g_aiParityCounter;
            float dt = (now > st.prevUs) ? (static_cast<float>(now - st.prevUs) * 1.0e-6f) : (1.0f / 30.0f);
            dt = std::clamp(dt, 0.008f, 0.050f);
            st.prevUs = now;
            const float invDt = 1.0f / dt;
            const float vx = dx * invDt;
            const float vy = dy * invDt;
            const float vz = dz * invDt;
            float dYaw = yaw - st.prevYaw;
            constexpr float kPi = 3.14159265f;
            while (dYaw > kPi)  dYaw -= 2.0f * kPi;
            while (dYaw < -kPi) dYaw += 2.0f * kPi;
            const float angVel = std::clamp(dYaw * invDt, -14.0f, 14.0f);
            st.prevX = px;
            st.prevY = py;
            st.prevZ = pz;
            st.prevYaw = yaw;

            const float sinY = std::sin(yaw);
            const float cosY = std::cos(yaw);
            const float vFwd  = std::clamp(vx * sinY + vz * cosY, -10.0f, 10.0f);
            const float vLeft = std::clamp(vx * cosY - vz * sinY, -10.0f, 10.0f);
            const float horizSpd = std::sqrt(vFwd * vFwd + vLeft * vLeft);
            const float vVert = std::clamp(vy, -12.0f, 12.0f);

            st.phase += dt * (2.35f + horizSpd * 1.15f);
            if (st.phase > 62.83185f)
                st.phase -= 62.83185f;

            // Lift gently off dirt during knockdowns / low pelvis crouch.
            const float pelvY = rdF32(rdram, p17 + 0xB4u);
            const float lowLift = (pelvY < py + 0.55f) ? std::clamp((py + 0.55f - pelvY) * 0.85f, 0.0f, 0.36f) : 0.0f;

            // Progressively looser spring links (root -> mid -> fluffy tip) for trailing cape-like whip.
            static constexpr float kStiff[3]   = {56.0f, 40.0f, 27.0f};
            static constexpr float kDamp[3]    = { 8.4f,  6.5f,  4.9f};
            static constexpr float kSwayAmp[3] = { 0.11f, 0.17f, 0.24f};
            static constexpr float kBobAmp[3]  = { 0.04f, 0.06f, 0.09f};
            static constexpr float kDragX[3]   = { 0.045f, 0.062f, 0.075f};
            static constexpr float kDragY[3]   = { 0.048f, 0.066f, 0.085f};
            static constexpr float kMaxRx[3]   = { 0.58f, 0.66f, 0.72f};
            static constexpr float kMinRx[3]   = {-0.34f, -0.40f, -0.46f};
            static constexpr float kMaxRy[3]   = { 0.46f, 0.56f, 0.64f};

            for (int k = 0; k < 3; ++k) {
                const float ph = st.phase - static_cast<float>(k) * 1.12f;
                const float flutter = std::min(1.0f, horizSpd * 0.22f);
                const float prevLagRx = (k > 0) ? (st.rx[k - 1] * 0.32f) : 0.0f;
                const float prevLagRy = (k > 0) ? (st.ry[k - 1] * 0.36f) : 0.0f;
                const float tgtRx = std::clamp(
                    vFwd * kDragX[k] - vVert * (0.042f + 0.014f * static_cast<float>(k)) +
                    lowLift + std::sin(ph * 2.0f) * kBobAmp[k] * (1.0f + flutter * 1.25f) + prevLagRx,
                    kMinRx[k], kMaxRx[k]);
                const float tgtRy = std::clamp(
                    (angVel * 0.78f + vLeft) * kDragY[k] +
                    std::sin(ph) * kSwayAmp[k] * (1.0f + flutter * 0.90f) + prevLagRy,
                    -kMaxRy[k], kMaxRy[k]);
                st.vrx[k] += ((tgtRx - st.rx[k]) * kStiff[k] - st.vrx[k] * kDamp[k]) * dt;
                st.vry[k] += ((tgtRy - st.ry[k]) * kStiff[k] - st.vry[k] * kDamp[k]) * dt;
                st.rx[k] = std::clamp(st.rx[k] + st.vrx[k] * dt, kMinRx[k], kMaxRx[k]);
                st.ry[k] = std::clamp(st.ry[k] + st.vry[k] * dt, -kMaxRy[k], kMaxRy[k]);
            }
        }

        const uint32_t worldFlags = fl250 & ~0x00040000u;
        for (int k = 0; k < 3; ++k) {
            const uint32_t part = pTail[k];
            const float rx = st.rx[k];
            const float ry = st.ry[k];
            const float rz = -0.26f * ry;
            wrF32(rdram, part + 0x100u, rx);
            wrF32(rdram, part + 0x104u, ry);
            wrF32(rdram, part + 0x108u, rz);
            wrF32(rdram, part + 0x130u, 0.0f);
            wrF32(rdram, part + 0x134u, 0.0f);
            wrF32(rdram, part + 0x138u, 0.0f);
            (void)callGuest(rdram, ctx, runtime, 0x00150138u, part);
            (void)callGuest(rdram, ctx, runtime, 0x001501D0u, part, worldFlags);
        }
    }

    static bool uploadCostumeToRdram(uint8_t *rdram, uint8_t costumeNo) noexcept
    {
        if (!rdram || !loadCostumeIntoHostCache(costumeNo))
            return false;
        std::memcpy(rdram + g_costumeCache.guestTm3Addr, g_costumeCache.tm3.data(), g_costumeCache.tm3.size());
        std::memcpy(rdram + g_costumeCache.guestMdAddr, g_costumeCache.md.data(), g_costumeCache.md.size());
        std::memcpy(rdram + kP2CostumeCompBase, g_costumeCache.compDat.data(), g_costumeCache.compDat.size());
        return true;
    }

    // -------------------------------------------------------------------------
    // Sidecar Persistence (keeps vanilla PS2 mc0 saves 100% untouched)
    // -------------------------------------------------------------------------
    static void saveSidecar() noexcept
    {
        if (g_sidecarPath.empty() || !g_prof[1].initialized)
            return;
        SidecarFileV1 f{};
        f.magic            = kSidecarMagic;
        f.version          = kSidecarVersion;
        const uint8_t baseP2Costume = static_cast<uint8_t>(g_prof[1].costumeNo & ~1u);
        g_p2PreferredCostume = baseP2Costume;
        f.preferredCostume = g_p2PreferredCostume;
        f.invertCamX[0]    = g_prof[0].invertCamX;
        f.invertCamX[1]    = g_prof[1].invertCamX;
        f.p2               = g_prof[1];
        f.p2.costumeNo     = baseP2Costume;
        f.p2.prevCostumeNo = baseP2Costume;
        const auto *payload = reinterpret_cast<const uint8_t *>(&f.preferredCostume);
        const size_t payLen = sizeof(SidecarFileV1) - offsetof(SidecarFileV1, preferredCostume);
        f.checksum          = fnv1a(payload, payLen);

        const std::string tmp = g_sidecarPath + ".tmp";
        FILE *fp = std::fopen(tmp.c_str(), "wb");
        if (!fp)
            return;
        const bool ok = (std::fwrite(&f, 1u, sizeof(f), fp) == sizeof(f));
        std::fclose(fp);
        if (ok) {
            // CellOS LV2 / RPCS3 sys_fs_rename fails with CELL_EEXIST if target already exists;
            // remove existing target and retry rename (with direct-write fallback).
            if (std::rename(tmp.c_str(), g_sidecarPath.c_str()) != 0) {
                std::remove(g_sidecarPath.c_str());
                if (std::rename(tmp.c_str(), g_sidecarPath.c_str()) != 0) {
                    FILE *dfp = std::fopen(g_sidecarPath.c_str(), "wb");
                    if (dfp) {
                        (void)std::fwrite(&f, 1u, sizeof(f), dfp);
                        std::fclose(dfp);
                    }
                    std::remove(tmp.c_str());
                }
            }
        } else {
            std::remove(tmp.c_str());
        }
    }

    static bool loadSidecar() noexcept
    {
        if (g_sidecarPath.empty())
            return false;
        FILE *fp = std::fopen(g_sidecarPath.c_str(), "rb");
        if (!fp)
            return false;
        SidecarFileV1 f{};
        const bool ok = (std::fread(&f, 1u, sizeof(f), fp) == sizeof(f));
        std::fclose(fp);
        if (!ok || f.magic != kSidecarMagic || f.version != kSidecarVersion)
            return false;
        const auto *payload = reinterpret_cast<const uint8_t *>(&f.preferredCostume);
        const size_t payLen = sizeof(SidecarFileV1) - offsetof(SidecarFileV1, preferredCostume);
        if (fnv1a(payload, payLen) != f.checksum)
            return false;
        if (!f.p2.initialized || f.p2.vitalMax < 40 || f.p2.vitalMax > 1000 || f.p2.comboST < 1u || f.p2.comboST > 6u)
            return false;
        g_p2PreferredCostume = static_cast<uint8_t>(f.preferredCostume & ~1u);
        g_prof[0].invertCamX = f.invertCamX[0] ? 1u : 0u;
        g_prof[1]            = f.p2;
        g_prof[1].costumeNo     = (g_prof[1].costumeNo <= 7u) ? static_cast<uint8_t>(g_prof[1].costumeNo & ~1u) : 0u;
        g_prof[1].prevCostumeNo = g_prof[1].costumeNo;
        g_prof[1].invertCamX = f.invertCamX[1] ? 1u : 0u;
        g_atomicVib[1].store(g_prof[1].vibration ? 1u : 0u, std::memory_order_relaxed);
        godhand::ps3::ttyLog("[GH-COOP] Loaded P2 sidecar save (costume=%s hp=%d/%d orbs=%u)",
                             costumeName(g_prof[1].costumeNo), g_prof[1].vital, g_prof[1].vitalMax,
                             static_cast<unsigned>(g_prof[1].reelItemNum));
        godhand::ps3::flushTtyLogs();
        return true;
    }

    // -------------------------------------------------------------------------
    // cCoreSave + cHeatSys Profile Capture / Apply / Discovery Sync
    // -------------------------------------------------------------------------
    static inline uint32_t getCoreSaveBase(const uint8_t *rdram) noexcept
    {
        const uint32_t p = rdU32(rdram, kAddrCoreSaveWrapper);
        return validRange(p, 0x14A0u) ? p : 0u;
    }

    static inline uint32_t computeHeatLv(float curHeat, float maxHeat) noexcept
    {
        if (!(maxHeat > 0.0f))
            return 0u;
        const float ratio = curHeat / maxHeat;
        if (ratio < 0.5f)
            return 0u;
        if (ratio <= 0.75f)
            return 1u;
        return 2u;
    }

    static inline void clearScenarioActCache() noexcept
    {
        g_scenActCount[0]      = 0u;
        g_scenActCount[1]      = 0u;
        g_scenActPosValid[0]   = false;
        g_scenActPosValid[1]   = false;
        g_inScenarioActCapture = false;
        g_scenActCaptureSlot   = -1;
        g_scenLastAltSlot      = -1;
        g_scenReplayNeeded     = false;
    }

    static inline bool isPlayerInGrabOrPummel(const uint8_t *rdram, uint32_t pl) noexcept
    {
        if (!rdram || pl == 0u || !validRange(pl, 0x2F8u))
            return false;
        const uint8_t m = rdU8(rdram, pl + 0x2F4u);
        if (m == 1u)
            return true;
        if (m == 0u) {
            const uint8_t s = rdU8(rdram, pl + 0x2F5u);
            // func_00129718 sets m=0, s=0x38..0x43 for giant-boss & special Circle pummels
            if (s >= 0x38u && s <= 0x45u)
                return true;
        }
        return false;
    }

    static inline bool isEnemyPummelVictimState(uint8_t m, uint8_t s) noexcept
    {
        // Verified against SLUS-21503 cEm damage dispatch table (0x003BF59C):
        // ONLY s=0x1C (func_002477F0) has NO self-exit (discards func_157C18 and writes em+0x54C=3.0f
        // forever until the pummeler releases it). s=0x1D (func_00247588: suplex/throw slam + floor lie),
        // 0x1E (0x247708), 0x1F (0x2478D8), 0x20 (0x247B18), and 0x2F..0x32 ALL self-exit cleanly!
        return (m == 1u && s == 0x1Cu);
    }

    static inline void resetTrackedUpgradeCaps() noexcept
    {
        g_trackedVitalMax    = 0;
        g_trackedTensionItem = 0xFFu;
        g_trackedReelCap     = 0u;
        g_trackedComboSt     = 0u;
    }

    static inline void addGodOrbsPacked(uint8_t godItem[6], uint8_t cap, uint8_t count) noexcept
    {
        const uint8_t lim = std::min<uint8_t>(cap, 6u);
        for (uint8_t n = 0u; n < count; ++n) {
            for (uint8_t k = 0u; k < lim; ++k) {
                if (godItem[k] == 0u) {
                    godItem[k] = 1u;
                    break;
                }
            }
        }
        for (uint8_t k = lim; k < 6u; ++k)
            godItem[k] = 0u;
    }

    static void propagateComboSlotsToProfile(PlayerProfile &prof, uint8_t curComboSt) noexcept
    {
        const uint8_t cap = std::clamp<uint8_t>(curComboSt, 4u, 6u);
        prof.comboST = cap;
        uint8_t *sq = prof.equippedCombos; // combo 0 = Square (stride 0x24)
        if (cap >= 5u) {
            if (prof.unlockedSkills[0x1Au] < 0)
                prof.unlockedSkills[0x1Au] = 0;
            if (static_cast<int32_t>(ps3::le_load_u32(sq + 4u * 4u)) < 0) {
                ps3::le_store_u32(sq + 4u * 4u, 0x1Au);
                sq[0x18u + 4u] = 0u;
            }
        }
        if (cap >= 6u) {
            if (prof.unlockedSkills[0x20u] < 0)
                prof.unlockedSkills[0x20u] = 0;
            if (static_cast<int32_t>(ps3::le_load_u32(sq + 5u * 4u)) < 0) {
                ps3::le_store_u32(sq + 5u * 4u, 0x20u);
                sq[0x18u + 5u] = 0u;
            }
        }
        const uint32_t curMax = ps3::le_load_u32(sq + 0x20u);
        if (curMax < cap)
            ps3::le_store_u32(sq + 0x20u, static_cast<uint32_t>(cap));
    }

    // Ensure every equipped combo technique & roulette slot in `dst` is unlocked in `dst`;
    // intentionally empty slots (-1 / 0x1F) are preserved, while any locked/invalid move
    // (e.g., from a rolled-back mid-room pickup or a fresh New Game vs an old sidecar)
    // falls back cleanly per-slot to `fallback`.
    static void sanitizeLoadoutAgainstUnlocks(PlayerProfile &dst, const PlayerProfile &fallback) noexcept
    {
        const uint8_t cap = std::clamp<uint8_t>(dst.comboST, 4u, 6u);
        dst.comboST = cap;
        for (uint32_t cid = 0u; cid < 6u; ++cid) {
            uint8_t       *drec = dst.equippedCombos + cid * 0x24u;
            const uint8_t *frec = fallback.equippedCombos + cid * 0x24u;
            const uint32_t maxK = (cid == 0u) ? static_cast<uint32_t>(cap) : 1u;
            for (uint32_t k = 0u; k < 6u; ++k) {
                if (k >= maxK) {
                    ps3::le_store_u32(drec + k * 4u, 0xFFFFFFFFu);
                    drec[0x18u + k] = 0u;
                    continue;
                }
                const int32_t sk = static_cast<int32_t>(ps3::le_load_u32(drec + k * 4u));
                if (sk >= 0 && (sk >= 114 || dst.unlockedSkills[sk] < 0)) {
                    const int32_t fsk = static_cast<int32_t>(ps3::le_load_u32(frec + k * 4u));
                    if (fsk >= 0 && fsk < 114 && dst.unlockedSkills[fsk] >= 0) {
                        ps3::le_store_u32(drec + k * 4u, static_cast<uint32_t>(fsk));
                        drec[0x18u + k] = frec[0x18u + k];
                    } else {
                        ps3::le_store_u32(drec + k * 4u, 0xFFFFFFFFu);
                        drec[0x18u + k] = 0u;
                    }
                }
            }
            ps3::le_store_u32(drec + 0x20u, maxK);
        }
        for (uint32_t r = 0u; r < 10u; ++r) {
            const uint8_t rid = dst.equippedReels[r];
            if (rid != 0x1Fu && (rid >= 31u || (dst.unlockedReelsMask & (1u << rid)) == 0u)) {
                const uint8_t frid = fallback.equippedReels[r];
                if (frid != 0x1Fu && frid < 31u && (dst.unlockedReelsMask & (1u << frid)) != 0u)
                    dst.equippedReels[r] = frid;
                else
                    dst.equippedReels[r] = 0x1Fu;
            }
        }
    }

    static inline void syncLoadoutToCheckpointP2() noexcept
    {
        if (!g_hasCheckpointP2 || !g_checkpointP2.initialized || !g_prof[1].initialized)
            return;
        std::memcpy(g_checkpointP2.equippedCombos, g_prof[1].equippedCombos, sizeof(g_checkpointP2.equippedCombos));
        std::memcpy(g_checkpointP2.equippedReels, g_prof[1].equippedReels, sizeof(g_checkpointP2.equippedReels));
        g_checkpointP2.costumeNo     = g_prof[1].costumeNo;
        g_checkpointP2.prevCostumeNo = g_prof[1].prevCostumeNo;
        g_checkpointP2.soundMode     = g_prof[1].soundMode;
        g_checkpointP2.vibration     = g_prof[1].vibration;
        g_checkpointP2.hideEnemyHp   = g_prof[1].hideEnemyHp;
        g_checkpointP2.invertCamX    = g_prof[1].invertCamX;
    }

    static void syncSharedUpgradeCaps(uint8_t *rdram) noexcept
    {
        if (!rdram || !g_coopActive.load(std::memory_order_relaxed))
            return;
        const uint32_t cs = getCoreSaveBase(rdram);
        if (cs == 0u)
            return;

        // 1) Shared Max HP upgrade (vitalMax @ cs+0x80, vitalItem @ cs+0x154) — live HP stays per-player!
        const int32_t  curMaxHp   = std::clamp<int32_t>(rdS32(rdram, cs + 0x80u), 40, 32767);
        const int16_t  maxHp16    = static_cast<int16_t>(curMaxHp);
        const uint8_t  curVitItem = rdU8(rdram, cs + 0x154u);
        const bool     maxHpUp    = (g_trackedVitalMax > 0 && curMaxHp > g_trackedVitalMax);
        const uint32_t pls[2]     = {g_p1, g_p2};

        for (int s = 0; s < 2; ++s) {
            if (!g_prof[s].initialized)
                continue;
            g_prof[s].vitalMax  = curMaxHp;
            g_prof[s].vitalItem = curVitItem;
            const uint32_t pl   = pls[s];
            const bool plValid  = (pl != 0u && validRange(pl, 0x550u));
            const bool alive    = !g_dead[s] && !g_dying[s];
            if (plValid)
                wrS16(rdram, pl + 0x548u, maxHp16);
            if (maxHpUp) {
                // Buying a Life Gauge upgrade heals both alive players to the new max HP (matching retail).
                if (alive) {
                    g_prof[s].vital = curMaxHp;
                    if (plValid)
                        wrS16(rdram, pl + 0x54Au, maxHp16);
                }
            } else if (plValid) {
                if (alive) {
                    int32_t hp = rdS16(rdram, pl + 0x54Au);
                    if (hp > curMaxHp) {
                        hp = curMaxHp;
                        wrS16(rdram, pl + 0x54Au, maxHp16);
                    }
                    g_prof[s].vital = std::clamp<int32_t>(hp, 0, curMaxHp);
                } else {
                    g_prof[s].vital = 0;
                }
            } else if (g_prof[s].vital > curMaxHp) {
                g_prof[s].vital = curMaxHp;
            }
        }
        if (maxHpUp) {
            if (g_boundSlot == 0 || g_boundSlot == 1)
                wrS32(rdram, cs + 0x84u, g_prof[g_boundSlot].vital);
            godhand::ps3::ttyLog("[GH-COOP][UPGRADE] Shared MaxHP %d -> %d (vitalItem=%u)",
                                 g_trackedVitalMax, curMaxHp, static_cast<unsigned>(curVitItem));
        }
        g_trackedVitalMax = curMaxHp;

        // 2) Shared Max TP capacity upgrade (tensionItem @ cs+0x155) — live curHeat & God Hand stay per-player!
        const uint8_t curTens = rdU8(rdram, cs + 0x155u);
        const float   maxH    = 120.0f + 30.0f * static_cast<float>(curTens);
        const bool    tensUp  = (g_trackedTensionItem != 0xFFu && curTens > g_trackedTensionItem);
        if (tensUp || g_trackedTensionItem != curTens) {
            const float liveCurH = std::clamp(rdF32(rdram, kAddrHeatSys + 0x04u), 0.0f, maxH);
            wrF32(rdram, kAddrHeatSys + 0x00u, maxH);
            wrF32(rdram, kAddrHeatSys + 0x04u, liveCurH);
            wrU32(rdram, kAddrHeatSys + 0x14u, computeHeatLv(liveCurH, maxH));
            for (int s = 0; s < 2; ++s) {
                if (!g_prof[s].initialized)
                    continue;
                g_prof[s].tensionItem = curTens;
                if (g_prof[s].heatValid) {
                    const float ch = std::clamp(ps3::le_load_f32(g_prof[s].heatSysBytes + 0x04u), 0.0f, maxH);
                    ps3::le_store_f32(g_prof[s].heatSysBytes + 0x00u, maxH);
                    ps3::le_store_f32(g_prof[s].heatSysBytes + 0x04u, ch);
                    ps3::le_store_u32(g_prof[s].heatSysBytes + 0x14u, computeHeatLv(ch, maxH));
                }
            }
            if (tensUp) {
                godhand::ps3::ttyLog("[GH-COOP][UPGRADE] Shared MaxTP %.0f (tensionItem %u -> %u)",
                                     maxH, static_cast<unsigned>(g_trackedTensionItem),
                                     static_cast<unsigned>(curTens));
            }
            g_trackedTensionItem = curTens;
        }

        // 3) Shared Max Roulette Orb slots (reelItemNum @ cs+0x156) — live godItem[6] stays per-player!
        const uint8_t curReelCap = std::clamp<uint8_t>(rdU8(rdram, cs + 0x156u), 2u, 6u);
        const bool    reelUp     = (g_trackedReelCap > 0u && curReelCap > g_trackedReelCap);
        if (reelUp || g_trackedReelCap != curReelCap) {
            const uint8_t addedOrbs = reelUp ? static_cast<uint8_t>(curReelCap - g_trackedReelCap) : 0u;
            for (int s = 0; s < 2; ++s) {
                if (!g_prof[s].initialized)
                    continue;
                g_prof[s].reelItemNum = curReelCap;
                addGodOrbsPacked(g_prof[s].godItem, curReelCap, addedOrbs);
                if (s == g_boundSlot)
                    std::memcpy(rdram + cs + 0xA8u, g_prof[s].godItem, 6u);
            }
            if (reelUp) {
                godhand::ps3::ttyLog("[GH-COOP][UPGRADE] Shared MaxOrbs %u -> %u",
                                     static_cast<unsigned>(g_trackedReelCap),
                                     static_cast<unsigned>(curReelCap));
            }
            g_trackedReelCap = curReelCap;
        }

        // 4) Shared Square Combo Slots upgrade (comboST @ cs+0x8A)
        const uint8_t curComboSt = std::clamp<uint8_t>(rdU8(rdram, cs + 0x8Au), 4u, 6u);
        const bool    comboUp    = (g_trackedComboSt > 0u && curComboSt > g_trackedComboSt);
        if (comboUp || g_trackedComboSt != curComboSt) {
            for (int s = 0; s < 2; ++s) {
                if (!g_prof[s].initialized)
                    continue;
                if (comboUp) {
                    propagateComboSlotsToProfile(g_prof[s], curComboSt);
                    if (s == g_boundSlot) {
                        std::memcpy(rdram + cs + 0x1B0u, g_prof[s].equippedCombos, sizeof(g_prof[s].equippedCombos));
                        std::memcpy(rdram + cs + 0xB0u, g_prof[s].unlockedSkills, 128u);
                    }
                } else {
                    g_prof[s].comboST = curComboSt;
                }
            }
            if (comboUp) {
                godhand::ps3::ttyLog("[GH-COOP][UPGRADE] Shared ComboSlots %u -> %u",
                                     static_cast<unsigned>(g_trackedComboSt),
                                     static_cast<unsigned>(curComboSt));
            }
            g_trackedComboSt = curComboSt;
        }
    }

    static void captureProfileFromRam(const uint8_t *rdram, int slot, bool mergeDiscoveries) noexcept
    {
        const uint32_t cs = getCoreSaveBase(rdram);
        if (cs == 0u || slot < 0 || slot > 1)
            return;
        PlayerProfile &dst   = g_prof[slot];
        PlayerProfile &other = g_prof[slot ^ 1];

        // Detect newly discovered skills (-1 -> >=0) and Roulette bits before overwriting dst!
        // Fast memcmp guard skips the 114-byte scalar loop 99.999% of frames.
        if (mergeDiscoveries && dst.initialized && other.initialized) {
            if (__builtin_expect(std::memcmp(dst.unlockedSkills, rdram + cs + 0xB0u, 114u) != 0, 0)) {
                for (uint32_t i = 0u; i < 114u; ++i) {
                    const int8_t cur = static_cast<int8_t>(rdram[cs + 0xB0u + i]);
                    if (dst.unlockedSkills[i] < 0 && cur >= 0 && other.unlockedSkills[i] < 0)
                        other.unlockedSkills[i] = cur;
                }
            }
            const uint32_t curMask = rdU32(rdram, cs + 0x130u);
            const uint32_t added   = curMask & ~dst.unlockedReelsMask;
            if (__builtin_expect(added != 0u, 0))
                other.unlockedReelsMask |= added;
        }

        // Mirror shared upgrade/key fields into dst for sidecar/diagnostic compatibility
        // (applyProfileToRam NEVER overwrites these shared cCoreSave fields!).
        dst.vitalMax    = std::clamp<int32_t>(rdS32(rdram, cs + 0x80u), 40, 32767);
        dst.vitalItem   = rdU8(rdram, cs + 0x154u);
        dst.tensionItem = rdU8(rdram, cs + 0x155u);
        dst.reelItemNum = std::clamp<uint8_t>(rdU8(rdram, cs + 0x156u), 2u, 6u);
        dst.comboST     = std::clamp<uint8_t>(rdU8(rdram, cs + 0x8Au), 4u, 6u);
        std::memcpy(dst.stock, rdram + cs + 0x134u, 32u);

        // Per-player live HP & live Roulette Orbs (godItem[6])
        const uint32_t pl = (slot == 1) ? g_p2 : g_p1;
        if (pl != 0u && validRange(pl, 0x550u)) {
            dst.vital = (g_dead[slot] || g_dying[slot])
                            ? 0
                            : std::clamp<int32_t>(rdS16(rdram, pl + 0x54Au), 0, dst.vitalMax);
        } else {
            dst.vital = std::clamp<int32_t>(rdS32(rdram, cs + 0x84u), 0, dst.vitalMax);
        }
        std::memcpy(dst.godItem, rdram + cs + 0xA8u, 6u);

        std::memcpy(dst.equippedCombos, rdram + cs + 0x1B0u, sizeof(dst.equippedCombos));
        std::memcpy(dst.equippedReels, rdram + cs + 0x98u, 10u);
        std::memcpy(dst.unlockedSkills, rdram + cs + 0xB0u, 128u);
        dst.unlockedReelsMask = rdU32(rdram, cs + 0x130u);

        dst.keyCardNum    = rdS32(rdram, cs + 0x68u);
        dst.keyNum        = rdS32(rdram, cs + 0x6Cu);
        for (uint32_t i = 0u; i < 4u; ++i)
            dst.upgradeLv[i] = rdS32(rdram, cs + 0x70u + i * 4u);
        dst.paper         = (slot == 0) ? rdU8(rdram, cs + 0x157u) : 0u;
        dst.casinoTickets = rdS32(rdram, cs + 0xB94u);

        dst.costumeNo     = rdU8(rdram, cs + 0xAEu);
        dst.prevCostumeNo = rdU8(rdram, cs + 0xAFu);

        dst.soundMode     = rdU32(rdram, kAddrSoundGlobal);
        dst.vibration     = rdU32(rdram, kAddrVibGlobal);
        dst.hideEnemyHp   = rdU16(rdram, cs + 0xBBAu);
        g_atomicVib[slot].store(dst.vibration ? 1u : 0u, std::memory_order_relaxed);

        // Pass 59b: Per-player live TP (curHeat, minHeatFloor, heatMode, heatLv) with SHARED maxHeat capacity!
        std::memcpy(dst.heatSysBytes, rdram + kAddrHeatSys, 0x18u);
        const float maxH = 120.0f + 30.0f * static_cast<float>(dst.tensionItem);
        const float curH = std::clamp(ps3::le_load_f32(dst.heatSysBytes + 0x04u), 0.0f, maxH);
        ps3::le_store_f32(dst.heatSysBytes + 0x00u, maxH);
        ps3::le_store_f32(dst.heatSysBytes + 0x04u, curH);
        ps3::le_store_u32(dst.heatSysBytes + 0x14u, computeHeatLv(curH, maxH));
        if (other.initialized && other.heatValid) {
            const float och = std::clamp(ps3::le_load_f32(other.heatSysBytes + 0x04u), 0.0f, maxH);
            ps3::le_store_f32(other.heatSysBytes + 0x00u, maxH);
            ps3::le_store_f32(other.heatSysBytes + 0x04u, och);
            ps3::le_store_u32(other.heatSysBytes + 0x14u, computeHeatLv(och, maxH));
        }
        dst.heatValid   = true;
        dst.initialized = true;
    }

    static void applyProfileToRam(uint8_t *rdram, int slot) noexcept
    {
        const uint32_t cs = getCoreSaveBase(rdram);
        if (cs == 0u || slot < 0 || slot > 1 || !g_prof[slot].initialized)
            return;
        const PlayerProfile &src = g_prof[slot];

        // Pass 59b: Keys, keycards, Kick Me Sign, casino tickets, shop stocks, and upgrade CAPS
        // (vitalMax, vitalItem, tensionItem, reelItemNum, comboST) stay SHARED directly in cCoreSave!
        // Swap each player's live HP (vital), live Roulette Orbs (godItem[6]), live TP (cHeatSys),
        // personal loadout, unlocks, costume, and options.
        const int32_t sharedMaxHp = std::clamp<int32_t>(rdS32(rdram, cs + 0x80u), 40, 32767);
        wrS32(rdram, cs + 0x84u, std::clamp<int32_t>(src.vital, 0, sharedMaxHp));
        std::memcpy(rdram + cs + 0xA8u, src.godItem, 6u);

        std::memcpy(rdram + cs + 0x1B0u, src.equippedCombos, sizeof(src.equippedCombos));
        std::memcpy(rdram + cs + 0x98u, src.equippedReels, 10u);
        std::memcpy(rdram + cs + 0xB0u, src.unlockedSkills, 128u);
        wrU32(rdram, cs + 0x130u, src.unlockedReelsMask);

        wrU8(rdram, cs + 0xAEu, src.costumeNo);
        wrU8(rdram, cs + 0xAFu, src.prevCostumeNo);
        // Pass 68: Keep Kick Me Sign (cCoreSave + 0x157) exclusive to P1 so P2 never wears it too.
        wrU8(rdram, cs + 0x157u, (slot == 0) ? src.paper : 0u);

        wrU32(rdram, cs + 0x170u, src.soundMode);
        wrU32(rdram, cs + 0x174u, src.vibration);
        wrU32(rdram, kAddrVibGlobal, src.vibration);
        wrU16(rdram, cs + 0xBBAu, src.hideEnemyHp);

        if (src.heatValid) {
            std::memcpy(rdram + kAddrHeatSys, src.heatSysBytes, 0x18u);
            const float maxH = 120.0f + 30.0f * static_cast<float>(rdU8(rdram, cs + 0x155u));
            const float curH = std::clamp(rdF32(rdram, kAddrHeatSys + 0x04u), 0.0f, maxH);
            wrF32(rdram, kAddrHeatSys + 0x00u, maxH);
            wrF32(rdram, kAddrHeatSys + 0x04u, curH);
            wrU32(rdram, kAddrHeatSys + 0x14u, computeHeatLv(curH, maxH));
        }
    }

    static inline void bindProfile(uint8_t *rdram, int slot) noexcept
    {
        if (slot == g_boundSlot || !g_prof[0].initialized || !g_prof[1].initialized)
            return;
        captureProfileFromRam(rdram, g_boundSlot, true);
        applyProfileToRam(rdram, slot);
        g_boundSlot = slot;
    }

    static inline void bindPad(uint8_t *rdram, int slot) noexcept
    {
        if (!g_padSnapValid || slot == g_boundPadSlot)
            return;
        std::memcpy(rdram + kAddrPad0Decoded, g_padDecoded[slot], kPadDecodedSize);
        std::memcpy(rdram + kAddrPad0Action,  g_padAction[slot],  kPadActionSize);
        g_boundPadSlot = slot;
    }

    static inline void bindActionBtn(uint8_t *rdram, int slot) noexcept
    {
        if (!g_actBtnInit || slot == g_boundActSlot)
            return;
        std::memcpy(g_actBtnShadow[g_boundActSlot], rdram + kAddrActionBtnMgr, kActionBtnMgrSize);
        std::memcpy(rdram + kAddrActionBtnMgr, g_actBtnShadow[slot], kActionBtnMgrSize);
        g_boundActSlot = slot;
    }

    static inline void bindEmSlice(uint8_t *rdram, int slot) noexcept
    {
        if (slot == g_boundEmSlot)
            return;
        EmMgrPlayerSlice &cur = g_emSlice[g_boundEmSlot];
        cur.slotWait  = rdU32(rdram, kAddrEmManage + 0x514u);
        cur.plBombHit = rdU8(rdram,  kAddrEmManage + 0x53Bu);
        cur.plCatched = rdU8(rdram,  kAddrEmManage + 0x53Cu);
        cur.plSorry   = rdU8(rdram,  kAddrEmManage + 0x53Du);

        const EmMgrPlayerSlice &nxt = g_emSlice[slot];
        wrU32(rdram, kAddrEmManage + 0x514u, nxt.slotWait);
        wrU8(rdram,  kAddrEmManage + 0x53Bu, nxt.plBombHit);
        wrU8(rdram,  kAddrEmManage + 0x53Cu, nxt.plCatched);
        wrU8(rdram,  kAddrEmManage + 0x53Du, nxt.plSorry);
        g_boundEmSlot = slot;
    }

    static inline void bindHudShadow(uint8_t *rdram, int slot) noexcept
    {
        const uint32_t ck = rdU32(rdram, kAddrCockpitPtr);
        if (!validRange(ck, 0x1480u) || !g_hudShadow[0].valid || !g_hudShadow[1].valid)
            return;
        if (slot == g_boundHudSlot)
            return;
        HudPlayerShadow &cur = g_hudShadow[g_boundHudSlot];
        std::memcpy(cur.plBar,  rdram + ck + kCockPlBarOff,  kCockPlBarSize);
        std::memcpy(cur.rader,  rdram + ck + kCockRaderOff,  kCockRaderSize);
        std::memcpy(cur.actBtn, rdram + ck + kCockActBtnOff, kCockActBtnSize);

        const HudPlayerShadow &nxt = g_hudShadow[slot];
        std::memcpy(rdram + ck + kCockPlBarOff,  nxt.plBar,  kCockPlBarSize);
        std::memcpy(rdram + ck + kCockRaderOff,  nxt.rader,  kCockRaderSize);
        std::memcpy(rdram + ck + kCockActBtnOff, nxt.actBtn, kCockActBtnSize);

        // Keep cCockRader's cached Getplayer() pointer (+0x98) pointing to the bound player
        const uint32_t pl = (slot == 1 && g_p2 != 0u) ? g_p2 : g_p1;
        if (pl != 0u)
            wrU32(rdram, ck + kCockRaderOff + 0x98u, pl);
        g_boundHudSlot = slot;
    }

    static inline void bindPlayerPtrs(uint8_t *rdram, int slot) noexcept
    {
        if (slot == 1 && g_p2 != 0u) {
            wrU32(rdram, kAddrPlayerPtr, g_p2);
            wrU32(rdram, kAddrJacketPtr, g_p2Jacket);
        } else if (g_p1 != 0u) {
            wrU32(rdram, kAddrPlayerPtr, g_p1);
            wrU32(rdram, kAddrJacketPtr, g_p1Jacket);
        }
    }

    static inline void setPlCamTarget(uint8_t *rdram, uint32_t camAddr, uint32_t plAddr) noexcept
    {
        if (plAddr != 0u) {
            wrU32(rdram, camAddr + 0x3F0u, plAddr); // active target read every frame by cPlCamera
            wrU32(rdram, camAddr + 0x430u, plAddr); // saved target copied to +0x3F0 by SetNormalZoomOutMode
        }
    }

    static inline void swapPlCameraBodies(uint8_t *rdram) noexcept
    {
        // Single-pass in-register 64-bit swap (kPlCameraSize == 0x530, multiple of 16 B):
        // 2 passes over memory and 0 stack buffer vs 3 std::memcpy passes.
        uint64_t *__restrict a = reinterpret_cast<uint64_t *>(rdram + kAddrCamMgr);
        uint64_t *__restrict b = reinterpret_cast<uint64_t *>(rdram + kP2CamGuestAddr);
        static_assert((kPlCameraSize & 15u) == 0u, "kPlCameraSize must be 16-byte aligned");
        constexpr uint32_t kPairs = kPlCameraSize / 16u;
        for (uint32_t i = 0u; i < kPairs; ++i) {
            const uint64_t a0 = a[0], a1 = a[1];
            const uint64_t b0 = b[0], b1 = b[1];
            a[0] = b0; a[1] = b1;
            b[0] = a0; b[1] = a1;
            a += 2;
            b += 2;
        }
    }

    static inline bool hasActiveMessage(const uint8_t *rdram) noexcept
    {
        if (!rdram)
            return false;
        const uint32_t msg = rdU32(rdram, kAddrMessagePtr);
        return validRange(msg, 0x14u) && rdU32(rdram, msg + 0x10u) != 0u;
    }

    static inline bool isRawSoftOrFullEvent(const uint8_t *rdram) noexcept
    {
        if (!rdram)
            return false;
        return ((rdU32(rdram, kAddrGameFlags) & 0x70002000u) != 0u) ||
               ((rdU32(rdram, kAddrSysFlags) & 0x02000000u) != 0u) ||
               (static_cast<int32_t>(rdU32(rdram, kAddrTransient2C)) < 0);
    }

    // Pass 64: Door/NPC text dialogues ("The door has been opened.", "It's locked.", NPC talk)
    // call cScenario_startSoftEvent(scen, 2) -> gfl=0x40000040, sfl=0x02100000, cam=0x01 (cPlCamera),
    // sub=0, scen+0xE0==2, scen+0xE8>0 without switching cameras or entering Event.elf!
    // Keep these inline in split-screen and render cMessage ONLY inside the triggering player's half!
    static inline bool isInlineSplitDialogue(const uint8_t *rdram) noexcept
    {
        if (!rdram || !g_coopActive.load(std::memory_order_relaxed) ||
            g_p1 == 0u || g_p2 == 0u || !g_p2CamReady || (g_dead[0] && g_dead[1]))
            return false;
        if (rdU8(rdram, kAddrCGameState) != 4u || rdU8(rdram, kAddrNowLoadingFlag) != 0u)
            return false;
        const uint32_t sub = rdU32(rdram, kAddrSubScrPtr);
        if (validRange(sub, 0x54u) && rdS16(rdram, sub + 0x50u) != 0)
            return false;
        if ((rdU32(rdram, kAddrSysState24) & 0x00000008u) != 0u)
            return false;
        if (static_cast<int32_t>(rdU32(rdram, kAddrTransient2C)) < 0)
            return false;
        if (rdU32(rdram, kAddrActiveCamClass) != 0x01u)
            return false;
        const uint32_t gfl = rdU32(rdram, kAddrGameFlags);
        if ((gfl & 0x40000000u) == 0u || (gfl & 0x3F092000u) != 0u)
            return false;
        const uint32_t scen = rdU32(rdram, kAddrScenarioPtr);
        if (!validRange(scen, 0xECu))
            return false;
        return rdU32(rdram, scen + 0xE0u) == 2u && rdS16(rdram, scen + 0xE8u) > 0;
    }

    static inline bool shouldMaskDialogueOnOtherHalf(const uint8_t *rdram) noexcept
    {
        if (!rdram || !hasActiveMessage(rdram))
            return false;
        if (isInlineSplitDialogue(rdram))
            return true;
        const uint32_t scen = rdU32(rdram, kAddrScenarioPtr);
        return validRange(scen, 0xECu) && rdS16(rdram, scen + 0xE8u) > 0;
    }

    static inline int dialogueOwnerSlot() noexcept
    {
        if (g_dead[0] && !g_dead[1])
            return 1;
        if (g_dead[1] && !g_dead[0])
            return 0;
        return (g_lastEventSlot == 1) ? 1 : 0;
    }

    static inline bool isFullScreenEventActive(const uint8_t *rdram) noexcept
    {
        return isRawSoftOrFullEvent(rdram) && !isInlineSplitDialogue(rdram);
    }

    // Verified from func_0030CB30 (0x30cc50..0x30cd54) & sceGsSwapDBuffDc (0x396440):
    // God Hand sets BOTH draw0 (+0x60) AND draw1 (+0x1D0) FRAME_1 to FBP=0x70 (ZBP=0xF8),
    // and copies 0x70 -> 0x00 scanout inside func_0030B870 before SwapDBuffDc.
    // Reading FRAME_1 straight from 0x007476C0 guarantees we ALWAYS clear & capture the real
    // draw buffer (0x70) for any parity instead of mistakenly capturing the 0x00 scanout copy!
    static inline uint32_t getDbuffDrawFbp(const uint8_t *rdram, uint32_t parity, uint32_t fallback) noexcept
    {
        if (!rdram || !validRange(kAddrDBuffDc + 0x1D4u, 4u))
            return fallback;
        const uint32_t f0 = rdU32(rdram, kAddrDBuffDc + 0x60u)  & 0x1FFu;
        const uint32_t f1 = rdU32(rdram, kAddrDBuffDc + 0x1D0u) & 0x1FFu;
        if ((f0 | f1) == 0u)
            return fallback;
        return ((parity & 1u) != 0u) ? f1 : f0;
    }

    static inline uint64_t nowUs() noexcept
    {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    static inline const char *splitPaceModeShort(uint8_t m) noexcept
    {
        return (m == 1u) ? "AUTO" : ((m == 2u) ? "ALT" : "DUAL");
    }

    struct SplitFogPreset
    {
        const char *shortName;
        const char *toastLabel;
        float       fogNear;
        float       fogFar;
        float       farClip;
    };

    static inline const SplitFogPreset &splitFogPreset(uint8_t m) noexcept
    {
        static constexpr SplitFogPreset kPresets[4] = {
            { "OFF",   "SPLIT FOG: OFF",         0.0f,  0.0f,  0.0f },
            { "MED",   "SPLIT FOG: MED (48m)",  18.0f, 46.0f, 48.0f },
            { "CLOSE", "SPLIT FOG: CLOSE (34m)",11.0f, 32.0f, 34.0f },
            { "FAR",   "SPLIT FOG: FAR (64m)",  28.0f, 62.0f, 64.0f },
        };
        return kPresets[m & 3u];
    }

    static inline uint32_t splitClearRgba() noexcept
    {
        return (g_splitFogMode != 0u)
            ? g_splitFogClearRgba.load(std::memory_order_relaxed)
            : 0x00000000u;
    }

    static inline void resetPerfSchedState() noexcept
    {
        g_altHalfActive     = false;
        g_frameAltHalf      = false;
        g_frameAltSlot      = 0;
        g_altHalfNextSlot   = 0;
        g_splitDualWarmup   = 0u;
        g_altEnterStreak    = 0u;
        g_altExitStreak     = 0u;
        g_prevSplitEndUs    = 0ull;
        g_emaFrameWallMs    = 33.3f;
        g_halfCapturedMask.store(0u, std::memory_order_release);
        g_preferP2First     = false;
        g_frameTransSlot    = 0;
        g_p1HudDeferred     = false;
        g_orderSwitchStreak = 0u;
        g_orderRelaxStreak  = 0u;
        g_prevAsyncSlot     = -1;
        g_emaInit           = false;
        g_perfWin           = PerfWindowAccum{};
        g_perfWin.swStart    = g_orderSwitches;
        g_perfWin.altSwStart = g_altSwitches;
    }

    static inline void readVisSlice(const uint8_t *rdram, uint32_t dst[5]) noexcept
    {
        for (uint32_t i = 0u; i < 5u; ++i)
            dst[i] = rdU32(rdram, kAddrObjVisMgr + 0x60u + i * 4u);
    }

    static inline void writeVisSlice(uint8_t *rdram, const uint32_t src[5]) noexcept
    {
        for (uint32_t i = 0u; i < 5u; ++i)
            wrU32(rdram, kAddrObjVisMgr + 0x60u + i * 4u, src[i]);
    }

    static inline void zeroVisSlice(uint8_t *rdram) noexcept
    {
        for (uint32_t i = 0u; i < 5u; ++i)
            wrU32(rdram, kAddrObjVisMgr + 0x60u + i * 4u, 0u);
    }

    static inline void resetVisPtrShadows() noexcept
    {
        std::memset(g_visSlice, 0, sizeof(g_visSlice));
        g_visPtrValid[0]           = false;
        g_visPtrValid[1]           = false;
        g_lastEventSlot            = 0;
        g_pendingScenTriggerSlot   = -1;
        g_pendingScenTriggerFrames = 0u;
        g_sceAtShadowCount         = 0u;
        g_sceAtPendingSlot      = -1;
        g_scenBoundSlot         = -1;
        g_scenFullEvtBefore     = false;
        g_scenarioAltern        = 1u; // first post-reset cScenario_move evaluates P1 (slot 0), next P2 (slot 1)
        g_lastVisLoggedValid[0] = false;
        g_lastVisLoggedValid[1] = false;
        for (auto &s : g_objFlickTbl)
            s = ObjFlickSlot{};
        for (auto &m : g_modelFadeTbl)
            m = ModelFadeSlot{};
        g_modelFadeEpoch = 1u;
        clearScenarioActCache();
        g_vpObjFadeCount            = 0u;
        g_globalPartsCamStuckFrames = 0u;
        g_whiteFadeStallFrames      = 0u;
        g_whiteFadeLogged           = false;
        g_doorExecPending           = false;
        for (auto &sp : g_stuckPummelTbl)
            sp = StuckPummelRec{};
        resetPerfSchedState();
    }

    // Exact match to cSceAtManager_getNextUnit (0x002C30C8): bit 31 marks active linked nodes,
    // 0xFFFFFFFF terminates the intrusive list rooted at 0x005FEA60 + 0x5C.
    static inline uint32_t nextSceAtUnit(const uint8_t *rdram, uint32_t cur, uint32_t &steps) noexcept
    {
        if (!validRange(cur, 4u))
            return 0u;
        uint32_t next = rdU32(rdram, cur);
        while (next != 0xFFFFFFFFu && steps < 512u) {
            ++steps;
            if ((next & 0x80000000u) != 0u) {
                const uint32_t u = next & 0x7FFFFFFFu;
                return validRange(u, 0x80u) ? u : 0u;
            }
            if (!validRange(next, 4u))
                return 0u;
            next = rdU32(rdram, next);
        }
        return 0u;
    }

    static inline bool isActiveSceAtUnit(const uint8_t *rdram, uint32_t targetUnit) noexcept
    {
        if (!rdram || targetUnit == 0u || !validRange(targetUnit, 0x80u))
            return false;
        uint32_t steps = 0u;
        uint32_t cur = kAddrObjVisMgr + 0x5Cu;
        while (uint32_t u = nextSceAtUnit(rdram, cur, steps)) {
            if (u == targetUnit)
                return (rdU8(rdram, u + 0x3Bu) & 0x08u) != 0u;
            cur = u;
        }
        return false;
    }

    static inline SceAtUnitShadow *findOrAddSceAtShadow(uint32_t addr, uint8_t type35) noexcept
    {
        for (uint32_t i = 0u; i < g_sceAtShadowCount; ++i) {
            if (g_sceAtShadow[i].addr == addr) {
                if (g_sceAtShadow[i].type35 != type35) {
                    g_sceAtShadow[i].type35    = type35;
                    g_sceAtShadow[i].curHit[0] = false;
                    g_sceAtShadow[i].curHit[1] = false;
                }
                return &g_sceAtShadow[i];
            }
        }
        if (g_sceAtShadowCount >= kMaxSceAtShadow)
            return nullptr;
        SceAtUnitShadow &e = g_sceAtShadow[g_sceAtShadowCount++];
        e.addr      = addr;
        e.type35    = type35;
        e.curHit[0] = false;
        e.curHit[1] = false;
        return &e;
    }

    // Swap per-player PREV_HIT (bit 30) into every active cSceAtManager unit before cScenario_move
    // so alternating P1/P2 never emits spurious 15 Hz ENTER (bit 29) / EXIT (bit 28) transitions.
    // Preserves low config/enable bits (0x01FFFFFF) and EXTRA_40 (0x04000000).
    static void prepareSceAtUnitsForSlot(uint8_t *rdram, int slot) noexcept
    {
        const int salvageSlot = (g_sceAtPendingSlot == 0 || g_sceAtPendingSlot == 1) ? g_sceAtPendingSlot : -1;
        uint32_t steps = 0u;
        uint32_t cur = kAddrObjVisMgr + 0x5Cu;
        while (uint32_t u = nextSceAtUnit(rdram, cur, steps)) {
            cur = u;
            const uint8_t  type35 = rdU8(rdram, u + 0x35u);
            const uint32_t live   = rdU32(rdram, u + 0x50u);
            SceAtUnitShadow *ent  = findOrAddSceAtShadow(u, type35);
            if (!ent)
                continue;
            if (salvageSlot >= 0) {
                // Prior cScenario_move yielded without reaching our epilogue; func_002C1540 shifted its
                // CUR_HIT (bit 31) into PREV_HIT (bit 30) at the top of this frame.
                ent->curHit[salvageSlot] = (live & 0x40000000u) != 0u;
            }
            const uint32_t nextFlags = (live & 0x05FFFFFFu) | (ent->curHit[slot] ? 0x40000000u : 0u);
            if (nextFlags != live)
                wrU32(rdram, u + 0x50u, nextFlags);
        }
    }

    static void commitSceAtUnitsForSlot(const uint8_t *rdram, int slot,
                                        uint32_t &outHitCnt, uint32_t &outEdgeCnt,
                                        uint32_t &outFirstU, uint8_t &outFirstTp,
                                        uint8_t &outFirstM3b, uint32_t &outFirstFl) noexcept
    {
        outHitCnt = 0u; outEdgeCnt = 0u;
        outFirstU = 0u; outFirstTp = 0u; outFirstM3b = 0u; outFirstFl = 0u;
        uint32_t steps = 0u;
        uint32_t cur = kAddrObjVisMgr + 0x5Cu;
        while (uint32_t u = nextSceAtUnit(rdram, cur, steps)) {
            cur = u;
            const uint8_t  type35 = rdU8(rdram, u + 0x35u);
            const uint32_t live   = rdU32(rdram, u + 0x50u);
            if (SceAtUnitShadow *ent = findOrAddSceAtShadow(u, type35))
                ent->curHit[slot] = (live & 0x80000000u) != 0u;
            const bool isHit  = (live & 0x80000000u) != 0u;
            const bool isEdge = (live & 0x30000000u) != 0u;
            if (isHit)
                ++outHitCnt;
            if (isEdge)
                ++outEdgeCnt;
            if ((isHit || isEdge) && (outFirstU == 0u || type35 == 7u || type35 == 8u)) {
                outFirstU   = u;
                outFirstTp  = type35;
                outFirstM3b = rdU8(rdram, u + 0x3Bu);
                outFirstFl  = live;
            }
        }
    }

    static inline bool safeHudSubTick(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                      uint32_t subAddr, uint32_t moveFn) noexcept
    {
        if (rdU8(rdram, subAddr + 0x77u) != 0u)
            return false; // retail 0x140ef8 hidden/disabled gate
        const uint32_t entries = rdU32(rdram, subAddr + 0x04u);
        const int32_t  count   = rdS32(rdram, subAddr + 0x0Cu);
        if (count < 0 || count > 512 ||
            (count > 0 && !validRange(entries, static_cast<uint32_t>(count) * 0xACu)))
        {
            return false;
        }
        callGuest(rdram, ctx, runtime, moveFn, subAddr);
        return true;
    }

    static inline void tickPlayerHudSubs(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                         uint32_t ck, int slot) noexcept
    {
        if (!validRange(ck, 0x1480u) || !g_hudShadow[slot].valid)
            return;
        (void)safeHudSubTick(rdram, ctx, runtime, ck + kCockPlBarOff,  kFnCockPlBarMove);
        (void)safeHudSubTick(rdram, ctx, runtime, ck + kCockRaderOff,  kFnCockRaderMove);
        (void)safeHudSubTick(rdram, ctx, runtime, ck + kCockActBtnOff, kFnCockActBtnMove);
    }

    static inline void clearPartsCamState() noexcept
    {
        g_partsCamActive[0]     = false;
        g_partsCamActive[1]     = false;
        g_partsCamIdleFrames[0] = 0u;
        g_partsCamIdleFrames[1] = 0u;
        g_lastPartsCamOwner     = -1;
        g_evtBorrowedCam        = false;
        g_camAreaInit           = false;
    }

    static inline void promotePartsCamIfFullScreenEvent(uint8_t *rdram) noexcept
    {
        if (!rdram || !isFullScreenEventActive(rdram))
            return;
        const uint32_t sub = rdU32(rdram, kAddrSubScrPtr);
        const bool subOpen = validRange(sub, 0x54u) && rdS16(rdram, sub + 0x50u) != 0;
        if (subOpen)
            return; // Never promote shadowed grab/pummel cPartsCamera (0x40) when Pause/SubScr opens!
        if (rdU32(rdram, kAddrActiveCamClass) == 0x01u &&
            g_lastPartsCamOwner >= 0 && g_lastPartsCamOwner <= 1 &&
            g_partsCamActive[g_lastPartsCamOwner])
        {
            std::memcpy(rdram + kAddrCamMgr + kPartsCameraOff,
                        g_partsCamShadow[g_lastPartsCamOwner], kPartsCameraSize);
            wrU32(rdram, kAddrActiveCamClass, 0x40u);
            wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr + kPartsCameraOff);
            godhand::ps3::ttyLog("[GH-COOP] Promoted P%d cPartsCamera (0x40) to full-screen event",
                                 g_lastPartsCamOwner + 1);
            g_partsCamActive[0]     = false;
            g_partsCamActive[1]     = false;
            g_partsCamIdleFrames[0] = 0u;
            g_partsCamIdleFrames[1] = 0u;
            g_lastPartsCamOwner     = -1;
        }
    }

    static inline void ensureSoftEventCamForTriggerSlot(uint8_t *rdram) noexcept
    {
        if (!rdram || !g_p2CamReady || g_p1 == 0u || g_p2 == 0u)
            return;
        if (!isFullScreenEventActive(rdram))
            return;
        const uint32_t sub = rdU32(rdram, kAddrSubScrPtr);
        const bool subOpen = validRange(sub, 0x54u) && rdS16(rdram, sub + 0x50u) != 0;
        if (subOpen)
            return; // Pause/Shop/Waza/Option menu manages its own camera (0x80)
        if (g_lastEventSlot == 1 && !g_evtBorrowedCam &&
            rdU32(rdram, kAddrActiveCamClass) == 0x01u)
        {
            std::memcpy(g_savedP1CamBeforeEvt, rdram + kAddrCamMgr, kPlCameraSize);
            std::memcpy(rdram + kAddrCamMgr, rdram + kP2CamGuestAddr, kPlCameraSize);
            setPlCamTarget(rdram, kAddrCamMgr, g_p2);
            wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
            g_evtBorrowedCam = true;
            if (g_visPtrValid[1] && validRange(kAddrObjVisMgr + 0x70u, 4u))
                writeVisSlice(rdram, g_visSlice[1]);
            godhand::ps3::ttyLog(
                "[GH-COOP] Full-screen dialogue/event borrowed P2 cPlCamera (gfl=0x%08X sfl=0x%08X t2c=0x%08X)",
                rdU32(rdram, kAddrGameFlags), rdU32(rdram, kAddrSysFlags), rdU32(rdram, kAddrTransient2C));
        }
    }

    static inline void restoreBorrowedEventCam(uint8_t *rdram) noexcept
    {
        if (!rdram || !g_evtBorrowedCam)
            return;
        if (g_p2CamReady && g_p2 != 0u && rdU32(rdram, kAddrActiveCamClass) == 0x01u) {
            std::memcpy(rdram + kP2CamGuestAddr, rdram + kAddrCamMgr, kPlCameraSize);
            setPlCamTarget(rdram, kP2CamGuestAddr, g_p2);
        }
        std::memcpy(rdram + kAddrCamMgr, g_savedP1CamBeforeEvt, kPlCameraSize);
        if (g_p1 != 0u)
            setPlCamTarget(rdram, kAddrCamMgr, g_p1);
        if (rdU32(rdram, kAddrActiveCamClass) == 0x01u)
            wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
        g_evtBorrowedCam = false;
    }

    static inline void initPartsCamShadows(const uint8_t *rdram) noexcept
    {
        if (!rdram || !validRange(kAddrCamMgr + kPartsCameraOff, kPartsCameraSize))
            return;
        std::memcpy(g_partsCamShadow[0], rdram + kAddrCamMgr + kPartsCameraOff, kPartsCameraSize);
        std::memcpy(g_partsCamShadow[1], rdram + kAddrCamMgr + kPartsCameraOff, kPartsCameraSize);
        clearPartsCamState();
    }

    static inline void validatePartsCam(const uint8_t *rdram, int slot) noexcept
    {
        if (slot < 0 || slot > 1 || !g_partsCamActive[slot])
            return;
        const uint32_t partsObj = ps3::le_load_u32(g_partsCamShadow[slot] + 0x360u);
        const uint32_t boneCam  = ps3::le_load_u32(g_partsCamShadow[slot] + 0x364u);
        const uint32_t boneAt   = ps3::le_load_u32(g_partsCamShadow[slot] + 0x368u);
        const bool objOk = validRange(partsObj, 0x254u) &&
                           ((rdU32(rdram, partsObj + 0x250u) & 0x80008000u) == 0u) &&
                           validRange(boneCam, 0x40u) && validRange(boneAt, 0x40u);
        if (!objOk) {
            g_partsCamActive[slot]     = false;
            g_partsCamIdleFrames[slot] = 0u;
            return;
        }
        const uint32_t pl = (slot == 1) ? g_p2 : g_p1;
        if (!g_dying[slot] && validRange(pl, 0x2F8u)) {
            const uint8_t m = rdU8(rdram, pl + 0x2F4u);
            const uint8_t s = rdU8(rdram, pl + 0x2F5u);
            if (m == 0u && s == 0u) {
                if (++g_partsCamIdleFrames[slot] >= 12u) {
                    g_partsCamActive[slot]     = false;
                    g_partsCamIdleFrames[slot] = 0u;
                }
            } else {
                g_partsCamIdleFrames[slot] = 0u;
            }
        }
    }

    // Isolates BOTH cPlCamera (0x01) AND cPartsCamera (0x40) per player during MoveObj /
    // cActionButtonManage / cEmManage callbacks so enemy grabs, pummels, and 1-down deaths
    // keep their dynamic close-up camera INSIDE that player's own split-screen half!
    struct PlayerCamScopeState
    {
        bool engaged         = false;
        bool swappedP2PlCam  = false;
        bool loadedPartsCam  = false;
    };

    static inline void enterPlayerCamScope(uint8_t *rdram, int slot, PlayerCamScopeState &st) noexcept
    {
        st = PlayerCamScopeState{};
        if (!rdram || slot < 0 || slot > 1)
            return;
        if (isFullScreenEventActive(rdram))
            return; // Keep story/soft-event (e.g. demon eruption) full-screen cameras untouched!
        if (rdU32(rdram, kAddrActiveCamClass) != 0x01u)
            return; // Keep real story cutscenes (0x04), SubScr (0x80), locked (0x10) untouched
        st.engaged = true;
        if (slot == 1 && g_p2CamReady) {
            swapPlCameraBodies(rdram);
            setPlCamTarget(rdram, kAddrCamMgr, g_p2);
            wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
            st.swappedP2PlCam = true;
        } else if (g_p1 != 0u) {
            setPlCamTarget(rdram, kAddrCamMgr, g_p1);
            wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
        }
        if (g_partsCamActive[slot] || g_partsCamActive[slot ^ 1]) {
            std::memcpy(rdram + kAddrCamMgr + kPartsCameraOff, g_partsCamShadow[slot], kPartsCameraSize);
            st.loadedPartsCam = true;
        }
        if (g_partsCamActive[slot]) {
            wrU32(rdram, kAddrActiveCamClass, 0x40u);
            wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr + kPartsCameraOff);
        }
    }

    static inline void leavePlayerCamScope(uint8_t *rdram, int slot, const PlayerCamScopeState &st) noexcept
    {
        if (!st.engaged)
            return;
        const uint32_t postCls = rdU32(rdram, kAddrActiveCamClass);
        const bool fullEvt     = isFullScreenEventActive(rdram);
        const uint32_t sub     = rdU32(rdram, kAddrSubScrPtr);
        const bool subOpen     = validRange(sub, 0x54u) && rdS16(rdram, sub + 0x50u) != 0;

        if (postCls == 0x40u) {
            if (fullEvt && !subOpen) {
                // Soft-event / demon eruption started with cPartsCamera: keep global 0x40 intact!
                wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr + kPartsCameraOff);
                g_partsCamActive[0]     = false;
                g_partsCamActive[1]     = false;
                g_partsCamIdleFrames[0] = 0u;
                g_partsCamIdleFrames[1] = 0u;
                g_lastPartsCamOwner     = -1;
            } else {
                std::memcpy(g_partsCamShadow[slot], rdram + kAddrCamMgr + kPartsCameraOff, kPartsCameraSize);
                if (!g_partsCamActive[slot]) {
                    g_partsCamActive[slot]     = true;
                    g_partsCamIdleFrames[slot] = 0u;
                }
                g_lastPartsCamOwner = slot;
                // Keep global camClass = 0x01 so split-screen stays active and partner is undisturbed!
                wrU32(rdram, kAddrActiveCamClass, 0x01u);
                wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
            }
        } else if (postCls == 0x01u) {
            if (st.loadedPartsCam)
                std::memcpy(g_partsCamShadow[slot], rdram + kAddrCamMgr + kPartsCameraOff, kPartsCameraSize);
            g_partsCamActive[slot]     = false;
            g_partsCamIdleFrames[slot] = 0u;
            if (g_lastPartsCamOwner == slot)
                g_lastPartsCamOwner = -1;
        } else {
            // Object activated a real full-screen camera (cMotCamera 0x04 / cSubScr 0x80 / 0x10)
            g_partsCamActive[0]     = false;
            g_partsCamActive[1]     = false;
            g_partsCamIdleFrames[0] = 0u;
            g_partsCamIdleFrames[1] = 0u;
            g_lastPartsCamOwner     = -1;
        }
        if (st.swappedP2PlCam) {
            if (postCls == 0x01u && fullEvt && !subOpen) {
                // A P2-side soft-event (e.g. demon eruption inside saloon) aimed cPlCamera in kAddrCamMgr!
                // Keep the event's camera in kAddrCamMgr instead of swapping it away to P1's empty view;
                // stash P1's saved cPlCamera (currently in kP2CamGuestAddr) to restore on enteringSplit.
                if (!g_evtBorrowedCam) {
                    std::memcpy(g_savedP1CamBeforeEvt, rdram + kP2CamGuestAddr, kPlCameraSize);
                    g_evtBorrowedCam = true;
                    godhand::ps3::ttyLog("[GH-COOP] Soft-event borrowed P2 cPlCamera (gfl=0x%08X sfl=0x%08X t2c=0x%08X)",
                                         rdU32(rdram, kAddrGameFlags), rdU32(rdram, kAddrSysFlags),
                                         rdU32(rdram, kAddrTransient2C));
                }
                wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
            } else {
                swapPlCameraBodies(rdram);
                if (!fullEvt)
                    setPlCamTarget(rdram, kAddrCamMgr, g_p1);
                setPlCamTarget(rdram, kP2CamGuestAddr, g_p2);
                if (rdU32(rdram, kAddrActiveCamClass) == 0x01u)
                    wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
            }
        }
    }

    static inline void clearSoloDeathScenarioMask(uint8_t *rdram) noexcept
    {
        // Retail func_002C3500 sets 0x747A80 |= 0x00100000 and scen+0x48 |= 2 when gpPlayer->hp <= 0,
        // which blocks door/area triggers while the partner is still alive!
        wrU32(rdram, kAddrSysFlags, rdU32(rdram, kAddrSysFlags) & ~0x00100000u);
        const uint32_t scen = rdU32(rdram, kAddrScenarioPtr);
        if (validRange(scen, 0x4Cu))
            wrU32(rdram, scen + 0x48u, rdU32(rdram, scen + 0x48u) & ~0x2u);
    }

    static inline void bindFullContext(uint8_t *rdram, int slot, bool includePad, bool includeCam) noexcept
    {
        bindPlayerPtrs(rdram, slot);
        bindProfile(rdram, slot);
        bindActionBtn(rdram, slot);
        bindEmSlice(rdram, slot);
        if (includePad)
            bindPad(rdram, slot);
        if (includeCam && g_p2CamReady && rdU32(rdram, kAddrActiveCamClass) == 0x01u &&
            !isFullScreenEventActive(rdram))
        {
            if (slot == 1) {
                wrU32(rdram, kAddrActiveCamPtr, kP2CamGuestAddr);
                setPlCamTarget(rdram, kP2CamGuestAddr, g_p2);
            } else {
                wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
                setPlCamTarget(rdram, kAddrCamMgr, g_p1);
            }
        }
    }

    static void initFreshP2Profile(uint8_t *rdram) noexcept
    {
        ensureEverythingUnlocked(rdram);
        captureProfileFromRam(rdram, 0, false);

        if (loadSidecar()) {
            // Use P1's canonical save-slot unlock pool (every unlock by either player merges to P1 & mc0),
            // and sanitize P2's saved combos/roulettes so same-save customizations stay 100% intact while
            // a fresh New Game cleanly falls back to P1's starter default combos/techniques/roulettes.
            std::memcpy(g_prof[1].unlockedSkills, g_prof[0].unlockedSkills, sizeof(g_prof[1].unlockedSkills));
            g_prof[1].unlockedReelsMask = g_prof[0].unlockedReelsMask;
            if (g_prof[1].costumeNo > 7u)
                g_prof[1].costumeNo = 0u;
            g_prof[1].prevCostumeNo = g_prof[1].costumeNo;
            // Inherit shared upgrade CAPS from live P1 cCoreSave while keeping P2's own live HP/TP/Orbs!
            const int32_t oldMax    = g_prof[1].vitalMax;
            const uint8_t oldCap    = std::clamp<uint8_t>(g_prof[1].reelItemNum, 2u, 6u);
            const int32_t newMax    = std::clamp<int32_t>(g_prof[0].vitalMax, 40, 32767);
            const uint8_t newCap    = std::clamp<uint8_t>(g_prof[0].reelItemNum, 2u, 6u);
            const uint8_t newCst    = std::clamp<uint8_t>(g_prof[0].comboST, 4u, 6u);
            g_prof[1].vitalMax      = newMax;
            g_prof[1].vital         = (newMax > oldMax || g_prof[1].vital <= 0)
                                          ? newMax
                                          : std::clamp<int32_t>(g_prof[1].vital, 1, newMax);
            g_prof[1].vitalItem     = g_prof[0].vitalItem;
            g_prof[1].tensionItem   = g_prof[0].tensionItem;
            g_prof[1].reelItemNum   = newCap;
            addGodOrbsPacked(g_prof[1].godItem, newCap, (newCap > oldCap) ? static_cast<uint8_t>(newCap - oldCap) : 0u);
            g_prof[1].comboST       = newCst;
            sanitizeLoadoutAgainstUnlocks(g_prof[1], g_prof[0]);
            propagateComboSlotsToProfile(g_prof[1], newCst);
            const float hMax = 120.0f + 30.0f * static_cast<float>(g_prof[1].tensionItem);
            const float hCur = g_prof[1].heatValid
                                   ? std::clamp(ps3::le_load_f32(g_prof[1].heatSysBytes + 0x04u), 0.0f, hMax)
                                   : 0.0f;
            std::memset(g_prof[1].heatSysBytes, 0, sizeof(g_prof[1].heatSysBytes));
            ps3::le_store_f32(g_prof[1].heatSysBytes + 0x00u, hMax);
            ps3::le_store_f32(g_prof[1].heatSysBytes + 0x04u, hCur);
            ps3::le_store_f32(g_prof[1].heatSysBytes + 0x08u, 0.0f);
            ps3::le_store_f32(g_prof[1].heatSysBytes + 0x0Cu, 120.0f);
            g_prof[1].heatSysBytes[0x10u] = 0u; // P2 always starts not unleashed
            ps3::le_store_u32(g_prof[1].heatSysBytes + 0x14u, computeHeatLv(hCur, hMax));
            g_prof[1].heatValid = true;
            return;
        }

        PlayerProfile p2{};
        p2.initialized = true;
        // Start with P1's shared upgrade capacities, independent live HP/TP/Orbs!
        p2.vitalItem   = g_prof[0].vitalItem;
        p2.vitalMax    = std::clamp<int32_t>(g_prof[0].vitalMax, 40, 32767);
        p2.vital       = p2.vitalMax;
        p2.tensionItem = g_prof[0].tensionItem;
        p2.reelItemNum = std::clamp<uint8_t>(g_prof[0].reelItemNum, 2u, 6u);
        std::memset(p2.godItem, 0, sizeof(p2.godItem));
        for (uint8_t i = 0u; i < p2.reelItemNum && i < 6u; ++i)
            p2.godItem[i] = 1u;
        p2.comboST = std::clamp<uint8_t>(g_prof[0].comboST, 4u, 6u);
        std::memcpy(p2.stock, g_prof[0].stock, sizeof(p2.stock));

        // Copy P1's exact unlocked pool, equipped combos, techniques, and roulettes as P2's baseline
        // (no custom online moves or extra private unlocks; P2 can customize independently afterwards).
        std::memcpy(p2.unlockedSkills, g_prof[0].unlockedSkills, sizeof(p2.unlockedSkills));
        p2.unlockedReelsMask = g_prof[0].unlockedReelsMask;
        std::memcpy(p2.equippedCombos, g_prof[0].equippedCombos, sizeof(p2.equippedCombos));
        std::memcpy(p2.equippedReels, g_prof[0].equippedReels, sizeof(p2.equippedReels));
        propagateComboSlotsToProfile(p2, p2.comboST);

        // Separate inventory: P2 starts empty-handed (keys/quest items live in shared cCoreSave!)
        p2.keyCardNum    = 0;
        p2.keyNum        = 0;
        std::memset(p2.upgradeLv, 0, sizeof(p2.upgradeLv));
        p2.paper         = 0u;
        p2.casinoTickets = 0;

        // Default to ORIGINAL (0 -> Cat Fighter for P2; player can change in Shop)
        p2.costumeNo     = 0u;
        p2.prevCostumeNo = 0u;

        // Independent settings
        p2.soundMode   = g_prof[0].soundMode;
        p2.vibration   = 1u;
        p2.hideEnemyHp = 0u;
        p2.invertCamX  = 0u;
        g_atomicVib[1].store(1u, std::memory_order_relaxed);

        // Independent cHeatSys TP bar using shared maxHeat capacity (starts at 0 TP, not unleashed)
        const float hMax = 120.0f + 30.0f * static_cast<float>(p2.tensionItem);
        std::memset(p2.heatSysBytes, 0, sizeof(p2.heatSysBytes));
        ps3::le_store_f32(p2.heatSysBytes + 0x00u, hMax);
        ps3::le_store_f32(p2.heatSysBytes + 0x04u, 0.0f);
        ps3::le_store_f32(p2.heatSysBytes + 0x08u, 0.0f);
        ps3::le_store_f32(p2.heatSysBytes + 0x0Cu, 120.0f);
        p2.heatSysBytes[0x10u] = 0u;
        ps3::le_store_u32(p2.heatSysBytes + 0x14u, 0u);
        p2.heatValid = true;

        g_prof[1] = p2;
        godhand::ps3::ttyLog("[GH-COOP] Initialized fresh P2 profile from P1 defaults: costume=%s hp=%d/%d orbs=%u comboST=%u",
                             costumeName(p2.costumeNo), p2.vital, p2.vitalMax,
                             static_cast<unsigned>(p2.reelItemNum), static_cast<unsigned>(p2.comboST));
    }

    // -------------------------------------------------------------------------
    // Live Gameplay / Split-Screen State Predicate
    // -------------------------------------------------------------------------
    static inline bool isNonGameplayRoom(uint16_t room) noexcept
    {
        // 0x0001..0x0008 = intermission/cutscene rooms;
        // 0x0020 = Title, 0x0021 = Stage Clear / World Map, 0x0022 = Clear Results, 0x0023 = Credits.
        return (room >= 0x0001u && room <= 0x0008u) ||
               (room >= 0x0020u && room <= 0x0023u);
    }

    static bool isLiveGameplayFrame(const uint8_t *rdram) noexcept
    {
        if (!rdram)
            return false;
        if (rdU8(rdram, kAddrCGameState) != 4u)
            return false;
        if (isNonGameplayRoom(rdU16(rdram, kAddrCurRoomId)))
            return false;
        const uint32_t pl = (g_p1 != 0u) ? g_p1 : rdU32(rdram, kAddrPlayerPtr);
        if (!validRange(pl, 0x300u))
            return false;
        if (rdU8(rdram, kAddrNowLoadingFlag) != 0u)
            return false;
        const uint32_t sub = rdU32(rdram, kAddrSubScrPtr);
        if (validRange(sub, 0x54u) && rdS16(rdram, sub + 0x50u) != 0)
            return false; // Pause / Shop / Map / Waza / GodReel / Option
        const bool inlineDlg = isInlineSplitDialogue(rdram);
        if (!inlineDlg && (rdU32(rdram, kAddrGameFlags) & 0x70002000u) != 0u)
            return false; // Real-time cutscene / cinematic soft-event / FMV movie
        if ((rdU32(rdram, kAddrSysState24) & 0x00000008u) != 0u)
            return false; // Both dead -> Game Over / Continue
        const uint32_t sfl = rdU32(rdram, kAddrSysFlags);
        if ((sfl & 0xFC000000u) == 0xFC000000u)
            return false; // Stage Clear / World Map / full control lockout overlay
        if (!inlineDlg && (sfl & 0x02000000u) != 0u)
            return false; // HUD hidden (Title screen / intro / transition)
        if (static_cast<int32_t>(rdU32(rdram, kAddrTransient2C)) < 0)
            return false;
        const uint32_t camCls = rdU32(rdram, kAddrActiveCamClass);
        if (camCls != 0x01u)
            return false; // cMotCamera (0x04), cPartsCamera (0x40), Casino/SubScr (0x80), locked (0x10)
        if (rdU8(rdram, pl + 0x2F4u) == 6u)
            return false; // Pirate cannon minigame
        if (g_p2 != 0u && validRange(g_p2, 0x300u) && rdU8(rdram, g_p2 + 0x2F4u) == 6u)
            return false;
        return true;
    }

    static bool isRouletteWheelOpen(const uint8_t *rdram) noexcept
    {
        const uint32_t ck = rdU32(rdram, kAddrCockpitPtr);
        if (!validRange(ck, kCockRouletteStateOff + 2u))
            return false;
        return rdS16(rdram, ck + kCockRouletteStateOff) != 0;
    }

    static bool isRoulettePendingOrOpen(const uint8_t *rdram) noexcept
    {
        const uint32_t ck = rdU32(rdram, kAddrCockpitPtr);
        if (!validRange(ck, kCockRouletteStateOff + 2u))
            return false;
        return rdS16(rdram, ck + kCockRouletteStateOff) != 0 ||
               (rdU32(rdram, ck + kCockRouletteFlagOff) & 0x40000000u) != 0u;
    }

    static inline void setRouletteTransHidden(uint8_t *rdram, bool hidden) noexcept
    {
        const uint32_t ck = rdU32(rdram, kAddrCockpitPtr);
        if (validRange(ck, kCockRouletteHideTransOff + 1u))
            wrU8(rdram, ck + kCockRouletteHideTransOff, hidden ? 1u : 0u);
    }

    static inline void releaseRouletteOwnerIfClosed(uint8_t *rdram) noexcept
    {
        if (g_rouletteOwner >= 0 && !isRoulettePendingOrOpen(rdram)) {
            setRouletteTransHidden(rdram, false);
            g_rouletteOwner = -1;
        }
    }

    static int detectActiveRouletteOwner(const uint8_t *rdram) noexcept
    {
        if (!g_actBtnInit || !validRange(kAddrActionBtnMgr, kActionBtnMgrSize))
            return 0;
        auto hasOpenType3 = [rdram](int slot) noexcept -> bool {
            const uint8_t *base = (g_boundActSlot == slot) ? (rdram + kAddrActionBtnMgr) : g_actBtnShadow[slot];
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t off = 0x104u + e * 0x44u;
                if ((ps3::le_load_u32(base + off) & 1u) != 0u &&
                    ps3::le_load_u32(base + off + 0x24u) == 3u &&
                    base[off + 0x35u] == 1u)
                {
                    return true;
                }
            }
            return false;
        };
        const bool p1Open = hasOpenType3(0);
        const bool p2Open = hasOpenType3(1);
        return (p2Open && !p1Open) ? 1 : 0;
    }

    // Temporarily mask active type-3 (Roulette command-list) entries in the CURRENTLY BOUND slot
    // so a waiting player cannot hijack cCockRoulette while the partner owns the wheel.
    static inline void maskActiveType3Entries(uint8_t *rdram, int slot) noexcept
    {
        if (!g_actBtnInit || g_boundActSlot != slot || (slot != 0 && slot != 1))
            return;
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t ent = kAddrActionBtnMgr + 0x104u + e * 0x44u;
            if ((rdU32(rdram, ent) & 1u) != 0u &&
                rdU32(rdram, ent + 0x24u) == 3u &&
                rdU32(rdram, ent + 0x0Cu) != 0u)
            {
                wrU32(rdram, ent + 0x0Cu, 0u);
                g_maskedType3Mask[slot] |= static_cast<uint8_t>(1u << e);
            }
        }
    }

    static inline void restoreMaskedType3Entries(uint8_t *rdram, int slot) noexcept
    {
        if ((slot != 0 && slot != 1) || g_maskedType3Mask[slot] == 0u)
            return;
        if (!g_actBtnInit || g_boundActSlot != slot)
            return;
        const uint8_t mask = g_maskedType3Mask[slot];
        g_maskedType3Mask[slot] = 0u;
        for (uint32_t e = 0u; e < 8u; ++e) {
            if ((mask & static_cast<uint8_t>(1u << e)) == 0u)
                continue;
            const uint32_t ent = kAddrActionBtnMgr + 0x104u + e * 0x44u;
            const bool active  = (rdU32(rdram, ent) & 1u) != 0u;
            if (!active || rdU32(rdram, ent + 0x24u) == 3u)
                wrU32(rdram, ent + 0x0Cu, 1u);
        }
    }

    // Verify cActionButtonManage (0x00568288) integrity for the CURRENTLY BOUND player slot:
    //   1) Validate the intrusive priority sentinel chain bucket[15] -> ... -> bucket[0] -> 0.
    //   2) Reset any orphaned type-3 Roulette entry (done36==0 && ent != pl+0x165C), which sits in
    //      bucket 13 and breaks out of func_001F7360 before buckets 12..0 (O lift/fruit/chest)!
    //   3) Clear stale freed held-object pointers at pl+0x6A0 checked by pl00_ckAtkActBtnEnable.
    static void sanitizeActionBtnForSlot(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, int slot) noexcept
    {
        if (!g_actBtnInit || g_boundActSlot != slot || (slot != 0 && slot != 1))
            return;
        if (!validRange(kAddrActionBtnMgr, kActionBtnMgrSize))
            return;
        const uint32_t pl = (slot == 1) ? g_p2 : g_p1;

        constexpr uint32_t kBucketBase = kAddrActionBtnMgr + 0x04u;
        constexpr uint32_t kEntBase    = kAddrActionBtnMgr + 0x104u;
        constexpr uint32_t kEntStride  = 0x44u;
        constexpr uint32_t kEntEnd     = kEntBase + 8u * kEntStride;
        bool chainOk = true;
        uint32_t cur = kBucketBase + 15u * 0x10u;
        int nextExpectedBucket = 15;
        uint8_t visitedEnt = 0u;
        uint32_t steps = 0u;
        while (cur != 0u) {
            if (++steps > 24u) {
                chainOk = false;
                break;
            }
            if (nextExpectedBucket >= 0 && cur == (kBucketBase + static_cast<uint32_t>(nextExpectedBucket) * 0x10u)) {
                --nextExpectedBucket;
            } else if (nextExpectedBucket < 15 && cur >= kEntBase && cur < kEntEnd && ((cur - kEntBase) % kEntStride) == 0u) {
                const uint32_t idx = (cur - kEntBase) / kEntStride;
                const uint8_t bit  = static_cast<uint8_t>(1u << idx);
                if ((visitedEnt & bit) != 0u) {
                    chainOk = false;
                    break;
                }
                visitedEnt |= bit;
            } else {
                chainOk = false;
                break;
            }
            cur = rdU32(rdram, cur + 0x04u);
        }
        if (nextExpectedBucket != -1)
            chainOk = false;

        if (!chainOk) {
            callGuest(rdram, ctx, runtime, kFnActionBtnResetAll, kAddrActionBtnMgr);
            g_maskedType3Mask[slot] = 0u;
            if (validRange(pl, 0x1660u)) {
                const uint32_t link = rdU32(rdram, pl + 0x165Cu);
                if (link >= kEntBase && link < kEntEnd)
                    wrU32(rdram, pl + 0x165Cu, 0u);
            }
            if (g_actBtnRepairLogCount < 16u) {
                ++g_actBtnRepairLogCount;
                godhand::ps3::ttyLog("[GH-COOP][ACTBTN] Rebuilt corrupt P%d bucket chain (steps=%u expB=%d cur=0x%08X)",
                                     slot + 1, steps, nextExpectedBucket, cur);
            }
        } else if (validRange(pl, 0x1660u)) {
            const uint32_t plLink = rdU32(rdram, pl + 0x165Cu);
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t ent = kEntBase + e * kEntStride;
                if ((rdU32(rdram, ent) & 1u) != 0u &&
                    rdU32(rdram, ent + 0x24u) == 3u &&
                    rdU8(rdram, ent + 0x36u) == 0u &&
                    plLink != ent)
                {
                    const uint8_t st35 = rdU8(rdram, ent + 0x35u);
                    callGuest(rdram, ctx, runtime, kFnActionBtnEntReset, ent);
                    g_maskedType3Mask[slot] &= static_cast<uint8_t>(~(1u << e));
                    if (g_actBtnRepairLogCount < 16u) {
                        ++g_actBtnRepairLogCount;
                        godhand::ps3::ttyLog(
                            "[GH-COOP][ACTBTN] Reset orphaned P%d type-3 entry[%u]=0x%08X (st35=%u pl+0x165C=0x%08X)",
                            slot + 1, e, ent, static_cast<unsigned>(st35), plLink);
                    }
                }
            }
        }

        if (validRange(pl, 0x6A4u)) {
            const uint32_t held = rdU32(rdram, pl + 0x6A0u);
            if (held != 0u && (!validRange(held, 0x254u) || (rdU32(rdram, held + 0x250u) & 0x80000000u) != 0u)) {
                wrU32(rdram, pl + 0x6A0u, 0u);
                if (g_actBtnRepairLogCount < 16u) {
                    ++g_actBtnRepairLogCount;
                    godhand::ps3::ttyLog("[GH-COOP][ACTBTN] Cleared stale freed P%d +0x6A0=0x%08X", slot + 1, held);
                }
            }
        }
    }

    static bool shouldRenderSplitScreen(const uint8_t *rdram) noexcept
    {
        if (!g_coopActive.load(std::memory_order_relaxed))
            return false;
        if (g_p1 == 0u || g_p2 == 0u || !g_p2CamReady)
            return false;
        if (g_dead[0] && g_dead[1])
            return false;
        if (!isLiveGameplayFrame(rdram))
            return false;
        // Roulette (R1), enemy grabs (shadowed cPartsCamera), and 1-down death animations
        // all stay SPLIT-SCREEN inside the owning player's half!
        return true;
    }

    static inline bool canUseP2First(const uint8_t *rdram) noexcept
    {
        return g_preferP2First &&
               shouldRenderSplitScreen(rdram) &&
               !g_dead[0] && !g_dead[1] &&
               !g_dying[0] && !g_dying[1] &&
               !isRawSoftOrFullEvent(rdram) &&
               !hasActiveMessage(rdram) &&
               !isRoulettePendingOrOpen(rdram) && !ps3_coop_slingshot_is_active() &&
               g_hudShadow[0].valid && g_hudShadow[1].valid;
    }

    static inline bool canUseAltHalf(const uint8_t *rdram) noexcept
    {
        if (g_splitPaceMode == 0u) // DUAL: always true 30/30 Hz, never drop to 15 Hz alternating-half
            return false;
        const bool wantAlt = (g_splitPaceMode == 2u) || g_altHalfActive ||
                             (g_splitPaceMode == 1u && rdram && rdram[kAddrFrameDivider] == 1u);
        return wantAlt &&
               g_splitDualWarmup >= 4u &&
               g_halfCapturedMask.load(std::memory_order_acquire) == 0x3u &&
               shouldRenderSplitScreen(rdram) &&
               !g_dead[0] && !g_dead[1] &&
               !g_dying[0] && !g_dying[1] &&
               !isRawSoftOrFullEvent(rdram) &&
               !hasActiveMessage(rdram) &&
               !isRoulettePendingOrOpen(rdram) && !ps3_coop_slingshot_is_active() &&
               g_hudShadow[0].valid && g_hudShadow[1].valid;
    }

    static inline bool getObjPos(const uint8_t *rdram, uint32_t obj, float &x, float &y, float &z) noexcept;

    static void scanObjectFlickerDiag(const uint8_t *rdram) noexcept
    {
        if (g_objFlickLogCount >= 24u)
            return;
        const uint32_t vec = rdU32(rdram, kAddrObjVecPtr);
        if (!validRange(vec, 12u))
            return;
        const uint32_t begin = rdU32(rdram, vec + 4u);
        const uint32_t end   = rdU32(rdram, vec + 8u);
        if (begin == 0u || end <= begin || !validRange(begin, end - begin))
            return;
        const uint32_t curFrm = ++g_objFlickFrame;
        const uint32_t vis0 = g_visPtrValid[0] ? g_visSlice[0][2] : 0u;
        const uint32_t vis1 = g_visPtrValid[1] ? g_visSlice[1][2] : 0u;
        const float c1x = rdF32(rdram, kAddrCamMgr + 0x210u), c1z = rdF32(rdram, kAddrCamMgr + 0x218u);
        const float c2x = rdF32(rdram, kP2CamGuestAddr + 0x210u), c2z = rdF32(rdram, kP2CamGuestAddr + 0x218u);
        float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f, p2x = 0.0f, p2y = 0.0f, p2z = 0.0f;
        (void)getObjPos(rdram, g_p1, p1x, p1y, p1z);
        (void)getObjPos(rdram, g_p2, p2x, p2y, p2z);

        for (uint32_t it = begin; it < end; it += 4u) {
            const uint32_t obj = rdU32(rdram, it);
            if (!validRange(obj, 0x300u))
                continue;
            const uint32_t fl = rdU32(rdram, obj + 0x250u);
            if ((fl & 0x80000000u) != 0u)
                continue;
            const float alpha = rdF32(rdram, obj + 0x24Cu);
            const uint32_t oidPre = rdU16(rdram, obj + 0x2FEu);
            const bool hideClip = (oidPre >= 0x500u && oidPre < 0x600u && validRange(obj, 0x5A4u) &&
                                   (rdU32(rdram, obj + 0x5A0u) & 0x3u) != 0u);
            const uint32_t key = ((fl & 0x00000002u) ? 1u : 0u) |
                                 ((fl & 0x00008000u) ? 2u : 0u) |
                                 ((fl & 0x00080000u) ? 4u : 0u) |
                                 ((alpha <= 0.30f)   ? 8u : 0u) |
                                 (hideClip           ? 16u : 0u);
            uint32_t h = ((obj >> 4u) * 2654435761u) & (kObjFlickCap - 1u);
            ObjFlickSlot *slotPtr = nullptr;
            for (uint32_t p = 0u; p < 8u; ++p) {
                ObjFlickSlot &s = g_objFlickTbl[(h + p) & (kObjFlickCap - 1u)];
                if (!s.used) {
                    s.used       = true;
                    s.objAddr    = obj;
                    s.lastKey    = key;
                    s.flipHist   = 0u;
                    s.lastLogFrm = 0u;
                    slotPtr      = nullptr;
                    break;
                }
                if (s.objAddr == obj) {
                    slotPtr = &s;
                    break;
                }
            }
            if (!slotPtr)
                continue;
            const bool flipped = (key != slotPtr->lastKey);
            slotPtr->lastKey  = key;
            slotPtr->flipHist = static_cast<uint16_t>((slotPtr->flipHist << 1u) | (flipped ? 1u : 0u));
            if (flipped && (curFrm - slotPtr->lastLogFrm) >= 120u) {
                const uint32_t cnt = static_cast<uint32_t>(__builtin_popcount(slotPtr->flipHist));
                if (cnt >= 4u) {
                    slotPtr->lastLogFrm = curFrm;
                    ++g_objFlickLogCount;
                    const uint32_t grp = rdU8(rdram, obj + 0x2FDu);
                    const uint32_t oid = rdU16(rdram, obj + 0x2FEu);
                    const uint32_t h0 = (vis0 != 0u && validRange(vis0 + ((grp >> 5u) << 2u), 4u) &&
                        ((rdU32(rdram, vis0 + ((grp >> 5u) << 2u)) & (0x80000000u >> (grp & 31u))) != 0u)) ? 1u : 0u;
                    const uint32_t h1 = (vis1 != 0u && validRange(vis1 + ((grp >> 5u) << 2u), 4u) &&
                        ((rdU32(rdram, vis1 + ((grp >> 5u) << 2u)) & (0x80000000u >> (grp & 31u))) != 0u)) ? 1u : 0u;
                    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
                    (void)getObjPos(rdram, obj, ox, oy, oz);
                    const float dc1 = std::sqrt((ox - c1x) * (ox - c1x) + (oz - c1z) * (oz - c1z));
                    const float dc2 = std::sqrt((ox - c2x) * (ox - c2x) + (oz - c2z) * (oz - c2z));
                    const float dp1 = std::sqrt((ox - p1x) * (ox - p1x) + (oz - p1z) * (oz - p1z));
                    const float dp2 = std::sqrt((ox - p2x) * (ox - p2x) + (oz - p2z) * (oz - p2z));
                    godhand::ps3::ttyLog(
                        "[GH-COOP][OBJFLICK] obj=0x%08X oid=0x%04X grp=%u flips=%u/16 fl=0x%08X a=%.2f "
                        "visH=%u/%u dCam=%.1f/%.1f dPl=%.1f/%.1f pos=(%.1f,%.1f,%.1f)",
                        obj, oid, grp, cnt, fl, alpha, h0, h1, dc1, dc2, dp1, dp2, ox, oy, oz);
                    if (g_objFlickLogCount >= 24u)
                        break;
                }
            }
        }
    }

    static void onSyncFirstVifDone(void * /*arg*/) noexcept
    {
        g_syncVifRunUs.store(ps2x::asyncvif::lastZeroCopyRunUs(), std::memory_order_release);
        g_syncVifDoneUs.store(nowUs(), std::memory_order_release);
    }

    static void onAsyncP2VifDone(void *arg) noexcept
    {
        const auto *p = static_cast<const AsyncP2Params *>(arg);
        if (!p || p->token != g_asyncP2Token.load(std::memory_order_acquire)) {
            g_asyncP2CallbackDone.store(true, std::memory_order_release);
            return;
        }
        g_asyncVifRunUs.store(ps2x::asyncvif::lastZeroCopyRunUs(), std::memory_order_release);
        g_asyncVifDoneUs.store(nowUs(), std::memory_order_release);
        const int okHalf = ps3RsxCoopCaptureHalf(p->halfIdx, p->drawFbp, p->w, p->h);
        if (p->token == g_asyncP2Token.load(std::memory_order_acquire)) {
            if (okHalf) {
                if (p->halfIdx == 0 || p->halfIdx == 1)
                    g_halfCapturedMask.fetch_or(static_cast<uint8_t>(1u << p->halfIdx), std::memory_order_release);
                if (p->singleHalfCommit)
                    ps3RsxCoopCommitSingleHalf(p->halfIdx, p->commitMode, p->w, p->h);
                else
                    ps3RsxCoopCommitFrame(p->commitMode, p->w, p->h);
                if (p->isSpec)
                    g_specFrames.fetch_add(1ull, std::memory_order_relaxed);
                else
                    g_splitFrames.fetch_add(1ull, std::memory_order_relaxed);
            }
            // Pre-clear drawFbp + all compatible depth targets (ZBP=0xF8) ready for next frame's pass.
            ps3RsxCoopClearCurrentTarget(p->drawFbp, 0xFFFFu, splitClearRgba());
        }
        g_asyncP2CallbackDone.store(true, std::memory_order_release);
    }

    static void cancelAsyncP2(PS2Runtime *runtime) noexcept
    {
        g_asyncP2Token.fetch_add(1u, std::memory_order_acq_rel);
        ps2x::asyncvif::clearNextZeroCopyPostCallback();
        if (g_asyncP2Armed) {
            if (runtime)
                ps2x::asyncvif::sync(runtime->memory());
            g_asyncP2Armed = false;
        }
        g_asyncP2CallbackDone.store(true, std::memory_order_release);
        ps2x::asyncvif::setKeepSmtMed(false);
        ps2x::asyncvif::setVblankCatchUpMs(2u);
    }

    static void logSplitTransitionIfChanged(const uint8_t *rdram, bool splitNow, const char *where) noexcept
    {
        if (!rdram || splitNow == g_prevLoggedSplit)
            return;
        g_prevLoggedSplit = splitNow;
        if (g_splitTransLogCount >= 32u || g_p2 == 0u)
            return;
        ++g_splitTransLogCount;
        const uint32_t sub = rdU32(rdram, kAddrSubScrPtr);
        const int16_t  subOpen = validRange(sub, 0x54u) ? rdS16(rdram, sub + 0x50u) : 0;
        const int32_t  subId   = validRange(sub, 0x54u) ? rdS32(rdram, sub + 0x48u) : -1;
        const uint8_t  m1 = validRange(g_p1, 0x2F5u) ? rdU8(rdram, g_p1 + 0x2F4u) : 0xFFu;
        const uint8_t  m2 = validRange(g_p2, 0x2F5u) ? rdU8(rdram, g_p2 + 0x2F4u) : 0xFFu;
        const uint32_t fl1 = validRange(g_p1, 0x254u) ? rdU32(rdram, g_p1 + 0x250u) : 0u;
        const uint32_t fl2 = validRange(g_p2, 0x254u) ? rdU32(rdram, g_p2 + 0x250u) : 0u;
        float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f, p2x = 0.0f, p2y = 0.0f, p2z = 0.0f;
        (void)getObjPos(rdram, g_p1, p1x, p1y, p1z);
        (void)getObjPos(rdram, g_p2, p2x, p2y, p2z);
        godhand::ps3::ttyLog(
            "[GH-COOP] split %d->%d (%s): st=%u load=%u sub=%d(id=%d) gfl=0x%08X s24=0x%08X "
            "sfl=0x%08X t2c=0x%08X cam=0x%X m1=%u m2=%u fl=0x%X/0x%X p1=(%.1f,%.1f,%.1f) p2=(%.1f,%.1f,%.1f) rl=%d dead=%d/%d",
            splitNow ? 0 : 1, splitNow ? 1 : 0, where,
            static_cast<unsigned>(rdU8(rdram, kAddrCGameState)),
            static_cast<unsigned>(rdU8(rdram, kAddrNowLoadingFlag)),
            static_cast<int>(subOpen), static_cast<int>(subId),
            rdU32(rdram, kAddrGameFlags),
            rdU32(rdram, kAddrSysState24),
            rdU32(rdram, kAddrSysFlags),
            rdU32(rdram, kAddrTransient2C),
            rdU32(rdram, kAddrActiveCamClass),
            static_cast<unsigned>(m1), static_cast<unsigned>(m2),
            fl1, fl2, p1x, p1y, p1z, p2x, p2y, p2z,
            isRouletteWheelOpen(rdram) ? 1 : 0,
            g_dead[0] ? 1 : 0, g_dead[1] ? 1 : 0);
    }

    // -------------------------------------------------------------------------
    // Position & Nearest-Alive-Player Geometry Helpers
    // -------------------------------------------------------------------------
    static inline bool getObjPos(const uint8_t *rdram, uint32_t obj, float &x, float &y, float &z) noexcept
    {
        if (!validRange(obj, 0xF4u))
            return false;
        const uint32_t pAddr = rdU32(rdram, obj + 0xF0u);
        if (!validRange(pAddr, 12u))
            return false;
        x = rdF32(rdram, pAddr + 0u);
        y = rdF32(rdram, pAddr + 4u);
        z = rdF32(rdram, pAddr + 8u);
        return true;
    }

    [[maybe_unused]] static inline int pickTargetPlayerForObj(const uint8_t *rdram, uint32_t obj) noexcept
    {
        // Always redirect enemies/objects away from a dead or dying player first so killers
        // whose pointer remained latched in deadPl+0x640/+0x644/+0x694 immediately chase the survivor!
        const bool p1Down = g_dead[0] || g_dying[0];
        const bool p2Down = g_dead[1] || g_dying[1];
        if (p1Down && !p2Down)
            return 1;
        if (p2Down && !p1Down)
            return 0;

        // Pin enemies locked in active grab/pummel/QTE (+0x694, or +0x640/+0x644 while pummeling)
        // and held weapons/props (+0x698/+0x6A0); never let a stale soft melee lock (+0x640) hijack across the room.
        const bool p1Pum = isPlayerInGrabOrPummel(rdram, g_p1);
        const bool p2Pum = isPlayerInGrabOrPummel(rdram, g_p2);
        const uint16_t oid = validRange(obj, 0x300u) ? rdU16(rdram, obj + 0x2FEu) : 0u;
        const bool isEnemy = ((oid & 0xFF00u) == 0x0200u);
        if (g_p1 != 0u && validRange(g_p1, 0x6A4u)) {
            const uint32_t l640 = rdU32(rdram, g_p1 + 0x640u);
            const uint32_t l644 = rdU32(rdram, g_p1 + 0x644u);
            if ((p1Pum && (l640 == obj || l644 == obj || rdU32(rdram, g_p1 + 0x694u) == obj)) ||
                (!isEnemy && l644 == obj) ||
                rdU32(rdram, g_p1 + 0x698u) == obj || rdU32(rdram, g_p1 + 0x6A0u) == obj)
            {
                return 0;
            }
        }
        if (g_p2 != 0u && validRange(g_p2, 0x6A4u)) {
            const uint32_t l640 = rdU32(rdram, g_p2 + 0x640u);
            const uint32_t l644 = rdU32(rdram, g_p2 + 0x644u);
            if ((p2Pum && (l640 == obj || l644 == obj || rdU32(rdram, g_p2 + 0x694u) == obj)) ||
                (!isEnemy && l644 == obj) ||
                rdU32(rdram, g_p2 + 0x698u) == obj || rdU32(rdram, g_p2 + 0x6A0u) == obj)
            {
                return 1;
            }
        }
        if (g_p2 == 0u)
            return 0;

        float ox, oy, oz, p1x, p1y, p1z, p2x, p2y, p2z;
        if (!getObjPos(rdram, obj, ox, oy, oz) ||
            !getObjPos(rdram, g_p1, p1x, p1y, p1z) ||
            !getObjPos(rdram, g_p2, p2x, p2y, p2z)) {
            return 0;
        }
        const float d1 = (ox - p1x) * (ox - p1x) + (oz - p1z) * (oz - p1z) + (oy - p1y) * (oy - p1y) * 0.25f;
        const float d2 = (ox - p2x) * (ox - p2x) + (oz - p2z) * (oz - p2z) + (oy - p2y) * (oy - p2y) * 0.25f;
        return (d2 < d1) ? 1 : 0;
    }

    static void placePlayerBeside(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                  uint32_t dstPl, float refX, float refY, float refZ, float refYaw,
                                  float sideMeters = 1.15f, bool checkWall = false) noexcept
    {
        if (!validRange(dstPl, 0x690u))
            return;
        float chosenSide = sideMeters;
        if (checkWall && sideMeters != 0.0f) {
            const float cands[3] = {sideMeters, -sideMeters, 0.0f};
            chosenSide = 0.0f;
            const float cosY = std::cos(refYaw);
            const float sinY = std::sin(refYaw);
            for (float cand : cands) {
                if (cand == 0.0f) {
                    chosenSide = 0.0f;
                    break;
                }
                const float probeDist = (cand >= 0.0f) ? (cand + 0.25f) : (cand - 0.25f);
                const float px = refX + cosY * probeDist;
                const float pz = refZ - sinY * probeDist;
                float hx = 0.0f, hy = 0.0f, hz = 0.0f;
                if (!callGuestChkLine(rdram, ctx, runtime, refX, refY + 0.55f, refZ,
                                      px, refY + 0.55f, pz, 0x7u, hx, hy, hz))
                {
                    chosenSide = cand;
                    break;
                }
            }
        }
        const float sx = std::cos(refYaw) * chosenSide;
        const float sz = -std::sin(refYaw) * chosenSide;
        const float nx = refX + sx;
        const float ny = refY + 0.05f;
        const float nz = refZ + sz;

        const uint32_t scen = rdU32(rdram, kAddrScenarioPtr);
        const bool prevInPlace = g_inCoopPlace;
        g_inCoopPlace = true;
        if (validRange(scen, 0x10u)) {
            // Retail cScenario_moveObjPos (0x2C4440) ignores $a1 for oid==0x100 and calls
            // setPlayerPos (0x31C7E0), which ALWAYS moves Getplayer() (kAddrPlayerPtr)!
            const uint32_t savedPl  = rdU32(rdram, kAddrPlayerPtr);
            const uint32_t savedJkt = rdU32(rdram, kAddrJacketPtr);
            const uint32_t dstJkt   = rdU32(rdram, dstPl + 0x68Cu);
            wrU32(rdram, kAddrPlayerPtr, dstPl);
            if (dstJkt != 0u)
                wrU32(rdram, kAddrJacketPtr, dstJkt);
            callGuestF4(rdram, ctx, runtime, kFnScenMoveObjPos, scen, dstPl, nx, ny, nz, refYaw);
            wrU32(rdram, kAddrPlayerPtr, savedPl);
            wrU32(rdram, kAddrJacketPtr, savedJkt);
        } else {
            const uint32_t posPtr = rdU32(rdram, dstPl + 0xF0u);
            if (validRange(posPtr, 12u)) {
                wrF32(rdram, posPtr + 0u, nx);
                wrF32(rdram, posPtr + 4u, ny);
                wrF32(rdram, posPtr + 8u, nz);
            }
            wrF32(rdram, dstPl + 0x104u, refYaw);
        }
        g_inCoopPlace = prevInPlace;
        const uint32_t posPtr = rdU32(rdram, dstPl + 0xF0u);
        if (validRange(posPtr, 12u)) {
            callGuest(rdram, ctx, runtime, kFnMatSetTrans, dstPl + 0x80u, posPtr);
            callGuest(rdram, ctx, runtime, kFnMatSetRot, dstPl + 0x80u, dstPl + 0x80u,
                      dstPl + 0x100u, rdU8(rdram, dstPl + 0x140u));
        }
        const uint32_t jkt = rdU32(rdram, dstPl + 0x68Cu);
        if (validRange(jkt, 0x2F4u))
            wrU32(rdram, jkt + 0x2F0u, rdU32(rdram, jkt + 0x2F0u) | 1u);
    }

    static void syncP2CameraToPlayer(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
    {
        if (g_p2 == 0u || !validRange(g_p2, 0x690u))
            return;
        // Keep P1's embedded cPlCamera pinned to P1 before cloning
        setPlCamTarget(rdram, kAddrCamMgr, g_p1);
        // Clone P1's live initialized cPlCamera (copies vtable, stage bounds, FOV, follow config)
        std::memcpy(rdram + kP2CamGuestAddr, rdram + kAddrCamMgr, kPlCameraSize);
        setPlCamTarget(rdram, kP2CamGuestAddr, g_p2);

        float p1x, p1y, p1z, p2x, p2y, p2z;
        if (getObjPos(rdram, g_p1, p1x, p1y, p1z) && getObjPos(rdram, g_p2, p2x, p2y, p2z)) {
            const float dx = p2x - p1x;
            const float dy = p2y - p1y;
            const float dz = p2z - p1z;
            wrF32(rdram, kP2CamGuestAddr + 0x200u, rdF32(rdram, kP2CamGuestAddr + 0x200u) + dx);
            wrF32(rdram, kP2CamGuestAddr + 0x204u, rdF32(rdram, kP2CamGuestAddr + 0x204u) + dy);
            wrF32(rdram, kP2CamGuestAddr + 0x208u, rdF32(rdram, kP2CamGuestAddr + 0x208u) + dz);
            wrF32(rdram, kP2CamGuestAddr + 0x210u, rdF32(rdram, kP2CamGuestAddr + 0x210u) + dx);
            wrF32(rdram, kP2CamGuestAddr + 0x214u, rdF32(rdram, kP2CamGuestAddr + 0x214u) + dy);
            wrF32(rdram, kP2CamGuestAddr + 0x218u, rdF32(rdram, kP2CamGuestAddr + 0x218u) + dz);
        }
        g_p2CamReady = true;

        const uint32_t savedCam = rdU32(rdram, kAddrActiveCamPtr);
        const float savedAspect = rdF32(rdram, kAddrAspectDiv);
        wrF32(rdram, kAddrAspectDiv, splitAspectDivisor());
        bindPlayerPtrs(rdram, 1);
        bindPad(rdram, 1);
        swapPlCameraBodies(rdram);
        wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
        setPlCamTarget(rdram, kAddrCamMgr, g_p2);
        callGuest(rdram, ctx, runtime, kFnCamSetUpdate, kAddrCamMgr, 0u);
        callGuest(rdram, ctx, runtime, kFnCamMove, kAddrCamMgr);
        swapPlCameraBodies(rdram);
        setPlCamTarget(rdram, kAddrCamMgr, g_p1);
        setPlCamTarget(rdram, kP2CamGuestAddr, g_p2);
        wrU32(rdram, kAddrActiveCamPtr, savedCam);
        wrF32(rdram, kAddrAspectDiv, savedAspect > 0.1f ? savedAspect : kDefaultAspectDiv);
        bindPlayerPtrs(rdram, 0);
        bindPad(rdram, 0);
    }

    static void reviveDeadPlayersInPlace(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                         const char *reason) noexcept
    {
        if (!g_coopActive.load(std::memory_order_relaxed))
            return;
        const int prevAct = g_boundActSlot;
        bool anyRevived = false;
        bool p1AtDoorWarp = false;
        if (g_inSameRoomDoorWarp && validRange(g_p1, 0x690u)) {
            float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f;
            if (getObjPos(rdram, g_p1, p1x, p1y, p1z)) {
                const float wdx = p1x - g_doorWarpX;
                const float wdy = p1y - g_doorWarpY;
                const float wdz = p1z - g_doorWarpZ;
                p1AtDoorWarp = (wdx * wdx + wdz * wdz < 4.0f) && (std::fabs(wdy) < 4.0f);
            }
        }
        const uint32_t csRev = getCoreSaveBase(rdram);
        const int32_t sharedRevMax = (csRev != 0u) ? std::clamp<int32_t>(rdS32(rdram, csRev + 0x80u), 40, 32767) : 100;
        for (int i = 0; i < 2; ++i) {
            if (!g_dead[i] && !g_dying[i])
                continue;
            anyRevived = true;
            const uint32_t pl    = (i == 0) ? g_p1 : g_p2;
            const uint32_t other = (i == 0) ? g_p2 : g_p1;
            g_dead[i]             = false;
            g_dying[i]            = false;
            g_dyingTimer[i]       = 0u;
            g_dyingElapsed[i]     = 0u;
            g_partsCamActive[i]   = false;
            g_partsCamIdleFrames[i] = 0u;
            g_bothDeadTriggered   = false;
            g_prof[i].vitalMax    = sharedRevMax;
            g_prof[i].vital       = sharedRevMax;
            if (validRange(pl, 0x690u)) {
                stopPlayerLoopingSe(rdram, ctx, runtime, pl);
                const int16_t maxHp = static_cast<int16_t>(sharedRevMax);
                wrS16(rdram, pl + 0x548u, maxHp);
                wrS16(rdram, pl + 0x54Au, maxHp);
                wrF32(rdram, pl + 0x54Cu, 60.0f); // brief respawn i-frames
                wrU8(rdram,  pl + 0x2F4u, 0u);
                wrU8(rdram,  pl + 0x2F5u, 0u);
                wrU8(rdram,  pl + 0x2F6u, 0u);
                wrU8(rdram,  pl + 0x2F7u, 0u);
                wrU32(rdram, pl + 0x250u, rdU32(rdram, pl + 0x250u) & ~0x00008002u); // unhide & unsuspend
                wrU32(rdram, pl + 0x5A0u, rdU32(rdram, pl + 0x5A0u) & ~0x0000000Cu); // re-enable solid collision
                // Bind matching action-button table so pl00_reset -> 0x126770 unlinks this player's
                // own type-3 entry instead of clearing P1's table and orphaning P2's bucket 13!
                bindPlayerPtrs(rdram, i);
                bindActionBtn(rdram, i);
                callGuest(rdram, ctx, runtime, kFnPlReset, pl);
                // During a same-room door warp, P1 was already moved to the indoor destination before
                // cScenario_runExitFunc -> setCheckPoint fired; never yank P1 back out beside pre-warp P2!
                if (i == 0 && p1AtDoorWarp) {
                    // Keep P1 at its indoor door warp position.
                } else if (i == 1 && p1AtDoorWarp) {
                    placePlayerBeside(rdram, ctx, runtime, pl,
                                      g_doorWarpX, g_doorWarpY, g_doorWarpZ, g_doorWarpYaw, 0.85f, true);
                } else {
                    float ox, oy, oz;
                    if (validRange(other, 0x690u) && getObjPos(rdram, other, ox, oy, oz)) {
                        placePlayerBeside(rdram, ctx, runtime, pl, ox, oy, oz,
                                          rdF32(rdram, other + 0x104u), (i == 1) ? 1.15f : -1.15f, true);
                    }
                }
            }
            if (g_boundSlot == i)
                applyProfileToRam(rdram, i);
            wrU32(rdram, kAddrSysState24, rdU32(rdram, kAddrSysState24) & ~0x00000008u);
            clearSoloDeathScenarioMask(rdram);
            const uint32_t ck = rdU32(rdram, kAddrCockpitPtr);
            if (validRange(ck, kCockGameOverStateOff + 1u))
                wrU8(rdram, ck + kCockGameOverStateOff, 0u);
            showToast(i == 0 ? "P1 REVIVED!" : "P2 REVIVED!", 150u, 0xFF66FF99u);
            godhand::ps3::ttyLog("[GH-COOP] Revived P%d (%s)", i + 1, reason);
        }
        bindPlayerPtrs(rdram, 0);
        bindActionBtn(rdram, prevAct);
        if (anyRevived) {
            syncSharedUpgradeCaps(rdram);
            if (!g_inSameRoomDoorWarp && g_p2 != 0u)
                syncP2CameraToPlayer(rdram, ctx, runtime);
        }
    }

    static void resetActionBtnShadows(uint8_t *rdram) noexcept
    {
        if (!validRange(kAddrActionBtnMgr, kActionBtnMgrSize))
            return;
        std::memcpy(g_actBtnShadow[0], rdram + kAddrActionBtnMgr, kActionBtnMgrSize);
        std::memcpy(g_actBtnShadow[1], rdram + kAddrActionBtnMgr, kActionBtnMgrSize);
        // Exact match to retail func_001F77D0: chain all 16 priority sentinel buckets into ONE
        // intrusive singly-linked list (bucket[15].next -> bucket[14] -> ... -> bucket[0].next = 0).
        // Zeroing bucket[15].next previously terminated func_001F7360 on iteration 0 so P2 never
        // processed buckets 0..14 (O interact, stick wiggle, triangle QTE, or R1 Roulette)!
        for (uint32_t b = 0u; b < 16u; ++b) {
            const uint32_t boff = 0x04u + b * 0x10u;
            const uint32_t next = (b > 0u) ? (kAddrActionBtnMgr + 0x04u + (b - 1u) * 0x10u) : 0u;
            ps3::le_store_u32(g_actBtnShadow[1] + boff + 0x04u, next);
            ps3::le_store_u32(g_actBtnShadow[1] + boff + 0x0Cu, 0u);
        }
        // Exact match to retail func_001F72C0 for all 8 entries (preserving +0x08 untouched)
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t off = 0x104u + e * 0x44u;
            const uint32_t fl  = ps3::le_load_u32(g_actBtnShadow[1] + off);
            ps3::le_store_u32(g_actBtnShadow[1] + off, fl & ~1u);
            ps3::le_store_u32(g_actBtnShadow[1] + off + 0x04u, 0u);
            ps3::le_store_u32(g_actBtnShadow[1] + off + 0x0Cu, 1u);
            std::memset(g_actBtnShadow[1] + off + 0x10u, 0, 0x34u);
            ps3::le_store_u32(g_actBtnShadow[1] + off + 0x1Cu, 0x31u);
            ps3::le_store_u32(g_actBtnShadow[1] + off + 0x2Cu, 0x1Fu);
        }
        std::memset(g_actBtnShadow[1] + 0x328u, 0, kActionBtnMgrSize - 0x328u);
        g_maskedType3Mask[0]   = 0u;
        g_maskedType3Mask[1]   = 0u;
        g_rlOpenBeforeP1ActBtn = false;
        g_lastP2ActSig = 0u;
        g_actBtnInit   = true;
        g_boundActSlot = 0;
    }

    static void initHudShadowsIfNeeded(const uint8_t *rdram) noexcept
    {
        if (g_hudShadow[0].valid && g_hudShadow[1].valid)
            return;
        const uint32_t ck = rdU32(rdram, kAddrCockpitPtr);
        if (!validRange(ck, 0x1480u))
            return;
        // Wait until cCockpit's cIDBase entry arrays are allocated before snapshotting!
        auto hasValidIdBase = [rdram](uint32_t sub) noexcept -> bool {
            const uint32_t entries = rdU32(rdram, sub + 0x04u);
            const int32_t  count   = rdS32(rdram, sub + 0x0Cu);
            return count > 0 && count <= 512 && validRange(entries, static_cast<uint32_t>(count) * 0xACu);
        };
        if (!hasValidIdBase(ck + kCockPlBarOff) ||
            !hasValidIdBase(ck + kCockRaderOff) ||
            !hasValidIdBase(ck + kCockActBtnOff))
        {
            return;
        }
        for (int s = 0; s < 2; ++s) {
            std::memcpy(g_hudShadow[s].plBar,  rdram + ck + kCockPlBarOff,  kCockPlBarSize);
            std::memcpy(g_hudShadow[s].rader,  rdram + ck + kCockRaderOff,  kCockRaderSize);
            std::memcpy(g_hudShadow[s].actBtn, rdram + ck + kCockActBtnOff, kCockActBtnSize);
            g_hudShadow[s].valid = true;
        }
        g_boundHudSlot = 0;
    }

    static void updateOverlayBadges(const uint8_t *rdram, bool splitNow) noexcept
    {
        const int curSixty = ps3_sixty_fps_is_enabled() ? 1 : 0;
        if (g_lastObservedSixtyFps >= 0 && curSixty != g_lastObservedSixtyFps) {
            showToast(curSixty ? "MODE: 60 FPS" : "MODE: 30 FPS (FULL SPEED)",
                      60u,
                      curSixty ? 0xFF70DEFFu : 0xFF66FF99u);
        }
        g_lastObservedSixtyFps = curSixty;

        const uint32_t curParity = rdU32(rdram, kAddrParityCounter);
        const bool canTickToast  = (curParity != g_lastToastParity);
        if (canTickToast)
            g_lastToastParity = curParity;

        if (!g_coopActive.load(std::memory_order_relaxed)) {
            setOverlayCached(0, "", 0u, 0u);
            setOverlayCached(1, "", 0u, 0u);
            setOverlayCached(3, "", 0u, 0u);
            setOverlayCached(4, "", 0u, 0u);
            const uint32_t sub = rdram ? rdU32(rdram, kAddrSubScrPtr) : 0u;
            const bool subOpen = rdram && validRange(sub, 0x54u) && rdS16(rdram, sub + 0x50u) != 0;
            const int32_t sid  = subOpen ? rdS32(rdram, sub + 0x48u) : -1;
            if (!subOpen || sid != 0) {
                if (g_stageWarpOpen) {
                    g_stageWarpOpen = false;
                    clearStageWarpOverlay();
                }
            }
            if (g_toastFrames > 0u) {
                if (canTickToast)
                    --g_toastFrames;
                setOverlayCached(2, g_toastText, g_toastColor, 0xC8101420u);
            } else if (subOpen && sid == 0 && !g_stageWarpOpen) {
                setOverlayCached(2, "L1+R1: STAGE WARP", 0xFF70DEFFu, 0xD0081B2Au);
            } else {
                setOverlayCached(2, "", 0u, 0u);
            }
            return;
        }

        if (splitNow) {
            if (g_dead[0] && !g_dead[1])
                setOverlayCached(0, "P1 (SPEC)", 0xFFAAB8C8u, 0xB8081420u);
            else
                setOverlayCached(0, "P1", 0xFF66D9FFu, 0xB8081828u);
            if (g_dead[1] && !g_dead[0])
                setOverlayCached(1, "P2 (SPEC)", 0xFFC8AAA8u, 0xB8200C0Au);
            else
                setOverlayCached(1, "P2", 0xFFFF7A66u, 0xB8280A08u);
            setOverlayCached(3, g_dead[0] ? "P1 DOWN - NEXT AREA" : "",
                             0xFFFF6666u, 0xDC180404u);
            setOverlayCached(4, g_dead[1] ? "P2 DOWN - NEXT AREA" : "",
                             0xFFFF6666u, 0xDC180404u);
        } else {
            setOverlayCached(0, "", 0u, 0u);
            setOverlayCached(1, "", 0u, 0u);
            setOverlayCached(3, "", 0u, 0u);
            setOverlayCached(4, "", 0u, 0u);
        }

        // Top-center banner (SubScreen owner / Roulette owner / temporary toast)
        const uint32_t sub = rdU32(rdram, kAddrSubScrPtr);
        const bool subOpen = validRange(sub, 0x54u) && rdS16(rdram, sub + 0x50u) != 0;
        const int32_t curSid = subOpen ? rdS32(rdram, sub + 0x48u) : -1;
        if (!subOpen || curSid != 0) {
            if (g_stageWarpOpen) {
                g_stageWarpOpen = false;
                clearStageWarpOverlay();
            }
        }
        if (g_toastFrames > 0u) {
            if (canTickToast)
                --g_toastFrames;
            setOverlayCached(2, g_toastText, g_toastColor, 0xD0121622u);
        } else if (g_stageWarpOpen) {
            setOverlayCached(2, "", 0u, 0u);
        } else if (subOpen) {
            const int32_t sid = curSid;
            const bool isP2   = (g_menuOwner == 1);
            const uint32_t col = isP2 ? 0xFFFF8870u : 0xFF70DEFFu;
            const uint32_t bg  = isP2 ? 0xD02A0B08u : 0xD0081B2Au;
            if (sid == 0 && isP2) {
                char b[64];
                std::snprintf(b, sizeof(b), "P2 SEL:1P L2:%s L3:%s L1+R1:WARP",
                              splitFogPreset(g_splitFogMode).shortName,
                              splitPaceModeShort(g_splitPaceMode));
                setOverlayCached(2, b, col, bg);
            } else if (sid == 0) {
                char b[64];
                std::snprintf(b, sizeof(b), "P1 L2:%s L3:%s L1+R1:STAGE WARP",
                              splitFogPreset(g_splitFogMode).shortName,
                              splitPaceModeShort(g_splitPaceMode));
                setOverlayCached(2, b, col, bg);
            } else if (sid == 1)
                setOverlayCached(2, isP2 ? "P2 MOVE LIST" : "P1 MOVE LIST", col, bg);
            else if (sid == 2)
                setOverlayCached(2, isP2 ? "P2 GOD REEL" : "P1 GOD REEL", col, bg);
            else if (sid == 4) {
                const bool inv = g_prof[g_menuOwner].invertCamX != 0u;
                char b[40];
                std::snprintf(b, sizeof(b), "P%d OPT L3:INV-%s", g_menuOwner + 1, inv ? "ON" : "OFF");
                setOverlayCached(2, b, col, bg);
            } else if (sid == 7 || sid == 8) {
                setOverlayCached(2, isP2 ? "P2 SHOP R3:SWITCH P1" : "P1 SHOP R3:SWITCH P2", col, bg);
            } else {
                setOverlayCached(2, isP2 ? "P2 MENU" : "P1 MENU", col, bg);
            }
        } else if (isRouletteWheelOpen(rdram) && g_rouletteOwner >= 0) {
            const bool isP2 = (g_rouletteOwner == 1);
            setOverlayCached(2, isP2 ? "P2 GOD REEL" : "P1 GOD REEL",
                             isP2 ? 0xFFFF8870u : 0xFF70DEFFu,
                             isP2 ? 0xD02A0B08u : 0xD0081B2Au);
        } else {
            setOverlayCached(2, "", 0u, 0u);
        }
    }

    static void resetPass65TransientState() noexcept
    {
        g_pendingRegroupFrames      = 0u;
        g_pendingRegroupSlot        = 0;
        g_pendingRegroupReason      = "none";
        g_pendingEventRevive        = false;
        g_pendingBarrierCheckFrames = 0u;
        g_barrierLosProofFrames     = 0u;
        g_pendingBarrierAnchorSlot  = 0;
        g_barrierAllowEnemyProof    = false;
        g_barrierCallerVa           = 0u;
        g_cEventEndPending          = false;
        g_eventHiddenP2             = false;
        g_preCEventValid             = false;
        g_preCEventTriggerSlot       = 0;
        g_barrierLockedDuringCEvent  = false;
        g_preSoftEvtValid            = false;
        g_preSoftEvtTriggerSlot      = 0;
        g_barrierLockedDuringSoftEvt = false;
        g_lastBarrierLockValid       = false;
        g_lastBarrierLockRoom        = 0u;
        g_lastBarrierLockTick        = 0u;
        g_chihuahuaOwnerSlot         = -1;
        g_pendingP1Restore           = PendingP1RestoreState{};
        g_lastP2RestoreValid         = false;
        g_lastP2RestoreTick          = 0u;
        g_lastNullCpMgr              = 0u;
        g_lastNullCpRoom             = 0u;
        g_lastNullCpTick             = 0u;
        g_lastNullCpLiveTick         = 0u;
        g_lastNullCpSlot             = 0;
        g_softEvtSuspendedSlot      = -1;
        g_softEvtEndPending         = false;
        g_p2ListenerValid           = false;
        g_ringSavedP2.valid         = false;
        std::memset(g_p2ActQueue, 0, sizeof(g_p2ActQueue));
        for (auto &r : g_recentHitTbl)  r = RecentOwnerRec{};
        for (auto &r : g_recentPropTbl) r = RecentOwnerRec{};
        for (auto &r : g_itemPickerTbl) r = RecentOwnerRec{};
    }

    static inline void recordRecentOwner(RecentOwnerRec *tbl, uint32_t cap, uint32_t &cursor,
                                         uint32_t obj, int slot, uint32_t frame) noexcept
    {
        if (obj == 0u || (slot != 0 && slot != 1))
            return;
        for (uint32_t i = 0u; i < cap; ++i) {
            if (tbl[i].obj == obj) {
                tbl[i].slot  = static_cast<int8_t>(slot);
                tbl[i].frame = frame;
                return;
            }
        }
        RecentOwnerRec &r = tbl[cursor % cap];
        ++cursor;
        r.obj   = obj;
        r.slot  = static_cast<int8_t>(slot);
        r.frame = frame;
    }

    static inline int lookupRecentOwner(const RecentOwnerRec *tbl, uint32_t cap,
                                        uint32_t obj, uint32_t curFrame, uint32_t maxAge) noexcept
    {
        if (obj == 0u)
            return -1;
        for (uint32_t i = 0u; i < cap; ++i) {
            if (tbl[i].obj == obj && tbl[i].slot >= 0 &&
                static_cast<uint32_t>(curFrame - tbl[i].frame) <= maxAge)
            {
                return static_cast<int>(tbl[i].slot);
            }
        }
        return -1;
    }

    static void dropOutToSinglePlayer(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
    {
        if (!g_coopActive.load(std::memory_order_relaxed))
            return;
        ps3_coop_slingshot_reset(rdram);
        cancelAsyncP2(runtime);
        ps3::pad::setVibration(1u, 0u, 0u);
        ps3::audio::stopOverlay();
        g_subScrYielded = false;
        // Pass 65: If P1 is currently dead/dying when P2 drops out, revive P1 cleanly in-place
        // BEFORE deleting P2 so 1P mode never resumes softlocked with a frozen corpse!
        if ((g_dead[0] || g_dying[0]) && g_p1 != 0u && validRange(g_p1, 0x690u)) {
            const uint32_t cs = getCoreSaveBase(rdram);
            const int32_t maxHp = (cs != 0u) ? std::clamp<int32_t>(rdS32(rdram, cs + 0x80u), 40, 32767) : 100;
            const int32_t reviveHp = std::clamp<int32_t>(std::max<int32_t>(40, g_prof[1].vital), 40, maxHp);
            g_dead[0]            = false;
            g_dying[0]           = false;
            g_dyingTimer[0]      = 0u;
            g_dyingElapsed[0]    = 0u;
            g_prof[0].vitalMax   = maxHp;
            g_prof[0].vital      = reviveHp;
            wrS16(rdram, g_p1 + 0x548u, static_cast<int16_t>(maxHp));
            wrS16(rdram, g_p1 + 0x54Au, static_cast<int16_t>(reviveHp));
            wrF32(rdram, g_p1 + 0x54Cu, 60.0f);
            wrU8(rdram,  g_p1 + 0x2F4u, 0u);
            wrU8(rdram,  g_p1 + 0x2F5u, 0u);
            wrU8(rdram,  g_p1 + 0x2F6u, 0u);
            wrU8(rdram,  g_p1 + 0x2F7u, 0u);
            wrU32(rdram, g_p1 + 0x250u, rdU32(rdram, g_p1 + 0x250u) & ~0x00008002u);
            wrU32(rdram, g_p1 + 0x5A0u, rdU32(rdram, g_p1 + 0x5A0u) & ~0x0000000Cu);
            if (g_p1Jacket != 0u && validRange(g_p1Jacket, 0x254u))
                wrU32(rdram, g_p1Jacket + 0x250u, rdU32(rdram, g_p1Jacket + 0x250u) & ~0x00008002u);
            if (ctx && runtime) {
                bindPlayerPtrs(rdram, 0);
                bindActionBtn(rdram, 0);
                callGuest(rdram, ctx, runtime, kFnPlReset, g_p1);
            }
            wrU32(rdram, kAddrSysState24, rdU32(rdram, kAddrSysState24) & ~0x00000008u);
            clearSoloDeathScenarioMask(rdram);
            const uint32_t ck = rdU32(rdram, kAddrCockpitPtr);
            if (validRange(ck, kCockGameOverStateOff + 1u))
                wrU8(rdram, ck + kCockGameOverStateOff, 0u);
            godhand::ps3::ttyLog("[GH-COOP] Revived dead P1 (hp=%d/%d) on P2 drop-out to prevent 1P softlock",
                                 reviveHp, maxHp);
        }
        // Flush any modified P2 profile & save sidecar before returning to P1
        bindFullContext(rdram, 0, true, true);
        bindHudShadow(rdram, 0);
        saveSidecar();

        // Mark P2 and P2's jacket dead/deleted so ObjTrans cleans them up cleanly
        if (g_p2 != 0u && validRange(g_p2, 0x254u))
            wrU32(rdram, g_p2 + 0x250u, rdU32(rdram, g_p2 + 0x250u) | 0x80008002u);
        if (g_p2Jacket != 0u && validRange(g_p2Jacket, 0x254u))
            wrU32(rdram, g_p2Jacket + 0x250u, rdU32(rdram, g_p2Jacket + 0x250u) | 0x80008002u);

        g_p2            = 0u;
        g_p2Jacket      = 0u;
        g_p2CamReady    = false;
        g_needSpawnP2   = false;
        g_spawnAttempts = 0u;
        g_p2StartPrev1P = true;
        g_dead[0]             = false;
        g_dead[1]             = false;
        g_dying[0]            = false;
        g_dying[1]            = false;
        g_dyingTimer[0]       = 0u;
        g_dyingTimer[1]       = 0u;
        g_dyingElapsed[0]     = 0u;
        g_dyingElapsed[1]     = 0u;
        g_bothDeadTriggered   = false;
        resetTrackedUpgradeCaps();
        resetPass65TransientState();
        clearPartsCamState();
        resetVisPtrShadows();
        setRouletteTransHidden(rdram, false);
        g_menuOwner            = 0;
        g_rouletteOwner        = -1;
        g_rlOpenBeforeP1ActBtn = false;
        g_maskedType3Mask[0]   = 0u;
        g_maskedType3Mask[1]   = 0u;
        resetP2MovesetStaging();
        g_inSameRoomDoorWarp   = false;
        g_atomicP2.store(0u, std::memory_order_release);
        g_atomicP2Jacket.store(0u, std::memory_order_release);
        g_coopActive.store(false, std::memory_order_release);
        g_splitRendering.store(false, std::memory_order_release);
        wrF32(rdram, kAddrAspectDiv, kDefaultAspectDiv);
        ps3RsxCoopCommitFrame(0, 512u, 448u);
        ps3_sixty_fps_set_enabled(g_preCoopSixtyFps);
        g_lastObservedSixtyFps = ps3_sixty_fps_is_enabled() ? 1 : 0;
        showToast("RETURNED TO 1P MODE", 150u, 0xFF70DEFFu);
        godhand::ps3::ttyLog("[GH-COOP] P2 dropped out -> returned to 1P fullscreen (fps60=%d)",
                             g_preCoopSixtyFps ? 1 : 0);
    }

    // Apply per-player Right-Stick invert-X inside a decoded/action pad buffer copy
    static void applyPerPlayerStickOptions(uint8_t *dec, uint8_t *act, int slot) noexcept
    {
        if (g_prof[slot].invertCamX == 0u)
            return;
        // Decoded pad: +0x72 s8 rightX, +0x60 u8 rawRX
        const int8_t rx = static_cast<int8_t>(dec[0x72u]);
        const int8_t invRx = (rx == -128) ? 127 : static_cast<int8_t>(-rx);
        dec[0x72u] = static_cast<uint8_t>(invRx);
        dec[0x60u] = static_cast<uint8_t>(255u - dec[0x60u]);
        // Swap synthetic RX+ (0x00080000) and RX- (0x00040000) bits in held/prev/edge/rel
        for (uint32_t off = 0u; off <= 0x0Cu; off += 4u) {
            uint32_t w = ps3::le_load_u32(dec + off);
            const uint32_t p = (w & 0x00080000u) >> 1u;
            const uint32_t m = (w & 0x00040000u) << 1u;
            w = (w & ~0x000C0000u) | p | m;
            ps3::le_store_u32(dec + off, w);
        }
        // Remapped action pad: +0x7A s8 rightX (0x747692)
        const int8_t arx = static_cast<int8_t>(act[0x7Au]);
        act[0x7Au] = static_cast<uint8_t>((arx == -128) ? 127 : static_cast<int8_t>(-arx));
        for (uint32_t off = 0x08u; off <= 0x10u; off += 4u) {
            uint32_t w = ps3::le_load_u32(act + off);
            const uint32_t p = (w & 0x08u) >> 1u;
            const uint32_t m = (w & 0x04u) << 1u;
            w = (w & ~0x0Cu) | p | m;
            ps3::le_store_u32(act + off, w);
        }
    }

    // Pass 73: Native C++ replacements for tiny arena resets in buildSlotDrawList
    // (0x0015B0C0 ResetPktArena & 0x002A4ED8 ResetFontArena) to avoid 2x 2.8 KiB R5900Context save/restore!
    static inline void fastResetPktArena(uint8_t *rdram) noexcept
    {
        const uint32_t flip = rdU32(rdram, kAddrParityCounter) & 1u;
        wrU32(rdram, 0x00566E10u, 0x004A6E10u + flip * 0x00060000u);
    }

    static inline void fastResetFontArena(uint8_t *rdram, uint32_t fontMgr) noexcept
    {
        const uint32_t flip = rdU32(rdram, kAddrParityCounter) & 1u;
        const uint32_t start = fontMgr + 0x50u + flip * 0x15000u;
        wrU32(rdram, fontMgr + 0x2A054u, start);
        wrU32(rdram, fontMgr + 0x2A058u, start + 0x15000u);
    }

    // Native bit-exact replacement for cTexMgr::ResetFrame (0x00150AA8):
    // skips 5 retail DebugFontPrintf (0x2E0DA8) calls and resets bump cursors + 3x150 lookup tables.
    static inline void fastResetTexMgr(uint8_t *rdram, uint32_t texMgr) noexcept
    {
        const uint32_t hi = texMgr + 0x38000u;
        wrU32(rdram, texMgr + 0x34u, 0x2800u);
        wrU32(rdram, texMgr + 0x38u, 0x1C20u);
        wrU32(rdram, texMgr + 0x3Cu, 0u);
        wrU32(rdram, hi + 0x5C60u, 0x2800u);
        wrU32(rdram, hi + 0x5C64u, 0x1C20u);
        wrU32(rdram, hi + 0x5C6Cu, 0x2800u);
        wrU32(rdram, hi + 0x5C70u, 0x1C20u);
        wrU32(rdram, hi + 0x5C78u, 0x2800u);
        wrU32(rdram, hi + 0x5C7Cu, 0x1C20u);
        wrU16(rdram, hi + 0x78A8u, 0u);
        uint8_t *t0 = rdram + texMgr + 0x3C040u;
        uint8_t *t1 = rdram + texMgr + 0x3C9A0u;
        uint8_t *t2 = rdram + texMgr + 0x3D300u;
        for (uint32_t i = 0u; i < 150u; ++i) {
            *reinterpret_cast<uint32_t *>(t0) = 0xFFFFFFFFu;
            *reinterpret_cast<uint32_t *>(t1) = 0xFFFFFFFFu;
            *reinterpret_cast<uint32_t *>(t2) = 0xFFFFFFFFu;
            t0 += 16u;
            t1 += 16u;
            t2 += 16u;
        }
        wrU8(rdram, hi + 0x78ABu, 0u);
        wrU8(rdram, hi + 0x78AAu, 0u);
    }

    // Native word-bitmask replacement for TransEsp (0x002FB310): uses __builtin_clz over
    // 32x32 active/hide masks to skip inactive ESP slots in ~32 loads instead of 1024 MIPS loops.
    static inline void runTransEspFast(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
    {
        if ((rdU32(rdram, kAddrSysFlags) & 0x10000000u) != 0u)
            return;
        if ((rdU32(rdram, kAddrTransient2C) & 0x00000400u) != 0u)
            return;
        const bool evGate = (rdU32(rdram, kAddrGameFlags) & 0x00010000u) != 0u;
        ScopedGuestBatch espBatch(ctx, runtime);
        for (uint32_t w = 0u; w < 32u; ++w) {
            const uint32_t act = rdU32(rdram, kAddrEspActiveMask + w * 4u);
            if (act == 0u)
                continue;
            uint32_t live = act & ~(rdU32(rdram, kAddrEspHideMask1 + w * 4u) |
                                    rdU32(rdram, kAddrEspHideMask2 + w * 4u));
            while (live != 0u) {
                const uint32_t b = static_cast<uint32_t>(__builtin_clz(live));
                live &= ~(0x80000000u >> b);
                const uint32_t esp = kAddrEspPool + (((w << 5u) | b) << 10u);
                const uint32_t parent = rdU32(rdram, esp + 0x114u);
                if (parent != 0u && validRange(parent, 0x254u) &&
                    (rdU32(rdram, parent + 0x250u) & 0x8000u) != 0u)
                    continue;
                if (__builtin_expect(evGate, 0)) {
                    const uint32_t fl104 = rdU32(rdram, esp + 0x104u);
                    if ((fl104 & 0x2u) == 0u) {
                        if (((fl104 >> 6u) & 1u) != 0u) {
                            if ((rdU32(rdram, kAddrGameFlags) & 0x04000000u) == 0u)
                                continue;
                        } else if (parent == 0u) {
                            continue;
                        }
                    }
                }
                const uint32_t vtbl = rdU32(rdram, esp + 0xF0u);
                if (validRange(vtbl, 0x30u)) {
                    const int16_t  delta = rdS16(rdram, vtbl + 0x28u);
                    const uint32_t fn    = rdU32(rdram, vtbl + 0x2Cu);
                    if (fn != 0u)
                        espBatch.call1(rdram, fn,
                                       static_cast<uint32_t>(static_cast<int32_t>(esp) + delta));
                }
            }
        }
    }

    static inline void drawNonDyingObjectsPass(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
    {
        const uint32_t vec = rdU32(rdram, kAddrObjVecPtr);
        if (!validRange(vec, 12u))
            return;
        const uint32_t begin = rdU32(rdram, vec + 4u);
        const uint32_t end   = rdU32(rdram, vec + 8u);
        if (begin == 0u || end <= begin || !validRange(begin, end - begin))
            return;
        const uint32_t visTbl = rdU32(rdram, kAddrObjVisMgr + 0x68u);
        ScopedGuestBatch batch(ctx, runtime);

        for (uint32_t it = begin; it < end; it += 4u) {
            const uint32_t obj = rdU32(rdram, it);
            if (!validRange(obj, 0x300u))
                continue;
            const uint32_t fl = rdU32(rdram, obj + 0x250u);
            // CRITICAL: Skip dying/GC-pending objects (bit 31) so we NEVER double-advance
            // ObjTrans's 2-frame deletion delay, and skip suspended objects (0x8000)!
            if ((fl & 0x80008000u) != 0u)
                continue;

            const uint32_t vtbl = rdU32(rdram, obj + 0x214u);
            if (!validRange(vtbl, 0x20u))
                continue;

            if ((fl & 0x00080000u) != 0u) {
                const int16_t  delta = rdS16(rdram, vtbl + 0x18u);
                const uint32_t fn    = rdU32(rdram, vtbl + 0x1Cu);
                if (fn != 0u)
                    batch.call1(rdram, fn, static_cast<uint32_t>(static_cast<int32_t>(obj) + delta));
            } else {
                // Exact inline match of func_002C3190(0x5FEA60, obj->+0x2FD)
                if (visTbl != 0u) {
                    const uint32_t grp  = rdU8(rdram, obj + 0x2FDu);
                    const uint32_t word = rdU32(rdram, visTbl + ((grp >> 5u) << 2u));
                    if ((word & (0x80000000u >> (grp & 31u))) != 0u)
                        continue;
                }
                const int16_t  delta = rdS16(rdram, vtbl + 0x10u);
                const uint32_t fn    = rdU32(rdram, vtbl + 0x14u);
                if (fn != 0u)
                    batch.call1(rdram, fn, static_cast<uint32_t>(static_cast<int32_t>(obj) + delta));
            }
        }
    }

    static inline void syncGsPathDrain(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
    {
        for (uint32_t guard = 0u; guard < 100000u; ++guard) {
            if (callGuest(rdram, ctx, runtime, kFnGsSyncPath, 0u, 0u) == 0u)
                break;
        }
    }

    static inline void captureActiveDrawBufferInfo(PS2Runtime *runtime) noexcept
    {
        if (!runtime)
            return;
        // God Hand double-buffers DISPFB between fbp=0 and fbp=0x70 (zbp=0xE0).
        // Infer current draw FBP as the opposite of DISPFB1 when dispfb1 matches standard pair.
        const uint32_t dispFbp = static_cast<uint32_t>(runtime->memory().gs().dispfb1 & 0x1FFu);
        if (dispFbp == 0x00u)
            g_cachedDrawFbp = 0x70u;
        else if (dispFbp == 0x70u)
            g_cachedDrawFbp = 0x00u;
        else
            g_cachedDrawFbp = 0xFFFFu; // let GSRsxBackend pick boundDstFbp / most recent >=512px target
        // God Hand uses ZBP=0xF8 (not 0xE0); pass 0xFFFF so GSRsxBackend clears all active
        // width-compatible depth targets instead of leaving P1's reverse-Z buffer uncleared.
        g_cachedDrawZbp = 0xFFFFu;
    }

    // Apply Pass 29 60 FPS sprint double-tap window fix to a given player pointer
    static inline void applySprint60Fix(uint8_t *rdram, uint32_t pl, uint8_t prevWin) noexcept
    {
        if (!rdram || rdram[kAddrFrameDivider] != 1u || !validRange(pl, 0x62Cu))
            return;
        const uint8_t curWin  = rdram[pl + 0x628u];
        const uint8_t curTrig = rdram[pl + 0x627u];
        if (prevWin <= 1u && curWin == 10u)
            rdram[pl + 0x628u] = 22u;
        if (prevWin >= 2u && curWin == 0u && curTrig == 2u)
            rdram[pl + 0x627u] = 4u;
    }

    // -------------------------------------------------------------------------
    // Pass 40: Per-Player Solid Collision Verification / Repair (0x00462FC0)
    //   cGameObj::setSuspend (0x12C7D0 / 0x2A9350) sets BOTH +0x250 |= 0x8000
    //   AND +0x5A0 |= 0x8 (disabling solid push in cCollisionSolidManage::ChkHit
    //   0x1348E8 at 0x134928 and 0x134AF4). Cutscene cleanup only unsuspends P1.
    // -------------------------------------------------------------------------
    static inline uint32_t findSolidUnit(const uint8_t *rdram, uint32_t obj) noexcept
    {
        if (obj == 0u || !validRange(kAddrSolidMgr, 8u))
            return 0u;
        uint32_t u = rdU32(rdram, kAddrSolidMgr);
        for (uint32_t n = 0u; n < 256u && u != 0u && validRange(u, 0x14u); ++n) {
            if (rdU32(rdram, u) == obj)
                return u;
            u = rdU32(rdram, u + 0x10u);
        }
        return 0u;
    }

    static inline void clearPlayerSuspendAndSolidDisable(uint8_t *rdram, uint32_t pl, uint32_t jkt,
                                                         int slot, const char *where) noexcept
    {
        auto clearVis = [&](uint32_t o) noexcept {
            if (o == 0u || !validRange(o, 0x254u))
                return;
            const uint32_t fl = rdU32(rdram, o + 0x250u);
            if ((fl & 0x00008002u) != 0u)
                wrU32(rdram, o + 0x250u, fl & ~0x00008002u);
        };
        if (pl != 0u && validRange(pl, 0x5A4u)) {
            const uint32_t fl = rdU32(rdram, pl + 0x250u);
            if ((fl & 0x00008002u) != 0u)
                wrU32(rdram, pl + 0x250u, fl & ~0x00008002u);
            const uint32_t s5 = rdU32(rdram, pl + 0x5A0u);
            if ((s5 & 0x0000000Cu) != 0u) {
                wrU32(rdram, pl + 0x5A0u, s5 & ~0x0000000Cu);
                if (g_solidLogCount < 24u) {
                    ++g_solidLogCount;
                    godhand::ps3::ttyLog("[GH-COOP][SOLID] Cleared P%d +0x5A0 0x%08X -> 0x%08X (%s fl250=0x%08X)",
                                         slot + 1, s5, s5 & ~0x0000000Cu, where, fl);
                }
            }
        }
        clearVis(jkt);
        // Mirror func_0012C7D0 (0x12C860..0x12C8BC): unsuspend attached weapon/prop sub-objects too.
        if (pl != 0u && validRange(pl, 0x6ACu)) {
            clearVis(rdU32(rdram, pl + 0x698u));
            clearVis(rdU32(rdram, pl + 0x6A0u));
            clearVis(rdU32(rdram, pl + 0x6A8u));
        }
    }

    static void sanitizeSolidUnitList(uint8_t *rdram, const char *where) noexcept
    {
        if (!rdram || !validRange(kAddrSolidMgr, 8u))
            return;
        // Defensive guard against any cycle or invalid pointer in cCollisionSolidManage (0x462FC0).
        // Walks head -> +0x10 next with a bounded visited table; truncates immediately if a cycle
        // or out-of-range pointer is ever encountered so ChkHit (0x1348E8) can never spin.
        uint32_t seen[128]{};
        uint32_t nSeen = 0u;
        uint32_t prev  = 0u;
        uint32_t u     = rdU32(rdram, kAddrSolidMgr);
        while (u != 0u) {
            bool bad = !validRange(u, 0x40u) || ((u & 3u) != 0u);
            if (!bad) {
                for (uint32_t i = 0u; i < nSeen; ++i) {
                    if (seen[i] == u) {
                        bad = true;
                        break;
                    }
                }
            }
            if (bad || nSeen >= 128u) {
                if (prev != 0u)
                    wrU32(rdram, prev + 0x10u, 0u);
                else
                    wrU32(rdram, kAddrSolidMgr, 0u);
                wrU32(rdram, kAddrSolidMgr + 0x04u, nSeen);
                godhand::ps3::ttyLog("[GH-COOP][SOLID] Repaired corrupt/cyclic solid list at u=0x%08X prev=0x%08X n=%u (%s)",
                                     u, prev, nSeen, where);
                break;
            }
            // Also guard each unit's inner sphere linked list (u+0x04 -> sph+0x00 next)
            uint32_t sSeen[32]{};
            uint32_t nS    = 0u;
            uint32_t sPrev = 0u;
            uint32_t s     = rdU32(rdram, u + 0x04u);
            while (s != 0u) {
                bool sBad = !validRange(s, 0x80u) || ((s & 3u) != 0u);
                if (!sBad) {
                    for (uint32_t i = 0u; i < nS; ++i) {
                        if (sSeen[i] == s) {
                            sBad = true;
                            break;
                        }
                    }
                }
                if (sBad || nS >= 32u) {
                    if (sPrev != 0u)
                        wrU32(rdram, sPrev, 0u);
                    else
                        wrU32(rdram, u + 0x04u, 0u);
                    godhand::ps3::ttyLog("[GH-COOP][SOLID] Repaired corrupt/cyclic sphere list on u=0x%08X s=0x%08X n=%u (%s)",
                                         u, s, nS, where);
                    break;
                }
                sSeen[nS++] = s;
                sPrev       = s;
                s           = rdU32(rdram, s);
            }
            seen[nSeen++] = u;
            prev          = u;
            u             = rdU32(rdram, u + 0x10u);
        }
    }

    static void ensurePlayersSolidUnits(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                        const char *where) noexcept
    {
        if (!rdram || !ctx || !runtime)
            return;
        sanitizeSolidUnitList(rdram, where);
        auto repair = [&](uint32_t pl, int slot) noexcept {
            if (pl == 0u || g_dead[slot] || !validRange(pl, 0x5A4u))
                return;
            uint32_t u = findSolidUnit(rdram, pl);
            bool repaired = false;
            if (u == 0u) {
                callGuestA4F1(rdram, ctx, runtime, kFnSolidCreateUnit, kAddrSolidMgr, pl, 5u, 0u, 0.2f);
                u = findSolidUnit(rdram, pl);
                repaired = (u != 0u);
            }
            if (u != 0u && rdU32(rdram, u + 0x04u) == 0u) {
                wrF32(rdram, kCamProbeScratchAddr + 0u,  0.0f);
                wrF32(rdram, kCamProbeScratchAddr + 4u,  0.5f);
                wrF32(rdram, kCamProbeScratchAddr + 8u,  0.0f);
                wrF32(rdram, kCamProbeScratchAddr + 12u, 1.0f);
                callGuestA4F1(rdram, ctx, runtime, kFnSolidCreateSphere, kAddrSolidMgr, pl,
                              pl + 0x80u, kCamProbeScratchAddr, 0.5f);
                callGuest(rdram, ctx, runtime, kFnSolidSetActive, kAddrSolidMgr, pl, 1u);
                repaired = true;
            }
            if (repaired && g_solidLogCount < 24u) {
                ++g_solidLogCount;
                godhand::ps3::ttyLog("[GH-COOP][SOLID] Recreated P%d solid unit=0x%08X sph=0x%08X (%s)",
                                     slot + 1, u, u ? rdU32(rdram, u + 0x04u) : 0u, where);
            }
        };
        repair(g_p1, 0);
        repair(g_p2, 1);

        if (g_solidLogCount < 10u) {
            ++g_solidLogCount;
            const uint32_t u1 = findSolidUnit(rdram, g_p1);
            const uint32_t u2 = findSolidUnit(rdram, g_p2);
            const uint32_t s1 = (u1 != 0u) ? rdU32(rdram, u1 + 0x04u) : 0u;
            const uint32_t s2 = (u2 != 0u) ? rdU32(rdram, u2 + 0x04u) : 0u;
            godhand::ps3::ttyLog(
                "[GH-COOP][SOLID] (%s) cnt=%u "
                "P1(u=0x%X sph=0x%X sfl=0x%X r=%.2f 5a0=0x%X 250=0x%X) "
                "P2(u=0x%X sph=0x%X sfl=0x%X r=%.2f 5a0=0x%X 250=0x%X)",
                where, rdU32(rdram, kAddrSolidMgr + 0x04u),
                u1, s1, (s1 && validRange(s1, 0x74u)) ? rdU32(rdram, s1 + 0x08u) : 0u,
                (s1 && validRange(s1, 0x74u)) ? rdF32(rdram, s1 + 0x70u) : 0.0f,
                validRange(g_p1, 0x5A4u) ? rdU32(rdram, g_p1 + 0x5A0u) : 0u,
                validRange(g_p1, 0x254u) ? rdU32(rdram, g_p1 + 0x250u) : 0u,
                u2, s2, (s2 && validRange(s2, 0x74u)) ? rdU32(rdram, s2 + 0x08u) : 0u,
                (s2 && validRange(s2, 0x74u)) ? rdF32(rdram, s2 + 0x70u) : 0.0f,
                validRange(g_p2, 0x5A4u) ? rdU32(rdram, g_p2 + 0x5A0u) : 0u,
                validRange(g_p2, 0x254u) ? rdU32(rdram, g_p2 + 0x250u) : 0u);
        }
    }

    // -------------------------------------------------------------------------
    // Pass 40: Per-Player 2D Screen-Space Esp Overlay Isolation
    //   Verified in pl00 damage handler func_00109928 (0x109C64..0x109D28) and
    //   func_00102418 (0x1025E8..0x102668): hitTypes 0x4A..0x4D spawn screen-lens
    //   overlays with owner=NULL (a2=0, t1=-1):
    //     (0x58, 0x2A) EFF_EM00 #42 — pocket sand / dust throw (0x223628)
    //     (0xA8, 0x0E) EFF_EM50 #14 — hitType 0x4B screen splatter (0x2264B4)
    //     (0x63, 0x0E) EFF_EM0B #14 — hitType 0x4C screen splatter (0x2292CC)
    //     (0xBD, 0x04) EFF_EM65 #04 — hitType 0x4D screen splatter (0x2358A8)
    //   And effData+0xBE == -4 is the engine's 2D screen-space attach mode (0x301BA0).
    //   We tag emitter+0x10C (killOwner, copied verbatim to espWork+0x108 at 0x300ED4 ->
    //   0x300F54, never cleared at 0x301080) with the hit player's cObj* (g_p1 or g_p2),
    //   then temporarily mask the other player's screen-space espWork bits in 0x0071B8C0
    //   around TransEsp (0x002FB310) for each split-screen viewport.
    // -------------------------------------------------------------------------
    static inline bool isKnownPlayerScreenEff(int16_t grp, uint16_t effNo) noexcept
    {
        return (grp == 0x0058 && effNo == 0x002Au) ||
               (grp == 0x00A8 && effNo == 0x000Eu) ||
               (grp == 0x0063 && effNo == 0x000Eu) ||
               (grp == 0x00BD && effNo == 0x0004u);
    }

    static inline bool isScreenSpaceEffData(const uint8_t *rdram, uint32_t effData,
                                            int16_t grp, uint16_t effNo, int8_t &outBe) noexcept
    {
        outBe = (effData != 0u && validRange(effData, 0xC0u)) ? rdS8(rdram, effData + 0xBEu) : int8_t{0};
        return (outBe == -4) || isKnownPlayerScreenEff(grp, effNo);
    }

    static inline void tagNewPlayerScreenEffects(uint8_t *rdram,
                                                 const uint32_t prevEmMask[8],
                                                 const uint32_t *prevEspMask,
                                                 uint32_t ownerPl, int slot,
                                                 bool playerObjMove) noexcept
    {
        if (ownerPl == 0u)
            return;
        for (uint32_t w = 0u; w < 8u; ++w) {
            uint32_t diff = rdU32(rdram, kAddrEmitterActMask + w * 4u) & ~prevEmMask[w];
            while (diff != 0u) {
                const uint32_t b = static_cast<uint32_t>(__builtin_clz(diff));
                diff &= ~(0x80000000u >> b);
                const uint32_t idx = (w << 5u) | b;
                const uint32_t em  = kAddrEmitterPool + idx * 0x260u;
                const uint32_t effData = rdU32(rdram, em + 0x100u);
                const int16_t  grp     = rdS16(rdram, em + 0x18Cu);
                const uint16_t effNo   = rdU16(rdram, em + 0x18Eu);
                int8_t be = 0;
                const bool known = isKnownPlayerScreenEff(grp, effNo);
                const bool isScr = isScreenSpaceEffData(rdram, effData, grp, effNo, be);
                if ((playerObjMove && isScr) || (!playerObjMove && known)) {
                    const uint32_t curOwn = rdU32(rdram, em + 0x10Cu);
                    if (curOwn == 0u)
                        wrU32(rdram, em + 0x10Cu, ownerPl);
                    if (g_scrEspTagLogCount < 24u) {
                        ++g_scrEspTagLogCount;
                        godhand::ps3::ttyLog(
                            "[GH-COOP][SCRESP] Tagged P%d em[%u] grp=0x%X no=0x%X be=%d own=0x%X->0x%X (%s)",
                            slot + 1, idx, static_cast<unsigned>(static_cast<uint16_t>(grp)),
                            static_cast<unsigned>(effNo), static_cast<int>(be),
                            curOwn, curOwn ? curOwn : ownerPl, playerObjMove ? "pl" : "obj");
                    }
                }
            }
        }
        if (!playerObjMove || !prevEspMask)
            return;
        for (uint32_t w = 0u; w < 32u; ++w) {
            uint32_t diff = rdU32(rdram, kAddrEspActiveMask + w * 4u) & ~prevEspMask[w];
            while (diff != 0u) {
                const uint32_t b = static_cast<uint32_t>(__builtin_clz(diff));
                diff &= ~(0x80000000u >> b);
                const uint32_t idx = (w << 5u) | b;
                const uint32_t esp = kAddrEspPool + idx * 0x400u;
                const uint32_t effData = rdU32(rdram, esp + 0x110u);
                const int16_t  grp     = rdS16(rdram, esp + 0x23Au);
                const uint16_t effNo   = rdU16(rdram, esp + 0x23Cu);
                int8_t be = 0;
                if (isScreenSpaceEffData(rdram, effData, grp, effNo, be)) {
                    const uint32_t curOwn = rdU32(rdram, esp + 0x108u);
                    if (curOwn == 0u)
                        wrU32(rdram, esp + 0x108u, ownerPl);
                    if (g_scrEspTagLogCount < 24u) {
                        ++g_scrEspTagLogCount;
                        godhand::ps3::ttyLog(
                            "[GH-COOP][SCRESP] Tagged P%d esp[%u] grp=0x%X no=0x%X be=%d own=0x%X->0x%X",
                            slot + 1, idx, static_cast<unsigned>(static_cast<uint16_t>(grp)),
                            static_cast<unsigned>(effNo), static_cast<int>(be),
                            curOwn, curOwn ? curOwn : ownerPl);
                    }
                }
            }
        }
    }

    // Pass 73: Native C++ replacement for func_00308BC0 (HideModelMgr::unhide) used in
    // ScopedViewportHideModel destructor. Eliminates 1.4 KiB R5900Context save/restore + MIPS
    // loop over 32 scroll slots and the entire cGameObj vector on every P2 viewport pass!
    static inline void fastHideModelUnhide(uint8_t *rdram) noexcept
    {
        if (!rdram || !validRange(kAddrHideModelMgr, 0x80u))
            return;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint32_t scr = rdU32(rdram, kAddrHideModelMgr + i * 4u);
            if (scr == 0u || !validRange(scr, 0x260u))
                continue;
            // Clear mesh+0x380 bit 0 along the entire cMesh linked list (matches 0x308BF8..0x308C28).
            uint32_t mesh = rdU32(rdram, scr + 0x25Cu);
            for (uint32_t g = 0u; g < 512u && validRange(mesh, 0x408u); ++g) {
                const uint32_t fl = rdU32(rdram, mesh + 0x380u);
                if ((fl & 1u) != 0u)
                    wrU32(rdram, mesh + 0x380u, fl & ~1u);
                mesh = rdU32(rdram, mesh + 0x404u);
            }
        }
        const uint32_t vec = rdU32(rdram, kAddrGameObjVecPtr);
        if (validRange(vec, 12u)) {
            const uint32_t begin = rdU32(rdram, vec + 4u);
            const uint32_t end   = rdU32(rdram, vec + 8u);
            if (begin != 0u && end > begin && validRange(begin, end - begin)) {
                for (uint32_t it = begin; it < end; it += 4u) {
                    const uint32_t obj = rdU32(rdram, it);
                    if (!validRange(obj, 0x5A4u))
                        continue;
                    const uint16_t oid = rdU16(rdram, obj + 0x2FEu);
                    if (!((oid >= 0x100u && oid < 0x1FFu) || (oid >= 0x200u && oid < 0x600u)))
                        continue;
                    const uint32_t s5a0 = rdU32(rdram, obj + 0x5A0u);
                    if ((s5a0 & 2u) != 0u)
                        wrU32(rdram, obj + 0x5A0u, s5a0 & ~2u);
                }
            }
        }
    }

    // Per-viewport retail HideModelMgr (0x00747B20 -> func_00307B28) wall & prop occlusion guard.
    // Retail Move() calls func_00307B28 once per frame right after camPostMove using ONLY P1's
    // camera & player, hiding buildings/walls (mesh+0x380 |= 1) and props (obj+0x5A0 |= 2) along
    // P1's sightline. For P2's viewport (and either player's shadowed cPartsCamera), snapshot P1's
    // hidden list & clip bits, re-evaluate func_00307B28 for the bound slot's camera/player, then
    // restore P1's exact hidden state in ~1 us (preserving P1 Trans & audio wall-occlusion).
    struct ScopedViewportHideModel
    {
        uint8_t      *rdram_          = nullptr;
        R5900Context *ctx_            = nullptr;
        PS2Runtime   *runtime_        = nullptr;
        uint32_t      savedList_[32]{};
        uint32_t      savedClipObjs_[256]{};
        uint32_t      savedClipCount_ = 0u;
        bool          active_         = false;

        ScopedViewportHideModel(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                int renderSlot, bool enable) noexcept
        {
            if (!enable || !rdram || !ctx || !runtime || g_p1 == 0u || g_p2 == 0u)
                return;
            if ((rdU32(rdram, kAddrStopFlags) & 0x00200000u) != 0u)
                return;
            if (!validRange(kAddrHideModelMgr, 0x80u))
                return;

            // Pass 73: Skip P2 HideModelMgr re-evaluation when P1 & P2 cameras are < 2.0m apart
            // and neither uses cPartsCamera (P1's HideModelMgr result from Move() is already valid,
            // saving ~0.7-1.2 ms/frame of wall-raycast + object-list scan in tr2!).
            const bool usePartsCam = (renderSlot == 0 || renderSlot == 1) && g_partsCamActive[renderSlot];
            if (renderSlot == 1 && !usePartsCam && !g_partsCamActive[0] && g_p2CamReady) {
                const float dx = rdF32(rdram, kAddrCamMgr + 0x200u) - rdF32(rdram, kP2CamGuestAddr + 0x200u);
                const float dy = rdF32(rdram, kAddrCamMgr + 0x204u) - rdF32(rdram, kP2CamGuestAddr + 0x204u);
                const float dz = rdF32(rdram, kAddrCamMgr + 0x208u) - rdF32(rdram, kP2CamGuestAddr + 0x208u);
                if (dx * dx + dy * dy + dz * dz < 4.0f)
                    return;
            }

            rdram_   = rdram;
            ctx_     = ctx;
            runtime_ = runtime;

            // 1) Snapshot P1's 32-entry hidden cScroll* list
            uint32_t p1HiddenCnt = 0u;
            for (uint32_t i = 0u; i < 32u; ++i) {
                const uint32_t scr = rdU32(rdram, kAddrHideModelMgr + i * 4u);
                savedList_[i] = scr;
                if (scr != 0u)
                    ++p1HiddenCnt;
            }

            // 2) Snapshot cGameObj pointers carrying obj+0x5A0 bit 1 (exact oid range of 0x308BC0)
            const uint32_t vec = rdU32(rdram, kAddrGameObjVecPtr);
            if (validRange(vec, 12u)) {
                const uint32_t begin = rdU32(rdram, vec + 4u);
                const uint32_t end   = rdU32(rdram, vec + 8u);
                if (begin != 0u && end > begin && validRange(begin, end - begin)) {
                    for (uint32_t it = begin; it < end; it += 4u) {
                        const uint32_t obj = rdU32(rdram, it);
                        if (!validRange(obj, 0x5A4u))
                            continue;
                        const uint16_t oid = rdU16(rdram, obj + 0x2FEu);
                        if (!((oid >= 0x100u && oid < 0x1FFu) || (oid >= 0x200u && oid < 0x600u)))
                            continue;
                        if ((rdU32(rdram, obj + 0x5A0u) & 2u) != 0u && savedClipCount_ < 256u)
                            savedClipObjs_[savedClipCount_++] = obj;
                    }
                }
            }

            // 3) Run retail HideModelMgr::move for the currently bound player & camera.
            //    When shadowed cPartsCamera (0x40) is active for this slot, temporarily clear bit 0
            //    of kAddrActiveCamClass so 0x307B28 reads kAddrActiveCamPtr instead of cPlCamera.
            const uint32_t savedCamClass = rdU32(rdram, kAddrActiveCamClass);
            if (usePartsCam)
                wrU32(rdram, kAddrActiveCamClass, 0x40u);
            callGuest(rdram, ctx, runtime, kFnHideModelMove, kAddrHideModelMgr);
            if (usePartsCam)
                wrU32(rdram, kAddrActiveCamClass, savedCamClass);
            active_ = true;

            if (renderSlot == 1 && g_p2HideWallLogCount < 6u) {
                uint32_t p2HiddenCnt = 0u;
                uint32_t firstScr = 0u;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const uint32_t scr = rdU32(rdram, kAddrHideModelMgr + i * 4u);
                    if (scr != 0u) {
                        if (firstScr == 0u)
                            firstScr = scr;
                        ++p2HiddenCnt;
                    }
                }
                if (p2HiddenCnt > 0u) {
                    ++g_p2HideWallLogCount;
                    godhand::ps3::ttyLog(
                        "[GH-COOP] P2 HideModelMgr hid %u wall(s) (first=0x%08X, p1Hid=%u, parts=%d)",
                        p2HiddenCnt, firstScr, p1HiddenCnt, usePartsCam ? 1 : 0);
                }
            }
        }

        ~ScopedViewportHideModel() noexcept
        {
            if (!active_ || !rdram_)
                return;
            fastHideModelUnhide(rdram_);
            for (uint32_t i = 0u; i < 32u; ++i) {
                const uint32_t scr = savedList_[i];
                wrU32(rdram_, kAddrHideModelMgr + i * 4u, scr);
                if (scr != 0u && validRange(scr, 0x260u)) {
                    uint32_t mesh = rdU32(rdram_, scr + 0x25Cu);
                    for (uint32_t g = 0u; g < 512u && validRange(mesh, 0x408u); ++g) {
                        wrU32(rdram_, mesh + 0x380u, rdU32(rdram_, mesh + 0x380u) | 1u);
                        mesh = rdU32(rdram_, mesh + 0x404u);
                    }
                }
            }
            if (savedClipCount_ > 0u) {
                for (uint32_t k = 0u; k < savedClipCount_; ++k) {
                    const uint32_t obj = savedClipObjs_[k];
                    if (validRange(obj, 0x5A4u))
                        wrU32(rdram_, obj + 0x5A0u, rdU32(rdram_, obj + 0x5A0u) | 2u);
                }
            }
        }
    };

    // Per-viewport cModel distance-fade isolation (cModel::+0x2B7 far fade & +0x2BC near fade)
    // plus Pass 50 conservative split-screen far-fade (+0x2AE) tightening for far enemies/props/pickups.
    // Retail cModel_Trans (0x0014A3E8) skips mesh draw completely when +0x2B7 == 0 (0x14A768), so
    // smoothly fading far non-boss objects (>36m grunts, >32m props, >26m pickups) in each viewport
    // independently saves P04/P17 VU1 kicks, uploads, and draws while keeping nearby players' objects
    // at 100% crisp opacity (players, jackets, bosses/landmarks with +0x2AE > 900, and cOm53 untouched!).
    struct ScopedViewportModelFade
    {
        static constexpr uint32_t kMaxTouched = 256u;
        static constexpr uint32_t kMaxCapped  = 256u;
        uint8_t  *rdram_       = nullptr;
        int       slot_        = 0;
        uint32_t  touchedCnt_  = 0u;
        uint32_t  cappedCnt_   = 0u;
        uint16_t  touchedIdx_[kMaxTouched]{};
        uint32_t  capObjs_[kMaxCapped]{};
        int16_t   capOrig_[kMaxCapped]{};
        bool      active_      = false;

        static inline uint32_t findOrAllocSlot(uint32_t obj, uint32_t curEpoch) noexcept
        {
            const uint32_t mask = kModelFadeCap - 1u;
            const uint32_t h0   = ((obj >> 4u) * 2654435761u) & mask;
            uint32_t firstFree  = kModelFadeCap;
            for (uint32_t p = 0u; p < 32u; ++p) {
                const uint32_t idx = (h0 + p) & mask;
                const ModelFadeSlot &e = g_modelFadeTbl[idx];
                if (e.obj == obj)
                    return idx;
                if (e.obj == 0u) {
                    return (firstFree < kModelFadeCap) ? firstFree : idx;
                }
                if (firstFree == kModelFadeCap && (curEpoch - e.epoch) > 2u)
                    firstFree = idx;
            }
            return firstFree;
        }

        ScopedViewportModelFade(uint8_t *rdram, int renderSlot, bool enable) noexcept
        {
            if (!enable || !rdram || (renderSlot != 0 && renderSlot != 1) || g_p1 == 0u || g_p2 == 0u)
                return;
            const uint32_t vec = rdU32(rdram, kAddrObjVecPtr);
            if (!validRange(vec, 12u))
                return;
            const uint32_t begin = rdU32(rdram, vec + 4u);
            const uint32_t end   = rdU32(rdram, vec + 8u);
            if (begin == 0u || end <= begin || !validRange(begin, end - begin))
                return;

            rdram_  = rdram;
            slot_   = renderSlot;
            active_ = true;
            const uint32_t curEpoch = g_modelFadeEpoch;
            const uint32_t p1 = g_p1, p2 = g_p2, j1 = g_p1Jacket, j2 = g_p2Jacket;

            for (uint32_t it = begin; it < end; it += 4u) {
                const uint32_t obj = rdU32(rdram, it);
                if (!validRange(obj, 0x300u))
                    continue;
                const uint32_t fl = rdU32(rdram, obj + 0x250u);
                if ((fl & 0x80008000u) != 0u)
                    continue;
                const uint32_t nodes = rdU32(rdram, obj + 0x278u);
                if (nodes == 0u)
                    continue;

                const uint32_t fl254   = rdU32(rdram, obj + 0x254u);
                const int16_t  orig2AE = rdS16(rdram, obj + 0x2AEu);
                const uint16_t oid     = rdU16(rdram, obj + 0x2FEu);

                // Conservative per-viewport far-fade tightening for standard split-screen objects
                // (never players, never bosses/landmarks with orig2AE > 900, never cOm53 balloon).
                if (cappedCnt_ < kMaxCapped && orig2AE > 260 && orig2AE <= 900 &&
                    obj != p1 && obj != p2 && obj != j1 && obj != j2)
                {
                    int16_t cap = 0;
                    const bool closeFog = (g_splitFogMode == 2u);
                    if (oid >= 0x200u && oid < 0x300u)
                        cap = closeFog ? 320 : 360; // cEm grunts: smooth fade inside split fog
                    else if (oid >= 0x300u && oid < 0x400u && oid != 0x353u)
                        cap = closeFog ? 290 : 320; // cOm crates/barrels/props
                    else if (oid >= 0x400u && oid < 0x500u)
                        cap = closeFog ? 240 : 260; // cIt coins/pickups
                    if (cap != 0) {
                        const int16_t band = static_cast<int16_t>(rdU8(rdram, obj + 0x2B0u));
                        const int16_t effCap = (cap > band + 64) ? cap : static_cast<int16_t>(band + 64);
                        if (effCap < orig2AE) {
                            capObjs_[cappedCnt_] = obj;
                            capOrig_[cappedCnt_] = orig2AE;
                            ++cappedCnt_;
                            wrS16(rdram, obj + 0x2AEu, effCap);
                        }
                    }
                }

                // Isolate ONLY models that actually execute exponential far-fade (bit 31 == 0,
                // finite +0x2AE < 4096) or near-camera fade (bit 30 == 1) in cModel_Trans (0x14A3E8).
                // Skips ~90% of static stage props & scrolls that never touch stateful +0x2B7/+0x2BC!
                const bool canExpFarFade = ((fl254 & 0x80000000u) == 0u) && (orig2AE < 4096);
                const bool canNearFade   = ((fl254 & 0x40000000u) != 0u);
                if ((!canExpFarFade && !canNearFade) || touchedCnt_ >= kMaxTouched)
                    continue;

                const uint8_t liveB7 = rdU8(rdram, obj + 0x2B7u);
                const uint8_t liveBC = rdU8(rdram, obj + 0x2BCu);

                const uint32_t idx = findOrAllocSlot(obj, curEpoch);
                if (idx >= kModelFadeCap)
                    continue;
                ModelFadeSlot &e = g_modelFadeTbl[idx];
                const bool fresh = (e.obj != obj) || (e.oid != oid) || (e.nodesPtr != nodes) ||
                                   ((curEpoch - e.epoch) > 2u) ||
                                   (liveB7 != e.savedB7) || (liveBC != e.savedBC);
                if (fresh) {
                    e.obj      = obj;
                    e.nodesPtr = nodes;
                    e.oid      = oid;
                    e.b7[0]    = liveB7;
                    e.b7[1]    = liveB7;
                    e.bc[0]    = liveBC;
                    e.bc[1]    = liveBC;
                    e.savedB7  = liveB7;
                    e.savedBC  = liveBC;
                }
                e.epoch = curEpoch;
                if (liveB7 != e.b7[renderSlot])
                    wrU8(rdram, obj + 0x2B7u, e.b7[renderSlot]);
                if (liveBC != e.bc[renderSlot])
                    wrU8(rdram, obj + 0x2BCu, e.bc[renderSlot]);
                touchedIdx_[touchedCnt_++] = static_cast<uint16_t>(idx);
            }

            // Pass 59: Apply per-viewport camera-proximity alpha (0x2A87E8 / 0x276478 / 0x123160)
            // so camera-intersecting enemies/objects/players fade ONLY in the intersecting viewport!
            if (renderSlot == 1 && g_vpObjFadeCount > 0u) {
                for (uint32_t i = 0u; i < g_vpObjFadeCount; ++i) {
                    const VpObjFadeRec &r = g_vpObjFadeList[i];
                    if (!validRange(r.obj, 0x254u))
                        continue;
                    wrF32(rdram, r.obj + 0x24Cu, r.alpha[1]);
                    const uint32_t fl = rdU32(rdram, r.obj + 0x250u);
                    const uint32_t nf = (fl & ~0x10u) | (r.fl10[1] & 0x10u);
                    if (nf != fl)
                        wrU32(rdram, r.obj + 0x250u, nf);
                }
            }
        }

        ~ScopedViewportModelFade() noexcept
        {
            if (!active_ || !rdram_)
                return;
            if (slot_ == 1 && g_vpObjFadeCount > 0u) {
                for (uint32_t i = 0u; i < g_vpObjFadeCount; ++i) {
                    const VpObjFadeRec &r = g_vpObjFadeList[i];
                    if (!validRange(r.obj, 0x254u))
                        continue;
                    wrF32(rdram_, r.obj + 0x24Cu, r.alpha[0]);
                    const uint32_t fl = rdU32(rdram_, r.obj + 0x250u);
                    const uint32_t nf = (fl & ~0x10u) | (r.fl10[0] & 0x10u);
                    if (nf != fl)
                        wrU32(rdram_, r.obj + 0x250u, nf);
                }
            }
            for (uint32_t i = 0u; i < cappedCnt_; ++i)
                wrS16(rdram_, capObjs_[i] + 0x2AEu, capOrig_[i]);
            for (uint32_t i = 0u; i < touchedCnt_; ++i) {
                ModelFadeSlot &e = g_modelFadeTbl[touchedIdx_[i]];
                const uint32_t obj = e.obj;
                const uint8_t postB7 = rdU8(rdram_, obj + 0x2B7u);
                const uint8_t postBC = rdU8(rdram_, obj + 0x2BCu);
                e.b7[slot_] = postB7;
                e.bc[slot_] = postBC;
                // Always leave P1's (slot 0) fade bytes in guest RAM outside Trans so solo/cutscene
                // transitions inherit exact retail P1 visibility state.
                if (slot_ != 0) {
                    if (postB7 != e.b7[0])
                        wrU8(rdram_, obj + 0x2B7u, e.b7[0]);
                    if (postBC != e.bc[0])
                        wrU8(rdram_, obj + 0x2BCu, e.bc[0]);
                }
                e.savedB7 = e.b7[0];
                e.savedBC = e.bc[0];

                if (__builtin_expect(g_modelFadeLogCount < 4u, 0) && e.oid >= 0x200u && e.oid < 0x300u) {
                    const int diff = static_cast<int>(e.b7[0]) - static_cast<int>(e.b7[1]);
                    if (diff >= 128 || diff <= -128) {
                        ++g_modelFadeLogCount;
                        godhand::ps3::ttyLog(
                            "[GH-COOP] ModelFade isolated obj=0x%08X oid=0x%03X p1=%u p2=%u",
                            obj, static_cast<unsigned>(e.oid),
                            static_cast<unsigned>(e.b7[0]), static_cast<unsigned>(e.b7[1]));
                    }
                }
            }
        }
    };

    // Per-viewport VU1 guard-band clip matrix clamp (cCamera + 0xC0).
    // Retail cCamera_update (0x00138740) sets screen scale fy = f1 * aspect, but constructs
    // cCamera+0xC0 with symmetric clip scale cx = cy = -f1 / 1600.0 (omitting * aspect).
    // At retail 4:3 (0.933) / 16:9 (1.244), |clip_y| <= w maps to 2048 +- 1493 / 1991 px
    // (safely inside PS2 GS 12.4 unsigned [0, 4095.9375]). Under 32:9 split-screen (2.35),
    // it expands to 2048 +- 3760 px = [-1712, +5808], letting tall meshes above the camera
    // (e.g. r102 Elvis balloon cOm53) bypass VU1 CLIPw.xyz and wrap u16(y*16) vertically
    // across the entire viewport at real Z depth. Scaling row 1 (and row 0 if ever needed)
    // dynamically clamps |screen - 2048| <= 1920 px ([128, 3968]), eliminating wraparound
    // while keeping a 1,696 px guard band outside [1824, 2272].
    struct ScopedViewportGuardBand
    {
        static constexpr float kMaxHalfBandPx = 1920.0f;
        uint8_t *rdram_       = nullptr;
        uint32_t cam_         = 0u;
        float    savedX_[4]{};
        float    savedY_[4]{};
        bool     scaledX_     = false;
        bool     scaledY_     = false;
        bool     active_      = false;

        ScopedViewportGuardBand(uint8_t *rdram, bool enable) noexcept
        {
            if (!enable || !rdram)
                return;
            const uint32_t cam = rdU32(rdram, kAddrActiveCamPtr);
            if (!validRange(cam, 0x100u))
                return;

            float sX2 = 0.0f, sY2 = 0.0f, sW2 = 0.0f;
            float cX2 = 0.0f, cY2 = 0.0f, cW2 = 0.0f;
            for (uint32_t col = 0u; col < 3u; ++col) {
                const uint32_t sb = cam + col * 16u;
                const uint32_t cb = cam + 0xC0u + col * 16u;
                const float sw = rdF32(rdram, sb + 12u);
                const float sx = rdF32(rdram, sb + 0u) - 2048.0f * sw;
                const float sy = rdF32(rdram, sb + 4u) - 2048.0f * sw;
                const float cx = rdF32(rdram, cb + 0u);
                const float cy = rdF32(rdram, cb + 4u);
                const float cw = rdF32(rdram, cb + 12u);
                sX2 += sx * sx;
                sY2 += sy * sy;
                sW2 += sw * sw;
                cX2 += cx * cx;
                cY2 += cy * cy;
                cW2 += cw * cw;
            }
            if (!(sW2 > 1e-8f) || !(cW2 > 1e-8f))
                return;

            if (cY2 > 1e-10f && sY2 > 1.0f) {
                const float halfY = std::sqrt((sY2 * cW2) / (cY2 * sW2));
                if (std::isfinite(halfY) && halfY > kMaxHalfBandPx && halfY < 65536.0f) {
                    const float scaleY = halfY / kMaxHalfBandPx;
                    for (uint32_t col = 0u; col < 4u; ++col) {
                        const uint32_t addr = cam + 0xC0u + col * 16u + 4u;
                        const float v = rdF32(rdram, addr);
                        savedY_[col] = v;
                        wrF32(rdram, addr, v * scaleY);
                    }
                    scaledY_ = true;
                    if (g_guardBandLogCount < 4u) {
                        ++g_guardBandLogCount;
                        godhand::ps3::ttyLog(
                            "[GH-COOP] GuardBandY clamped cam=0x%08X halfY=%.1f->%.1f (scale=%.3f)",
                            cam, halfY, kMaxHalfBandPx, scaleY);
                    }
                }
            }
            if (cX2 > 1e-10f && sX2 > 1.0f) {
                const float halfX = std::sqrt((sX2 * cW2) / (cX2 * sW2));
                if (std::isfinite(halfX) && halfX > kMaxHalfBandPx && halfX < 65536.0f) {
                    const float scaleX = halfX / kMaxHalfBandPx;
                    for (uint32_t col = 0u; col < 4u; ++col) {
                        const uint32_t addr = cam + 0xC0u + col * 16u + 0u;
                        const float v = rdF32(rdram, addr);
                        savedX_[col] = v;
                        wrF32(rdram, addr, v * scaleX);
                    }
                    scaledX_ = true;
                }
            }
            if (scaledX_ || scaledY_) {
                rdram_  = rdram;
                cam_    = cam;
                active_ = true;
            }
        }

        ~ScopedViewportGuardBand() noexcept
        {
            if (!active_ || !rdram_)
                return;
            if (scaledY_) {
                for (uint32_t col = 0u; col < 4u; ++col)
                    wrF32(rdram_, cam_ + 0xC0u + col * 16u + 4u, savedY_[col]);
            }
            if (scaledX_) {
                for (uint32_t col = 0u; col < 4u; ++col)
                    wrF32(rdram_, cam_ + 0xC0u + col * 16u + 0u, savedX_[col]);
            }
        }
    };

    // Pass 62: Scoped split-screen atmospheric fog + far-plane OBB culling guard.
    // Tightens cWorldLight's native linear eye-space fog (0x0061A850..0x0061A860 + the 4 secondary
    // fog slots in 0x00604700) strictly around split-screen Trans, and arms g_ps3CoopSplitFarClip
    // in fast_func_001F8AD8 so stage chunks/objects whose closest OBB corner sits inside 100% fog
    // skip Trans + VU1 + GIF + RSX completely without pop-in or breaking skyboxes (mesh+0x380 & 0x200000).
    struct ScopedSplitFogAndFarClip
    {
        static constexpr uint32_t kSecPairs[4] = {
            kAddrWorldLight + 0x18u, // mesh+0x380 & 0x00000002
            kAddrWorldLight + 0x20u, // mesh+0x380 & 0x00000004
            kAddrWorldLight + 0x64u, // mesh+0x380 & 0x00020000
            kAddrWorldLight + 0x70u, // mesh+0x380 & 0x10000000
        };
        uint8_t *rdram_            = nullptr;
        float    savedMain_[5]{};
        float    savedSec_[4][2]{};
        bool     secModified_[4]{};
        float    prevFarClip_      = 0.0f;
        bool     active_           = false;

        ScopedSplitFogAndFarClip(uint8_t *rdram, bool enable) noexcept
        {
            if (!enable || !rdram || g_splitFogMode == 0u)
                return;
            if (!validRange(kAddrWorldFog, 20u) || !validRange(kAddrWorldLight, 0x78u))
                return;

            const SplitFogPreset &pre = splitFogPreset(g_splitFogMode);
            if (pre.farClip <= 0.0f)
                return;

            rdram_       = rdram;
            prevFarClip_ = g_ps3CoopSplitFarClip;

            const float origNear = rdF32(rdram, kAddrWorldFog + 0x00u);
            const float origFar  = rdF32(rdram, kAddrWorldFog + 0x04u);
            const float origR    = rdF32(rdram, kAddrWorldFog + 0x08u);
            const float origG    = rdF32(rdram, kAddrWorldFog + 0x0Cu);
            const float origB    = rdF32(rdram, kAddrWorldFog + 0x10u);
            savedMain_[0] = origNear;
            savedMain_[1] = origFar;
            savedMain_[2] = origR;
            savedMain_[3] = origG;
            savedMain_[4] = origB;

            const bool stockValid = std::isfinite(origNear) && std::isfinite(origFar) &&
                                    origNear >= 0.0f && origFar > origNear + 0.5f && origFar < 5000.0f;
            float effNear = pre.fogNear;
            float effFar  = pre.fogFar;
            if (stockValid) {
                effNear = std::max(2.0f, std::min(origNear, pre.fogNear));
                effFar  = std::min(origFar, pre.fogFar);
                if (effFar < effNear + 6.0f)
                    effNear = std::max(2.0f, effFar - 6.0f);
            }

            // Preserve each room's native fog color whenever defined; only synthesize a clean
            // atmospheric fallback if the room left fog completely zeroed/disabled.
            auto clampCol = [](float c) noexcept -> float {
                if (!std::isfinite(c))
                    return 0.0f;
                return std::clamp(c, 0.0f, 255.0f);
            };
            float effR = clampCol(origR);
            float effG = clampCol(origG);
            float effB = clampCol(origB);
            const bool stockNearBlack = (effR + effG + effB) < 12.0f;
            if (stockNearBlack && (!stockValid || origFar >= 250.0f)) {
                const uint8_t bgR = rdU8(rdram, kAddrWorldLight + 0x00u);
                const uint8_t bgG = rdU8(rdram, kAddrWorldLight + 0x01u);
                const uint8_t bgB = rdU8(rdram, kAddrWorldLight + 0x02u);
                const uint8_t s1R = rdU8(rdram, kAddrWorldLight + 0x08u);
                const uint8_t s1G = rdU8(rdram, kAddrWorldLight + 0x09u);
                const uint8_t s1B = rdU8(rdram, kAddrWorldLight + 0x0Au);
                if (static_cast<uint32_t>(bgR) + bgG + bgB >= 18u) {
                    effR = static_cast<float>(bgR);
                    effG = static_cast<float>(bgG);
                    effB = static_cast<float>(bgB);
                } else if (static_cast<uint32_t>(s1R) + s1G + s1B >= 18u) {
                    effR = static_cast<float>(s1R);
                    effG = static_cast<float>(s1G);
                    effB = static_cast<float>(s1B);
                } else {
                    effR = 118.0f;
                    effG = 124.0f;
                    effB = 134.0f;
                }
            }

            wrF32(rdram, kAddrWorldFog + 0x00u, effNear);
            wrF32(rdram, kAddrWorldFog + 0x04u, effFar);
            wrF32(rdram, kAddrWorldFog + 0x08u, effR);
            wrF32(rdram, kAddrWorldFog + 0x0Cu, effG);
            wrF32(rdram, kAddrWorldFog + 0x10u, effB);

            // Also clamp active secondary cWorldLight fog slots so meshes using override bits
            // smoothly reach 100% fog before the far-clip plane instead of popping.
            for (int i = 0; i < 4; ++i) {
                const float sn = rdF32(rdram, kSecPairs[i] + 0u);
                const float sf = rdF32(rdram, kSecPairs[i] + 4u);
                if (std::isfinite(sn) && std::isfinite(sf) &&
                    sn >= 0.0f && sf > sn + 0.5f && sf > effFar)
                {
                    savedSec_[i][0] = sn;
                    savedSec_[i][1] = sf;
                    secModified_[i] = true;
                    float nn = std::max(2.0f, std::min(sn, effNear));
                    const float nf = effFar;
                    if (nf < nn + 6.0f)
                        nn = std::max(2.0f, nf - 6.0f);
                    wrF32(rdram, kSecPairs[i] + 0u, nn);
                    wrF32(rdram, kSecPairs[i] + 4u, nf);
                }
            }

            const float effFarClip = std::max(24.0f, std::min(pre.farClip, effFar + 2.0f));
            g_ps3CoopSplitFarClip  = effFarClip;
            active_                = true;

            const uint32_t cr = static_cast<uint32_t>(std::clamp(static_cast<int>(effR + 0.5f), 0, 255));
            const uint32_t cg = static_cast<uint32_t>(std::clamp(static_cast<int>(effG + 0.5f), 0, 255));
            const uint32_t cb = static_cast<uint32_t>(std::clamp(static_cast<int>(effB + 0.5f), 0, 255));
            g_splitFogClearRgba.store((cb << 16u) | (cg << 8u) | cr, std::memory_order_relaxed);

            const uint16_t curRoom = rdU16(rdram, kAddrCurRoomId);
            if (__builtin_expect(curRoom != g_fogLogRoom || g_splitFogMode != g_fogLogMode, 0)) {
                g_fogLogRoom = curRoom;
                g_fogLogMode = g_splitFogMode;
                godhand::ps3::ttyLog(
                    "[GH-COOP][FOG] room=0x%04X mode=%s stock=(%.1f..%.1f rgb=%.0f,%.0f,%.0f) -> "
                    "eff=(%.1f..%.1f rgb=%.0f,%.0f,%.0f) farClip=%.1fm",
                    static_cast<unsigned>(curRoom), pre.shortName,
                    origNear, origFar, origR, origG, origB,
                    effNear, effFar, effR, effG, effB, effFarClip);
            }
        }

        ~ScopedSplitFogAndFarClip() noexcept
        {
            if (!active_ || !rdram_)
                return;
            g_ps3CoopSplitFarClip = prevFarClip_;
            wrF32(rdram_, kAddrWorldFog + 0x00u, savedMain_[0]);
            wrF32(rdram_, kAddrWorldFog + 0x04u, savedMain_[1]);
            wrF32(rdram_, kAddrWorldFog + 0x08u, savedMain_[2]);
            wrF32(rdram_, kAddrWorldFog + 0x0Cu, savedMain_[3]);
            wrF32(rdram_, kAddrWorldFog + 0x10u, savedMain_[4]);
            for (int i = 0; i < 4; ++i) {
                if (secModified_[i]) {
                    wrF32(rdram_, kSecPairs[i] + 0u, savedSec_[i][0]);
                    wrF32(rdram_, kSecPairs[i] + 4u, savedSec_[i][1]);
                }
            }
        }
    };

    struct ScopedScreenEspMask
    {
        uint8_t *rdram_ = nullptr;
        uint32_t added_[32]{};
        bool     any_   = false;

        ScopedScreenEspMask(uint8_t *rdram, int renderSlot, bool active) noexcept
        {
            if (!active || !rdram || g_p1 == 0u || g_p2 == 0u)
                return;
            const uint32_t otherPl = (renderSlot == 0) ? g_p2 : g_p1;
            rdram_ = rdram;
            for (uint32_t w = 0u; w < 32u; ++w) {
                const uint32_t act = rdU32(rdram, kAddrEspActiveMask + w * 4u);
                if (act == 0u)
                    continue;
                const uint32_t h1 = rdU32(rdram, kAddrEspHideMask1 + w * 4u);
                const uint32_t h2 = rdU32(rdram, kAddrEspHideMask2 + w * 4u);
                uint32_t live = act & ~(h1 | h2);
                uint32_t maskAdd = 0u;
                while (live != 0u) {
                    const uint32_t b   = static_cast<uint32_t>(__builtin_clz(live));
                    const uint32_t bit = 0x80000000u >> b;
                    live &= ~bit;
                    const uint32_t idx = (w << 5u) | b;
                    const uint32_t esp = kAddrEspPool + idx * 0x400u;
                    const uint32_t own = rdU32(rdram, esp + 0x108u);
                    if (own == otherPl) {
                        const uint32_t effData = rdU32(rdram, esp + 0x110u);
                        const int16_t  grp     = rdS16(rdram, esp + 0x23Au);
                        const uint16_t effNo   = rdU16(rdram, esp + 0x23Cu);
                        int8_t be = 0;
                        if (isScreenSpaceEffData(rdram, effData, grp, effNo, be)) {
                            maskAdd |= bit;
                            continue;
                        }
                    } else if (__builtin_expect(own == 0u && renderSlot == 0 && g_scrEspUnownLogCount < 12u, 0)) {
                        const uint32_t effData = rdU32(rdram, esp + 0x110u);
                        const int16_t  grp     = rdS16(rdram, esp + 0x23Au);
                        const uint16_t effNo   = rdU16(rdram, esp + 0x23Cu);
                        int8_t be = 0;
                        if (isScreenSpaceEffData(rdram, effData, grp, effNo, be)) {
                            ++g_scrEspUnownLogCount;
                            godhand::ps3::ttyLog(
                                "[GH-COOP][SCRESP] Unowned 2D esp[%u] grp=0x%X no=0x%X be=%d p114=0x%X vtbl=0x%X",
                                idx, static_cast<unsigned>(static_cast<uint16_t>(grp)),
                                static_cast<unsigned>(effNo), static_cast<int>(be),
                                rdU32(rdram, esp + 0x114u), rdU32(rdram, esp + 0xF0u));
                        }
                    }
                    // Pass 50: skip 3D world-space particles attached to a non-player model that is
                    // already completely far-faded out (+0x2B7 == 0) in this viewport!
                    const uint32_t parent = rdU32(rdram, esp + 0x114u);
                    if (parent != 0u && parent != g_p1 && parent != g_p2 &&
                        parent != g_p1Jacket && parent != g_p2Jacket &&
                        validRange(parent, 0x2B8u) && rdU8(rdram, parent + 0x2B7u) == 0u)
                    {
                        const uint32_t effData = rdU32(rdram, esp + 0x110u);
                        const int16_t  grp     = rdS16(rdram, esp + 0x23Au);
                        const uint16_t effNo   = rdU16(rdram, esp + 0x23Cu);
                        int8_t be = 0;
                        if (!isScreenSpaceEffData(rdram, effData, grp, effNo, be))
                            maskAdd |= bit;
                    }
                }
                if (maskAdd != 0u) {
                    added_[w] = maskAdd;
                    wrU32(rdram, kAddrEspHideMask2 + w * 4u, h2 | maskAdd);
                    any_ = true;
                }
            }
        }

        ~ScopedScreenEspMask() noexcept
        {
            if (!any_ || !rdram_)
                return;
            for (uint32_t w = 0u; w < 32u; ++w) {
                if (added_[w] != 0u) {
                    const uint32_t addr = kAddrEspHideMask2 + w * 4u;
                    wrU32(rdram_, addr, rdU32(rdram_, addr) & ~added_[w]);
                }
            }
        }

        ScopedScreenEspMask(const ScopedScreenEspMask &) = delete;
        ScopedScreenEspMask &operator=(const ScopedScreenEspMask &) = delete;
    };

    // Pass 64: Hide cMessage (0x3C23A4 -> +0x10 head) inside the NON-triggering player's split-screen
    // viewport during inline Door/NPC dialogues so the dialogue text appears ONLY on whoever triggered it!
    struct ScopedDialogueMask
    {
        uint8_t *rdram_     = nullptr;
        uint32_t msgAddr_   = 0u;
        uint32_t savedHead_ = 0u;
        bool     active_    = false;

        ScopedDialogueMask(uint8_t *rdram, int renderSlot, bool enable) noexcept
        {
            if (!enable || !rdram || !shouldMaskDialogueOnOtherHalf(rdram))
                return;
            if (renderSlot == dialogueOwnerSlot())
                return;
            const uint32_t msg = rdU32(rdram, kAddrMessagePtr);
            if (!validRange(msg, 0x14u))
                return;
            const uint32_t head = rdU32(rdram, msg + 0x10u);
            if (head == 0u)
                return;
            rdram_     = rdram;
            msgAddr_   = msg;
            savedHead_ = head;
            active_    = true;
            wrU32(rdram, msg + 0x10u, 0u);
        }

        ~ScopedDialogueMask() noexcept
        {
            if (active_ && rdram_ && msgAddr_ != 0u)
                wrU32(rdram_, msgAddr_ + 0x10u, savedHead_);
        }

        ScopedDialogueMask(const ScopedDialogueMask &) = delete;
        ScopedDialogueMask &operator=(const ScopedDialogueMask &) = delete;
    };

    // Pass 72: Techniques / God Reel / Shop 3D Preview Isolation
    //   In cSubScr Techniques (sid==1, func_00168560) and God Reel (sid==2, func_0016C260),
    //   the game clears 0x747A80 bit 0x00200000 so ALL pl00 objects (both P1 & P2) pass
    //   IsTargetVisibleOrForced (0x1004C8 -> 0x14B470). When both P1 & P2 stand near the
    //   preview camera they overlap on screen; meanwhile, if P2 was hidden/far-faded or
    //   P1 was still visible, P2 can be obscured or invisible.
    //   This RAII scope temporarily:
    //     1) Hides the NON-owning player (body + jacket +0x250 |= 0x2) during Trans, and
    //     2) Forces the OWNING player (body + jacket) unhidden (+0x250 &= ~0x00080002),
    //        fully opaque (+0x2B7/+0x2BC = 0xFF, +0x24C = 1.0f), with draw slot active,
    //   and restores all original bytes/flags immediately after Trans completes!
    struct ScopedSubScrPreviewIsolation
    {
        uint8_t *rdram_       = nullptr;
        uint32_t hideObj_[2]{};
        uint32_t hideFl_[2]{};
        uint32_t showObj_[2]{};
        uint32_t showFl_[2]{};
        uint8_t  showB7_[2]{};
        uint8_t  showBC_[2]{};
        float    showAlpha_[2]{};
        bool     active_      = false;

        ScopedSubScrPreviewIsolation(uint8_t *rdram, bool splitActive) noexcept
        {
            if (!rdram || splitActive || g_p1 == 0u || g_p2 == 0u)
                return;
            const uint32_t sub = rdU32(rdram, kAddrSubScrPtr);
            if (!validRange(sub, 0x54u) || rdS16(rdram, sub + 0x50u) == 0)
                return;
            const int32_t sid = rdS32(rdram, sub + 0x48u);
            // Only isolate 3D character preview sub-screens: Techniques (1), God Reel (2), Shop (7/8).
            if (sid != 1 && sid != 2 && sid != 7 && sid != 8)
                return;

            const int owner = (g_menuOwner == 1) ? 1 : 0;
            const uint32_t showPl  = (owner == 1) ? g_p2 : g_p1;
            const uint32_t showJkt = (owner == 1) ? g_p2Jacket : g_p1Jacket;
            const uint32_t hidePl  = (owner == 1) ? g_p1 : g_p2;
            const uint32_t hideJkt = (owner == 1) ? g_p1Jacket : g_p2Jacket;

            rdram_ = rdram;
            active_ = true;

            const uint32_t hideTargets[2] = {hidePl, hideJkt};
            for (int i = 0; i < 2; ++i) {
                const uint32_t o = hideTargets[i];
                if (o != 0u && validRange(o, 0x254u)) {
                    hideObj_[i] = o;
                    hideFl_[i]  = rdU32(rdram, o + 0x250u);
                    wrU32(rdram, o + 0x250u, hideFl_[i] | 0x00000002u);
                }
            }

            const uint32_t showTargets[2] = {showPl, showJkt};
            for (int i = 0; i < 2; ++i) {
                const uint32_t o = showTargets[i];
                if (o != 0u && validRange(o, 0x2C0u)) {
                    showObj_[i]   = o;
                    showFl_[i]    = rdU32(rdram, o + 0x250u);
                    showB7_[i]    = rdU8(rdram, o + 0x2B7u);
                    showBC_[i]    = rdU8(rdram, o + 0x2BCu);
                    showAlpha_[i] = rdF32(rdram, o + 0x24Cu);
                    // Clear hide (0x2), fade-out (0x10), and suspend-draw (0x8000) so the owner
                    // is always visible in the Techniques / God Reel / Shop preview.
                    wrU32(rdram, o + 0x250u, showFl_[i] & ~0x00008012u);
                    wrU8(rdram, o + 0x2B7u, 0xFFu);
                    wrU8(rdram, o + 0x2BCu, 0xFFu);
                    wrF32(rdram, o + 0x24Cu, 1.0f);
                }
            }
        }

        ~ScopedSubScrPreviewIsolation() noexcept
        {
            if (!active_ || !rdram_)
                return;
            for (int i = 0; i < 2; ++i) {
                if (hideObj_[i] != 0u)
                    wrU32(rdram_, hideObj_[i] + 0x250u, hideFl_[i]);
                if (showObj_[i] != 0u) {
                    wrU32(rdram_, showObj_[i] + 0x250u, showFl_[i]);
                    wrU8(rdram_, showObj_[i] + 0x2B7u, showB7_[i]);
                    wrU8(rdram_, showObj_[i] + 0x2BCu, showBC_[i]);
                    wrF32(rdram_, showObj_[i] + 0x24Cu, showAlpha_[i]);
                }
            }
        }

        ScopedSubScrPreviewIsolation(const ScopedSubScrPreviewIsolation &) = delete;
        ScopedSubScrPreviewIsolation &operator=(const ScopedSubScrPreviewIsolation &) = delete;
    };

    // -------------------------------------------------------------------------
    // Pass 40: Finalize cScenario_move (0x002C3678) even when it yielded inside
    //   cTaskManager_runTasksWithWait_0x2d5358 (0x2C37C8)! On resume, the codegen
    //   wrapper jumps directly into cScenario_move_0x2c3678_orig (ctx->pc != 0x2C3678),
    //   bypassing ps3_coop_on_scenario_move_around's epilogue. Calling this from BOTH
    //   the synchronous epilogue AND the top of ps3_coop_hook_camPostMove (0x30EFEC,
    //   immediately after cScenario_move @ 0x30EFE4) guarantees P1 & P2's 20-byte
    //   cSceAtManager cursor slices (0x005FEA60+0x60..+0x73) and unit+0x50 CUR_HIT
    //   shadows are captured on 100% of frames instead of <0.1%!
    // -------------------------------------------------------------------------
    static void finalizePendingScenarioSlot(uint8_t *rdram, bool restoreCam) noexcept
    {
        if (!rdram || (g_sceAtPendingSlot < 0 && g_scenBoundSlot < 0))
            return;
        const int slot = (g_sceAtPendingSlot == 0 || g_sceAtPendingSlot == 1)
                             ? g_sceAtPendingSlot
                             : g_scenBoundSlot;
        const bool didRunSceAt = (g_sceAtPendingSlot == 0 || g_sceAtPendingSlot == 1);
        g_sceAtPendingSlot     = -1;
        g_scenBoundSlot        = -1;
        g_inScenarioActCapture = false;
        g_scenActCaptureSlot   = -1;

        const bool rawEvtAfter  = isRawSoftOrFullEvent(rdram) || hasActiveMessage(rdram);
        const bool fullEvtAfter = isFullScreenEventActive(rdram);
        if (!g_scenFullEvtBefore && rawEvtAfter && (slot == 0 || slot == 1)) {
            g_lastEventSlot            = slot;
            g_lastEventTick            = g_aiParityCounter;
            g_pendingScenTriggerFrames = 0u;
            g_pendingScenTriggerSlot   = -1;
            if (isInlineSplitDialogue(rdram) && g_inlineDlgLogCount < 24u) {
                ++g_inlineDlgLogCount;
                godhand::ps3::ttyLog("[GH-COOP] Inline split-screen dialogue P%d (gfl=0x%08X sfl=0x%08X msg=%d)",
                                     slot + 1, rdU32(rdram, kAddrGameFlags), rdU32(rdram, kAddrSysFlags),
                                     hasActiveMessage(rdram) ? 1 : 0);
            }
        }
        if (didRunSceAt && !rawEvtAfter && (slot == 0 || slot == 1) && isLiveGameplayFrame(rdram)) {
            g_scenLastAltSlot  = slot;
            g_scenReplayNeeded = true;
            const uint32_t pl  = (slot == 1) ? g_p2 : g_p1;
            g_scenActPosValid[slot] = getObjPos(rdram, pl, g_scenActPos[slot][0],
                                                g_scenActPos[slot][1], g_scenActPos[slot][2]);
        } else {
            g_scenReplayNeeded = false;
            if (rawEvtAfter)
                clearScenarioActCache();
        }

        uint32_t hitCnt = 0u, edgeCnt = 0u, firstU = 0u, firstFl = 0u;
        uint8_t  firstTp = 0u, firstM3b = 0u;
        if (didRunSceAt)
            commitSceAtUnitsForSlot(rdram, slot, hitCnt, edgeCnt, firstU, firstTp, firstM3b, firstFl);

        if (validRange(kAddrObjVisMgr + 0x70u, 4u)) {
            if (didRunSceAt) {
                readVisSlice(rdram, g_visSlice[slot]);
                g_visPtrValid[slot] = true;

                if (g_visLogCount < 48u &&
                    (!g_lastVisLoggedValid[slot] ||
                     std::memcmp(g_lastVisLogged[slot], g_visSlice[slot], sizeof(g_visSlice[slot])) != 0))
                {
                    std::memcpy(g_lastVisLogged[slot], g_visSlice[slot], sizeof(g_visSlice[slot]));
                    g_lastVisLoggedValid[slot] = true;
                    ++g_visLogCount;
                    const uint32_t p68 = g_visSlice[slot][2];
                    const uint32_t m0  = (p68 != 0u && validRange(p68, 8u)) ? rdU32(rdram, p68) : 0u;
                    const uint32_t m1  = (p68 != 0u && validRange(p68, 8u)) ? rdU32(rdram, p68 + 4u) : 0u;
                    float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f, p2x = 0.0f, p2y = 0.0f, p2z = 0.0f;
                    (void)getObjPos(rdram, g_p1, p1x, p1y, p1z);
                    (void)getObjPos(rdram, g_p2, p2x, p2y, p2z);
                    godhand::ps3::ttyLog(
                        "[GH-COOP][VIS] P%d 60=0x%X 64=0x%X 68=0x%X(m=%08X:%08X) 6C=0x%X 70=0x%X "
                        "hits=%u edges=%u u=0x%X(tp=%u m3b=0x%02X fl=0x%08X) p1=(%.1f,%.1f) p2=(%.1f,%.1f)",
                        slot + 1, g_visSlice[slot][0], g_visSlice[slot][1] & 0xFFu, p68, m0, m1,
                        g_visSlice[slot][3], g_visSlice[slot][4], hitCnt, edgeCnt,
                        firstU, static_cast<unsigned>(firstTp), static_cast<unsigned>(firstM3b), firstFl,
                        p1x, p1z, p2x, p2z);
                }
            }
            if (!fullEvtAfter) {
                if (g_visPtrValid[0])
                    writeVisSlice(rdram, g_visSlice[0]);
                else
                    zeroVisSlice(rdram);
            } else if (g_lastEventSlot == 1 && g_visPtrValid[1]) {
                writeVisSlice(rdram, g_visSlice[1]);
            }
        }
        if (fullEvtAfter)
            ensureSoftEventCamForTriggerSlot(rdram);
        const uint8_t prevCostSlot = (slot == 0 || slot == 1) ? g_prof[slot].costumeNo : 0u;
        bindFullContext(rdram, 0, true, restoreCam);
        if (slot == 1 && g_prof[1].initialized && g_prof[1].costumeNo != prevCostSlot) {
            if (g_prof[1].costumeNo > 7u)
                g_prof[1].costumeNo = 0u;
            g_prof[1].prevCostumeNo = g_prof[1].costumeNo;
            saveSidecar();
            godhand::ps3::ttyLog("[GH-COOP] P2 changed character via NPC -> %s (cost=%u, P1=%s)",
                                 costumeName(g_prof[1].costumeNo),
                                 static_cast<unsigned>(g_prof[1].costumeNo),
                                 costumeName(g_prof[0].costumeNo));
            godhand::ps3::flushTtyLogs();
        }
    }

    static void handleMcLoadDetected(uint8_t *rdram) noexcept
    {
        // A Memory Card load just overwrote cCoreSave in-place (s24 & 0x2).
        // Refresh P1 directly from the newly loaded save without writing stale P1/P2 over it!
        ps3_coop_slingshot_reset(rdram);
        ensureEverythingUnlocked(rdram);
        g_boundSlot = 0;
        captureProfileFromRam(rdram, 0, false);
        g_prof[1].initialized = false;
        g_hasCheckpointP2     = false;
        resetTrackedUpgradeCaps();
        resetPass65TransientState();
        g_menuOwner = 0;
        godhand::ps3::ttyLog("[GH-COOP][MC] Detected Memory Card load -> refreshed P1 & queued fresh P2 sync");
    }

    static void finalizePendingSubScrYield(uint8_t *rdram) noexcept
    {
        if (!rdram || !g_subScrYielded)
            return;
        g_subScrYielded = false;
        const int owner = g_subScrYieldOwner;
        const uint32_t sub = g_subScrYieldSub;
        const int32_t sid = validRange(sub, 0x54u) ? rdS32(rdram, sub + 0x48u) : -1;
        if ((rdU32(rdram, kAddrSysState24) & 0x00000002u) != 0u) {
            handleMcLoadDetected(rdram);
            return;
        }
        if (sid != 3 && sid != 5) {
            captureProfileFromRam(rdram, owner, true);
            syncSharedUpgradeCaps(rdram);
            if (owner == 1)
                syncLoadoutToCheckpointP2();
        }
        const bool stillOpen = validRange(sub, 0x54u) && rdS16(rdram, sub + 0x50u) != 0;
        if (!stillOpen) {
            saveSidecar();
            g_menuOwner = 0;
        }
        bindFullContext(rdram, 0, true, true);
    }

    static void finalizePendingDoorExec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
    {
        if (!rdram || !g_doorExecPending)
            return;
        const uint32_t door       = g_doorExecDoor;
        const bool     isSameRoom = g_doorExecSameRoom;
        const int8_t   doorSub    = g_doorExecSub;
        const float    p1x0       = g_doorExecP1Pos0[0];
        const float    p1y0       = g_doorExecP1Pos0[1];
        const float    p1z0       = g_doorExecP1Pos0[2];
        const int      prevAct    = g_doorExecPrevAct;
        const bool     armed      = g_doorExecWarpArmed;
        g_doorExecPending         = false;
        g_doorExecWarpArmed       = false;
        if (armed)
            g_inSameRoomDoorWarp = false;

        if (isSameRoom && doorSub == 0 && ctx && runtime && g_p1 != 0u && g_p2 != 0u) {
            float p1x1 = 0.0f, p1y1 = 0.0f, p1z1 = 0.0f;
            if (getObjPos(rdram, g_p1, p1x1, p1y1, p1z1)) {
                const float dx = p1x1 - p1x0;
                const float dy = p1y1 - p1y0;
                const float dz = p1z1 - p1z0;
                const bool warped = (validRange(door, 0x3Cu) && rdS8(rdram, door + 0x38u) != 0) ||
                                    (dx * dx + dy * dy + dz * dz > 1.0f);
                if (warped) {
                    const float yaw = validRange(door, 0x14u) ? rdF32(rdram, door + 0x10u) : 0.0f;
                    placePlayerBeside(rdram, ctx, runtime, g_p2, p1x1, p1y1, p1z1, yaw, 0.85f, true);
                    bindProfile(rdram, 1);
                    bindPlayerPtrs(rdram, 1);
                    bindActionBtn(rdram, 1);
                    callGuest(rdram, ctx, runtime, kFnPlReset, g_p2);
                    bindPlayerPtrs(rdram, 0);
                    bindActionBtn(rdram, 0);
                    bindProfile(rdram, 0);
                    reviveDeadPlayersInPlace(rdram, ctx, runtime, "same-room teleport");
                    syncSharedUpgradeCaps(rdram);
                    resetVisPtrShadows();
                    syncP2CameraToPlayer(rdram, ctx, runtime);
                    float p2x1 = 0.0f, p2y1 = 0.0f, p2z1 = 0.0f;
                    (void)getObjPos(rdram, g_p2, p2x1, p2y1, p2z1);
                    godhand::ps3::ttyLog(
                        "[GH-COOP] Same-room warp door=0x%08X p1=(%.2f,%.2f,%.2f) p2=(%.2f,%.2f,%.2f)",
                        door, p1x1, p1y1, p1z1, p2x1, p2y1, p2z1);
                }
            }
        }
        bindActionBtn(rdram, prevAct);
    }

    static void replayOtherPlayerScenarioPrompts(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
    {
        if (!g_scenReplayNeeded || !rdram || !ctx || !runtime)
            return;
        g_scenReplayNeeded = false;
        if (g_p1 == 0u || g_p2 == 0u || !g_actBtnInit)
            return;
        if (g_dead[0] || g_dying[0] || g_dead[1] || g_dying[1])
            return;
        if (!isLiveGameplayFrame(rdram) || isRawSoftOrFullEvent(rdram) || isRoulettePendingOrOpen(rdram))
            return;
        if (g_scenLastAltSlot != 0 && g_scenLastAltSlot != 1)
            return;
        const int other = g_scenLastAltSlot ^ 1;
        const uint32_t cnt = g_scenActCount[other];
        if (cnt == 0u)
            return;

        const uint32_t otherPl = (other == 1) ? g_p2 : g_p1;
        float ox = 0.0f, oy = 0.0f, oz = 0.0f;
        if (!g_scenActPosValid[other] || !getObjPos(rdram, otherPl, ox, oy, oz)) {
            g_scenActCount[other] = 0u;
            return;
        }
        const float dx = ox - g_scenActPos[other][0];
        const float dy = oy - g_scenActPos[other][1];
        const float dz = oz - g_scenActPos[other][2];
        if (dx * dx + dy * dy + dz * dz > 0.64f) {
            // Player warped or dashed far from last scenario sample: drop stale prompt immediately.
            g_scenActCount[other] = 0u;
            return;
        }

        const int prevAct = g_boundActSlot;
        bindPlayerPtrs(rdram, other);
        bindActionBtn(rdram, other);
        for (uint32_t i = 0u; i < cnt; ++i) {
            const ScenActBtnRec &r = g_scenActCache[other][i];
            if (r.mgr != kAddrActionBtnMgr || r.type == 3u)
                continue;
            // Verified at 0x002C1948: type==2 door/NPC prompts pass cSceAtUnit* (~0x80 B) in objArg,
            // NOT a cGameObj*! Never read objArg+0x250 on cSceAtUnit* (it hit adjacent units' active
            // bit 31 and dropped 100% of door/NPC replays, causing 15 Hz prompt flicker!).
            if (r.type == 2u) {
                if (!isActiveSceAtUnit(rdram, r.objArg))
                    continue;
            }
            (void)callGuest7(rdram, ctx, runtime, kFnActionBtnSet,
                             r.mgr, r.prio, r.icon, r.param, r.cbFn, r.objArg, r.type);
            if (g_scenReplayLogCount < 8u) {
                ++g_scenReplayLogCount;
                godhand::ps3::ttyLog("[GH-COOP][ACTBTN] Replayed P%d scenario prompt (type=%u icon=0x%X obj=0x%08X)",
                                     other + 1, r.type, r.icon, r.objArg);
            }
        }
        bindPlayerPtrs(rdram, 0);
        bindActionBtn(rdram, prevAct);
    }

    // -------------------------------------------------------------------------
    // Pass 65: Deferred Teleport / Cutscene / Soft-Event / Barrier Regroup Engine
    // -------------------------------------------------------------------------
    static void hidePlayerForCutscene(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                      uint32_t pl, uint32_t jkt, int slot) noexcept
    {
        if (!rdram || pl == 0u || !validRange(pl, 0x1660u))
            return;
        wrU32(rdram, pl + 0x250u, rdU32(rdram, pl + 0x250u) | 0x00008002u);
        if (jkt != 0u && validRange(jkt, 0x254u))
            wrU32(rdram, jkt + 0x250u, rdU32(rdram, jkt + 0x250u) | 0x00008002u);
        const uint32_t signObj = rdU32(rdram, pl + 0x6A8u);
        if (signObj != 0u && validRange(signObj, 0x254u))
            wrU32(rdram, signObj + 0x250u, rdU32(rdram, signObj + 0x250u) | 0x00008002u);
        if (ctx && runtime && rdU32(rdram, pl + 0x165Cu) != 0u && g_actBtnInit) {
            const int prevAct = g_boundActSlot;
            bindPlayerPtrs(rdram, slot);
            bindActionBtn(rdram, slot);
            callGuest(rdram, ctx, runtime, kFnPlClearRouletteLink, pl);
            bindPlayerPtrs(rdram, 0);
            bindActionBtn(rdram, prevAct);
        }
    }

    static inline uint32_t scaleCoopFrames30(const uint8_t *rdram, uint32_t framesAt30) noexcept
    {
        return (rdram && rdram[kAddrFrameDivider] == 1u) ? (framesAt30 * 2u) : framesAt30;
    }

    static inline uint32_t getLiveChihuahuaObj(const uint8_t *rdram) noexcept
    {
        if (!rdram || !validRange(kAddrChihuahuaPtr, 4u))
            return 0u;
        const uint32_t dog = rdU32(rdram, kAddrChihuahuaPtr);
        if (dog == 0u || !validRange(dog, 0x14B8u))
            return 0u;
        if (rdU16(rdram, dog + 0x2FEu) != 0x0103u || (rdU32(rdram, dog + 0x250u) & 0x80000000u) != 0u)
            return 0u;
        return dog;
    }

    static inline bool isChihuahuaObjActive(const uint8_t *rdram, uint32_t dog) noexcept
    {
        return (dog != 0u) && ((rdU32(rdram, dog + 0x14B0u) & 1u) != 0u);
    }

    static void revertPlayerFromChihuahua(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                          int slot, uint32_t dogObj, bool deactivateDog, const char *reason) noexcept
    {
        const uint32_t pl = (slot == 1) ? g_p2 : g_p1;
        if (!rdram || !ctx || !runtime || pl == 0u || !validRange(pl, 0x15F8u))
            return;
        const int prevSlot = g_boundSlot;
        const int prevAct  = g_boundActSlot;
        // func_0012C540 null-checks *(uint32_t *)0x00586A88 (0x12C680) before calling FollowObj_snapToPlayer,
        // so temporarily clearing it reverts an overtaken/orphaned player cleanly without turning off the
        // partner's active singleton chihuahua.
        if (!deactivateDog)
            wrU32(rdram, kAddrChihuahuaPtr, 0u);
        bindFullContext(rdram, slot, true, false);
        callGuest(rdram, ctx, runtime, kFnPlSetChihuahua, pl, 0u);
        if (!deactivateDog)
            wrU32(rdram, kAddrChihuahuaPtr, dogObj);
        else
            g_chihuahuaOwnerSlot = -1;
        bindFullContext(rdram, (prevSlot == 1) ? 1 : 0, true, false);
        bindActionBtn(rdram, prevAct);
        godhand::ps3::ttyLog("[GH-COOP][PUPPY] Reverted P%d to human (deactivateDog=%d reason=%s)",
                             slot + 1, deactivateDog ? 1 : 0, reason);
        godhand::ps3::flushTtyLogs();
    }

    static int chooseBarrierAnchorSlot(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                       float p1x, float p1y, float p1z,
                                       float p2x, float p2y, float p2z, int fallbackSlot,
                                       int &outLos0, int &outLos1) noexcept;
    static void reanchorRecentNullCheckpoint(uint8_t *rdram, int anchorSlot, uint32_t anchorPl) noexcept;

    static void keepP1InsideArenaBesideP2(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
    {
        float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f, p2x = 0.0f, p2y = 0.0f, p2z = 0.0f;
        if (!g_dead[0] && !g_dying[0] && getObjPos(rdram, g_p1, p1x, p1y, p1z) &&
            getObjPos(rdram, g_p2, p2x, p2y, p2z))
        {
            const float dx = p1x - p2x, dy = p1y - p2y, dz = p1z - p2z;
            if (dx * dx + dy * dy + dz * dz < 0.25f) {
                const float p2Yaw = validRange(g_p2, 0x108u) ? rdF32(rdram, g_p2 + 0x104u) : 0.0f;
                const int prevAct = g_boundActSlot;
                placePlayerBeside(rdram, ctx, runtime, g_p1, p2x, p2y, p2z, p2Yaw, -0.95f, true);
                bindPlayerPtrs(rdram, 0);
                bindActionBtn(rdram, 0);
                callGuest(rdram, ctx, runtime, kFnPlReset, g_p1);
                bindPlayerPtrs(rdram, 0);
                bindActionBtn(rdram, prevAct);
                resetVisPtrShadows();
            }
        }
        reanchorRecentNullCheckpoint(rdram, 1, g_p2);
    }

    // Pass 69/70: Defer P1's post-cutscene local restore by 10 live frames at 30 FPS (20 at 60 FPS)
    // instead of snapping synchronously inside finalizeCEventEnd/finalizeSoftEvtEnd. Boss intro cutscenes
    // (e.g., r301 Five Dwarves func_00799850 -> Event 0x3B) call setCheckPoint(mgr, 0, NULL, NULL) and
    // lock the arena gate right after returning; others (e.g., r501 BossControlTask, r408, r304, r206)
    // lock the barrier BEFORE/DURING the cutscene. Cancel the restore if a barrier locked before, during,
    // or shortly after the event, OR if prePos is now walled off from live enemies visible to P2.
    static bool queueRestoreP1AfterLocalP2Event(
        uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
        const float prePos[2][3], const float preYaw[2], int triggerSlot,
        bool barrierLockedForEvt, float p1x, float p1y, float p1z, float d0, float d1, const char *tag) noexcept
    {
        const uint32_t deferFrames = scaleCoopFrames30(rdram, 10u);
        if (g_pendingP1Restore.active) {
            if (barrierLockedForEvt) {
                g_pendingP1Restore     = PendingP1RestoreState{};
                g_pendingRegroupFrames = 0u;
                keepP1InsideArenaBesideP2(rdram, ctx, runtime);
                godhand::ps3::ttyLog(
                    "[GH-COOP][%s] Kept P1 inside arena beside P2 (barrier locked before/during chained event)",
                    tag);
                godhand::ps3::flushTtyLogs();
                return true;
            }
            g_pendingP1Restore.framesLeft = deferFrames;
            g_pendingRegroupFrames        = 0u;
            return true;
        }
        if (triggerSlot != 1)
            return false;
        const float d0ToPreP2 = std::sqrt((p1x - prePos[1][0]) * (p1x - prePos[1][0]) +
                                          (p1y - prePos[1][1]) * (p1y - prePos[1][1]) +
                                          (p1z - prePos[1][2]) * (p1z - prePos[1][2]));
        const float preSep    = std::sqrt((prePos[0][0] - prePos[1][0]) * (prePos[0][0] - prePos[1][0]) +
                                          (prePos[0][1] - prePos[1][1]) * (prePos[0][1] - prePos[1][1]) +
                                          (prePos[0][2] - prePos[1][2]) * (prePos[0][2] - prePos[1][2]));
        if (!(d0 > 4.0f && d0ToPreP2 < 8.0f && preSep > 6.0f && d1 < 4.0f))
            return false;

        if (barrierLockedForEvt) {
            g_pendingRegroupFrames = 0u;
            keepP1InsideArenaBesideP2(rdram, ctx, runtime);
            godhand::ps3::ttyLog(
                "[GH-COOP][%s] Kept P1 inside arena beside P2 (barrier locked before/during event; d0=%.1fm)",
                tag, d0);
            godhand::ps3::flushTtyLogs();
            return true;
        }

        g_pendingP1Restore.active     = true;
        g_pendingP1Restore.framesLeft = deferFrames;
        g_pendingP1Restore.prePos[0]  = prePos[0][0];
        g_pendingP1Restore.prePos[1]  = prePos[0][1];
        g_pendingP1Restore.prePos[2]  = prePos[0][2];
        g_pendingP1Restore.preYaw     = preYaw[0];
        g_pendingP1Restore.exitPos[0] = p1x;
        g_pendingP1Restore.exitPos[1] = p1y;
        g_pendingP1Restore.exitPos[2] = p1z;
        g_pendingP1Restore.exitYaw    = validRange(g_p1, 0x108u) ? rdF32(rdram, g_p1 + 0x104u) : preYaw[1];
        g_pendingP1Restore.d0         = d0;
        g_pendingP1Restore.d0ToPreP2  = d0ToPreP2;
        g_pendingP1Restore.tag        = tag;
        g_pendingRegroupFrames        = 0u;
        return true;
    }

    static void executeDeferredP1Restore(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
    {
        const PendingP1RestoreState req = g_pendingP1Restore;
        g_pendingP1Restore = PendingP1RestoreState{};

        // Pass 70: Live geometric guard (also covers unhooked barriers and delayed lockouts) —
        // refuse to yank P1 back behind a wall when P2 has unobstructed LOS to live enemies and prePos does not.
        float p2CurX = 0.0f, p2CurY = 0.0f, p2CurZ = 0.0f;
        if (!g_dead[1] && !g_dying[1] && getObjPos(rdram, g_p2, p2CurX, p2CurY, p2CurZ)) {
            float hx = 0.0f, hy = 0.0f, hz = 0.0f;
            const bool walledOff = callGuestChkLine(rdram, ctx, runtime,
                                                    p2CurX, p2CurY + 0.7f, p2CurZ,
                                                    req.prePos[0], req.prePos[1] + 0.7f, req.prePos[2],
                                                    0x7u, hx, hy, hz);
            if (walledOff) {
                int losPre = 0, losP2 = 0;
                if (chooseBarrierAnchorSlot(rdram, ctx, runtime,
                                            req.prePos[0], req.prePos[1], req.prePos[2],
                                            p2CurX, p2CurY, p2CurZ, -1, losPre, losP2) == 1)
                {
                    keepP1InsideArenaBesideP2(rdram, ctx, runtime);
                    godhand::ps3::ttyLog(
                        "[GH-COOP][%s] Kept P1 inside arena beside P2 (prePos walled off from active enemies los=%d/%d)",
                        req.tag, losPre, losP2);
                    godhand::ps3::flushTtyLogs();
                    return;
                }
            }
        }

        const int prevAct = g_boundActSlot;
        if (!g_dead[0] && !g_dying[0]) {
            placePlayerBeside(rdram, ctx, runtime, g_p1,
                              req.prePos[0], req.prePos[1], req.prePos[2], req.preYaw, 0.0f, true);
            bindPlayerPtrs(rdram, 0);
            bindActionBtn(rdram, 0);
            callGuest(rdram, ctx, runtime, kFnPlReset, g_p1);
        }
        bool movedP2 = false;
        if (!g_dead[1] && !g_dying[1] && req.d0ToPreP2 > 0.75f) {
            float p2x = 0.0f, p2y = 0.0f, p2z = 0.0f;
            if (getObjPos(rdram, g_p2, p2x, p2y, p2z)) {
                const float dx = req.exitPos[0] - p2x;
                const float dy = req.exitPos[1] - p2y;
                const float dz = req.exitPos[2] - p2z;
                if (dx * dx + dy * dy + dz * dz < 64.0f) {
                    placePlayerBeside(rdram, ctx, runtime, g_p2,
                                      req.exitPos[0], req.exitPos[1], req.exitPos[2], req.exitYaw, 0.0f, true);
                    bindPlayerPtrs(rdram, 1);
                    bindActionBtn(rdram, 1);
                    callGuest(rdram, ctx, runtime, kFnPlReset, g_p2);
                    movedP2 = true;
                }
            }
        }
        bindPlayerPtrs(rdram, 0);
        bindActionBtn(rdram, prevAct);
        resetVisPtrShadows();
        if (movedP2)
            syncP2CameraToPlayer(rdram, ctx, runtime);
        g_pendingRegroupFrames      = 0u;
        g_lastP2RestoreValid        = true;
        g_lastP2RestoreTick         = g_aiParityCounter;
        godhand::ps3::ttyLog(
            "[GH-COOP][%s] Restored P1 to (%.1f,%.1f,%.1f) after P2-triggered local event "
            "(exit=%.1f,%.1f,%.1f d0=%.1fm d0ToP2=%.1fm movedP2=%d)",
            req.tag, req.prePos[0], req.prePos[1], req.prePos[2],
            req.exitPos[0], req.exitPos[1], req.exitPos[2], req.d0, req.d0ToPreP2, movedP2 ? 1 : 0);
        godhand::ps3::flushTtyLogs();
    }

    static void reanchorRecentNullCheckpoint(uint8_t *rdram, int anchorSlot, uint32_t anchorPl) noexcept
    {
        if (!rdram || g_lastNullCpMgr == 0u || g_lastNullCpSlot == anchorSlot)
            return;
        const uint16_t curRoom = rdU16(rdram, kAddrCurRoomId);
        const uint32_t maxLiveTicks = scaleCoopFrames30(rdram, 300u); // ~10s of live gameplay (cutscene-immune)
        if (curRoom != g_lastNullCpRoom || (g_liveGameplayTick - g_lastNullCpLiveTick) > maxLiveTicks)
            return;
        const uint32_t mgrPos = g_lastNullCpMgr + kCheckPointMgrPosOff;
        if (!validRange(kAddrCheckPointPos, 0x18u) || !validRange(mgrPos, 0x18u) || !validRange(anchorPl, 0x10Cu))
            return;
        if (rdU32(rdram, mgrPos + 0u) != g_lastNullCpPosBits[0] ||
            rdU32(rdram, mgrPos + 4u) != g_lastNullCpPosBits[1] ||
            rdU32(rdram, mgrPos + 8u) != g_lastNullCpPosBits[2])
            return;
        float ax = 0.0f, ay = 0.0f, az = 0.0f;
        if (!getObjPos(rdram, anchorPl, ax, ay, az))
            return;
        const float rx = rdF32(rdram, anchorPl + 0x100u);
        const float ry = rdF32(rdram, anchorPl + 0x104u);
        const float rz = rdF32(rdram, anchorPl + 0x108u);
        const float vals[6] = {ax, ay, az, rx, ry, rz};
        for (uint32_t i = 0u; i < 6u; ++i) {
            wrF32(rdram, kAddrCheckPointPos + i * 4u, vals[i]);
            wrF32(rdram, mgrPos + i * 4u, vals[i]);
        }
        g_lastNullCpSlot       = anchorSlot;
        g_lastNullCpPosBits[0] = rdU32(rdram, mgrPos + 0u);
        g_lastNullCpPosBits[1] = rdU32(rdram, mgrPos + 4u);
        g_lastNullCpPosBits[2] = rdU32(rdram, mgrPos + 8u);
        godhand::ps3::ttyLog(
            "[GH-COOP][CHKPT] Re-anchored recent checkpoint pos to P%d inside arena (%.1f,%.1f,%.1f room=0x%04X)",
            anchorSlot + 1, ax, ay, az, static_cast<unsigned>(curRoom));
        godhand::ps3::flushTtyLogs();
    }

    static void finalizeCEventEnd(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
    {
        if (!rdram || !g_cEventEndPending)
            return;
        g_cEventEndPending = false;
        g_eventHiddenP2    = false;
        const bool barrierLocked = g_barrierLockedDuringCEvent;
        g_barrierLockedDuringCEvent = false;
        if (!g_coopActive.load(std::memory_order_relaxed) || g_p1 == 0u || g_p2 == 0u) {
            g_preCEventValid = false;
            return;
        }
        if (!g_dead[0] && !g_dying[0])
            clearPlayerSuspendAndSolidDisable(rdram, g_p1, g_p1Jacket, 0, "cEventEnd");
        if (!g_dead[1] && !g_dying[1]) {
            clearPlayerSuspendAndSolidDisable(rdram, g_p2, g_p2Jacket, 1, "cEventEnd");
            if (validRange(g_p2, 0x550u))
                wrF32(rdram, g_p2 + 0x54Cu, 60.0f); // match retail P1 60-frame post-cutscene i-frames
        }
        // Restore P1 if a P2-triggered local cutscene left gpPlayer at P2's marker;
        // otherwise arm regroup only if the cutscene genuinely relocated one player > 4.0m.
        if (g_preCEventValid) {
            float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f;
            float p2x = 0.0f, p2y = 0.0f, p2z = 0.0f;
            if (getObjPos(rdram, g_p1, p1x, p1y, p1z) && getObjPos(rdram, g_p2, p2x, p2y, p2z)) {
                const float d0 = std::sqrt((p1x - g_preCEventPos[0][0]) * (p1x - g_preCEventPos[0][0]) +
                                           (p1y - g_preCEventPos[0][1]) * (p1y - g_preCEventPos[0][1]) +
                                           (p1z - g_preCEventPos[0][2]) * (p1z - g_preCEventPos[0][2]));
                const float d1 = std::sqrt((p2x - g_preCEventPos[1][0]) * (p2x - g_preCEventPos[1][0]) +
                                           (p2y - g_preCEventPos[1][1]) * (p2y - g_preCEventPos[1][1]) +
                                           (p2z - g_preCEventPos[1][2]) * (p2z - g_preCEventPos[1][2]));
                g_lastEventTick = g_aiParityCounter;
                if (!queueRestoreP1AfterLocalP2Event(rdram, ctx, runtime, g_preCEventPos, g_preCEventYaw,
                                                     g_preCEventTriggerSlot, barrierLocked,
                                                     p1x, p1y, p1z, d0, d1, "CEVENT"))
                {
                    if (d0 > 4.0f && d0 >= d1 + 1.5f) {
                        g_pendingRegroupSlot   = 0;
                        g_pendingRegroupReason = "cEvent";
                        g_pendingRegroupFrames = std::max<uint32_t>(g_pendingRegroupFrames, 12u);
                    } else if (d1 > 4.0f && d1 >= d0 + 1.5f) {
                        g_pendingRegroupSlot   = 1;
                        g_pendingRegroupReason = "cEvent";
                        g_pendingRegroupFrames = std::max<uint32_t>(g_pendingRegroupFrames, 12u);
                    }
                }
            }
        }
        g_preCEventValid     = false;
        g_pendingEventRevive = true;
        (void)ctx;
        (void)runtime;
    }

    static void finalizeSoftEvtEnd(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
    {
        if (!rdram || !g_softEvtEndPending)
            return;
        g_softEvtEndPending = false;
        const bool barrierLocked = g_barrierLockedDuringSoftEvt;
        g_barrierLockedDuringSoftEvt = false;
        const uint32_t endedType = g_softEvtEndType;
        if (g_softEvtSuspendedSlot == 0 || g_softEvtSuspendedSlot == 1) {
            const int s = g_softEvtSuspendedSlot;
            g_softEvtSuspendedSlot = -1;
            if (!g_dead[s] && !g_dying[s]) {
                const uint32_t pl  = (s == 1) ? g_p2 : g_p1;
                const uint32_t jkt = (s == 1) ? g_p2Jacket : g_p1Jacket;
                clearPlayerSuspendAndSolidDisable(rdram, pl, jkt, s, "softEvtEnd");
            }
        }
        if (g_preSoftEvtValid && endedType != 2u && endedType != 5u &&
            g_coopActive.load(std::memory_order_relaxed) && g_p1 != 0u && g_p2 != 0u)
        {
            float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f;
            float p2x = 0.0f, p2y = 0.0f, p2z = 0.0f;
            if (getObjPos(rdram, g_p1, p1x, p1y, p1z) && getObjPos(rdram, g_p2, p2x, p2y, p2z)) {
                const float d0 = std::sqrt((p1x - g_preSoftEvtPos[0][0]) * (p1x - g_preSoftEvtPos[0][0]) +
                                           (p1y - g_preSoftEvtPos[0][1]) * (p1y - g_preSoftEvtPos[0][1]) +
                                           (p1z - g_preSoftEvtPos[0][2]) * (p1z - g_preSoftEvtPos[0][2]));
                const float d1 = std::sqrt((p2x - g_preSoftEvtPos[1][0]) * (p2x - g_preSoftEvtPos[1][0]) +
                                           (p2y - g_preSoftEvtPos[1][1]) * (p2y - g_preSoftEvtPos[1][1]) +
                                           (p2z - g_preSoftEvtPos[1][2]) * (p2z - g_preSoftEvtPos[1][2]));
                g_lastEventTick = g_aiParityCounter;
                if (!queueRestoreP1AfterLocalP2Event(rdram, ctx, runtime, g_preSoftEvtPos, g_preSoftEvtYaw,
                                                     g_preSoftEvtTriggerSlot, barrierLocked,
                                                     p1x, p1y, p1z, d0, d1, "SOFTEVT"))
                {
                    if (d0 > 4.0f && d0 > d1 + 2.0f) {
                        g_pendingRegroupSlot   = 0;
                        g_pendingRegroupReason = "softEvt";
                        g_pendingRegroupFrames = std::max<uint32_t>(g_pendingRegroupFrames, 10u);
                    } else if (d1 > 4.0f && d1 > d0 + 2.0f) {
                        g_pendingRegroupSlot   = 1;
                        g_pendingRegroupReason = "softEvt";
                        g_pendingRegroupFrames = std::max<uint32_t>(g_pendingRegroupFrames, 10u);
                    }
                }
            }
        }
        g_preSoftEvtValid = false;
        (void)ctx;
        (void)runtime;
    }

    static int chooseBarrierAnchorSlot(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                       float p1x, float p1y, float p1z,
                                       float p2x, float p2y, float p2z, int fallbackSlot,
                                       int &outLos0, int &outLos1) noexcept
    {
        outLos0 = 0;
        outLos1 = 0;
        // When an arena gate/bar closes between P1 and P2, find which alive player has clear
        // line-of-sight to active alive enemies (the player actually inside the locked boss/battle arena!).
        const uint32_t vec = rdU32(rdram, kAddrObjVecPtr);
        if (!validRange(vec, 12u))
            return fallbackSlot;
        const uint32_t begin = rdU32(rdram, vec + 4u);
        const uint32_t end   = rdU32(rdram, vec + 8u);
        if (begin == 0u || end <= begin || !validRange(begin, end - begin))
            return fallbackSlot;

        int checked = 0;
        for (uint32_t it = begin; it < end && checked < 16; it += 4u) {
            const uint32_t obj = rdU32(rdram, it);
            if (!validRange(obj, 0x550u))
                continue;
            const uint32_t fl = rdU32(rdram, obj + 0x250u);
            if ((fl & 0x80008002u) != 0u)
                continue;
            const uint16_t oid = rdU16(rdram, obj + 0x2FEu);
            if ((oid & 0xFF00u) != 0x0200u || rdS16(rdram, obj + 0x54Au) <= 0)
                continue;
            float ex = 0.0f, ey = 0.0f, ez = 0.0f;
            if (!getObjPos(rdram, obj, ex, ey, ez))
                continue;
            const float d1sq = (ex - p1x) * (ex - p1x) + (ey - p1y) * (ey - p1y) + (ez - p1z) * (ez - p1z);
            const float d2sq = (ex - p2x) * (ex - p2x) + (ey - p2y) * (ey - p2y) + (ez - p2z) * (ez - p2z);
            if (d1sq > 1600.0f && d2sq > 1600.0f)
                continue;
            ++checked;
            float hx = 0.0f, hy = 0.0f, hz = 0.0f;
            if (!callGuestChkLine(rdram, ctx, runtime, p1x, p1y + 0.7f, p1z, ex, ey + 0.7f, ez, 0x7u, hx, hy, hz))
                ++outLos0;
            if (!callGuestChkLine(rdram, ctx, runtime, p2x, p2y + 0.7f, p2z, ex, ey + 0.7f, ez, 0x7u, hx, hy, hz))
                ++outLos1;
        }
        if (outLos0 > 0 && outLos1 == 0)
            return 0;
        if (outLos1 > 0 && outLos0 == 0)
            return 1;
        return fallbackSlot;
    }

    static void processPendingRegroupAndBarriers(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
    {
        if (!rdram || !ctx || !runtime || !g_coopActive.load(std::memory_order_relaxed) ||
            g_p1 == 0u || g_p2 == 0u || g_inSameRoomDoorWarp)
        {
            return;
        }
        if (!isLiveGameplayFrame(rdram) || isRoulettePendingOrOpen(rdram))
            return;
        ++g_liveGameplayTick;

        if (g_pendingEventRevive) {
            g_pendingEventRevive = false;
            if (g_dead[0] || g_dead[1] || g_dying[0] || g_dying[1])
                reviveDeadPlayersInPlace(rdram, ctx, runtime, "event");
        }

        if (g_pendingP1Restore.active) {
            if (g_pendingP1Restore.framesLeft > 0u)
                --g_pendingP1Restore.framesLeft;
            if (g_pendingP1Restore.framesLeft == 0u)
                executeDeferredP1Restore(rdram, ctx, runtime);
            return;
        }

        if (g_pendingRegroupFrames == 0u && g_pendingBarrierCheckFrames == 0u)
            return;

        const bool p1Alive = !g_dead[0] && !g_dying[0];
        const bool p2Alive = !g_dead[1] && !g_dying[1];
        if (!p1Alive || !p2Alive) {
            if (g_pendingRegroupFrames > 0u)
                --g_pendingRegroupFrames;
            if (g_pendingBarrierCheckFrames > 0u)
                --g_pendingBarrierCheckFrames;
            if (g_barrierLosProofFrames > 0u)
                --g_barrierLosProofFrames;
            return;
        }

        // Never interrupt CannonGameMode (pl+0x2F4 == 6)
        if (rdU8(rdram, g_p1 + 0x2F4u) == 6u || rdU8(rdram, g_p2 + 0x2F4u) == 6u) {
            g_pendingRegroupFrames      = 0u;
            g_pendingBarrierCheckFrames = 0u;
            g_barrierLosProofFrames     = 0u;
            return;
        }

        float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f;
        float p2x = 0.0f, p2y = 0.0f, p2z = 0.0f;
        if (!getObjPos(rdram, g_p1, p1x, p1y, p1z) || !getObjPos(rdram, g_p2, p2x, p2y, p2z))
            return;

        const float dx = p2x - p1x;
        const float dy = p2y - p1y;
        const float dz = p2z - p1z;
        const float distSq = dx * dx + dy * dy + dz * dz;

        bool doWarp = false;
        bool isBarrierRescue = false;
        int  anchorSlot = 0;
        int  los0 = 0, los1 = 0;
        const char *reason = g_pendingRegroupReason;

        if (g_pendingRegroupFrames > 0u) {
            // Armed ONLY by verified teleports (pl00::setPos >3.5m, or cEvent/softEvt displacement >4.0m)
            --g_pendingRegroupFrames;
            anchorSlot = (g_pendingRegroupSlot == 1) ? 1 : 0;
            float hx = 0.0f, hy = 0.0f, hz = 0.0f;
            const bool wallBetween = (distSq > 6.25f) &&
                callGuestChkLine(rdram, ctx, runtime, p1x, p1y + 0.7f, p1z, p2x, p2y + 0.7f, p2z, 0x7u, hx, hy, hz);
            if (distSq > 16.0f || wallBetween)
                doWarp = true;
        } else if (g_pendingBarrierCheckFrames > 0u) {
            // Pass 66 strict geometric proof: NEVER warp just for open-room distance!
            // Warp ONLY when a closed barrier blocks P1<->P2 AND either:
            //   Proof A: LOS was CLEAR immediately before this barrier closed and is now BLOCKED, OR
            //   Proof B: Hard arena lock (setCloseFix/setLock/SetCollEnable) + asymmetric enemy LOS
            //            (one player is inside with live enemies, partner is locked out with 0 enemy LOS).
            --g_pendingBarrierCheckFrames;
            const bool proofA = (g_barrierLosProofFrames > 0u);
            if (g_barrierLosProofFrames > 0u)
                --g_barrierLosProofFrames;
            float hx = 0.0f, hy = 0.0f, hz = 0.0f;
            const bool wallBetween = (distSq > 6.25f) &&
                callGuestChkLine(rdram, ctx, runtime, p1x, p1y + 0.7f, p1z, p2x, p2y + 0.7f, p2z, 0x7u, hx, hy, hz);
            if (wallBetween) {
                const int candAnchor = chooseBarrierAnchorSlot(rdram, ctx, runtime, p1x, p1y, p1z, p2x, p2y, p2z,
                                                               (g_pendingBarrierAnchorSlot == 1) ? 1 : 0, los0, los1);
                const bool asymEnemyArena = (los0 > 0 && los1 == 0) || (los1 > 0 && los0 == 0);
                const bool proofB = g_barrierAllowEnemyProof && asymEnemyArena && (distSq > 25.0f);
                if (proofA || proofB) {
                    isBarrierRescue = true;
                    anchorSlot      = candAnchor;
                    reason          = proofA ? "barrier-los" : "barrier-arena";
                    doWarp          = true;
                }
            }
        }

        if (!doWarp)
            return;

        const int      otherSlot = anchorSlot ^ 1;
        const uint32_t anchorPl  = (anchorSlot == 1) ? g_p2 : g_p1;
        const uint32_t otherPl   = (otherSlot == 1) ? g_p2 : g_p1;
        const uint32_t otherJkt  = (otherSlot == 1) ? g_p2Jacket : g_p1Jacket;
        const float    ax = (anchorSlot == 1) ? p2x : p1x;
        const float    ay = (anchorSlot == 1) ? p2y : p1y;
        const float    az = (anchorSlot == 1) ? p2z : p1z;
        const float    aYaw = rdF32(rdram, anchorPl + 0x104u);

        placePlayerBeside(rdram, ctx, runtime, otherPl, ax, ay, az, aYaw,
                          (otherSlot == 1) ? 0.95f : -0.95f, true);
        const int prevAct = g_boundActSlot;
        bindPlayerPtrs(rdram, otherSlot);
        bindActionBtn(rdram, otherSlot);
        callGuest(rdram, ctx, runtime, kFnPlReset, otherPl);
        bindPlayerPtrs(rdram, 0);
        bindActionBtn(rdram, prevAct);
        clearPlayerSuspendAndSolidDisable(rdram, otherPl, otherJkt, otherSlot,
                                          isBarrierRescue ? "barrier" : "regroup");
        ensurePlayersSolidUnits(rdram, ctx, runtime, isBarrierRescue ? "barrier" : "regroup");
        resetVisPtrShadows();
        syncP2CameraToPlayer(rdram, ctx, runtime);

        if (isBarrierRescue)
            reanchorRecentNullCheckpoint(rdram, anchorSlot, anchorPl);

        g_pendingRegroupFrames      = 0u;
        g_pendingBarrierCheckFrames = 0u;
        g_barrierLosProofFrames     = 0u;
        godhand::ps3::ttyLog("[GH-COOP][%s] Warped P%d beside P%d (reason=%s ra=0x%X los=%d/%d dist=%.1fm room=0x%04X)",
                             isBarrierRescue ? "BARRIER" : "REGROUP",
                             otherSlot + 1, anchorSlot + 1, reason, g_barrierCallerVa, los0, los1,
                             std::sqrt(distSq), static_cast<unsigned>(rdU16(rdram, kAddrCurRoomId)));
        godhand::ps3::flushTtyLogs();
    }

    static int findStageWarpIndexByRoom(uint16_t roomId) noexcept
    {
        for (int i = 0; i < kStageWarpCount; ++i) {
            if (kStageWarpTable[i].roomId == roomId)
                return i;
        }
        return -1;
    }

    static int findStageWarpChapterStart(uint8_t chapter) noexcept
    {
        for (int i = 0; i < kStageWarpCount; ++i) {
            if (kStageWarpTable[i].chapter == chapter)
                return i;
        }
        return 0;
    }

    static void updateStageWarpOverlay(const uint8_t *rdram) noexcept
    {
        if (!g_stageWarpOpen) {
            clearStageWarpOverlay();
            return;
        }
        if (g_stageWarpIdx < 0)
            g_stageWarpIdx = 0;
        if (g_stageWarpIdx >= kStageWarpCount)
            g_stageWarpIdx = kStageWarpCount - 1;

        const uint16_t curRoom = rdram ? rdU16(rdram, kAddrCurRoomId) : 0xFFFFu;
        const int curIdx = findStageWarpIndexByRoom(curRoom);
        const StageWarpEntry &sel = kStageWarpTable[g_stageWarpIdx];
        const char *chapName = (sel.chapter < 9u) ? kStageWarpChapterNames[sel.chapter] : "STAGE";

        char line[64];
        if (curIdx >= 0) {
            std::snprintf(line, sizeof(line), "STAGE WARP | NOW: %s (r%03X)",
                          kStageWarpTable[curIdx].label, static_cast<unsigned>(curRoom));
        } else {
            std::snprintf(line, sizeof(line), "STAGE WARP | NOW: r%03X",
                          static_cast<unsigned>(curRoom));
        }
        setOverlayCached(kStageWarpMenuSlotBase + 0, line, 0xFFFFE066u, 0xE810182Cu);

        std::snprintf(line, sizeof(line), "< %s >  [%02d/%02d]",
                      chapName, g_stageWarpIdx + 1, kStageWarpCount);
        setOverlayCached(kStageWarpMenuSlotBase + 1, line, 0xFF7CE8FFu, 0xE00C1424u);

        int topIdx = g_stageWarpIdx - (kStageWarpVisibleRows / 2);
        if (topIdx < 0)
            topIdx = 0;
        if (topIdx > kStageWarpCount - kStageWarpVisibleRows)
            topIdx = kStageWarpCount - kStageWarpVisibleRows;
        if (topIdx < 0)
            topIdx = 0;

        for (int row = 0; row < kStageWarpVisibleRows; ++row) {
            const int idx = topIdx + row;
            if (idx < kStageWarpCount) {
                const StageWarpEntry &e = kStageWarpTable[idx];
                const bool isSel = (idx == g_stageWarpIdx);
                const bool isCur = (e.roomId == curRoom);
                std::snprintf(line, sizeof(line), "%s%-20s (r%03X)%s",
                              isSel ? "> " : "  ",
                              e.label,
                              static_cast<unsigned>(e.roomId),
                              isCur ? " *" : "");
                const uint32_t fg = isSel ? 0xFFFFF280u : (isCur ? 0xFF88FFAAu : 0xFFE4ECF8u);
                const uint32_t bg = isSel ? 0xF0283C62u : 0xDC0A0E18u;
                setOverlayCached(kStageWarpMenuSlotBase + 2 + row, line, fg, bg);
            } else {
                setOverlayCached(kStageWarpMenuSlotBase + 2 + row, "", 0u, 0u);
            }
        }

        setOverlayCached(kStageWarpMenuSlotBase + 10,
                         "UP/DN:STAGE  L/R:CHAPTER",
                         0xFFB8CCE4u, 0xDC0C1220u);
        setOverlayCached(kStageWarpMenuSlotBase + 11,
                         "X:WARP   O/TRI/START:BACK",
                         0xFF99EEAAu, 0xDC0C1220u);
    }

    // Lookup room spawn point 0 from retail RoomJmpTbl.dat loaded in EE RDRAM at *(u32*)0x00747A44.
    // Mirrors cRoomJump_setNextPos_0x2be998 (0x002BE998) + func_002BEB00 (0x002BEB00).
    static bool lookupRoomJumpSpawn(const uint8_t *rdram, uint16_t roomId,
                                    float &outX, float &outY, float &outZ, float &outYaw) noexcept
    {
        outX = 0.0f;
        outY = 0.0f;
        outZ = 0.0f;
        outYaw = 0.0f;
        if (!rdram)
            return false;
        const uint32_t tbl = rdU32(rdram, kAddrRoomJumpTblPtr);
        if (!validRange(tbl, 0x20u))
            return false;
        const uint32_t nRooms  = rdU32(rdram, tbl + 0x00u);
        const uint32_t dataOff = rdU32(rdram, tbl + 0x08u);
        if (nRooms == 0u || nRooms > 512u || dataOff < 0x10u || !validRange(tbl + 0x10u, nRooms * 4u))
            return false;
        for (uint32_t i = 0u; i < nRooms; ++i) {
            const uint32_t ent = tbl + 0x10u + i * 4u;
            if (rdU16(rdram, ent) != roomId)
                continue;
            const uint8_t nPts = rdU8(rdram, ent + 2u);
            const uint8_t startIdx = rdU8(rdram, ent + 3u);
            if (nPts == 0u)
                return false;
            const uint32_t ptAddr = tbl + dataOff + static_cast<uint32_t>(startIdx) * 0x30u;
            if (!validRange(ptAddr, 0x10u))
                return false;
            outX = rdF32(rdram, ptAddr + 0x00u);
            outY = rdF32(rdram, ptAddr + 0x04u);
            outZ = rdF32(rdram, ptAddr + 0x08u);
            float yaw = rdF32(rdram, ptAddr + 0x0Cu);
            // Retail cRoomJump_setNextPos converts degrees -> radians if |yaw| > pi.
            if (yaw < -3.1415927f || yaw > 3.1415927f)
                yaw *= 0.017453292f;
            outYaw = yaw;
            return true;
        }
        return false;
    }

    // Execute the deferred retail room/stage transition once Pause (cSubScr) has fully closed.
    // Works in both 1P and 2P co-op: preserves P1/P2 profiles, clears cDoor / cRoomJump / Fade
    // cleanly, writes nextRoomId + RoomJmpTbl spawn point, and lets retail 0x002A67D0 -> 0x002A5EC0
    // tear down Heap 2/Heap 3, objects, enemies, BGM, lighting, and scripts cleanly.
    static void executePendingStageWarp(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
    {
        if (!rdram || !g_pendingStageWarp)
            return;

        // Wait until Pause (cSubScr) has completely finished closing via retail cSubScr::move (0x15FF10).
        const uint32_t sub = rdU32(rdram, kAddrSubScrPtr);
        const bool subStillOpen = validRange(sub, 0x54u) && rdS16(rdram, sub + 0x50u) != 0;
        if (subStillOpen || (rdU32(rdram, kAddrGameFlags) & 0x08000000u) != 0u) {
            // If cSubScr is still in active Pause (state 4) or didn't transition to closing,
            // call retail cSubScr_end (0x0015FF10) directly so its sub-object destructor,
            // saved flags (+0xEE0/+0xEE4), bit 0x08000000, and state fields are torn down 100% cleanly!
            if (ctx && runtime && validRange(sub, 0xF20u)) {
                callGuest(rdram, ctx, runtime, kFnSubScrEnd, sub);
            } else {
                return;
            }
        }

        const StageWarpEntry target = g_pendingStageWarpTarget;
        g_pendingStageWarp = false;

        const bool coopOn = g_coopActive.load(std::memory_order_relaxed);
        if (coopOn) {
            // Capture current menu owner's profile, restore P1 canonical context, and persist sidecar.
            captureProfileFromRam(rdram, g_menuOwner, true);
            syncSharedUpgradeCaps(rdram);
            if (g_menuOwner == 1)
                syncLoadoutToCheckpointP2();
            bindFullContext(rdram, 0, true, false);
            captureProfileFromRam(rdram, 0, true);
            saveSidecar();
            g_menuOwner = 0;
            g_dead[0] = false;
            g_dead[1] = false;
            g_dying[0] = false;
            g_dying[1] = false;
            g_dyingTimer[0] = 0u;
            g_dyingTimer[1] = 0u;
            g_dyingElapsed[0] = 0u;
            g_dyingElapsed[1] = 0u;
            g_bothDeadTriggered = false;
            g_pendingRespawnOnSpawn = true;
            g_needSpawnP2 = true;
            g_spawnAttempts = 0u;
        }

        // Clear any leftover fade/door/stop/retry flags so the destination room never inherits
        // a stale Casino/Shop (r000) return jump or stuck Pause freeze mask.
        wrU32(rdram, kAddrStopFlags, rdU32(rdram, kAddrStopFlags) & ~0xF4020000u);
        wrU32(rdram, kAddrGameFlags, rdU32(rdram, kAddrGameFlags) & ~0x0A000000u);
        wrU32(rdram, kAddrSysState24, rdU32(rdram, kAddrSysState24) & ~0x04000008u);
        // Reset cDoor state (0x00583EC0): clear +0x14 target roomId, +0x16/+0x17 flags, +0x38/+0x39/+0x3A
        // and clear cCoreSave+0xB8C bit 0 (stage-clear-to-shop latch) so subsequent doors never jump to r000!
        wrU16(rdram, kAddrDoorMgr + 0x14u, 0xFFFFu);
        wrU8(rdram, kAddrDoorMgr + 0x16u, 0u);
        wrU8(rdram, kAddrDoorMgr + 0x17u, 0u);
        wrU32(rdram, kAddrDoorMgr + 0x18u, 0u);
        wrU8(rdram, kAddrDoorMgr + 0x38u, 0u);
        wrU8(rdram, kAddrDoorMgr + 0x39u, 0u);
        wrU8(rdram, kAddrDoorMgr + 0x3Au, 0u);
        // Clear classFADE status (+0x1C) so a previous Pause fade-out doesn't hold the screen black.
        wrU8(rdram, kAddrFadeObj + 0x1Cu, 0u);
        const uint32_t cs = getCoreSaveBase(rdram);
        if (cs != 0u && validRange(cs, 0xB90u)) {
            wrU32(rdram, cs + 0xB8Cu, rdU32(rdram, cs + 0xB8Cu) & ~1u);
            wrU16(rdram, cs + 0x0Cu, target.roomId);
            wrU16(rdram, cs + 0x0Eu, target.roomId);
        }

        // Populate next room ID, previous room ID (0x747A56), and exact retail RoomJmpTbl.dat spawn.
        float sx = 0.0f, sy = 0.0f, sz = 0.0f, sYaw = 0.0f;
        const bool gotSpawn = lookupRoomJumpSpawn(rdram, target.roomId, sx, sy, sz, sYaw);
        wrU16(rdram, kAddrNextRoomId, target.roomId);
        wrU16(rdram, 0x00747A56u, target.roomId);
        wrU8(rdram, kAddrNextRoomJumpIdx, 0u);
        wrU8(rdram, 0x00747A59u, 0u);
        wrU8(rdram, 0x00747A5Bu, 0u);
        wrF32(rdram, kAddrSpawnPos + 0x00u, sx);
        wrF32(rdram, kAddrSpawnPos + 0x04u, sy);
        wrF32(rdram, kAddrSpawnPos + 0x08u, sz);
        wrF32(rdram, kAddrSpawnYaw, sYaw);

        // Enter retail room-exit state (cGameState = 5 -> func_002A67D0 -> stageLoad 0x002A5EC0).
        wrU8(rdram, kAddrCGameState + 0u, 5u);
        wrU8(rdram, kAddrCGameState + 1u, 0u);
        wrU8(rdram, kAddrCGameState + 2u, 0u);
        wrU8(rdram, kAddrCGameState + 3u, 0u);

        char toast[64];
        std::snprintf(toast, sizeof(toast), "WARPING: %s (r%03X)",
                      target.label, static_cast<unsigned>(target.roomId));
        showToast(toast, 120u, 0xFFFFE066u);
        godhand::ps3::ttyLog("[GH-WARP] Warping to %s (r%03X, coop=%d, spawn=%s %.1f,%.1f,%.1f yaw=%.2f)",
                             target.label, static_cast<unsigned>(target.roomId), coopOn ? 1 : 0,
                             gotSpawn ? "tbl" : "zero", sx, sy, sz, sYaw);
        godhand::ps3::flushTtyLogs();
    }

    // Arm a deferred stage warp from Pause: close the Stage Warp overlay and let cSubScr close
    // cleanly via retail teardown (0x0015FF10) on the next gameLoop tick before triggering state 5.
    static void triggerStageWarp(uint8_t *rdram, uint32_t sub, const StageWarpEntry &target) noexcept
    {
        if (!rdram)
            return;
        (void)sub;
        g_pendingStageWarp       = true;
        g_pendingStageWarpTarget = target;
        g_stageWarpOpen          = false;
        g_stageWarpRepeatDir     = 0;
        g_stageWarpRepeatFrames  = 0u;
        g_stageWarpSuppressMask  = 0xFFFFFFFFu;
        clearStageWarpOverlay();
    }

    // Handle Stage Warp modal menu input while Pause (sid == 0) is open.
    // Returns true if the Stage Warp overlay consumed this frame (caller must skip retail cSubScr::move).
    static bool handleStageWarpInPause(uint8_t *rdram, uint32_t sub, int32_t sid,
                                       uint32_t heldBtns, uint32_t edgeBtns) noexcept
    {
        if (sid != 0) {
            if (g_stageWarpOpen) {
                g_stageWarpOpen = false;
                clearStageWarpOverlay();
            }
            return false;
        }

        // Open Stage Warp when L1 + R1 are pressed together while on top-level Pause.
        if (!g_stageWarpOpen) {
            const bool l1r1Held = (heldBtns & (kBtnL1 | kBtnR1)) == (kBtnL1 | kBtnR1);
            const bool l1r1Edge = (edgeBtns & (kBtnL1 | kBtnR1)) != 0u;
            if (l1r1Held && l1r1Edge) {
                const uint16_t curRoom = rdU16(rdram, kAddrCurRoomId);
                const int curIdx = findStageWarpIndexByRoom(curRoom);
                if (curIdx >= 0)
                    g_stageWarpIdx = curIdx;
                g_stageWarpOpen         = true;
                g_stageWarpPrevBtns     = heldBtns;
                g_stageWarpRepeatDir    = 0;
                g_stageWarpRepeatFrames = 0u;
                updateStageWarpOverlay(rdram);
                return true;
            }
            return false;
        }

        // Modal overlay is open: compute clean edge + D-Pad hold-repeat and suppress retail Pause inputs.
        const uint32_t freshEdge = heldBtns & ~g_stageWarpPrevBtns;
        g_stageWarpPrevBtns = heldBtns;

        // Close without warping: Circle / Triangle / Start
        if ((freshEdge & (kBtnCircle | kBtnTriangle | kBtnStart)) != 0u) {
            g_stageWarpOpen         = false;
            g_stageWarpRepeatDir    = 0;
            g_stageWarpRepeatFrames = 0u;
            g_stageWarpSuppressMask = heldBtns;
            clearStageWarpOverlay();
            return true;
        }

        // Confirm & warp: Cross
        if ((freshEdge & kBtnCross) != 0u) {
            const int idx = std::clamp(g_stageWarpIdx, 0, kStageWarpCount - 1);
            triggerStageWarp(rdram, sub, kStageWarpTable[idx]);
            return true;
        }

        // Up / Down with hold-to-repeat (initial delay 14 frames, then every 4 frames)
        int stepDir = 0;
        if ((freshEdge & kBtnUp) != 0u) {
            stepDir = -1;
            g_stageWarpRepeatDir = -1;
            g_stageWarpRepeatFrames = 0u;
        } else if ((freshEdge & kBtnDown) != 0u) {
            stepDir = +1;
            g_stageWarpRepeatDir = +1;
            g_stageWarpRepeatFrames = 0u;
        } else if ((heldBtns & kBtnUp) != 0u && g_stageWarpRepeatDir == -1) {
            ++g_stageWarpRepeatFrames;
            if (g_stageWarpRepeatFrames >= 14u && ((g_stageWarpRepeatFrames - 14u) % 4u) == 0u)
                stepDir = -1;
        } else if ((heldBtns & kBtnDown) != 0u && g_stageWarpRepeatDir == +1) {
            ++g_stageWarpRepeatFrames;
            if (g_stageWarpRepeatFrames >= 14u && ((g_stageWarpRepeatFrames - 14u) % 4u) == 0u)
                stepDir = +1;
        } else {
            g_stageWarpRepeatDir = 0;
            g_stageWarpRepeatFrames = 0u;
        }

        if (stepDir != 0) {
            g_stageWarpIdx = (g_stageWarpIdx + stepDir + kStageWarpCount) % kStageWarpCount;
        }

        // Chapter jump: D-Pad Left/Right or L1/R1 (only when not pressing both L1+R1 together)
        const bool bothShoulders = (heldBtns & (kBtnL1 | kBtnR1)) == (kBtnL1 | kBtnR1);
        const bool prevChap = ((freshEdge & kBtnLeft) != 0u) || (!bothShoulders && ((freshEdge & kBtnL1) != 0u));
        const bool nextChap = ((freshEdge & kBtnRight) != 0u) || (!bothShoulders && ((freshEdge & kBtnR1) != 0u));
        if (prevChap || nextChap) {
            const uint8_t curChap = kStageWarpTable[g_stageWarpIdx].chapter;
            const uint8_t targetChap = prevChap
                ? static_cast<uint8_t>((curChap + 8u) % 9u)
                : static_cast<uint8_t>((curChap + 1u) % 9u);
            g_stageWarpIdx = findStageWarpChapterStart(targetChap);
        }

        updateStageWarpOverlay(rdram);
        return true;
    }


} // namespace

// =============================================================================
// Public C++ & C API
// =============================================================================

void ps3_coop_init(const char *isoPath, const char *mcRootDir) noexcept
{
    g_isoPath     = isoPath ? isoPath : "";
    g_sidecarPath = (mcRootDir && mcRootDir[0] != '\0')
                        ? (std::string(mcRootDir) + "/coop_p2.bin")
                        : std::string("/dev_hdd0/game/GHPORT001/USRDIR/mc0/coop_p2.bin");
    g_modsDir     = "/dev_hdd0/game/GHPORT001/USRDIR/mods";
    if (mcRootDir && mcRootDir[0] != '\0') {
        std::string base(mcRootDir);
        while (base.size() > 1u && base.back() == '/')
            base.pop_back();
        const size_t slash = base.find_last_of('/');
        if (slash != std::string::npos && slash > 0u)
            g_modsDir = base.substr(0u, slash) + "/mods";
    }
    g_coopActive.store(false, std::memory_order_release);
    g_splitRendering.store(false, std::memory_order_release);
    g_atomicP1.store(0u, std::memory_order_release);
    g_atomicP2.store(0u, std::memory_order_release);
    g_atomicP1Jacket.store(0u, std::memory_order_release);
    g_atomicP2Jacket.store(0u, std::memory_order_release);
    g_atomicVib[0].store(1u, std::memory_order_relaxed);
    g_atomicVib[1].store(1u, std::memory_order_relaxed);
    godhand::ps3::ttyLog("[GH-COOP] Initialized (press START on Controller 2 during gameplay to join; "
                         "default P2 outfit=ORIGINAL (Cat Fighter), sidecar=%s)",
                         g_sidecarPath.c_str());
}

void ps3_coop_format_status(char *buf, size_t bufSize) noexcept
{
    if (!buf || bufSize == 0u)
        return;
    if (!g_coopActive.load(std::memory_order_relaxed)) {
        std::snprintf(buf, bufSize, "coop=1P(pad2=%d)", ps3::pad::isConnected(1u) ? 1 : 0);
        return;
    }
    std::snprintf(buf, bufSize, "coop=2P(split=%u p1=0x%X%s p2=0x%X%s sf=%llu sp=%llu fog=%s)",
                  static_cast<unsigned>(g_splitRendering.load(std::memory_order_relaxed)),
                  g_atomicP1.load(std::memory_order_relaxed), g_dead[0] ? ":DEAD" : "",
                  g_atomicP2.load(std::memory_order_relaxed), g_dead[1] ? ":DEAD" : "",
                  static_cast<unsigned long long>(g_splitFrames.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(g_specFrames.load(std::memory_order_relaxed)),
                  splitFogPreset(g_splitFogMode).shortName);
}

extern "C" {

float    g_ps3CoopSplitFarClip  = 0.0f;
uint32_t g_ps3CoopFarClipTested = 0u;
uint32_t g_ps3CoopFarClipCulled = 0u;

uint8_t ps3_coop_is_active(void) noexcept
{
    return g_coopActive.load(std::memory_order_relaxed) ? 1u : 0u;
}

uint8_t ps3_coop_is_split_rendering(void) noexcept
{
    return g_splitRendering.load(std::memory_order_relaxed) ? 1u : 0u;
}

uint32_t ps3_coop_get_p1_ptr(void) noexcept
{
    return g_atomicP1.load(std::memory_order_relaxed);
}

uint32_t ps3_coop_get_p2_ptr(void) noexcept
{
    return g_atomicP2.load(std::memory_order_relaxed);
}

uint32_t ps3_coop_get_p2_cam_ptr(void) noexcept
{
    return g_p2CamReady ? kP2CamGuestAddr : 0u;
}

uint32_t ps3_coop_get_render_slot(void) noexcept
{
    return g_curRenderSlot.load(std::memory_order_relaxed);
}

uint8_t ps3_coop_is_player_obj(uint32_t objAddr) noexcept
{
    if (objAddr == 0u)
        return 0u;
    return (objAddr == g_atomicP1.load(std::memory_order_relaxed) ||
            objAddr == g_atomicP2.load(std::memory_order_relaxed) ||
            objAddr == g_atomicP1Jacket.load(std::memory_order_relaxed) ||
            objAddr == g_atomicP2Jacket.load(std::memory_order_relaxed)) ? 1u : 0u;
}

uint8_t ps3_coop_is_vibration_enabled(uint32_t port) noexcept
{
    if (port >= 2u)
        return 1u;
    return g_atomicVib[port].load(std::memory_order_relaxed);
}

// -----------------------------------------------------------------------------
// 1. Pad Poll Hook (0x0031A808) — decode live Port 1 + detect P2 START join
// -----------------------------------------------------------------------------
void ps3_coop_hook_padPoll(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (__builtin_expect(!g_coopActive.load(std::memory_order_relaxed), 1)) {
        // Zero-overhead 1P fast path: no NestedGuestCallScope and no extra guest pad calls!
        if (rdram && g_padSnapValid) {
            std::memcpy(rdram + kAddrPad0Decoded, g_padRawDecoded[0], kPadDecodedSize);
            g_padSnapValid = false;
            g_boundPadSlot = 0;
        }
        const uint32_t entryRa = ctx ? GPR_U32(ctx, 31) : 0u;
        origFn(rdram, ctx, runtime);
        if (!rdram || !ctx || ctx->pc != entryRa)
            return;
        const ps2x::iop::PadInputState p2Host = ps3::pad::state(1u);
        const bool startNow  = p2Host.connected && ((p2Host.buttons & ps2x::iop::PadButton::Start) != 0u);
        const bool startEdge = startNow && !g_p2StartPrev1P;
        g_p2StartPrev1P = startNow;
        if (__builtin_expect(startEdge && !g_pendingJoinCheckpoint &&
                             isLiveGameplayFrame(rdram) && !isRouletteWheelOpen(rdram), 0))
        {
            initFreshP2Profile(rdram);
            g_checkpointP2          = g_prof[1];
            g_hasCheckpointP2       = true;
            g_pendingJoinCheckpoint = true;
            g_needSpawnP2           = true;
            g_spawnAttempts         = 0u;
            g_dead[0]               = false;
            g_dead[1]               = false;
            g_dying[0]              = false;
            g_dying[1]              = false;
            g_dyingTimer[0]         = 0u;
            g_dyingTimer[1]         = 0u;
            g_dyingElapsed[0]       = 0u;
            g_dyingElapsed[1]       = 0u;
            g_bothDeadTriggered     = false;
            clearPartsCamState();
            resetVisPtrShadows();
            g_menuOwner             = 0;
            g_rouletteOwner         = -1;
            g_firstSplitFrame       = true;
            g_loggedFirstSplit      = false;
            g_aiParityCounter       = rdU32(rdram, kAddrParityCounter);
            g_preCoopSixtyFps       = ps3_sixty_fps_is_enabled();
            // Default 2P split-screen to stock PS2 30 FPS (full 100% real-time game speed & clean audio);
            // player can still press L3+R3 anytime to switch 30 <-> 60 FPS live.
            ps3_sixty_fps_set_enabled(false);
            g_lastObservedSixtyFps  = 0;
            g_coopActive.store(true, std::memory_order_release);

            // Restart gameplay cleanly at the latest stage checkpoint!
            // (Exact retail Continue/Retry sequence: 0x5CAC90 = 5, zero 5CAC91..3, 0x747A24 |= 0x04000000)
            wrU8(rdram, kAddrCGameState + 0u, 5u);
            wrU8(rdram, kAddrCGameState + 1u, 0u);
            wrU8(rdram, kAddrCGameState + 2u, 0u);
            wrU8(rdram, kAddrCGameState + 3u, 0u);
            wrU32(rdram, kAddrSysState24, (rdU32(rdram, kAddrSysState24) & ~0x00000008u) | 0x04000000u);
            showToast("2P CO-OP 30FPS (L3+R3:60)", 120u, 0xFFFFE055u);
            godhand::ps3::ttyLog("[GH-COOP] P2 START pressed -> activating 2P split-screen (auto 30 FPS, prev fps60=%d) & reloading checkpoint "
                                 "(room=0x%04X)", g_preCoopSixtyFps ? 1 : 0, static_cast<unsigned>(rdU16(rdram, kAddrCurRoomId)));
        }
        return;
    }

    // Restore raw un-inverted Port 0 decoded struct so prevHeld edge tracking stays exact
    if (rdram && g_padSnapValid) {
        std::memcpy(rdram + kAddrPad0Decoded, g_padRawDecoded[0], kPadDecodedSize);
        g_boundPadSlot = 0;
    }

    if (!runOrigSync(rdram, ctx, runtime, origFn))
        return;

    if (!rdram || !runtime)
        return;

    // Populate Port 1's post-NOR raw DS2 buffer (0x005E85C0) directly from live DualShock 3
    // Port 1 state so: (1) disconnected Port 1 can NEVER emit phantom presses, and (2) wireless
    // Controller 2 hot-plug works immediately with zero IOP padman negotiation lag.
    constexpr uint32_t kAddrPad1RawBuf = kAddrPadWork + 0x480u; // 0x005E85C0
    uint8_t *raw1 = rdram + kAddrPad1RawBuf;
    std::memset(raw1, 0, 0x20u);
    const ps2x::iop::PadInputState p2Host = ps3::pad::state(1u);
    if (p2Host.connected) {
        raw1[0] = 0x00u; // SCE_PAD_OK
        raw1[1] = 0x79u; // DualShock 2 analog + pressure
        raw1[2] = static_cast<uint8_t>(p2Host.buttons & 0xFFu);        // active-high (post-NOR)
        raw1[3] = static_cast<uint8_t>((p2Host.buttons >> 8u) & 0xFFu);
        raw1[4] = static_cast<uint8_t>(~p2Host.rightX);                // post-NOR (0x31b67c undoes 0xFF-v)
        raw1[5] = static_cast<uint8_t>(~p2Host.rightY);
        raw1[6] = static_cast<uint8_t>(~p2Host.leftX);
        raw1[7] = static_cast<uint8_t>(~p2Host.leftY);
        for (size_t i = 0u; i < 12u; ++i)
            raw1[8u + i] = p2Host.pressure[i];
    } else {
        raw1[4] = 0x80u;
        raw1[5] = 0x80u;
        raw1[6] = 0x80u;
        raw1[7] = 0x80u;
    }

    // Retail calls func_0031B560 with portSel=0 instead of 2. Restore raw un-inverted Port 1
    // decoded state so prevHeld edges work, then decode & remap Port 1 cleanly!
    if (g_padSnapValid)
        std::memcpy(rdram + kAddrPad1Decoded, g_padRawDecoded[1], kPadDecodedSize);
    callGuest(rdram, ctx, runtime, kFnPadDecodePort, kAddrPadWork, kAddrPad1Decoded, 2u);
    callGuest(rdram, ctx, runtime, kFnPadRemapAction, kAddrPadWork, kP2PadActionGuestAddr, kAddrPad1Decoded);

    // Save raw un-inverted snapshots (for next frame's prevHeld) and working per-player snapshots
    std::memcpy(g_padRawDecoded[0], rdram + kAddrPad0Decoded,      kPadDecodedSize);
    std::memcpy(g_padRawDecoded[1], rdram + kAddrPad1Decoded,      kPadDecodedSize);
    std::memcpy(g_padDecoded[0],    g_padRawDecoded[0],            kPadDecodedSize);
    std::memcpy(g_padAction[0],     rdram + kAddrPad0Action,       kPadActionSize);
    std::memcpy(g_padDecoded[1],    g_padRawDecoded[1],            kPadDecodedSize);
    std::memcpy(g_padAction[1],     rdram + kP2PadActionGuestAddr, kPadActionSize);
    g_padSnapValid = true;
    g_boundPadSlot = 0;

    // Apply per-player camera stick invert-X without mutating prevHeld edge tracking of raw Port 1
    applyPerPlayerStickOptions(g_padDecoded[0], g_padAction[0], 0);
    applyPerPlayerStickOptions(g_padDecoded[1], g_padAction[1], 1);
    std::memcpy(rdram + kAddrPad0Decoded, g_padDecoded[0], kPadDecodedSize);
    std::memcpy(rdram + kAddrPad0Action,  g_padAction[0],  kPadActionSize);

    // Pass 65/66: Allow P2 to navigate shared fullscreen screens (Casino games, Continue/Game Over, Stage Clear)
    if (!shouldRenderSplitScreen(rdram)) {
        const uint32_t sub     = rdU32(rdram, kAddrSubScrPtr);
        const bool     subOpen = validRange(sub, 0x54u) && rdS16(rdram, sub + 0x50u) != 0;
        if (!subOpen) {
            const uint32_t s24    = rdU32(rdram, kAddrSysState24);
            const uint16_t room   = rdU16(rdram, kAddrCurRoomId);
            const uint32_t camCls = rdU32(rdram, kAddrActiveCamClass);
            const bool sharedFullscreenUi =
                g_bothDeadTriggered || ((s24 & 0x00000008u) != 0u) ||
                room == 0x0021u || room == 0x0022u || room == 0x0023u ||
                (room == 0x0000u && camCls != 0x01u && !hasActiveMessage(rdram));
            if (sharedFullscreenUi) {
                for (uint32_t off = 0u; off <= 0x0Cu; off += 4u) {
                    const uint32_t w0 = rdU32(rdram, kAddrPad0Decoded + off);
                    const uint32_t w1 = ps3::le_load_u32(g_padDecoded[1] + off);
                    wrU32(rdram, kAddrPad0Decoded + off, w0 | w1);
                }
                for (uint32_t off = 0x20u; off <= 0x38u; off += 4u) {
                    const uint32_t w0 = rdU32(rdram, kAddrPad0Action + off);
                    const uint32_t w1 = ps3::le_load_u32(g_padAction[1] + off);
                    wrU32(rdram, kAddrPad0Action + off, w0 | w1);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Stage Load Hook (0x002A5EC0) — clear stale P1/P2 pointers before heap wipe
// -----------------------------------------------------------------------------
void ps3_coop_hook_stageLoad(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    ps3_coop_slingshot_reset(rdram);
    ensureEverythingUnlocked(rdram);
    cancelAsyncP2(runtime);
    ps3::pad::setVibration(1u, 0u, 0u);
    ps3::audio::stopOverlay();
    g_subScrYielded = false;
    g_stageWarpOpen = false;
    g_pendingStageWarp = false;
    g_stageWarpRepeatDir = 0;
    g_stageWarpRepeatFrames = 0u;
    g_stageWarpSuppressMask = 0u;
    clearStageWarpOverlay();
    if (rdram && g_coopActive.load(std::memory_order_relaxed)) {
        // Persist latest P1/P2 profile before stage teardown, bind P1 for retail loader
        // (retail 0x002A5EC0 teardown clears stage SE voices cleanly on its own).
        bindFullContext(rdram, 0, true, false);
        captureProfileFromRam(rdram, 0, true);
        // If transitioning into a new stage/room while one player is dead/dying, revive them on spawn!
        if (g_dead[0] || g_dead[1] || g_dying[0] || g_dying[1])
            g_pendingRespawnOnSpawn = true;
        clearPartsCamState();
        setRouletteTransHidden(rdram, false);
        saveSidecar();
        ps3RsxCoopCommitFrame(0, 512u, 448u);
        g_splitRendering.store(false, std::memory_order_release);
        wrF32(rdram, kAddrAspectDiv, kDefaultAspectDiv);
    }

    g_p1             = 0u;
    g_p1Jacket       = 0u;
    g_p2             = 0u;
    g_p2Jacket       = 0u;
    g_p2CamReady     = false;
    g_needSpawnP2    = g_coopActive.load(std::memory_order_relaxed);
    g_spawnAttempts  = 0u;
    g_actBtnInit     = false;
    g_hudShadow[0].valid = false;
    g_hudShadow[1].valid = false;
    g_boundActSlot   = 0;
    g_boundEmSlot    = 0;
    g_boundHudSlot         = 0;
    g_rouletteOwner        = -1;
    g_rlOpenBeforeP1ActBtn = false;
    g_maskedType3Mask[0]   = 0u;
    g_maskedType3Mask[1]   = 0u;
    g_inSameRoomDoorWarp   = false;
    g_dying[0]             = false;
    g_dying[1]       = false;
    g_dyingTimer[0]  = 0u;
    g_dyingTimer[1]  = 0u;
    g_dyingElapsed[0] = 0u;
    g_dyingElapsed[1] = 0u;
    g_bothDeadTriggered = false;
    resetTrackedUpgradeCaps();
    resetPass65TransientState();
    clearPartsCamState();
    resetVisPtrShadows();
    resetP2MovesetStaging();
    std::memset(g_custom_p1.swappedObjs, 0, sizeof(g_custom_p1.swappedObjs));
    std::memset(g_custom_p1.csObjs, 0, sizeof(g_custom_p1.csObjs));
    std::memset(g_custom_p1.csObjIds, 0, sizeof(g_custom_p1.csObjIds));
    g_emSlice[0]     = EmMgrPlayerSlice{};
    g_emSlice[1]     = EmMgrPlayerSlice{};
    g_atomicP1.store(0u, std::memory_order_release);
    g_atomicP2.store(0u, std::memory_order_release);
    g_atomicP1Jacket.store(0u, std::memory_order_release);
    g_atomicP2Jacket.store(0u, std::memory_order_release);

    origFn(rdram, ctx, runtime);
}

// -----------------------------------------------------------------------------
// 3. cModel_setupModel Hook (0x00149738) — P1/cutscene CustomP1 + P2 built-in costume
// -----------------------------------------------------------------------------
void ps3_coop_hook_arenaInit(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (rdram && ctx) {
        const uint32_t heapStruct = GPR_U32(ctx, 4);
        const uint32_t base       = GPR_U32(ctx, 5);
        const uint32_t size       = GPR_U32(ctx, 6);
        if (heapStruct == kAddrHeap2Struct && base == kHeap2Base && size == kHeap2OrigSize) {
            // Pass 64: Keep 100% of retail Heap 2 (0x00E3B000 = 14.23 MiB) untrimmed!
            // CustomP1 + expanded cParts/cMesh slabs live in verified low-RAM holes with 0 B Heap 2 cost.
            g_custom_p1.partitionReserved = true;
            godhand::ps3::ttyLog("[GH-CUSTOM_P1] Low-RAM layout active (0 B Heap 2 trim; full 0x%08X = %u KiB preserved)",
                                 kHeap2OrigSize, kHeap2OrigSize / 1024u);
            godhand::ps3::flushTtyLogs();
        }
    }
    origFn(rdram, ctx, runtime);
}

void ps3_coop_hook_setTexExchange(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    const uint32_t obj = ctx ? GPR_U32(ctx, 4) : 0u;
    const bool skipTxe =
        ctx && (isCustomP1SwappedObj(obj) ||
                (g_p1 != 0u && obj == g_p1 && isP1CustomP1Active(rdram)) ||
                (g_p2 != 0u && obj == g_p2 && isP2CatActive()) ||
                (g_p2 != 0u && obj == g_p2 && g_p2ActiveCostume > 1u && g_prof[0].costumeNo != g_p2ActiveCostume));
    if (__builtin_expect(skipTxe, 0)) {
        if (rdram && validRange(obj, 0x258u))
            wrU32(rdram, obj + 0x254u, rdU32(rdram, obj + 0x254u) & ~0x10000000u);
        SET_GPR_U64(ctx, 2, 0u);
        ctx->pc = GPR_U32(ctx, 31);
        return; // Skip retail Gene TXE indices (11/12) or mismatched P1 TXE and clear bit 28 so base TM3 slots stay intact
    }
    origFn(rdram, ctx, runtime);
}

void ps3_coop_hook_seVoiceSetup(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (__builtin_expect(rdram && ctx && g_cat.voiceLoaded && isP2CatActive(), 0)) {
        const uint32_t voicePtr = GPR_U32(ctx, 4);
        int32_t bank = static_cast<int16_t>(GPR_U32(ctx, 5) & 0xFFFFu);
        int32_t seId = static_cast<int16_t>(GPR_U32(ctx, 6) & 0xFFFFu);
        if (bank == 0) {
            const uint16_t u = static_cast<uint16_t>(seId);
            if (static_cast<uint16_t>(u - 0xC8u) < 0x21u ||
                u == 0xEAu ||
                static_cast<uint16_t>(u - 0xEEu) < 0x02u ||
                u == 0xF2u || u == 0xF3u ||
                static_cast<uint16_t>(u - 0xF8u) < 0x02u)
            {
                bank = 3;
                seId -= 0xC8;
            } else if (u == 0x109u || u == 0x10Bu) {
                // Retail Gene effort/hurt bank-0 vocalizations outside 0xC8..0xF9
                bank = 3;
                seId = (u == 0x109u) ? 20 : 25;
            }
        }
        if (bank == 3 && seId >= 0 && seId <= 49) {
            const uint32_t ownerObj = validRange(voicePtr, 0x3Cu) ? rdU32(rdram, voicePtr + 0x38u) : 0u;
            const bool isP1 = (g_p1 != 0u && ownerObj == g_p1) || (g_p1Jacket != 0u && ownerObj == g_p1Jacket);
            const bool isP2 = !isP1 && (ownerObj == g_p2 || (g_p2Jacket != 0u && ownerObj == g_p2Jacket) ||
                                        (ownerObj == 0u && rdU32(rdram, kAddrPlayerPtr) == g_p2));
            if (isP2) {
                int32_t pickedSe = seId;
                int32_t slot = -1;
                if (seId == 15) {
                    pickedSe = 15 + static_cast<int32_t>(nextCatRand() % 3u);
                } else if (seId == 30) {
                    uint32_t r = nextCatRand() % 3u;
                    if (r == g_cat.lastProvokeIdx)
                        r = (r + 1u + (nextCatRand() & 1u)) % 3u;
                    g_cat.lastProvokeIdx = r;
                    pickedSe = 30 + static_cast<int32_t>(r);
                } else if (seId == 38) {
                    pickedSe = 38 + static_cast<int32_t>(nextCatRand() & 1u);
                }
                if (pickedSe >= 0 && pickedSe <= 12)       slot = pickedSe;
                else if (pickedSe == 13)                   slot = 12;
                else if (pickedSe >= 14 && pickedSe <= 18) slot = pickedSe - 1;
                else if (pickedSe == 19)                   slot = 14;
                else if (pickedSe >= 20 && pickedSe <= 23) slot = pickedSe - 2;
                else if (pickedSe == 24)                   slot = 20;
                else if (pickedSe >= 25 && pickedSe <= 28) slot = pickedSe - 3;
                else if (pickedSe == 29)                   slot = 25;
                else if (pickedSe >= 30 && pickedSe <= 32) slot = pickedSe - 4;
                else if (pickedSe >= 33 && pickedSe <= 37) slot = 26 + static_cast<int32_t>(nextCatRand() % 3u);
                else if (pickedSe >= 38 && pickedSe <= 39) slot = pickedSe - 8;
                else if (pickedSe >= 40 && pickedSe <= 49) {
                    uint32_t r = nextCatRand() % 15u;
                    if (r == g_cat.lastAfsIdx)
                        r = (r + 1u + (nextCatRand() % 14u)) % 15u;
                    g_cat.lastAfsIdx = r;
                    slot = 37 + static_cast<int32_t>(r);
                }
                if (slot >= 0 && static_cast<uint32_t>(slot) < CatHostAssets::kVoiceSlots) {
                    const uint32_t off = g_cat.voiceClipOff[slot];
                    const uint32_t len = g_cat.voiceClipLen[slot];
                    if (len > 0u && off + len <= g_cat.voicePcm.size()) {
                        const bool loud = (slot == 0 || slot == 1 || slot == 13 || (slot >= 25 && slot <= 28));
                        ps3::audio::playOverlayMono24k(g_cat.voicePcm.data() + off, len, loud ? 0.94f : 0.86f);
                        if (validRange(voicePtr, 0x18u))
                            wrU32(rdram, voicePtr + 0x14u, 0u); // release guest cSndSeVoice slot cleanly
                        SET_GPR_U64(ctx, 2, 0u);
                        ctx->pc = GPR_U32(ctx, 31);
                        if (g_cat.voiceLogCount < 24u) {
                            ++g_cat.voiceLogCount;
                            godhand::ps3::ttyLog("[GH-CAT] voice se=%d->%d slot=%d len=%u own=0x%08X",
                                                 seId, pickedSe, slot, len, ownerObj);
                            godhand::ps3::flushTtyLogs();
                        }
                        return;
                    }
                }
            }
        }
    }
    origFn(rdram, ctx, runtime);
}

static inline void runSetupModelChecked(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                        Ps3CoopGuestFn origFn, uint32_t obj) noexcept
{
    const bool ok = runOrigSync(rdram, ctx, runtime, origFn);
    if (__builtin_expect(ok && rdram && ctx && GPR_U32(ctx, 2) == 0u && g_setupFailLogCount < 24u, 0)) {
        ++g_setupFailLogCount;
        const uint16_t oid       = validRange(obj, 0x300u) ? rdU16(rdram, obj + 0x2FEu) : 0u;
        const uint32_t err24     = rdU32(rdram, kAddrSysState24);
        const uint32_t partsFree = validRange(kAddrPartsPool, 0x24u) ? rdU32(rdram, kAddrPartsPool + 0x1Cu) : 0u;
        const uint32_t meshFree  = validRange(kAddrMeshPool, 0x24u)  ? rdU32(rdram, kAddrMeshPool + 0x1Cu)  : 0u;
        godhand::ps3::ttyLog(
            "[GH-COOP][WARN] cModel_setupModel FAILED obj=0x%08X id=0x%04X err747A24=0x%08X partsFree=%u meshFree=%u spill=%u",
            obj, static_cast<unsigned>(oid), err24, partsFree, meshFree, g_heap2SpillCount);
        godhand::ps3::flushTtyLogs();
    }
}

void ps3_coop_hook_setupModel(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    const uint32_t obj     = GPR_U32(ctx, 4);
    const uint32_t origMd  = GPR_U32(ctx, 5);
    const uint32_t origTm3 = GPR_U32(ctx, 6);

    const bool isP2Setup = g_inP2Init || g_spawningP2 ||
                           (g_spawningP2Ptr != 0u && obj == g_spawningP2Ptr) ||
                           (rdram && g_p2 != 0u && obj == g_p2 && obj != rdU32(rdram, kAddrPlayerPtr)) ||
                           (rdram && g_p2Jacket != 0u && obj == g_p2Jacket && obj != rdU32(rdram, kAddrJacketPtr));

    if (__builtin_expect(!isP2Setup, 1)) {
        trackCustomP1SwappedObj(obj, false);
        uint16_t origBones = 0u;
        if (isP1CustomP1Active(rdram) && rdram && validRange(obj, 0x308u) && readScrBoneCountRdram(rdram, origMd, origBones)) {
            const uint16_t objId = rdU16(rdram, obj + 0x2FEu);
            uint32_t newMd = 0u;
            const char *tag = nullptr;

            if (objId == 0x0100u && origBones == 32u) {
                if (ensureCustomP1StagedInRdram(rdram)) {
                    for (size_t i = 0u; i < 4u; ++i)
                        g_custom_p1.csObjs[i] = 0u;
                    setCustomP1UnionMode(rdram, runtime, 1u);
                    newMd = g_custom_p1.guestPlAddr;
                    tag = "P1-body";
                }
            } else if (isCustomP1GameplayCoatId(objId) && origBones >= 1u && origBones <= 41u) {
                if (ensureCustomP1StagedInRdram(rdram)) {
                    wrU16(rdram, g_custom_p1.guestEmptyPlAddr + g_custom_p1.emptyMdbOff + 8u, origBones);
                    newMd = g_custom_p1.guestEmptyPlAddr;
                    tag = "P1-coat-hide";
                }
            } else if (isCustomP1CutsceneBodyId(objId) && (origBones == 32u || origBones == 29u || origBones == 37u)) {
                if (ensureCustomP1StagedInRdram(rdram)) {
                    g_custom_p1.elBodyCurBones = (origBones == 29u) ? 29u : 32u;
                    setCustomP1UnionMode(rdram, runtime, 2u);
                    trackCustomP1CsObj(obj, objId);
                    newMd = g_custom_p1.guestElBodyAddr;
                    tag = "CS-body";
                }
            } else if ((isCustomP1CutsceneHeadId(objId) || isCustomP1CutsceneGeneHeadScr(rdram, origMd)) && origBones == 33u) {
                if (ensureCustomP1StagedInRdram(rdram)) {
                    setCustomP1UnionMode(rdram, runtime, 2u);
                    trackCustomP1CsObj(obj, objId);
                    newMd = g_custom_p1.guestElHeadAddr;
                    tag = "CS-head-33";
                }
            } else if (isCustomP1CutsceneHandsId(objId) && origBones == 34u) {
                if (ensureCustomP1StagedInRdram(rdram)) {
                    newMd = g_custom_p1.guestElHandsAddr;
                    tag = "CS-hands-34";
                }
            } else if (isCustomP1CutsceneHideAddonId(objId) && origBones >= 1u && origBones <= 41u) {
                if (ensureCustomP1StagedInRdram(rdram)) {
                    const uint32_t slotAddr = (origBones == 41u) ? g_custom_p1.guestEmptyEl41Addr : g_custom_p1.guestEmptyElVarAddr;
                    wrU16(rdram, slotAddr + g_custom_p1.emptyMdbOff + 8u, origBones);
                    newMd = slotAddr;
                    tag = "CS-addon-hide";
                }
            }

            if (newMd != 0u) {
                SET_GPR_U32(ctx, 5, newMd);
                SET_GPR_U32(ctx, 6, g_custom_p1.guestTm3Addr);
                SET_GPR_U32(ctx, 8, 0u); // TM3, not T3L
                trackCustomP1SwappedObj(obj, true);
                if (g_custom_p1.swapLogCount < 48u) {
                    ++g_custom_p1.swapLogCount;
                    godhand::ps3::ttyLog("[GH-CUSTOM_P1] setupModel %s obj=0x%08X id=0x%04X bones=%u md=0x%08X tm3=0x%08X (orig=0x%08X/0x%08X)",
                                         tag, obj, static_cast<unsigned>(objId), static_cast<unsigned>(origBones),
                                         newMd, g_custom_p1.guestTm3Addr, origMd, origTm3);
                    godhand::ps3::flushTtyLogs();
                }
            }
        } else if (!isP1CustomP1Active(rdram) && rdram && validRange(obj, 0x308u) && readScrBoneCountRdram(rdram, origMd, origBones)) {
            // Non-CustomP1 modded costumes (DEMON=2/3, TIGER JOE=4/5, AZEL=6/7):
            // Retail cutscenes load separate el00/el01/el02/el03/el90/el93/el96 models where
            // el93 (Karate/Tiger Joe) and el96 (Carnival/Azel) are unmodded retail Gene costumes
            // (e.g., leopard/mesh outfit) and el01/el06 is Gene's separate head.
            // Substitute the active costume's complete full-body gameplay MD+TM3 from pinned
            // plXX.dat (0x00752C38) on the cutscene body objId and hide the separate retail
            // cutscene head/hands/addons so Tiger Joe, Demon, and Azel render with their exact
            // modded body & head in every cutscene!
            const uint16_t objId = rdU16(rdram, obj + 0x2FEu);
            const uint32_t plDat = rdU32(rdram, kAddrPlDatBufPtr);
            uint32_t plTm3 = 0u, plMd = 0u;
            uint16_t plBones = 0u;
            bool hasPlDat = false;
            if (validRange(plDat, 0x20u)) {
                const uint32_t nSub = rdU32(rdram, plDat + 0u);
                const uint32_t o0   = rdU32(rdram, plDat + 4u);  // [0] TM3
                const uint32_t o1   = rdU32(rdram, plDat + 8u);  // [1] MD
                if (nSub >= 4u && o0 < o1 && validRange(plDat + o0, 0x40u) && validRange(plDat + o1, 0x30u) &&
                    std::memcmp(rdram + plDat + o0, "TM3\0", 4u) == 0 &&
                    readScrBoneCountRdram(rdram, plDat + o1, plBones) && plBones >= 29u && plBones <= 41u) {
                    plTm3 = plDat + o0;
                    plMd  = plDat + o1;
                    hasPlDat = true;
                }
            }
            if (hasPlDat) {
                uint32_t newMd = 0u;
                uint32_t newTm3 = 0u;
                const char *tag = nullptr;
                if (isCustomP1CutsceneBodyId(objId) && (origBones == 32u || origBones == 29u || origBones == 37u)) {
                    newMd  = plMd;
                    newTm3 = plTm3;
                    tag    = "MOD-CS-body";
                } else if ((isCustomP1CutsceneHeadId(objId) || isCustomP1CutsceneGeneHeadScr(rdram, origMd)) &&
                           (origBones == 33u || origBones == 41u)) {
                    if (ensureCustomP1StagedInRdram(rdram)) {
                        const uint32_t slotAddr = (origBones == 41u) ? g_custom_p1.guestEmptyEl41Addr : g_custom_p1.guestEmptyPlAddr;
                        wrU16(rdram, slotAddr + g_custom_p1.emptyMdbOff + 8u, origBones);
                        newMd  = slotAddr;
                        newTm3 = g_custom_p1.guestTm3Addr;
                        tag    = "MOD-CS-head-hide";
                    }
                } else if (isCustomP1CutsceneHandsId(objId) && origBones == 34u) {
                    if (ensureCustomP1StagedInRdram(rdram)) {
                        wrU16(rdram, g_custom_p1.guestEmptyElVarAddr + g_custom_p1.emptyMdbOff + 8u, origBones);
                        newMd  = g_custom_p1.guestEmptyElVarAddr;
                        newTm3 = g_custom_p1.guestTm3Addr;
                        tag    = "MOD-CS-hands-hide";
                    }
                } else if (isCustomP1CutsceneHideAddonId(objId) && origBones >= 1u && origBones <= 41u) {
                    if (ensureCustomP1StagedInRdram(rdram)) {
                        const uint32_t slotAddr = (origBones == 41u) ? g_custom_p1.guestEmptyEl41Addr : g_custom_p1.guestEmptyElVarAddr;
                        wrU16(rdram, slotAddr + g_custom_p1.emptyMdbOff + 8u, origBones);
                        newMd  = slotAddr;
                        newTm3 = g_custom_p1.guestTm3Addr;
                        tag    = "MOD-CS-addon-hide";
                    }
                }
                if (newMd != 0u) {
                    SET_GPR_U32(ctx, 5, newMd);
                    SET_GPR_U32(ctx, 6, newTm3);
                    SET_GPR_U32(ctx, 8, 0u); // TM3, not T3L
                    trackCustomP1SwappedObj(obj, true);
                    if (g_custom_p1.swapLogCount < 48u) {
                        ++g_custom_p1.swapLogCount;
                        godhand::ps3::ttyLog("[GH-MOD-CS] setupModel %s obj=0x%08X id=0x%04X bones=%u->%u md=0x%08X tm3=0x%08X",
                                             tag, obj, static_cast<unsigned>(objId),
                                             static_cast<unsigned>(origBones), static_cast<unsigned>(plBones),
                                             newMd, newTm3);
                        godhand::ps3::flushTtyLogs();
                    }
                }
            }
        }
        runSetupModelChecked(rdram, ctx, runtime, origFn, obj);
        return;
    }

    trackCustomP1SwappedObj(obj, false);
    if (g_p2ActiveCostume <= 1u && rdram && validRange(obj, 0x308u) && ensureCatStagedInRdram(rdram)) {
        uint16_t origBones = 0u;
        if (readScrBoneCountRdram(rdram, origMd, origBones)) {
            const uint16_t objId = rdU16(rdram, obj + 0x2FEu);
            uint32_t newMd = 0u;
            const char *tag = nullptr;
            if (objId == 0x0100u && origBones >= 20u && origBones <= 45u) {
                newMd = g_cat.guestPlAddr;
                tag = "P2-cat-body";
            } else if (isCustomP1GameplayCoatId(objId) && origBones >= 1u && origBones <= 41u) {
                wrU16(rdram, g_cat.guestEmptyAddr + g_cat.emptyMdbOff + 8u, origBones);
                newMd = g_cat.guestEmptyAddr;
                tag = "P2-cat-coat-hide";
            }
            if (newMd != 0u) {
                SET_GPR_U32(ctx, 5, newMd);
                SET_GPR_U32(ctx, 6, g_cat.guestTm3Addr);
                SET_GPR_U32(ctx, 8, 0u); // TM3, not T3L
                trackCustomP1SwappedObj(obj, true);
                if (g_cat.swapLogCount < 24u) {
                    ++g_cat.swapLogCount;
                    godhand::ps3::ttyLog("[GH-CAT] setupModel %s obj=0x%08X id=0x%04X bones=%u md=0x%08X tm3=0x%08X (orig=0x%08X/0x%08X)",
                                         tag, obj, static_cast<unsigned>(objId), static_cast<unsigned>(origBones),
                                         newMd, g_cat.guestTm3Addr, origMd, origTm3);
                    godhand::ps3::flushTtyLogs();
                }
                const bool logPost = (objId == 0x0100u && g_cat.swapLogCount <= 24u);
                origFn(rdram, ctx, runtime);
                if (logPost) {
                    godhand::ps3::ttyLog("[GH-CAT] setupModel post obj=0x%08X fl250=0x%08X ret=%u",
                                         obj, rdU32(rdram, obj + 0x250u), GPR_U32(ctx, 2));
                    godhand::ps3::flushTtyLogs();
                }
                return;
            }
        }
    }

    const bool isP2AltBody = (g_spawningP2 && obj == g_spawningP2Ptr) || (g_p2 != 0u && obj == g_p2);
    const bool isP2AltJkt  = (g_spawningP2 && validRange(obj, 0x308u) && rdU16(rdram, obj + 0x2FEu) == 0x101u) ||
                             (g_p2Jacket != 0u && obj == g_p2Jacket);
    if (!g_spawningP2 && !isP2AltBody && !isP2AltJkt) {
        origFn(rdram, ctx, runtime);
        return;
    }
    if (g_p2ActiveCostume > 1u && g_costumeCache.valid && rdram) {
        if (isP2AltBody) {
            // Keep p2->+0x304 pointing at P1's shared plXX.dat; setMotionInfo hook streams P2's own MOT/SEQs!
            SET_GPR_U32(ctx, 5, g_costumeCache.guestMdAddr);  // $a1 = MD
            SET_GPR_U32(ctx, 6, g_costumeCache.guestTm3Addr); // $a2 = TM3
            SET_GPR_U32(ctx, 8, 0u);                          // $t0 = 0 (TM3, not T3L)
            godhand::ps3::ttyLog("[GH-COOP] setupModel P2 body obj=0x%08X cost=%s md=0x%08X tm3=0x%08X (orig=0x%08X/0x%08X)",
                                 obj, costumeName(g_costumeCache.loadedCostumeNo),
                                 g_costumeCache.guestMdAddr, g_costumeCache.guestTm3Addr, origMd, origTm3);
            godhand::ps3::flushTtyLogs();
        } else if (isP2AltJkt) {
            // Companion scarf/coat/belt (pl06/pl08/pl12): full archive uploaded at kP2CostumeCompBase
            const uint32_t mdOff  = rdU32(rdram, kP2CostumeCompBase + 4u);
            const uint32_t tm3Off = rdU32(rdram, kP2CostumeCompBase + 8u);
            if (mdOff < kP2CostumeCompMax && tm3Off < kP2CostumeCompMax) {
                wrU32(rdram, obj + 0x304u, kP2CostumeCompBase);
                SET_GPR_U32(ctx, 5, kP2CostumeCompBase + mdOff);
                SET_GPR_U32(ctx, 6, kP2CostumeCompBase + tm3Off);
                SET_GPR_U32(ctx, 8, 0u);                      // $t0 = 0 (TM3, not T3L)
                godhand::ps3::ttyLog("[GH-COOP] setupModel P2 jkt obj=0x%08X cost=%s md=0x%08X tm3=0x%08X (orig=0x%08X/0x%08X)",
                                     obj, costumeName(g_costumeCache.loadedCostumeNo),
                                     kP2CostumeCompBase + mdOff, kP2CostumeCompBase + tm3Off, origMd, origTm3);
                godhand::ps3::flushTtyLogs();
            } else {
                godhand::ps3::ttyLog("[GH-COOP] WARN: setupModel P2 jkt obj=0x%08X bad offsets mdOff=0x%X tm3Off=0x%X",
                                     obj, mdOff, tm3Off);
                godhand::ps3::flushTtyLogs();
            }
        }
    } else if (obj == g_spawningP2Ptr && g_p2ActiveCostume > 1u) {
        godhand::ps3::ttyLog("[GH-COOP] WARN: setupModel P2 body obj=0x%08X cache invalid!", obj);
        godhand::ps3::flushTtyLogs();
    }
    origFn(rdram, ctx, runtime);
}

// -----------------------------------------------------------------------------
// 4. CreatePlayer Hook (0x0031C4E0) — spawn P2 + costume + camera + respawn
// -----------------------------------------------------------------------------
static void trySpawnP2Now(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, const char *source) noexcept
{
    if (!rdram || !ctx || !runtime)
        return;
    if (!g_coopActive.load(std::memory_order_relaxed) || g_p2 != 0u)
        return;
    if (runtime->eeScheduler().transferPending() || runtime->isStopRequested()) {
        g_needSpawnP2 = true;
        return;
    }

    const uint32_t curP1 = rdU32(rdram, kAddrPlayerPtr);
    const uint16_t room  = rdU16(rdram, kAddrCurRoomId);
    if (isNonGameplayRoom(room) || !validRange(curP1, 0x690u))
        return; // non-gameplay rooms (Title 0x20, Stage Clear/Map 0x21..0x23, cutscene rooms 0x01..0x08) stay 1P fullscreen

    g_p1 = curP1;
    const uint32_t jktFromObj = rdU32(rdram, g_p1 + 0x68Cu);
    g_p1Jacket = validRange(jktFromObj, 0x2F4u) ? jktFromObj : rdU32(rdram, kAddrJacketPtr);
    g_atomicP1.store(g_p1, std::memory_order_release);
    g_atomicP1Jacket.store(g_p1Jacket, std::memory_order_release);

    ++g_spawnAttempts;

    // Refresh P1 profile (revive P1 if entering next stage/area after P1 died!)
    captureProfileFromRam(rdram, 0, false);
    if (g_pendingRespawnOnSpawn || g_pendingJoinCheckpoint || g_dead[0] || g_dying[0]) {
        g_dead[0] = false;
        g_dying[0] = false;
        g_dyingTimer[0] = 0u;
        g_dyingElapsed[0] = 0u;
        g_prof[0].vital = std::max<int32_t>(100, g_prof[0].vitalMax);
        const int16_t hp1 = static_cast<int16_t>(std::clamp<int32_t>(g_prof[0].vitalMax, 100, 32767));
        wrS16(rdram, g_p1 + 0x548u, hp1);
        wrS16(rdram, g_p1 + 0x54Au, hp1);
        applyProfileToRam(rdram, 0);
    }

    if (!g_prof[1].initialized) {
        initFreshP2Profile(rdram);
    } else {
        // Propagate any shared upgrades P1 bought between rooms (e.g. in r000 shop while P2 was despawned)
        const int32_t oldMax = g_prof[1].vitalMax;
        const uint8_t oldCap = std::clamp<uint8_t>(g_prof[1].reelItemNum, 2u, 6u);
        const uint8_t oldCst = std::clamp<uint8_t>(g_prof[1].comboST, 4u, 6u);
        const int32_t newMax = std::clamp<int32_t>(g_prof[0].vitalMax, 40, 32767);
        const uint8_t newCap = std::clamp<uint8_t>(g_prof[0].reelItemNum, 2u, 6u);
        const uint8_t newCst = std::clamp<uint8_t>(g_prof[0].comboST, 4u, 6u);
        g_prof[1].vitalMax    = newMax;
        g_prof[1].vitalItem   = g_prof[0].vitalItem;
        g_prof[1].tensionItem = g_prof[0].tensionItem;
        g_prof[1].reelItemNum = newCap;
        if (newMax > oldMax && !g_dead[1] && !g_dying[1])
            g_prof[1].vital = newMax;
        addGodOrbsPacked(g_prof[1].godItem, newCap, (newCap > oldCap) ? static_cast<uint8_t>(newCap - oldCap) : 0u);
        if (newCst > oldCst)
            propagateComboSlotsToProfile(g_prof[1], newCst);
        else
            g_prof[1].comboST = newCst;
        if (g_prof[1].heatValid) {
            const float hMax = 120.0f + 30.0f * static_cast<float>(g_prof[1].tensionItem);
            const float hCur = std::clamp(ps3::le_load_f32(g_prof[1].heatSysBytes + 0x04u), 0.0f, hMax);
            ps3::le_store_f32(g_prof[1].heatSysBytes + 0x00u, hMax);
            ps3::le_store_f32(g_prof[1].heatSysBytes + 0x04u, hCur);
            ps3::le_store_u32(g_prof[1].heatSysBytes + 0x14u, computeHeatLv(hCur, hMax));
        }
    }
    if (g_pendingRespawnOnSpawn || g_pendingJoinCheckpoint || g_dead[1] || g_dying[1] || g_prof[1].vital <= 0) {
        if ((g_dead[1] || g_dying[1]) && !g_pendingJoinCheckpoint)
            showToast("P2 REVIVED!", 150u, 0xFF66FF99u);
        g_dead[1] = false;
        g_dying[1] = false;
        g_dyingTimer[1] = 0u;
        g_dyingElapsed[1] = 0u;
        g_prof[1].vital = std::max<int32_t>(40, g_prof[1].vitalMax);
    } else {
        g_prof[1].vital = std::clamp<int32_t>(g_prof[1].vital, 1, std::max<int32_t>(40, g_prof[1].vitalMax));
    }
    g_bothDeadTriggered = false;
    wrU32(rdram, kAddrSysState24, rdU32(rdram, kAddrSysState24) & ~0x00000008u);
    clearSoloDeathScenarioMask(rdram);
    {
        const uint32_t ckSpawn = rdU32(rdram, kAddrCockpitPtr);
        if (validRange(ckSpawn, kCockGameOverStateOff + 1u))
            wrU8(rdram, ckSpawn + kCockGameOverStateOff, 0u);
    }

    // Select P2's own persisted costume (0..1 = Cat Fighter default; 2..7 = modded _DATA.AFS character).
    // Sync 2X bit 0 to P1's active stage mode (Stage 8-1/8-6 2X) while keeping base costume independent.
    const uint8_t p1Costume = (g_prof[0].costumeNo <= 7u) ? g_prof[0].costumeNo : 0u;
    g_p1ActiveCostume       = p1Costume;
    const uint8_t p2Base    = (g_prof[1].costumeNo <= 7u) ? static_cast<uint8_t>(g_prof[1].costumeNo & ~1u) : 0u;
    const uint8_t p2Costume = static_cast<uint8_t>(p2Base | (p1Costume & 1u));
    g_p2ActiveCostume       = p2Costume;
    g_prof[1].costumeNo     = p2Costume;
    g_prof[1].prevCostumeNo = p2Costume;
    resetP2MovesetStaging();
    if (p2Costume != p1Costume)
        (void)loadP2MovesetIntoHostCache(p2Costume);
    const bool wantCatP2    = (p2Costume <= 1u);
    const bool usingCatP2   = wantCatP2 && ensureCatStagedInRdram(rdram);
    const bool loadedAlt    = (!usingCatP2 && p2Costume > 1u)
                                  ? uploadCostumeToRdram(rdram, p2Costume)
                                  : false;

    // Snapshot P1's cPlCamera so P2's Initialize / pl00_reset never hijacks P1's +0x3F0/+0x430 target
    uint8_t savedP1Cam[kPlCameraSize];
    std::memcpy(savedP1Cam, rdram + kAddrCamMgr, kPlCameraSize);
    const uint32_t savedActiveCam = rdU32(rdram, kAddrActiveCamPtr);

    // Temporarily bind P2 profile so pl00::Initialize configures P2's exact vital & costume hand meshes
    bindProfile(rdram, 1);

    // Spawn P2 pl00 instance through retail CreateObj(0x100, 0xFFFF) synchronously!
    bool createOk = false;
    const uint32_t p2 = callGuest(rdram, ctx, runtime, kFnCreateObj, 0x100u, 0xFFFFu, 0u, 0u, &createOk);
    if (createOk && validRange(p2, 0x1690u)) {
        bool initOk = true;
        const uint32_t vtbl = rdU32(rdram, p2 + 0x214u);
        if (validRange(vtbl, 0x48u)) {
            const int16_t  delta  = rdS16(rdram, vtbl + 0x40u);
            const uint32_t initFn = rdU32(rdram, vtbl + 0x44u);
            g_inP2Init      = true;
            g_spawningP2    = loadedAlt;
            g_spawningP2Ptr = p2;
            (void)callGuest(rdram, ctx, runtime, initFn,
                            static_cast<uint32_t>(static_cast<int32_t>(p2) + delta),
                            0u, 0u, 0u, &initOk);
            g_inP2Init      = false;
            g_spawningP2    = false;
            g_spawningP2Ptr = 0u;
        }
        g_p2       = p2;
        g_p2Jacket = rdU32(rdram, p2 + 0x68Cu);

        // Apply shared MaxHP cap onto both players while keeping each player's own live HP!
        const int16_t max16 = static_cast<int16_t>(std::clamp<int32_t>(g_prof[1].vitalMax, 40, 32767));
        const int16_t p2Hp  = static_cast<int16_t>(std::clamp<int32_t>(g_prof[1].vital, 1, max16));
        wrS16(rdram, g_p1 + 0x548u, max16);
        wrS16(rdram, g_p2 + 0x548u, max16);
        wrS16(rdram, g_p2 + 0x54Au, p2Hp);

        // Position P2 cleanly beside P1 (perpendicular to P1's spawn yaw)
        float p1x = rdF32(rdram, kAddrSpawnPos + 0u);
        float p1y = rdF32(rdram, kAddrSpawnPos + 4u);
        float p1z = rdF32(rdram, kAddrSpawnPos + 8u);
        getObjPos(rdram, g_p1, p1x, p1y, p1z);
        const float p1Yaw = rdF32(rdram, g_p1 + 0x104u);
        placePlayerBeside(rdram, ctx, runtime, g_p2, p1x, p1y, p1z, p1Yaw, 1.15f, true);
        wrU32(rdram, kAddrPlayerPtr, g_p2);
        callGuest(rdram, ctx, runtime, kFnPlReset, g_p2);
        clearPlayerSuspendAndSolidDisable(rdram, g_p2, g_p2Jacket, 1, "spawn");
        ensurePlayersSolidUnits(rdram, ctx, runtime, "spawn");

        // Restore P1's cPlCamera, globals & profile before cloning P2's camera
        std::memcpy(rdram + kAddrCamMgr, savedP1Cam, kPlCameraSize);
        setPlCamTarget(rdram, kAddrCamMgr, g_p1);
        wrU32(rdram, kAddrActiveCamPtr, savedActiveCam);
        wrU32(rdram, kAddrPlayerPtr, g_p1);
        wrU32(rdram, kAddrJacketPtr, g_p1Jacket);
        bindProfile(rdram, 0);
        resetTrackedUpgradeCaps();
        syncSharedUpgradeCaps(rdram);
        resetActionBtnShadows(rdram);
        initPartsCamShadows(rdram);
        resetVisPtrShadows();
        syncP2CameraToPlayer(rdram, ctx, runtime);
        g_pendingRespawnOnSpawn = false;
        g_pendingJoinCheckpoint = false;
        g_needSpawnP2           = false;
        g_firstSplitFrame       = true;
        g_atomicP2.store(g_p2, std::memory_order_release);
        g_atomicP2Jacket.store(g_p2Jacket, std::memory_order_release);

        // Snapshot P2 checkpoint at stage entry
        g_checkpointP2    = g_prof[1];
        g_hasCheckpointP2 = true;

        godhand::ps3::ttyLog("[GH-COOP] Spawned P2=0x%08X (jkt=0x%08X initOk=%d) beside P1=0x%08X (jkt=0x%08X p1Cost=%u) "
                             "in room=0x%04X via %s costume=%s(%s) pos=(%.2f,%.2f,%.2f)",
                             g_p2, g_p2Jacket, initOk ? 1 : 0, g_p1, g_p1Jacket,
                             static_cast<unsigned>(g_prof[0].costumeNo),
                             static_cast<unsigned>(room), source,
                             costumeName(g_p2ActiveCostume), loadedAlt ? "iso" : "shared",
                             p1x, p1y, p1z);
        godhand::ps3::flushTtyLogs();
    } else {
        // Restore P1 safely if actor heap allocation failed; keep g_needSpawnP2 for bounded retry
        std::memcpy(rdram + kAddrCamMgr, savedP1Cam, kPlCameraSize);
        setPlCamTarget(rdram, kAddrCamMgr, g_p1);
        wrU32(rdram, kAddrActiveCamPtr, savedActiveCam);
        wrU32(rdram, kAddrPlayerPtr, g_p1);
        wrU32(rdram, kAddrJacketPtr, g_p1Jacket);
        bindProfile(rdram, 0);
        g_needSpawnP2 = (g_spawnAttempts < 8u);
        godhand::ps3::ttyLog("[GH-COOP] WARN: CreateObj(0x100) for P2 returned 0x%08X (ok=%d attempt=%u via %s) in room=0x%04X",
                             p2, createOk ? 1 : 0, g_spawnAttempts, source, static_cast<unsigned>(room));
        godhand::ps3::flushTtyLogs();
    }
}

void ps3_coop_hook_createPlayer(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    const uint32_t entryRa = ctx ? GPR_U32(ctx, 31) : 0u;
    origFn(rdram, ctx, runtime);

    if (!rdram || !ctx || !runtime)
        return;

    // CreatePlayer waits on async pl00.dat DVD loads (func_2D5AA0) and can legitimately unwind
    // mid-function on eeCheckpointDue(). Defer P2 spawn until CreatePlayer actually completes
    // (or the first ready gameLoop tick if EeScheduler resumes past this entry wrapper).
    if (ctx->pc != entryRa) {
        if (g_coopActive.load(std::memory_order_relaxed)) {
            g_needSpawnP2   = true;
            g_spawnAttempts = 0u;
        }
        return;
    }

    g_p1       = rdU32(rdram, kAddrPlayerPtr);
    const uint32_t jktFromObj = validRange(g_p1, 0x690u) ? rdU32(rdram, g_p1 + 0x68Cu) : 0u;
    g_p1Jacket = validRange(jktFromObj, 0x2F4u) ? jktFromObj : rdU32(rdram, kAddrJacketPtr);
    g_p2       = 0u;
    g_p2Jacket = 0u;
    g_p2CamReady = false;
    g_spawnAttempts = 0u;
    g_atomicP1.store(g_p1, std::memory_order_release);
    g_atomicP2.store(0u, std::memory_order_release);
    g_atomicP1Jacket.store(g_p1Jacket, std::memory_order_release);
    g_atomicP2Jacket.store(0u, std::memory_order_release);

    if (!g_coopActive.load(std::memory_order_relaxed))
        return;

    trySpawnP2Now(rdram, ctx, runtime, "createPlayer");
}

// -----------------------------------------------------------------------------
// 5. GameLoop Wrapper (called from ps3_60fps_hook_gameLoop @ 0x002A6690)
// -----------------------------------------------------------------------------
void ps3_coop_on_gameloop_around(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                 Ps3CoopGuestFn origFn) noexcept
{
    // Run before every early return. A stopped MoveObj must never strand the players.
    ps3_coop_slingshot_on_frame(rdram, ctx, runtime);
    if (rdram && g_pendingStageWarp && (!ctx || ctx->pc == kFnGameLoop)) {
        executePendingStageWarp(rdram, ctx, runtime);
    }
    if (!rdram || !g_coopActive.load(std::memory_order_relaxed)) {
        if (rdram && rdU8(rdram, kAddrNowLoadingFlag) == 0u)
            ensureEverythingUnlocked(rdram);
        updateOverlayBadges(rdram, false);
        origFn(rdram, ctx, runtime);
        return;
    }

    if (rdU8(rdram, kAddrNowLoadingFlag) == 0u)
        ensureEverythingUnlocked(rdram);

    // Track exact start of frame work right after retail 0x30AF48 KickOtDma (excludes VSync sleep!).
    if (!ctx || ctx->pc == kFnGameLoop) {
        g_frameStartUs      = nowUs();
        g_frameTransStartUs = 0ull;
        g_frameTransUs      = 0ull;
        g_frameTransSlot    = 0;
        g_p1HudDeferred     = false;
        g_frameAltHalf      = false;
        g_frameAltSlot      = 0;
    }

    initHudShadowsIfNeeded(rdram);
    if (!g_actBtnInit)
        resetActionBtnShadows(rdram);

    // Deferred P2 spawn safety net: if CreatePlayer unwound mid-wait on async pl00.dat load,
    // or a room reload recreated P1 outside our entry wrapper, spawn P2 cleanly on the first ready tick!
    if (g_p2 == 0u && g_needSpawnP2 && g_spawnAttempts < 8u &&
        rdU8(rdram, kAddrCGameState) == 4u &&
        rdU8(rdram, kAddrNowLoadingFlag) == 0u &&
        rdU16(rdram, kAddrCurRoomId) != 0x20u &&
        validRange(rdU32(rdram, kAddrPlayerPtr), 0x690u))
    {
        trySpawnP2Now(rdram, ctx, runtime, "gameLoop");
    }

    // Re-enforce 1-down survival at top of frame too (in case previous gameLoop unwound mid-frame)
    g_p2ActBtnTickedThisFrame = false;
    const bool p1DownTop = g_dead[0] || g_dying[0];
    const bool p2DownTop = g_dead[1] || g_dying[1];
    if (p1DownTop ^ p2DownTop) {
        wrU32(rdram, kAddrSysState24, rdU32(rdram, kAddrSysState24) & ~0x00000008u);
        clearSoloDeathScenarioMask(rdram);
        const uint32_t ck = rdU32(rdram, kAddrCockpitPtr);
        if (validRange(ck, kCockGameOverStateOff + 1u))
            wrU8(rdram, ck + kCockGameOverStateOff, 0u);
    }

    // Handle START button menu ownership BEFORE retail checks P1's pause bit
    const uint32_t sub = rdU32(rdram, kAddrSubScrPtr);
    const bool subOpenBefore = validRange(sub, 0x54u) && rdS16(rdram, sub + 0x50u) != 0;
    const bool rouletteOpenBefore = isRoulettePendingOrOpen(rdram);

    // Pass 59b: Keep shared upgrade caps synchronized (even in r000 shop where g_p2==0)
    if (rdU8(rdram, kAddrNowLoadingFlag) == 0u)
        syncSharedUpgradeCaps(rdram);

    // Pass 59: Guard against stuck camera/white-fade soft-locks
    if (g_p1 != 0u && g_p2 != 0u && rdU8(rdram, kAddrCGameState) == 4u && rdU8(rdram, kAddrNowLoadingFlag) == 0u) {

        // 1) Recover P1's borrowed camera immediately if a soft-event ended
        if (g_evtBorrowedCam && !isFullScreenEventActive(rdram))
            restoreBorrowedEventCam(rdram);

        // 2) Recover global cPartsCamera (0x40) stranded after a non-event grab/pummel or Pause menu close
        const uint32_t camClsTop = rdU32(rdram, kAddrActiveCamClass);
        if (camClsTop == 0x40u && !isFullScreenEventActive(rdram) && !subOpenBefore) {
            const uint32_t partsObj = rdU32(rdram, kAddrCamMgr + kPartsCameraOff + 0x360u);
            const bool partsDead = !validRange(partsObj, 0x254u) ||
                                   ((rdU32(rdram, partsObj + 0x250u) & 0x80008000u) != 0u);
            const bool p1Idle = validRange(g_p1, 0x2F8u) &&
                                rdU8(rdram, g_p1 + 0x2F4u) == 0u && rdU8(rdram, g_p1 + 0x2F5u) == 0u;
            const bool p2Idle = validRange(g_p2, 0x2F8u) &&
                                rdU8(rdram, g_p2 + 0x2F4u) == 0u && rdU8(rdram, g_p2 + 0x2F5u) == 0u;
            if (partsDead || (p1Idle && p2Idle)) {
                if (++g_globalPartsCamStuckFrames >= 15u) {
                    wrU32(rdram, kAddrActiveCamClass, 0x01u);
                    wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
                    setPlCamTarget(rdram, kAddrCamMgr, g_p1);
                    clearPartsCamState();
                    g_globalPartsCamStuckFrames = 0u;
                    godhand::ps3::ttyLog(
                        "[GH-COOP][RECOVER] Unstuck global cPartsCamera (0x40 -> 0x01) partsObj=0x%08X dead=%d "
                        "gfl=0x%08X sfl=0x%08X t2c=0x%08X",
                        partsObj, partsDead ? 1 : 0,
                        rdU32(rdram, kAddrGameFlags), rdU32(rdram, kAddrSysFlags), rdU32(rdram, kAddrTransient2C));
                    godhand::ps3::flushTtyLogs();
                }
            } else {
                g_globalPartsCamStuckFrames = 0u;
            }
        } else {
            g_globalPartsCamStuckFrames = 0u;
        }

        // 3) Solid white-screen door/fade stall diagnostics + safe recovery
        const uint8_t  fadeStat   = rdU8(rdram, kAddrFadeObj + 0x1Cu);
        const uint32_t fadeEndCol = rdU32(rdram, kAddrFadeObj + 0x14u);
        const bool opaqueWhiteHold =
            (fadeStat == 4u) &&
            ((fadeEndCol >> 24u) >= 0x7Eu) &&
            ((fadeEndCol & 0xFFu) >= 0x7Fu) &&
            (((fadeEndCol >> 8u) & 0xFFu) >= 0x7Fu) &&
            (((fadeEndCol >> 16u) & 0xFFu) >= 0x7Fu);
        if (opaqueWhiteHold && !subOpenBefore) {
            ++g_whiteFadeStallFrames;
            const uint32_t gfl = rdU32(rdram, kAddrGameFlags);
            // Orphaned SubScr flag (0x08000000) with sub+0x50==0 stalls func_002006B8 forever on solid white!
            if (g_whiteFadeStallFrames == 60u && (gfl & 0x08000000u) != 0u) {
                wrU32(rdram, kAddrGameFlags, gfl & ~0x08000000u);
                godhand::ps3::ttyLog(
                    "[GH-COOP][RECOVER] Cleared orphaned SubScr flag 0x08000000 during white fade (gfl=0x%08X door14=0x%04X d38=%d d39=%d)",
                    gfl, static_cast<unsigned>(rdU16(rdram, kAddrDoorMgr + 0x14u)),
                    static_cast<int>(rdS8(rdram, kAddrDoorMgr + 0x38u)),
                    static_cast<int>(rdS8(rdram, kAddrDoorMgr + 0x39u)));
                godhand::ps3::flushTtyLogs();
            }
            if (g_whiteFadeStallFrames >= 90u && !g_whiteFadeLogged) {
                g_whiteFadeLogged = true;
                godhand::ps3::ttyLog(
                    "[GH-COOP][DIAG] Solid white fade held %uf room=0x%04X gfl=0x%08X sfl=0x%08X stp=0x%08X t2c=0x%08X "
                    "s24=0x%08X cam=0x%X fade=(st=%u col=%08X->%08X) door=(r=0x%04X s38=%d s39=%d pend=%d)",
                    g_whiteFadeStallFrames, static_cast<unsigned>(rdU16(rdram, kAddrCurRoomId)),
                    gfl, rdU32(rdram, kAddrSysFlags), rdU32(rdram, kAddrStopFlags), rdU32(rdram, kAddrTransient2C),
                    rdU32(rdram, kAddrSysState24), camClsTop, static_cast<unsigned>(fadeStat),
                    rdU32(rdram, kAddrFadeObj + 0x10u), fadeEndCol,
                    static_cast<unsigned>(rdU16(rdram, kAddrDoorMgr + 0x14u)),
                    static_cast<int>(rdS8(rdram, kAddrDoorMgr + 0x38u)),
                    static_cast<int>(rdS8(rdram, kAddrDoorMgr + 0x39u)),
                    g_doorExecPending ? 1 : 0);
                godhand::ps3::flushTtyLogs();
            }
            if (g_whiteFadeStallFrames >= 150u && (gfl & 0x02000000u) != 0u) {
                wrU32(rdram, kAddrGameFlags, gfl & ~0x0A000000u);
                wrU32(rdram, kAddrStopFlags, rdU32(rdram, kAddrStopFlags) & ~0x04D10000u);
                wrU32(rdram, kAddrSysFlags,  rdU32(rdram, kAddrSysFlags)  & ~0x00100000u);
                const uint32_t scen = rdU32(rdram, kAddrScenarioPtr);
                if (validRange(scen, 0x4Cu))
                    wrU32(rdram, scen + 0x48u, rdU32(rdram, scen + 0x48u) & ~0x1u);
                wrU8(rdram, kAddrDoorMgr + 0x38u, 0u);
                wrU8(rdram, kAddrDoorMgr + 0x39u, 0u);
                g_doorExecPending = false;
                (void)callGuest7(rdram, ctx, runtime, kFnFadeStart,
                                 kAddrFadeObj, 0u, 8u, 0u, fadeEndCol, fadeEndCol & 0x00FFFFFFu, 15u);
                g_whiteFadeStallFrames = 0u;
                g_whiteFadeLogged      = false;
                godhand::ps3::ttyLog("[GH-COOP][RECOVER] Unstuck solid white door fade (restored flags & faded in)");
                godhand::ps3::flushTtyLogs();
            }
        } else {
            g_whiteFadeStallFrames = 0u;
            g_whiteFadeLogged      = false;
        }
    } else {
        g_globalPartsCamStuckFrames = 0u;
        g_whiteFadeStallFrames      = 0u;
        g_whiteFadeLogged           = false;
    }
    if (!subOpenBefore && !rouletteOpenBefore && !isInlineSplitDialogue(rdram) && g_padSnapValid &&
        rdS16(rdram, kAddrPauseCooldown) == 0 &&
        (rdU32(rdram, kAddrGameFlags) & 0x32206000u) == 0u &&
        (rdU32(rdram, kAddrStopFlags) & 0x02000000u) == 0u &&
        (rdU32(rdram, kAddrSysState24) & 0x00000008u) == 0u)
    {
        const uint64_t p1ActEdge = ps3::le_load_u64(g_padAction[0] + 0x28u);
        const uint64_t p2ActEdge = ps3::le_load_u64(g_padAction[1] + 0x28u);
        const uint32_t p1BtnEdge = ps3::le_load_u32(g_padDecoded[0] + 0x08u);
        const uint32_t p2BtnEdge = ps3::le_load_u32(g_padDecoded[1] + 0x08u);
        const bool p1Start = !g_dying[0] && (((p1ActEdge & 0x00200000ull) != 0ull) || ((p1BtnEdge & kBtnStart) != 0u));
        const bool p2Start = !g_dying[1] && (((p2ActEdge & 0x00200000ull) != 0ull) || ((p2BtnEdge & kBtnStart) != 0u));

        if (p1Start) {
            g_menuOwner = 0;
        } else if (p2Start && g_p2 != 0u && validRange(sub, 0x54u)) {
            const bool canP2Pause = g_dead[1] || (callGuest(rdram, ctx, runtime, kFnPlCkSubScreen, g_p2) == 1u);
            if (canP2Pause) {
                g_menuOwner = 1;
                bindFullContext(rdram, 1, true, false);
                callGuest(rdram, ctx, runtime, kFnSubScrOn, sub, 0u, 0u, 0u);
                // Clear P1's pause bit so retail doesn't immediately re-trigger/toggle
                wrU64(rdram, kAddrPad0ActEdge64, rdU64(rdram, kAddrPad0ActEdge64) & ~0x00200000ull);
                bindFullContext(rdram, 0, true, false);
                godhand::ps3::ttyLog("[GH-COOP] P2 opened Pause Menu");
            }
        }
    }

    // Set widened aspect divisor during live split-screen so P1 & P2 cameras project un-squished
    const bool splitNow = shouldRenderSplitScreen(rdram);
    const float prevAspect = rdF32(rdram, kAddrAspectDiv);
    if (splitNow)
        wrF32(rdram, kAddrAspectDiv, splitAspectDivisor());
    else if (prevAspect > 1.5f)
        wrF32(rdram, kAddrAspectDiv, kDefaultAspectDiv);

    // Ensure P1 HUD & context are bound entering retail cGame_gameLoop (so P1 Trans builds P1's half)
    bindFullContext(rdram, 0, true, true);
    bindHudShadow(rdram, 0);
    releaseRouletteOwnerIfClosed(rdram);
    restoreMaskedType3Entries(rdram, 0);
    sanitizeActionBtnForSlot(rdram, ctx, runtime, 0);
    g_rlOpenBeforeP1ActBtn = isRoulettePendingOrOpen(rdram);
    if (g_rouletteOwner == 1 && g_rlOpenBeforeP1ActBtn)
        maskActiveType3Entries(rdram, 0);
    if (g_pendingScenTriggerFrames > 0u) {
        --g_pendingScenTriggerFrames;
        if (g_pendingScenTriggerFrames == 0u)
            g_pendingScenTriggerSlot = -1;
    }
    g_p1EdgeBeforeActBtn  = g_padSnapValid ? ps3::le_load_u32(g_padDecoded[0] + 0x08u) : 0u;
    g_fullEvtBeforeActBtn = isRawSoftOrFullEvent(rdram) || hasActiveMessage(rdram);

    const uint32_t entryRa = ctx ? GPR_U32(ctx, 31) : 0u;
    origFn(rdram, ctx, runtime);
    // Keep cGame_gameLoop interruptible; if it yielded mid-frame, skip premature post-frame cleanup.
    if (ctx && ctx->pc != entryRa)
        return;

    if (rdU8(rdram, kAddrNowLoadingFlag) == 0u)
        syncSharedUpgradeCaps(rdram);

    // Enforce 1-down dying/survival vs 2-down Game Over (one-shot latch prevents double Retry!)
    auto checkStartDying = [&](int i, uint32_t pl) noexcept {
        if (pl == 0u || !validRange(pl, 0x550u) || g_dead[i] || g_dying[i])
            return;
        const int16_t hp = rdS16(rdram, pl + 0x54Au);
        const uint8_t m  = rdU8(rdram, pl + 0x2F4u);
        if (hp <= 0 || m == 2u) {
            g_dying[i]        = true;
            g_dyingTimer[i]   = (rdram[kAddrFrameDivider] >= 2u) ? 90u : 180u;
            g_dyingElapsed[i] = 0u;
            g_prof[i].vital   = 0;
            godhand::ps3::ttyLog("[GH-COOP] P%d DYING (hp=%d m=%u partnerDead=%d/%d) - playing fall in own half",
                                 i + 1, static_cast<int>(hp), static_cast<unsigned>(m),
                                 g_dead[i ^ 1] ? 1 : 0, g_dying[i ^ 1] ? 1 : 0);
        }
    };
    checkStartDying(0, g_p1);
    checkStartDying(1, g_p2);

    const bool p1DownEnd = g_dead[0] || g_dying[0];
    const bool p2DownEnd = g_dead[1] || g_dying[1];
    if (p1DownEnd ^ p2DownEnd) {
        // Keep game alive while one player still stands!
        wrU32(rdram, kAddrSysState24, rdU32(rdram, kAddrSysState24) & ~0x00000008u);
        clearSoloDeathScenarioMask(rdram);
        const uint32_t ck = rdU32(rdram, kAddrCockpitPtr);
        if (validRange(ck, kCockGameOverStateOff + 1u))
            wrU8(rdram, ck + kCockGameOverStateOff, 0u);
    } else if (p1DownEnd && p2DownEnd) {
        // Both down -> promote both to dead and pulse retail Game Over bit 0x8 ONCE!
        // (cCockpit_trans @ 0x141500 clears bit 0x8 when opening Retry; re-setting it every frame
        // previously caused a second Retry prompt immediately after reloading the checkpoint!)
        g_dead[0]           = true;
        g_dead[1]           = true;
        g_dying[0]          = false;
        g_dying[1]          = false;
        g_partsCamActive[0] = false;
        g_partsCamActive[1] = false;
        if (!g_bothDeadTriggered) {
            g_bothDeadTriggered = true;
            wrU32(rdram, kAddrSysState24, rdU32(rdram, kAddrSysState24) | 0x00000008u);
            godhand::ps3::ttyLog("[GH-COOP] Both players down -> triggering Game Over / Continue (one-shot)");
        }
    }

    // Restore any masked P1 type-3 entry and release Roulette owner immediately once cCockRoulette is idle
    // (state==0 && !(flag & 0x40000000)); post-wheel attack states 0x18..0x2A do not use cCockRoulette!
    bindActionBtn(rdram, 0);
    restoreMaskedType3Entries(rdram, 0);
    releaseRouletteOwnerIfClosed(rdram);

    // Restore default aspect when leaving split-screen (cutscenes / menus / FMV / game over)
    const bool splitAfter = shouldRenderSplitScreen(rdram);
    if (!splitAfter) {
        if (rdF32(rdram, kAddrAspectDiv) > 1.5f)
            wrF32(rdram, kAddrAspectDiv, kDefaultAspectDiv);
        if (g_asyncP2Armed || g_splitRendering.load(std::memory_order_relaxed)) {
            cancelAsyncP2(runtime);
            ps3RsxCoopCommitFrame(0, 512u, 448u);
            g_splitRendering.store(false, std::memory_order_release);
        }
        g_firstSplitFrame = true;
    }
    updateOverlayBadges(rdram, splitAfter);
    bindFullContext(rdram, 0, true, true);
    bindHudShadow(rdram, 0);
}

// -----------------------------------------------------------------------------
// 6. cEmManage_Main Post-Hook — tick P2's action buttons + grab/roulette link
// -----------------------------------------------------------------------------
// 1x/frame helper matching retail func_002C3500 -> func_001F7360(0x00568288) timing for P2:
//   1) O button prompts & lifting props / dizzy enemy pummels
//   2) Left-stick grab-escape wiggle icon & triangle QTE prompt/input
//   3) R1 God Reel Roulette wheel opening (type-3 entry -> func_1F70C8 -> func_144FD8)
static void tickP2ActionButtonsOnce(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
{
    if (g_p2ActBtnTickedThisFrame || !rdram || g_p1 == 0u || g_p2 == 0u)
        return;
    g_p2ActBtnTickedThisFrame = true;

    // Capture any stray P1 cPartsCamera (0x40) opened inside func_002C3500 / cEmManage_Main
    // (never swallow full-screen soft-event/story cameras!).
    if (!isFullScreenEventActive(rdram) && rdU32(rdram, kAddrActiveCamClass) == 0x40u) {
        std::memcpy(g_partsCamShadow[0], rdram + kAddrCamMgr + kPartsCameraOff, kPartsCameraSize);
        g_partsCamActive[0]     = true;
        g_partsCamIdleFrames[0] = 0u;
        g_lastPartsCamOwner     = 0;
        wrU32(rdram, kAddrActiveCamClass, 0x01u);
        wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
    }

    // Restore any masked P1 type-3 entry right after retail func_002C3500 -> func_001F7360 ran.
    bindActionBtn(rdram, 0);
    restoreMaskedType3Entries(rdram, 0);
    releaseRouletteOwnerIfClosed(rdram);

    // Detect if P1 just triggered a door/NPC scenario prompt (type 1/2 clears pad0+0x08 at 0x1F74C8/0x1F751C)
    if (!g_fullEvtBeforeActBtn) {
        if (isRawSoftOrFullEvent(rdram) || hasActiveMessage(rdram)) {
            g_lastEventSlot            = 0;
            g_pendingScenTriggerSlot   = -1;
            g_pendingScenTriggerFrames = 0u;
        } else if (g_p1EdgeBeforeActBtn != 0u && rdU32(rdram, kAddrPad0Decoded + 0x08u) == 0u &&
                   !isRoulettePendingOrOpen(rdram))
        {
            g_pendingScenTriggerSlot   = 0;
            g_pendingScenTriggerFrames = 4u;
        }
    }

    // Detect if P1's retail func_001F7360 inside func_002C3500 just triggered Roulette!
    if (!g_rlOpenBeforeP1ActBtn && isRoulettePendingOrOpen(rdram)) {
        g_rouletteOwner = 0;
        godhand::ps3::ttyLog("[GH-COOP] P1 opened God Reel Roulette wheel");
    } else if (g_rouletteOwner < 0 && isRoulettePendingOrOpen(rdram)) {
        g_rouletteOwner = detectActiveRouletteOwner(rdram);
        godhand::ps3::ttyLog("[GH-COOP] Adopted active God Reel Roulette wheel owner P%d", g_rouletteOwner + 1);
    }

    const bool p1Down = g_dead[0] || g_dying[0];
    const bool p2Down = g_dead[1] || g_dying[1];
    if (p1Down ^ p2Down)
        clearSoloDeathScenarioMask(rdram);

    // Mirror func_002C3500's exact 5-bit gate (0x2C35C0..0x2C3610)
    const bool actBtnAllowed =
        static_cast<int32_t>(rdU32(rdram, kAddrTransient2C)) >= 0 &&
        (rdU32(rdram, kAddrGameFlags) & 0x08000000u) == 0u &&
        (rdU32(rdram, kAddrSysState24) & 0x00000008u) == 0u &&
        (rdU32(rdram, kAddrStopFlags) & 0x00010000u) == 0u &&
        (rdU32(rdram, kAddrSysFlags30) & 0x00000001u) == 0u;
    if (actBtnAllowed && p1Down && !p2Down)
        callGuest(rdram, ctx, runtime, kFnSceAtResetFlags, kAddrObjVisMgr);
    if (actBtnAllowed && !p2Down && g_actBtnInit) {
        const bool rlBeforeP2 = isRoulettePendingOrOpen(rdram);
        bindFullContext(rdram, 1, true, false);
        bindHudShadow(rdram, 1);
        if (g_rouletteOwner == 0 && rlBeforeP2) {
            // Drain P2's non-command slots cleanly without running callbacks while P1 owns Roulette
            callGuest(rdram, ctx, runtime, kFnActionBtnHideHud);
            callGuest(rdram, ctx, runtime, kFnActionBtnClearNonCmd, kAddrActionBtnMgr);
        } else {
            sanitizeActionBtnForSlot(rdram, ctx, runtime, 1);
            if (g_p2ActBtnLogCount < 8u) {
                uint32_t sig = 0u;
                uint32_t actCnt = 0u;
                uint32_t firstType = 0u, firstIcon = 0u, firstObj = 0u;
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t ent = kAddrActionBtnMgr + 0x104u + e * 0x44u;
                    if ((rdU32(rdram, ent) & 1u) != 0u) {
                        const uint32_t tp = rdU32(rdram, ent + 0x24u);
                        const uint32_t ic = rdU32(rdram, ent + 0x1Cu);
                        if (actCnt == 0u) {
                            firstType = tp;
                            firstIcon = ic;
                            firstObj  = rdU32(rdram, ent + 0x14u);
                        }
                        ++actCnt;
                        sig = (sig * 31u) ^ ((tp << 8u) | (ic & 0xFFu));
                    }
                }
                if (actCnt > 0u && sig != g_lastP2ActSig) {
                    g_lastP2ActSig = sig;
                    ++g_p2ActBtnLogCount;
                    godhand::ps3::ttyLog("[GH-COOP] P2 actBtn active=%u type=%u icon=0x%X obj=0x%08X",
                                         actCnt, firstType, firstIcon, firstObj);
                } else if (actCnt == 0u) {
                    g_lastP2ActSig = 0u;
                }
            }
            const bool     rawEvtBeforeP2  = isRawSoftOrFullEvent(rdram) || hasActiveMessage(rdram);
            const bool     fullEvtBeforeP2 = isFullScreenEventActive(rdram);
            const uint32_t p2EdgeBefore    = rdU32(rdram, kAddrPad0Decoded + 0x08u);
            PlayerCamScopeState actCamSt;
            enterPlayerCamScope(rdram, 1, actCamSt);
            callGuest(rdram, ctx, runtime, kFnActionBtnMove, kAddrActionBtnMgr);
            const bool     p2ConsumedEdge  = (p2EdgeBefore != 0u && rdU32(rdram, kAddrPad0Decoded + 0x08u) == 0u);
            const bool     rawEvtAfterP2   = isRawSoftOrFullEvent(rdram) || hasActiveMessage(rdram);
            const bool     fullEvtAfterP2  = isFullScreenEventActive(rdram);
            if (!rawEvtBeforeP2) {
                if (rawEvtAfterP2) {
                    g_lastEventSlot            = 1;
                    g_pendingScenTriggerSlot   = -1;
                    g_pendingScenTriggerFrames = 0u;
                } else if (p2ConsumedEdge && !isRoulettePendingOrOpen(rdram)) {
                    g_pendingScenTriggerSlot   = 1;
                    g_pendingScenTriggerFrames = 4u;
                }
            }
            leavePlayerCamScope(rdram, 1, actCamSt);
            if (!fullEvtBeforeP2 && fullEvtAfterP2)
                ensureSoftEventCamForTriggerSlot(rdram);
            if (!rlBeforeP2 && isRoulettePendingOrOpen(rdram)) {
                g_rouletteOwner = 1;
                godhand::ps3::ttyLog("[GH-COOP] P2 opened God Reel Roulette wheel");
            }
        }
        bindHudShadow(rdram, 0);
        bindFullContext(rdram, 0, true, false);
    }
}

void ps3_coop_on_emmanage_after(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) noexcept
{
    if (!rdram || !g_coopActive.load(std::memory_order_relaxed) || g_p2 == 0u)
        return;

    // Save P1's freshly decremented slice from cEmManage_Main
    g_emSlice[0].slotWait  = rdU32(rdram, kAddrEmManage + 0x514u);
    g_emSlice[0].plBombHit = rdU8(rdram,  kAddrEmManage + 0x53Bu);
    g_emSlice[0].plCatched = rdU8(rdram,  kAddrEmManage + 0x53Cu);
    g_emSlice[0].plSorry   = rdU8(rdram,  kAddrEmManage + 0x53Du);
    g_boundEmSlot = 0;

    // Decrement P2's shadow cooldowns at the same cadence as cEmManage_Main (skip when frozen by hitstop/pause!)
    if ((rdU32(rdram, kAddrStopFlags) & 0x40000000u) == 0u) {
        if (g_emSlice[1].slotWait > 0u)
            --g_emSlice[1].slotWait;
        if (static_cast<int8_t>(g_emSlice[1].plBombHit) > 0)
            --g_emSlice[1].plBombHit;
        if (static_cast<int8_t>(g_emSlice[1].plCatched) > 0)
            --g_emSlice[1].plCatched;
        if (static_cast<int8_t>(g_emSlice[1].plSorry) > 0)
            --g_emSlice[1].plSorry;

        // Run P2's cActionButtonManage::move BEFORE func_00125F38(P2) (exact retail 0x30EF68 -> 0x30EF84 order!)
        // so P2's chosen Roulette reel is dispatched on the exact same frame with zero lag!
        tickP2ActionButtonsOnce(rdram, ctx, runtime);

        // Run retail func_00125F38(P2) (grab/QTE/Roulette link dispatch) in P2 context
        if (!g_dead[1] && !g_dying[1] && validRange(g_p2, 0x1660u)) {
            PlayerCamScopeState camSt;
            bindFullContext(rdram, 1, true, false);
            enterPlayerCamScope(rdram, 1, camSt);
            callGuest(rdram, ctx, runtime, kFnPlGrabTick, g_p2);
            leavePlayerCamScope(rdram, 1, camSt);
            bindFullContext(rdram, 0, true, false);
        }
    }
}

// -----------------------------------------------------------------------------
// 7. MoveObj Hook (0x0030F090) — Core Per-Object Context & Nearest-Player AI
// -----------------------------------------------------------------------------
void ps3_coop_hook_moveObj(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !g_coopActive.load(std::memory_order_relaxed) || g_p1 == 0u || g_p2 == 0u) {
        // 1P Solo Sky Spike support: run choreographer tick and suppress overridden player/enemy
        // normal Move while Sky Spike is active, while keeping normal 1P retail MoveObj otherwise!
        if (rdram && ps3_coop_slingshot_is_active()) {
            const uint32_t stopFlags1p = rdU32(rdram, kAddrStopFlags);
            if ((stopFlags1p & 0x08000000u) == 0u)
                wrF32(rdram, 0x00754C48u, 1.0f);
            if ((stopFlags1p & 0x00020000u) == 0u) {
                ps3_coop_slingshot_tick(rdram, ctx, runtime);
                const uint32_t vec1p = rdU32(rdram, kAddrObjVecPtr);
                if (validRange(vec1p, 12u)) {
                    const uint32_t b1p = rdU32(rdram, vec1p + 4u);
                    const uint32_t e1p = rdU32(rdram, vec1p + 8u);
                    if (b1p != 0u && e1p > b1p && validRange(b1p, e1p - b1p)) {
                        for (uint32_t it = b1p; it < e1p; it += 4u) {
                            const uint32_t obj = rdU32(rdram, it);
                            if (obj == 0u || !validRange(obj, 0x2F4u))
                                continue;
                            const uint32_t fl = rdU32(rdram, obj + 0x250u);
                            if ((fl & 0x80000000u) != 0u)
                                continue;
                            if (ps3_coop_slingshot_should_override_move(obj) != 0u) {
                                wrU32(rdram, obj + 0x2F0u, rdU32(rdram, obj + 0x2F0u) & ~3u);
                                continue;
                            }
                            const uint32_t vtbl = rdU32(rdram, obj + 0x214u);
                            if (validRange(vtbl, 0x58u)) {
                                const int16_t delta = rdS16(rdram, vtbl + 0x50u);
                                const uint32_t fn   = rdU32(rdram, vtbl + 0x54u);
                                if (fn != 0u)
                                    callGuest(rdram, ctx, runtime, fn, static_cast<uint32_t>(static_cast<int32_t>(obj) + static_cast<int32_t>(delta)));
                            }
                            const uint32_t objPost = rdU32(rdram, it);
                            if (objPost != 0u && validRange(objPost, 0x2F4u))
                                wrU32(rdram, objPost + 0x2F0u, rdU32(rdram, objPost + 0x2F0u) & ~3u);
                        }
                    }
                }
            }
            if ((rdU32(rdram, kAddrStopFlags) & 0x08000000u) == 0u)
                callGuest(rdram, ctx, runtime, kFnScrArrayMove, kAddrScrArray);
            ctx->pc = GPR_U32(ctx, 31);
            return;
        }
        origFn(rdram, ctx, runtime);
        return;
    }

    // If cEmManage_Main yielded past its wrapper, complete P2's action tick
    // AND selection dispatch before the cockpit advances past state 3, timer 0.
    if (!g_p2ActBtnTickedThisFrame && (rdU32(rdram, kAddrStopFlags) & 0x40000000u) == 0u)
        ps3_coop_on_emmanage_after(rdram, ctx, runtime);

    const uint32_t savedRenderParity = rdU32(rdram, kAddrParityCounter);
    // Async P2 overlap advances render parity by +2/frame so slot (p&1) stays disjoint from
    // in-flight P2 slot ((p+1)&1); drive monotonic +1/frame parity inside MoveObj so staggered
    // enemy AI timers (0x7476B0 & 7) preserve exact retail cadence.
    wrU32(rdram, kAddrParityCounter, g_aiParityCounter++);

    const uint32_t stopFlags = rdU32(rdram, kAddrStopFlags);
    if ((stopFlags & 0x08000000u) == 0u)
        wrF32(rdram, 0x00754C48u, 1.0f);

    if ((stopFlags & 0x00020000u) == 0u) {
        // Move calls the damage manager at 0x30EF9C, then MoveObj at 0x30EFA4.
        // Write spin/impact hits after the receiver clear and before enemy AI.
        if (ps3_coop_slingshot_is_active()) {
            ps3_coop_slingshot_tick(rdram, ctx, runtime);
        }
        const uint32_t vec = rdU32(rdram, kAddrObjVecPtr);
        if (validRange(vec, 12u)) {
            const uint32_t begin = rdU32(rdram, vec + 4u);
            const uint32_t end   = rdU32(rdram, vec + 8u);
            if (begin != 0u && end > begin && validRange(begin, end - begin)) {
                g_vpObjFadeCount = 0u;
                g_inMoveObjLoop  = true;
                ++g_stuckPummelEpoch;

                const bool rouletteWasOpen = isRoulettePendingOrOpen(rdram);
                const bool p1DownLoop      = g_dead[0] || g_dying[0];
                const bool p2DownLoop      = g_dead[1] || g_dying[1];
                const uint32_t deadPlLoop  = (p1DownLoop ^ p2DownLoop) ? (p1DownLoop ? g_p1 : g_p2) : 0u;
                const uint32_t livePlLoop  = (p1DownLoop ^ p2DownLoop) ? (p1DownLoop ? g_p2 : g_p1) : 0u;
                const bool liveFrameCached = isLiveGameplayFrame(rdram);

                // Pass 50/59: Hoist P1/P2 world positions & 5 grab/weapon lock pointers ONCE per frame.
                // Clear stale pl+0x694 whenever a player returns to neutral idle (retail 0x1179C8 never
                // clears +0x694 on pummel exit, which stole MoveObj binding from P2 during giant-boss pummels!).
                float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f;
                float p2x = 0.0f, p2y = 0.0f, p2z = 0.0f;
                bool hasPlPos = getObjPos(rdram, g_p1, p1x, p1y, p1z) &&
                                getObjPos(rdram, g_p2, p2x, p2y, p2z);
                uint32_t p1Locks[5]{}, p2Locks[5]{};
                bool p1Pummeling = false, p2Pummeling = false;
                auto refreshLocks = [&](int s) noexcept {
                    const uint32_t pl = (s == 0) ? g_p1 : g_p2;
                    uint32_t *dst = (s == 0) ? p1Locks : p2Locks;
                    bool &pum = (s == 0) ? p1Pummeling : p2Pummeling;
                    if (pl != 0u && validRange(pl, 0x6A4u)) {
                        const uint8_t pm = rdU8(rdram, pl + 0x2F4u);
                        const uint8_t ps = rdU8(rdram, pl + 0x2F5u);
                        if (pm == 0u && ps == 0u && rdU32(rdram, pl + 0x694u) != 0u)
                            wrU32(rdram, pl + 0x694u, 0u);
                        pum    = isPlayerInGrabOrPummel(rdram, pl);
                        dst[0] = rdU32(rdram, pl + 0x640u);
                        dst[1] = rdU32(rdram, pl + 0x644u);
                        dst[2] = pum ? rdU32(rdram, pl + 0x694u) : 0u;
                        dst[3] = rdU32(rdram, pl + 0x698u);
                        dst[4] = rdU32(rdram, pl + 0x6A0u);
                    } else {
                        pum = false;
                        dst[0] = dst[1] = dst[2] = dst[3] = dst[4] = 0u;
                    }
                };
                refreshLocks(0);
                refreshLocks(1);
                if (p1Locks[3] != 0u) recordRecentOwner(g_recentPropTbl, kMaxRecentProps, g_recentPropCursor, p1Locks[3], 0, g_aiParityCounter);
                if (p1Locks[4] != 0u) recordRecentOwner(g_recentPropTbl, kMaxRecentProps, g_recentPropCursor, p1Locks[4], 0, g_aiParityCounter);
                if (p2Locks[3] != 0u) recordRecentOwner(g_recentPropTbl, kMaxRecentProps, g_recentPropCursor, p2Locks[3], 1, g_aiParityCounter);
                if (p2Locks[4] != 0u) recordRecentOwner(g_recentPropTbl, kMaxRecentProps, g_recentPropCursor, p2Locks[4], 1, g_aiParityCounter);

                int curBoundSlot = -1;
                int curCamSlot   = 0;
                g_moveObjCurCamSlot = 0;
                if (!isFullScreenEventActive(rdram) && rdU32(rdram, kAddrActiveCamClass) == 0x01u) {
                    setPlCamTarget(rdram, kAddrCamMgr, g_p1);
                    wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
                }

                const uint32_t loopDogObj = getLiveChihuahuaObj(rdram);
                if (loopDogObj == 0u)
                    g_chihuahuaOwnerSlot = -1;
                int deferredPuppyRevertSlot      = -1;
                const char *deferredPuppyReason  = "dual-kiss";
                int deferredPuppyDeathRevertSlot = -1;

                {
                    ScopedGuestBatch moveBatch(ctx, runtime);
                    for (uint32_t it = begin; it < end; it += 4u) {
                    const uint32_t obj = rdU32(rdram, it);
                    if (!validRange(obj, 0x2F4u))
                        continue;
                    const uint32_t fl = rdU32(rdram, obj + 0x250u);
                    if ((fl & 0x80008000u) != 0u)
                        continue;

                    int targetSlot = 0;
                    const bool isP1Obj = (obj == g_p1 || (g_p1Jacket != 0u && obj == g_p1Jacket));
                    const bool isP2Obj = (obj == g_p2 || (g_p2Jacket != 0u && obj == g_p2Jacket));
                    const bool isAnyPl = isP1Obj || isP2Obj;
                    const uint16_t oid = validRange(obj, 0x300u) ? rdU16(rdram, obj + 0x2FEu) : 0u;
                    const bool isChihuahuaObj = __builtin_expect(loopDogObj != 0u && obj == loopDogObj && oid == 0x0103u, 0);
                    const bool isEnemy = ((oid & 0xFF00u) == 0x0200u);

                    if (isP1Obj) {
                        targetSlot = 0;
                    } else if (isP2Obj) {
                        targetSlot = 1;
                        if (obj == g_p2 && validRange(g_p2, 0x6ACu)) {
                            const uint32_t p2Sign = rdU32(rdram, g_p2 + 0x6A8u);
                            if (__builtin_expect(p2Sign != 0u && validRange(p2Sign, 0x254u), 0))
                                wrU32(rdram, p2Sign + 0x250u, rdU32(rdram, p2Sign + 0x250u) | 0x00008002u);
                        }
                    } else if (isChihuahuaObj) {
                        // Pass 70: Pin retail singleton pl03 (0x00586A88) to the transformed player so walking
                        // right next to the partner never steals puppy control, position sync, or revert cleanup.
                        if (g_chihuahuaOwnerSlot == 0 || g_chihuahuaOwnerSlot == 1) {
                            targetSlot = g_chihuahuaOwnerSlot;
                        } else {
                            const bool p1Pup = validRange(g_p1, 0x15F8u) && (rdU32(rdram, g_p1 + 0x15F4u) & 0x1000u) != 0u;
                            const bool p2Pup = validRange(g_p2, 0x15F8u) && (rdU32(rdram, g_p2 + 0x15F4u) & 0x1000u) != 0u;
                            targetSlot = (p2Pup && !p1Pup) ? 1 : 0;
                        }
                    } else if (oid >= 0x600u) {
                        // Static stage/scroll geometry: stay on current slot to avoid context thrashing.
                        targetSlot = (curBoundSlot >= 0) ? curBoundSlot : 0;
                    } else {
                        const bool p1D = g_dead[0] || g_dying[0];
                        const bool p2D = g_dead[1] || g_dying[1];
                        float d1 = 0.0f, d2 = 0.0f;
                        bool hasObjPos = false;
                        if (hasPlPos) {
                            float ox, oy, oz;
                            if (getObjPos(rdram, obj, ox, oy, oz)) {
                                d1 = (ox - p1x) * (ox - p1x) + (oz - p1z) * (oz - p1z) +
                                     (oy - p1y) * (oy - p1y) * 0.25f;
                                d2 = (ox - p2x) * (ox - p2x) + (oz - p2z) * (oz - p2z) +
                                     (oy - p2y) * (oy - p2y) * 0.25f;
                                hasObjPos = true;
                            }
                        }
                        // Pass 68: Separate active grab/pummel/held-prop hard locks from Gene's soft melee
                        // target-lock pointer (pl+0x640, written by func_00124540) so a stale lock never
                        // binds an enemy across the map to the distant player instead of the one fighting it.
                        const bool p1Soft = (obj == p1Locks[0] || obj == p1Locks[1]);
                        const bool p2Soft = (obj == p2Locks[0] || obj == p2Locks[1]);
                        const bool p1Hard = (obj == p1Locks[2] || obj == p1Locks[3] || obj == p1Locks[4]) ||
                                            (p1Soft && (p1Pummeling || (!isEnemy && obj == p1Locks[1])));
                        const bool p2Hard = (obj == p2Locks[2] || obj == p2Locks[3] || obj == p2Locks[4]) ||
                                            (p2Soft && (p2Pummeling || (!isEnemy && obj == p2Locks[1])));
                        if (p1D && !p2D) {
                            targetSlot = 1;
                        } else if (p2D && !p1D) {
                            targetSlot = 0;
                        } else if (p2Hard && !p1Hard) {
                            targetSlot = 1;
                        } else if (p1Hard && !p2Hard) {
                            targetSlot = 0;
                        } else if (p1Hard && p2Hard) {
                            targetSlot = (hasObjPos && d2 < d1) ? 1 : 0;
                        } else {
                            // Pass 65: Attribute pickups (cOmItem 0x400..0x4FF) to exact picker & combat hits
                            // (enemies + destructible props) to exact attacker so God Hand multiplier/TP match!
                            int attributedSlot = -1;
                            if (oid >= 0x400u && oid <= 0x4FFu && validRange(obj, 0x675u) && rdU8(rdram, obj + 0x674u) != 0u) {
                                attributedSlot = lookupRecentOwner(g_itemPickerTbl, kMaxItemPickers, obj, g_aiParityCounter, 300u);
                            } else if (isEnemy || (oid >= 0x300u && oid <= 0x3FFu)) {
                                attributedSlot = lookupRecentOwner(g_recentHitTbl, kMaxRecentHits, obj, g_aiParityCounter, 2u);
                            }
                            if (attributedSlot >= 0) {
                                targetSlot = attributedSlot;
                            } else if (p1Soft && !p2Soft && (!hasObjPos || (d1 <= 20.25f && d1 <= d2 + 2.25f))) {
                                targetSlot = 0;
                            } else if (p2Soft && !p1Soft && (!hasObjPos || (d2 <= 20.25f && d2 <= d1 + 2.25f))) {
                                targetSlot = 1;
                            } else if (hasObjPos) {
                                if (oid >= 0x400u && oid <= 0x4FFu && d1 < 6.25f && d2 < 6.25f &&
                                    validRange(g_p1, 0x550u) && validRange(g_p2, 0x550u))
                                {
                                    // If both players stand right on an unpicked fruit/pickup, favor the hurt player
                                    const bool p1Full = rdS16(rdram, g_p1 + 0x54Au) >= rdS16(rdram, g_p1 + 0x548u);
                                    const bool p2Full = rdS16(rdram, g_p2 + 0x54Au) >= rdS16(rdram, g_p2 + 0x548u);
                                    if (p1Full && !p2Full)
                                        targetSlot = 1;
                                    else if (p2Full && !p1Full)
                                        targetSlot = 0;
                                    else
                                        targetSlot = (d2 < d1) ? 1 : 0;
                                } else {
                                    targetSlot = (d2 < d1) ? 1 : 0;
                                }
                            }
                        }
                        // Retarget enemies whose linked target pointer (+0x5F8) still points at the dead corpse
                        if (__builtin_expect(deadPlLoop != 0u && livePlLoop != 0u && isEnemy, 0) &&
                            validRange(obj, 0x5FCu) && rdU32(rdram, obj + 0x5F8u) == deadPlLoop)
                            wrU32(rdram, obj + 0x5F8u, livePlLoop);
                    }

                    // Pass 59: Release orphaned bosses/enemies stuck forever in invulnerable pummel-victim
                    // states (e.g., 0x2477F0 2F4=1/2F5=0x1C sets em+0x54C=3.0f with no self-exit) once BOTH
                    // players have exited grab/pummel states!
                    if (__builtin_expect(isEnemy && liveFrameCached && !p1Pummeling && !p2Pummeling, 0) &&
                        validRange(obj, 0x16D8u) && rdS16(rdram, obj + 0x54Au) > 0)
                    {
                        const uint8_t emM = rdU8(rdram, obj + 0x2F4u);
                        const uint8_t emS = rdU8(rdram, obj + 0x2F5u);
                        const bool heldByAny = (obj == p1Locks[0] || obj == p1Locks[1] ||
                                                obj == p2Locks[0] || obj == p2Locks[1]);
                        if (!heldByAny && isEnemyPummelVictimState(emM, emS) && rdF32(rdram, obj + 0x54Cu) >= 1.5f) {
                            uint32_t slotIdx = kMaxStuckPummelRecs;
                            uint32_t freeIdx = kMaxStuckPummelRecs;
                            for (uint32_t k = 0u; k < kMaxStuckPummelRecs; ++k) {
                                if (g_stuckPummelTbl[k].em == obj) {
                                    slotIdx = k;
                                    break;
                                }
                                if (freeIdx == kMaxStuckPummelRecs &&
                                    (g_stuckPummelTbl[k].em == 0u ||
                                     static_cast<uint16_t>(g_stuckPummelEpoch - g_stuckPummelTbl[k].seen) > 2u))
                                {
                                    freeIdx = k;
                                }
                            }
                            if (slotIdx == kMaxStuckPummelRecs)
                                slotIdx = freeIdx;
                            if (slotIdx < kMaxStuckPummelRecs) {
                                StuckPummelRec &rec = g_stuckPummelTbl[slotIdx];
                                if (rec.em != obj || static_cast<uint16_t>(g_stuckPummelEpoch - rec.seen) > 2u) {
                                    rec.em     = obj;
                                    rec.frames = 1u;
                                } else {
                                    ++rec.frames;
                                }
                                rec.seen = g_stuckPummelEpoch;
                                const uint16_t stuckThresh = (rdram[kAddrFrameDivider] == 1u) ? 90u : 45u;
                                if (rec.frames >= stuckThresh) {
                                    const float oldInv = rdF32(rdram, obj + 0x54Cu);
                                    wrU8(rdram, obj + 0x2F4u, 0u);
                                    wrU8(rdram, obj + 0x2F5u, 0u);
                                    wrU8(rdram, obj + 0x2F6u, 0u);
                                    wrU8(rdram, obj + 0x2F7u, 0u);
                                    wrF32(rdram, obj + 0x54Cu, 0.0f);
                                    wrU8(rdram, obj + 0x617u, 0u);
                                    wrU32(rdram, obj + 0x16D0u, rdU32(rdram, obj + 0x16D0u) & ~0x00820000u);
                                    rec.em     = 0u;
                                    rec.frames = 0u;
                                    godhand::ps3::ttyLog(
                                        "[GH-COOP][RECOVER] Released orphaned pummel-locked enemy 0x%08X oid=0x%03X "
                                        "(was st=%u/0x%02X inv=%.1f)",
                                        obj, static_cast<unsigned>(oid), static_cast<unsigned>(emM),
                                        static_cast<unsigned>(emS), oldInv);
                                    godhand::ps3::flushTtyLogs();
                                }
                            }
                        }
                    }

                    // Keep finalized dead player frozen flat on the floor (never stands back up, even after Pause!)
                    if (__builtin_expect(isP1Obj && g_dead[0] && !g_dead[1], 0)) {
                        if (obj == g_p1) {
                            stopPlayerLoopingSe(rdram, ctx, runtime, g_p1);
                            wrF32(rdram, g_p1 + 0x54Cu, 5.0f);
                            wrS16(rdram, g_p1 + 0x54Au, 0);
                            wrU32(rdram, g_p1 + 0x5A0u, rdU32(rdram, g_p1 + 0x5A0u) | 0x00000008u);
                        }
                        if ((fl & 0x00000002u) != 0u)
                            wrU32(rdram, obj + 0x250u, fl & ~0x00000002u);
                        continue;
                    }
                    if (__builtin_expect(isP2Obj && g_dead[1] && !g_dead[0], 0)) {
                        if (obj == g_p2) {
                            stopPlayerLoopingSe(rdram, ctx, runtime, g_p2);
                            wrF32(rdram, g_p2 + 0x54Cu, 5.0f);
                            wrS16(rdram, g_p2 + 0x54Au, 0);
                            wrU32(rdram, g_p2 + 0x5A0u, rdU32(rdram, g_p2 + 0x5A0u) | 0x00000008u);
                        }
                        if ((fl & 0x00000002u) != 0u)
                            wrU32(rdram, obj + 0x250u, fl & ~0x00000002u);
                        continue;
                    }

                    // Guard alive players against stuck solid-collision disable (+0x5A0 bits 2/3)
                    // left behind by cutscene/script cGameObj::setSuspend(pl, 1) calls.
                    // Skip during Human Slingshot / Sky Spike choreography (for both players and grabbed/tossed enemy).
                    const bool isMainPl = (obj == g_p1 || obj == g_p2);
                    const bool slingshotOverride = ps3_coop_slingshot_should_override_move(obj) != 0u;
                    if (__builtin_expect(isMainPl && !slingshotOverride, 0) && !g_dead[targetSlot] && !g_dying[targetSlot]) {
                        if (liveFrameCached) {
                            const uint32_t s5a0 = rdU32(rdram, obj + 0x5A0u);
                            if ((s5a0 & 0x0000000Cu) != 0u) {
                                wrU32(rdram, obj + 0x5A0u, s5a0 & ~0x0000000Cu);
                                if (g_solidLogCount < 24u) {
                                    ++g_solidLogCount;
                                    godhand::ps3::ttyLog("[GH-COOP][SOLID] Cleared stuck P%d +0x5A0 0x%08X -> 0x%08X (moveObj)",
                                                         targetSlot + 1, s5a0, s5a0 & ~0x0000000Cu);
                                }
                            }
                        }
                        // Start 1-down dying fall state immediately when hp <= 0 or m == 2
                        const int16_t curHp = rdS16(rdram, obj + 0x54Au);
                        const uint8_t curM  = rdU8(rdram, obj + 0x2F4u);
                        if (curHp <= 0 || curM == 2u) {
                            g_dying[targetSlot]        = true;
                            g_dyingTimer[targetSlot]   = (rdram[kAddrFrameDivider] >= 2u) ? 90u : 180u;
                            g_dyingElapsed[targetSlot] = 0u;
                            g_prof[targetSlot].vital   = 0;
                            godhand::ps3::ttyLog("[GH-COOP] P%d DYING (MoveObj hp=%d m=%u)",
                                                 targetSlot + 1, static_cast<int>(curHp), static_cast<unsigned>(curM));
                        }
                    }

                    if (targetSlot != curBoundSlot) {
                        bindFullContext(rdram, targetSlot, true, false);
                        curBoundSlot = targetSlot;
                    }
                    // Suppress normal player move/input while choreographed by Human Slingshot
                    if (__builtin_expect(slingshotOverride, 0)) {
                        wrU32(rdram, obj + 0x2F0u, rdU32(rdram, obj + 0x2F0u) & ~3u);
                        continue;
                    }

                    // Hide non-owning player's R1/input during active Roulette wheel freeze
                    if (__builtin_expect(rouletteWasOpen && isAnyPl && g_rouletteOwner >= 0 && targetSlot != g_rouletteOwner, 0)) {
                        if (isMainPl)
                            stopPlayerLoopingSe(rdram, ctx, runtime, obj);
                        continue;
                    }

                    const uint32_t vtbl = rdU32(rdram, obj + 0x214u);
                    if (validRange(vtbl, 0x58u)) {
                        const int16_t  delta = rdS16(rdram, vtbl + 0x50u);
                        const uint32_t fn    = rdU32(rdram, vtbl + 0x54u);
                        if (fn != 0u) {
                            const uint32_t beforeGo = (isMainPl || isChihuahuaObj)
                                                          ? (rdU32(rdram, kAddrSysState24) & 0x00000008u) : 0u;
                            const bool trackDog = __builtin_expect(loopDogObj != 0u && (isMainPl || isChihuahuaObj), 0);
                            const bool dogActiveBefore = trackDog && isChihuahuaObjActive(rdram, loopDogObj);
                            const uint32_t dogTimerBefore = trackDog ? rdU32(rdram, loopDogObj + 0x14B4u) : 0u;
                            const bool plHiddenBefore = (trackDog && isMainPl) && ((fl & 0x00000002u) != 0u);
                            const bool rawEvtBeforeObj  = isRawSoftOrFullEvent(rdram) || hasActiveMessage(rdram);
                            const bool fullEvtBeforeObj = isFullScreenEventActive(rdram);
                            const bool fixPlSprint60    = isMainPl && rdram[kAddrFrameDivider] == 1u && validRange(obj, 0x62Cu);
                            const uint8_t prevPlSprintWin = fixPlSprint60 ? rdram[obj + 0x628u] : 0u;
                            uint64_t prevEmRaw[4];
                            uint64_t prevEspRaw[16];
                            const bool snapEm = isMainPl || isEnemy;
                            if (snapEm)
                                std::memcpy(prevEmRaw, rdram + kAddrEmitterActMask, 32u);
                            if (__builtin_expect(isMainPl, 0))
                                std::memcpy(prevEspRaw, rdram + kAddrEspActiveMask, 128u);

                            // Persistent cPlCamera scope: swap only on targetSlot != curCamSlot!
                            bool camEngaged     = false;
                            bool loadedPartsCam = false;
                            if (__builtin_expect(!fullEvtBeforeObj && rdU32(rdram, kAddrActiveCamClass) == 0x01u, 1)) {
                                camEngaged = true;
                                if (targetSlot != curCamSlot && g_p2CamReady) {
                                    swapPlCameraBodies(rdram);
                                    curCamSlot = targetSlot;
                                    g_moveObjCurCamSlot = curCamSlot;
                                    setPlCamTarget(rdram, kAddrCamMgr, (curCamSlot == 1) ? g_p2 : g_p1);
                                    wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
                                }
                                if (__builtin_expect(g_partsCamActive[targetSlot] || g_partsCamActive[targetSlot ^ 1], 0)) {
                                    std::memcpy(rdram + kAddrCamMgr + kPartsCameraOff,
                                                g_partsCamShadow[targetSlot], kPartsCameraSize);
                                    loadedPartsCam = true;
                                    if (g_partsCamActive[targetSlot]) {
                                        wrU32(rdram, kAddrActiveCamClass, 0x40u);
                                        wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr + kPartsCameraOff);
                                    }
                                }
                            } else if (curCamSlot == 1) {
                                swapPlCameraBodies(rdram);
                                curCamSlot = 0;
                                g_moveObjCurCamSlot = 0;
                                setPlCamTarget(rdram, kP2CamGuestAddr, g_p2);
                            }

                            moveBatch.call1(rdram, fn,
                                            static_cast<uint32_t>(static_cast<int32_t>(obj) + delta));

                            // Pass 64: Apply 60 FPS double-tap analog sprint parity synchronously right after
                            // pl00_Move (func_00108AB0) for BOTH P1 & P2, immune to mid-frame gameLoop yields!
                            if (__builtin_expect(fixPlSprint60, 0))
                                applySprint60Fix(rdram, obj, prevPlSprintWin);

                            // Pass 70: Track singleton pl03 (chihuahua) owner transitions and prevent dual-kiss
                            // hijacking or solo puppy-death Game Over while the partner is alive.
                            if (trackDog) {
                                const bool dogActiveAfter = isChihuahuaObjActive(rdram, loopDogObj);
                                const uint32_t dogTimerAfter = rdU32(rdram, loopDogObj + 0x14B4u);
                                if (isMainPl) {
                                    const bool plHiddenAfter = (rdU32(rdram, obj + 0x250u) & 0x00000002u) != 0u;
                                    const bool inPuppyState  = (rdU8(rdram, obj + 0x2F5u) == 0x46u);
                                    const bool claimedDog = dogActiveAfter && inPuppyState &&
                                        (!dogActiveBefore || dogTimerAfter > dogTimerBefore ||
                                         (!plHiddenBefore && plHiddenAfter && dogTimerAfter >= 0x12Bu));
                                    if (claimedDog) {
                                        if (g_chihuahuaOwnerSlot == (targetSlot ^ 1)) {
                                            deferredPuppyRevertSlot = targetSlot ^ 1;
                                            deferredPuppyReason     = "dual-kiss";
                                        }
                                        g_chihuahuaOwnerSlot = targetSlot;
                                        godhand::ps3::ttyLog("[GH-COOP][PUPPY] P%d transformed (dog=0x%08X timer=%u)",
                                                             targetSlot + 1, loopDogObj, dogTimerAfter);
                                    }
                                } else if (isChihuahuaObj) {
                                    const uint32_t ownerPl = (targetSlot == 1) ? g_p2 : g_p1;
                                    const bool partnerAlive = (!g_dead[targetSlot ^ 1] && !g_dying[targetSlot ^ 1]);
                                    if (beforeGo == 0u && partnerAlive &&
                                        (rdU32(rdram, kAddrSysState24) & 0x00000008u) != 0u)
                                    {
                                        wrU32(rdram, kAddrSysState24, rdU32(rdram, kAddrSysState24) & ~0x00000008u);
                                    }
                                    if (dogActiveBefore && !dogActiveAfter) {
                                        g_chihuahuaOwnerSlot = -1;
                                    } else if (dogActiveAfter && partnerAlive && validRange(ownerPl, 0x54Cu) &&
                                               rdS16(rdram, ownerPl + 0x54Au) <= 0)
                                    {
                                        deferredPuppyDeathRevertSlot = targetSlot;
                                    }
                                }
                            }

                            const bool rawEvtAfterObj  = isRawSoftOrFullEvent(rdram) || hasActiveMessage(rdram);
                            const bool fullEvtAfterObj = isFullScreenEventActive(rdram);
                            if (__builtin_expect(camEngaged, 1)) {
                                const uint32_t postCls = rdU32(rdram, kAddrActiveCamClass);
                                if (__builtin_expect(postCls == 0x01u && !fullEvtAfterObj && !loadedPartsCam, 1)) {
                                    g_partsCamActive[targetSlot]     = false;
                                    g_partsCamIdleFrames[targetSlot] = 0u;
                                    if (__builtin_expect(g_lastPartsCamOwner == targetSlot, 0))
                                        g_lastPartsCamOwner = -1;
                                } else {
                                    const uint32_t sub = rdU32(rdram, kAddrSubScrPtr);
                                    const bool subOpen = validRange(sub, 0x54u) && rdS16(rdram, sub + 0x50u) != 0;
                                    if (postCls == 0x40u) {
                                        if (fullEvtAfterObj && !subOpen) {
                                            wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr + kPartsCameraOff);
                                            g_partsCamActive[0] = g_partsCamActive[1] = false;
                                            g_partsCamIdleFrames[0] = g_partsCamIdleFrames[1] = 0u;
                                            g_lastPartsCamOwner = -1;
                                        } else {
                                            std::memcpy(g_partsCamShadow[targetSlot],
                                                        rdram + kAddrCamMgr + kPartsCameraOff, kPartsCameraSize);
                                            if (!g_partsCamActive[targetSlot]) {
                                                g_partsCamActive[targetSlot]     = true;
                                                g_partsCamIdleFrames[targetSlot] = 0u;
                                            }
                                            g_lastPartsCamOwner = targetSlot;
                                            wrU32(rdram, kAddrActiveCamClass, 0x01u);
                                            wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
                                        }
                                    } else if (postCls == 0x01u) {
                                        if (loadedPartsCam)
                                            std::memcpy(g_partsCamShadow[targetSlot],
                                                        rdram + kAddrCamMgr + kPartsCameraOff, kPartsCameraSize);
                                        g_partsCamActive[targetSlot]     = false;
                                        g_partsCamIdleFrames[targetSlot] = 0u;
                                        if (g_lastPartsCamOwner == targetSlot)
                                            g_lastPartsCamOwner = -1;
                                    } else {
                                        g_partsCamActive[0] = g_partsCamActive[1] = false;
                                        g_partsCamIdleFrames[0] = g_partsCamIdleFrames[1] = 0u;
                                        g_lastPartsCamOwner = -1;
                                    }
                                    if (curCamSlot == 1 && (postCls != 0x01u || fullEvtAfterObj)) {
                                        if (postCls == 0x01u && fullEvtAfterObj && !subOpen) {
                                            if (!g_evtBorrowedCam) {
                                                std::memcpy(g_savedP1CamBeforeEvt,
                                                            rdram + kP2CamGuestAddr, kPlCameraSize);
                                                g_evtBorrowedCam = true;
                                                godhand::ps3::ttyLog(
                                                    "[GH-COOP] Soft-event borrowed P2 cPlCamera (gfl=0x%08X sfl=0x%08X t2c=0x%08X)",
                                                    rdU32(rdram, kAddrGameFlags), rdU32(rdram, kAddrSysFlags),
                                                    rdU32(rdram, kAddrTransient2C));
                                            }
                                            wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
                                            curCamSlot = 0; // Leave borrowed P2 camera in kAddrCamMgr
                                            g_moveObjCurCamSlot = 0;
                                        } else {
                                            swapPlCameraBodies(rdram);
                                            curCamSlot = 0;
                                            g_moveObjCurCamSlot = 0;
                                            if (!fullEvtAfterObj)
                                                setPlCamTarget(rdram, kAddrCamMgr, g_p1);
                                            setPlCamTarget(rdram, kP2CamGuestAddr, g_p2);
                                            if (rdU32(rdram, kAddrActiveCamClass) == 0x01u)
                                                wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
                                        }
                                    }
                                }
                            }

                            if (snapEm) {
                                uint64_t curEmRaw[4];
                                std::memcpy(curEmRaw, rdram + kAddrEmitterActMask, 32u);
                                const uint64_t emNew =
                                    (curEmRaw[0] & ~prevEmRaw[0]) | (curEmRaw[1] & ~prevEmRaw[1]) |
                                    (curEmRaw[2] & ~prevEmRaw[2]) | (curEmRaw[3] & ~prevEmRaw[3]);
                                uint64_t espNew = 0ull;
                                if (__builtin_expect(isMainPl, 0)) {
                                    const auto *ce = reinterpret_cast<const uint64_t *>(rdram + kAddrEspActiveMask);
                                    for (uint32_t q = 0u; q < 16u; ++q)
                                        espNew |= (ce[q] & ~prevEspRaw[q]);
                                }
                                if (__builtin_expect((emNew | espNew) != 0ull, 0)) {
                                    uint32_t prevEmMask[8];
                                    uint32_t prevEspMask[32];
                                    const auto *eb = reinterpret_cast<const uint8_t *>(prevEmRaw);
                                    for (uint32_t w = 0u; w < 8u; ++w)
                                        prevEmMask[w] = ps3::le_load_u32(eb + w * 4u);
                                    if (isMainPl) {
                                        const auto *sb = reinterpret_cast<const uint8_t *>(prevEspRaw);
                                        for (uint32_t w = 0u; w < 32u; ++w)
                                            prevEspMask[w] = ps3::le_load_u32(sb + w * 4u);
                                    }
                                    const uint32_t ownerPl = (targetSlot == 1) ? g_p2 : g_p1;
                                    tagNewPlayerScreenEffects(rdram, prevEmMask, isMainPl ? prevEspMask : nullptr,
                                                              ownerPl, targetSlot, isMainPl);
                                }
                                // Keep cached grab/weapon locks & player positions exact
                                refreshLocks(targetSlot);
                                if (__builtin_expect(isMainPl, 0)) {
                                    hasPlPos = getObjPos(rdram, g_p1, p1x, p1y, p1z) &&
                                               getObjPos(rdram, g_p2, p2x, p2y, p2z);
                                }
                            }

                            // If an object/enemy just triggered a soft-event or dialogue, latch its owner slot
                            // (and bind that player's portal visibility mask if it is a full-screen event).
                            if (__builtin_expect(!rawEvtBeforeObj && rawEvtAfterObj, 0)) {
                                g_lastEventSlot = targetSlot;
                                if (fullEvtAfterObj && g_visPtrValid[targetSlot] && validRange(kAddrObjVisMgr + 0x70u, 4u))
                                    writeVisSlice(rdram, g_visSlice[targetSlot]);
                            }

                            // Detect if a player directly requested Roulette open inside MoveObj
                            if (__builtin_expect(!rouletteWasOpen && isAnyPl && isRoulettePendingOrOpen(rdram), 0)) {
                                g_rouletteOwner = targetSlot;
                                godhand::ps3::ttyLog("[GH-COOP] P%d opened God Reel Roulette wheel", targetSlot + 1);
                            }

                            // Suppress solo death Game Over flag while the partner is still alive!
                            if (__builtin_expect(isMainPl, 0)) {
                                const int pi = (obj == g_p2) ? 1 : 0;
                                const bool partnerAlive = (!g_dead[pi ^ 1] && !g_dying[pi ^ 1]);
                                if (beforeGo == 0u && (rdU32(rdram, kAddrSysState24) & 0x00000008u) != 0u) {
                                    if (!g_dead[pi] && !g_dying[pi]) {
                                        g_dying[pi]        = true;
                                        g_dyingTimer[pi]   = (rdram[kAddrFrameDivider] >= 2u) ? 90u : 180u;
                                        g_dyingElapsed[pi] = 0u;
                                        g_prof[pi].vital   = 0;
                                    }
                                    if (partnerAlive)
                                        wrU32(rdram, kAddrSysState24, rdU32(rdram, kAddrSysState24) & ~0x00000008u);
                                }
                                // Advance 1-down fall animation until Gene lies flat on the floor (func_122D18 s2 >= 2)
                                if (g_dying[pi] && partnerAlive) {
                                    wrU32(rdram, kAddrSysState24, rdU32(rdram, kAddrSysState24) & ~0x00000008u);
                                    ++g_dyingElapsed[pi];
                                    if (g_dyingTimer[pi] > 0u)
                                        --g_dyingTimer[pi];
                                    const uint8_t pm  = rdU8(rdram, obj + 0x2F4u);
                                    const uint8_t ps2 = rdU8(rdram, obj + 0x2F6u);
                                    const bool hitFloor = (pm == 2u && ps2 >= 2u) ||
                                                          (pm != 2u && g_dyingElapsed[pi] >= 12u) ||
                                                          (g_dyingTimer[pi] == 0u);
                                    if (hitFloor) {
                                        g_dying[pi]              = false;
                                        g_dead[pi]               = true;
                                        g_partsCamActive[pi]     = false;
                                        g_partsCamIdleFrames[pi] = 0u;
                                        stopPlayerLoopingSe(rdram, ctx, runtime, obj);
                                        wrS16(rdram, obj + 0x54Au, 0);
                                        wrF32(rdram, obj + 0x54Cu, 5.0f);
                                        // Release any killer/grabber lock pointers so enemies immediately chase survivor
                                        wrU32(rdram, obj + 0x640u, 0u);
                                        wrU32(rdram, obj + 0x644u, 0u);
                                        wrU32(rdram, obj + 0x694u, 0u);
                                        refreshLocks(pi);
                                        godhand::ps3::ttyLog("[GH-COOP] P%d DOWN! (m=%u s2=%u elapsed=%u) -> dark spectate",
                                                             pi + 1, static_cast<unsigned>(pm),
                                                             static_cast<unsigned>(ps2), g_dyingElapsed[pi]);
                                    }
                                }
                            }
                        }
                    }

                    // Reload obj slot pointer (exact match to 0x30f16c..0x30f178)
                    const uint32_t objPost = rdU32(rdram, it);
                    if (validRange(objPost, 0x2F4u))
                        wrU32(rdram, objPost + 0x2F0u, rdU32(rdram, objPost + 0x2F0u) & 0xFFFFFFFCu);
                    }
                }

                // Restore P1's cPlCamera once at end of MoveObj if loop ended on P2's camera!
                g_inMoveObjLoop     = false;
                g_moveObjCurCamSlot = 0;
                if (curCamSlot == 1) {
                    swapPlCameraBodies(rdram);
                    if (!isFullScreenEventActive(rdram))
                        setPlCamTarget(rdram, kAddrCamMgr, g_p1);
                    setPlCamTarget(rdram, kP2CamGuestAddr, g_p2);
                    if (rdU32(rdram, kAddrActiveCamClass) == 0x01u)
                        wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
                }

                if (__builtin_expect(loopDogObj != 0u, 0)) {
                    if (deferredPuppyRevertSlot == 0 || deferredPuppyRevertSlot == 1) {
                        revertPlayerFromChihuahua(rdram, ctx, runtime, deferredPuppyRevertSlot,
                                                  loopDogObj, false, deferredPuppyReason);
                    }
                    if (deferredPuppyDeathRevertSlot == 0 || deferredPuppyDeathRevertSlot == 1) {
                        revertPlayerFromChihuahua(rdram, ctx, runtime, deferredPuppyDeathRevertSlot,
                                                  loopDogObj, true, "solo-down");
                    }
                    if (!isChihuahuaObjActive(rdram, loopDogObj)) {
                        g_chihuahuaOwnerSlot = -1;
                        for (int s = 0; s < 2; ++s) {
                            const uint32_t pl = (s == 1) ? g_p2 : g_p1;
                            if (validRange(pl, 0x15F8u) && (rdU32(rdram, pl + 0x15F4u) & 0x1000u) != 0u)
                                revertPlayerFromChihuahua(rdram, ctx, runtime, s, loopDogObj, false, "orphaned");
                        }
                    }
                }
            }
        }
    }

    // Validate shadowed cPartsCamera pointers against despawned enemies / stuck idle states,
    // and promote shadowed 0x40 back to global if a full-screen soft-event just started.
    validatePartsCam(rdram, 0);
    validatePartsCam(rdram, 1);
    promotePartsCamIfFullScreenEvent(rdram);

    // Restore render parity & P1 context cleanly after object loop
    wrU32(rdram, kAddrParityCounter, savedRenderParity);
    bindFullContext(rdram, 0, true, true);
    syncSharedUpgradeCaps(rdram);

    if ((rdU32(rdram, kAddrStopFlags) & 0x08000000u) == 0u)
        callGuest(rdram, ctx, runtime, kFnScrArrayMove, kAddrScrArray);
    ctx->pc = GPR_U32(ctx, 31);
}

// -----------------------------------------------------------------------------
// 8. cDamageGive::Check Hook (0x001FCF20) — Zero Friendly Fire + P2 Hitstop
// -----------------------------------------------------------------------------
void ps3_coop_hook_damageCheck(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !g_coopActive.load(std::memory_order_relaxed) || g_p1 == 0u || g_p2 == 0u) {
        origFn(rdram, ctx, runtime);
        return;
    }

    const uint32_t give = GPR_U32(ctx, 4);
    if (!validRange(give, 0x40u)) {
        origFn(rdram, ctx, runtime);
        return;
    }

    const uint32_t owner  = rdU32(rdram, give + 0x30u);
    const uint32_t ignore = rdU32(rdram, give + 0x38u);
    uint32_t savedIgnore  = ignore;
    bool     patchedIgn   = false;
    uint32_t savedPl      = rdU32(rdram, kAddrPlayerPtr);
    bool     swappedPl    = false;

    // Pass 65: Resolve attacker slot for players AND player-kicked/thrown props (cOm 0x300..0x4FF)
    int atkSlot = -1;
    if (owner == g_p1) {
        atkSlot = 0;
    } else if (owner == g_p2) {
        atkSlot = 1;
    } else if (owner != 0u && validRange(owner, 0x300u)) {
        const uint16_t oid = rdU16(rdram, owner + 0x2FEu);
        if (oid >= 0x300u && oid <= 0x4FFu) {
            atkSlot = lookupRecentOwner(g_recentPropTbl, kMaxRecentProps, owner, g_aiParityCounter, 180u);
            if (atkSlot < 0 && validRange(owner, 0x648u)) {
                const uint32_t carrier = rdU32(rdram, owner + 0x644u);
                if (carrier == g_p1)      atkSlot = 0;
                else if (carrier == g_p2) atkSlot = 1;
            }
        }
    }

    // Block friendly fire for both direct player attacks and player-kicked/thrown props
    if (atkSlot == 0 && ignore == 0u) {
        wrU32(rdram, give + 0x38u, g_p2);
        patchedIgn = true;
    } else if (atkSlot == 1 && ignore == 0u) {
        wrU32(rdram, give + 0x38u, g_p1);
        patchedIgn = true;
    }

    // Grant hitstop feedback for P2 attacks too (retail compares give->owner == Getplayer())
    if (owner == g_p2 && savedPl != g_p2) {
        wrU32(rdram, kAddrPlayerPtr, g_p2);
        swappedPl = true;
    }

    // Track exact newly struck victim (0x1FCF20 never reads give+0x34, only writes recv->owner on hit)
    const uint32_t prevGiveVictim = rdU32(rdram, give + 0x34u);
    wrU32(rdram, give + 0x34u, 0u);

    (void)runOrigSync(rdram, ctx, runtime, origFn);

    const uint32_t newVictim = rdU32(rdram, give + 0x34u);
    if (newVictim == 0u) {
        wrU32(rdram, give + 0x34u, prevGiveVictim);
    } else {
        if (atkSlot == 0 || atkSlot == 1) {
            recordRecentOwner(g_recentHitTbl, kMaxRecentHits, g_recentHitCursor,
                              newVictim, atkSlot, g_aiParityCounter);
            if (validRange(newVictim, 0x300u)) {
                const uint16_t vOid = rdU16(rdram, newVictim + 0x2FEu);
                if (vOid >= 0x300u && vOid <= 0x4FFu) {
                    recordRecentOwner(g_recentPropTbl, kMaxRecentProps, g_recentPropCursor,
                                      newVictim, atkSlot, g_aiParityCounter);
                }
            }
        }
        // Grant exact retail victim damage-taken hitstop when P2 is struck while Getplayer() != g_p2
        if (newVictim == g_p2 && owner != g_p2 && rdU32(rdram, kAddrPlayerPtr) != g_p2) {
            callGuest(rdram, ctx, runtime, kFnSetHitStop, kAddrHitStopMgr, rdU32(rdram, kAddrVictimHitStopVal));
        }
    }

    if (patchedIgn)
        wrU32(rdram, give + 0x38u, savedIgnore);
    if (swappedPl)
        wrU32(rdram, kAddrPlayerPtr, savedPl);
}

// -----------------------------------------------------------------------------
// 9. cActionButton_set Hook (0x001F7858) — Prevent Double-Grab Softlocks + Cache Scenario Prompts
// -----------------------------------------------------------------------------
void ps3_coop_hook_actionBtnSet(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (rdram && g_coopActive.load(std::memory_order_relaxed) && g_p1 != 0u && g_p2 != 0u) {
        const uint32_t targetObj = GPR_U32(ctx, 9); // $t1 -> entry+0x14
        if (targetObj != 0u) {
            const uint32_t curPl = rdU32(rdram, kAddrPlayerPtr);
            const uint32_t other = (curPl == g_p2) ? g_p1 : g_p2;
            const bool otherPum  = isPlayerInGrabOrPummel(rdram, other);
            if (validRange(other, 0x6A4u) &&
                ((otherPum && rdU32(rdram, other + 0x640u) == targetObj) ||
                 rdU32(rdram, other + 0x644u) == targetObj ||
                 rdU32(rdram, other + 0x698u) == targetObj ||
                 rdU32(rdram, other + 0x6A0u) == targetObj ||
                 (otherPum && rdU32(rdram, other + 0x694u) == targetObj)))
            {
                ctx->pc = GPR_U32(ctx, 31);
                return; // Other player is actively grabbing/pummeling/holding this target!
            }
            // Don't offer prompts to a dead or dying player
            if ((curPl == g_p1 && (g_dead[0] || g_dying[0])) ||
                (curPl == g_p2 && (g_dead[1] || g_dying[1])))
            {
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
        }
        // Pass 59: Record door/NPC prompts registered during alternating cScenario_move so the
        // non-evaluated player keeps a steady 30/30 Hz prompt with zero 15 Hz flicker!
        if (g_inScenarioActCapture && (g_scenActCaptureSlot == 0 || g_scenActCaptureSlot == 1)) {
            const uint32_t mgr  = GPR_U32(ctx, 4);
            const uint32_t type = GPR_U32(ctx, 10);
            if (mgr == kAddrActionBtnMgr && type != 3u) {
                uint32_t &cnt = g_scenActCount[g_scenActCaptureSlot];
                if (cnt < kMaxScenActRecs) {
                    ScenActBtnRec &rec = g_scenActCache[g_scenActCaptureSlot][cnt++];
                    rec.mgr    = mgr;
                    rec.prio   = GPR_U32(ctx, 5);
                    rec.icon   = GPR_U32(ctx, 6);
                    rec.param  = GPR_U32(ctx, 7);
                    rec.cbFn   = GPR_U32(ctx, 8);
                    rec.objArg = targetObj;
                    rec.type   = type;
                }
            }
        }
    }
    origFn(rdram, ctx, runtime);
}

// -----------------------------------------------------------------------------
// 10. cSubScr::move Hook (0x001601D8) — Per-Player Pause / Shop / Waza / Opt
// -----------------------------------------------------------------------------
void ps3_coop_hook_subScrMove(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram) {
        g_subScrYielded = false;
        origFn(rdram, ctx, runtime);
        return;
    }

    // 1P mode: support the Stage Warp quick menu (L1+R1 on top-level Pause) cleanly without co-op overhead.
    if (!g_coopActive.load(std::memory_order_relaxed)) {
        g_subScrYielded = false;
        if (ctx && ctx->pc == 0x001601D8u) {
            const uint32_t sub = GPR_U32(ctx, 4);
            const bool isOpen  = validRange(sub, 0x54u) && rdS16(rdram, sub + 0x50u) != 0;
            if (isOpen) {
                const int32_t  sid      = rdS32(rdram, sub + 0x48u);
                const uint32_t heldBtns = rdU32(rdram, kAddrPad0Decoded + 0x00u);
                const uint32_t edgeBtns = rdU32(rdram, kAddrPad0Decoded + 0x08u);
                if (handleStageWarpInPause(rdram, sub, sid, heldBtns, edgeBtns)) {
                    ctx->pc = GPR_U32(ctx, 31);
                    return;
                }
                if (g_stageWarpSuppressMask != 0u) {
                    if ((heldBtns & g_stageWarpSuppressMask) == 0u) {
                        g_stageWarpSuppressMask = 0u;
                    } else {
                        // Suppress buttons still held from closing the Stage Warp modal so retail Pause
                        // never accidentally triggers Resume/Quit/Options on the release transition.
                        wrU32(rdram, kAddrPad0Decoded + 0x00u, heldBtns & ~g_stageWarpSuppressMask);
                        wrU32(rdram, kAddrPad0Decoded + 0x08u, edgeBtns & ~g_stageWarpSuppressMask);
                    }
                }
            } else if (g_stageWarpOpen) {
                g_stageWarpOpen = false;
                clearStageWarpOverlay();
            }
        }
        origFn(rdram, ctx, runtime);
        return;
    }

    // Resuming after an internal eeCheckpointDue() yield (e.g. cDvd_CheckWait 0x201180 or McPort WaitSema).
    if (ctx && ctx->pc != 0x001601D8u && g_subScrYielded) {
        const int owner = g_subScrYieldOwner;
        const uint32_t sub = g_subScrYieldSub;
        const uint32_t expectedRa = g_subScrYieldRa;
        const int32_t resumeSid = validRange(sub, 0x54u) ? rdS32(rdram, sub + 0x48u) : -1;
        const bool isMcMenu = (resumeSid == 3 || resumeSid == 5);
        bindFullContext(rdram, isMcMenu ? 0 : owner, true, false);
        if (isMcMenu)
            bindPad(rdram, owner);
        origFn(rdram, ctx, runtime);
        if (ctx->pc != expectedRa)
            return;
        g_subScrYielded = false;
        if ((rdU32(rdram, kAddrSysState24) & 0x00000002u) != 0u) {
            handleMcLoadDetected(rdram);
            return;
        }
        if (!isMcMenu) {
            captureProfileFromRam(rdram, owner, true);
            syncSharedUpgradeCaps(rdram);
            if (owner == 1)
                syncLoadoutToCheckpointP2();
        }
        const bool stillOpen = validRange(sub, 0x54u) && rdS16(rdram, sub + 0x50u) != 0;
        if (!stillOpen) {
            saveSidecar();
            g_menuOwner = 0;
        }
        bindFullContext(rdram, 0, true, true);
        return;
    }
    g_subScrYielded = false;

    const uint32_t sub = GPR_U32(ctx, 4);
    const bool isOpen  = validRange(sub, 0x54u) && rdS16(rdram, sub + 0x50u) != 0;
    if (!isOpen) {
        if (g_stageWarpOpen) {
            g_stageWarpOpen = false;
            clearStageWarpOverlay();
        }
        origFn(rdram, ctx, runtime);
        return;
    }
    ps3::audio::stopOverlay();

    const int32_t sid = rdS32(rdram, sub + 0x48u);
    const uint32_t ownerHeld = g_padSnapValid ? ps3::le_load_u32(g_padDecoded[g_menuOwner] + 0x00u) : 0u;
    const uint32_t ownerEdge = g_padSnapValid ? ps3::le_load_u32(g_padDecoded[g_menuOwner] + 0x08u) : 0u;
    const uint32_t otherEdge = g_padSnapValid ? ps3::le_load_u32(g_padDecoded[g_menuOwner ^ 1] + 0x08u) : 0u;

    // 2P mode: Stage Warp quick menu (L1+R1 on top-level Pause) blocks all Pause & co-op Pause hotkeys while open.
    if (handleStageWarpInPause(rdram, sub, sid, ownerHeld, ownerEdge)) {
        ctx->pc = GPR_U32(ctx, 31);
        return;
    }
    if (g_stageWarpSuppressMask != 0u) {
        if ((ownerHeld & g_stageWarpSuppressMask) == 0u) {
            g_stageWarpSuppressMask = 0u;
        } else {
            // Suppress buttons still held from closing Stage Warp so retail Pause doesn't consume them.
            ctx->pc = GPR_U32(ctx, 31);
            return;
        }
    }

    // Inside Shop (7/8): allow R3 by either player to switch active loadout profile (upgrades apply to both!)
    if ((sid == 7 || sid == 8) && (((ownerEdge | otherEdge) & kBtnR3) != 0u)) {
        bindProfile(rdram, g_menuOwner); // capture any pending purchase & merge unlocked moves!
        syncSharedUpgradeCaps(rdram);
        g_menuOwner ^= 1;
        showToast(g_menuOwner == 1 ? "SHOP: P2 PROFILE" : "SHOP: P1 PROFILE", 90u,
                  g_menuOwner == 1 ? 0xFFFF8870u : 0xFF70DEFFu);
    }

    // Inside Option screen (4): allow L3 by menu owner to toggle personal Right-Stick Invert-X!
    if (sid == 4 && (ownerEdge & kBtnL3) != 0u) {
        g_prof[g_menuOwner].invertCamX ^= 1u;
        showToast(g_prof[g_menuOwner].invertCamX ? "CAM INVERT-X: ON" : "CAM INVERT-X: OFF", 90u);
        saveSidecar();
    }

    // Inside top-level Pause screen (0):
    //   * L2 by either player cycles split-screen fog + far-plane culling preset:
    //     MED (48m, default) -> CLOSE (34m) -> FAR (64m) -> OFF
    //   * L3 by either player cycles split-screen pacing mode:
    //     DUAL (default: always true 30/30 Hz) -> AUTO (>20FPS) -> ALT-HALF
    if (sid == 0 && (((ownerEdge | otherEdge) & kBtnL2) != 0u)) {
        g_splitFogMode = static_cast<uint8_t>((g_splitFogMode + 1u) & 3u);
        g_fogLogRoom   = 0xFFFFu;
        g_fogLogMode   = 0xFFu;
        if (g_splitFogMode == 0u)
            g_splitFogClearRgba.store(0x00000000u, std::memory_order_relaxed);
        const SplitFogPreset &pre = splitFogPreset(g_splitFogMode);
        showToast(pre.toastLabel, 120u, 0xFF88DDFFu);
        godhand::ps3::ttyLog("[GH-COOP][FOG] User switched mode -> %s", pre.toastLabel);
    }
    if (sid == 0 && (((ownerEdge | otherEdge) & kBtnL3) != 0u)) {
        g_splitPaceMode = static_cast<uint8_t>((g_splitPaceMode + 1u) % 3u);
        const char *label = (g_splitPaceMode == 1u) ? "SPLIT: AUTO (>20FPS)"
                          : (g_splitPaceMode == 2u) ? "SPLIT: ALT-HALF"
                                                    : "SPLIT: DUAL 30/30";
        showToast(label, 120u, 0xFF88FFAAu);
        godhand::ps3::ttyLog("[GH-COOP][PACE] User switched mode -> %s", splitPaceModeShort(g_splitPaceMode));
    }

    // Inside P2 top-level Pause screen (0):
    //   * SELECT drops P2 cleanly back out to full-screen 1P
    //   (Costume switching is Shop-only via R3 profile toggle -> CHANGE CHARACTER.)
    if (sid == 0 && g_menuOwner == 1) {
        if ((ownerEdge & kBtnSelect) != 0u) {
            // Close menu & return cleanly to 1P
            wrS16(rdram, sub + 0x50u, 0);
            wrU32(rdram, kAddrStopFlags, rdU32(rdram, kAddrStopFlags) & ~0xF4020000u);
            dropOutToSinglePlayer(rdram, ctx, runtime);
            ctx->pc = GPR_U32(ctx, 31);
            return;
        }
    }

    // Bind ONLY g_menuOwner's pad, profile, cHeatSys, and player pointer while inside SubScr!
    // Exception: Save (sid==3) and Load (sid==5) ALWAYS bind P1's canonical cCoreSave so mc0
    // saves are never corrupted with P2's loadout even when P2 opened Pause -> Save/Load!
    const int owner = g_menuOwner;
    const bool isMcMenu = (sid == 3 || sid == 5);
    bindFullContext(rdram, isMcMenu ? 0 : owner, true, false);
    if (isMcMenu)
        bindPad(rdram, owner);
    // Keep cSubScr's cached player pointers (+0x1D8, +0x264) updated if already initialized
    const uint32_t ownerPl = (!isMcMenu && owner == 1 && g_p2 != 0u) ? g_p2 : g_p1;
    if (validRange(sub, 0x268u) && ownerPl != 0u) {
        if (rdU32(rdram, sub + 0x1D8u) == g_p1 || rdU32(rdram, sub + 0x1D8u) == g_p2)
            wrU32(rdram, sub + 0x1D8u, ownerPl);
        if (rdU32(rdram, sub + 0x264u) == g_p1 || rdU32(rdram, sub + 0x264u) == g_p2)
            wrU32(rdram, sub + 0x264u, ownerPl);
    }
    // Pass 72: When inside Techniques (sid==1) or God Reel (sid==2), ensure the active owner
    // player (and their jacket) is not suspended/hidden (+0x250 bits 0x8002) so preview
    // animation ticks & renders reliably for P2 even if P2 was far-culled or suspended.
    if ((sid == 1 || sid == 2) && ownerPl != 0u) {
        const uint32_t ownerJkt = (ownerPl == g_p2) ? g_p2Jacket : g_p1Jacket;
        if (validRange(ownerPl, 0x254u)) {
            const uint32_t fl = rdU32(rdram, ownerPl + 0x250u);
            if ((fl & 0x00008002u) != 0u)
                wrU32(rdram, ownerPl + 0x250u, fl & ~0x00008002u);
        }
        if (ownerJkt != 0u && validRange(ownerJkt, 0x254u)) {
            const uint32_t jfl = rdU32(rdram, ownerJkt + 0x250u);
            if ((jfl & 0x00008002u) != 0u)
                wrU32(rdram, ownerJkt + 0x250u, jfl & ~0x00008002u);
        }
    }

    // Ensure baseline upgrade caps are captured before any shop purchase executes this frame
    if (g_trackedVitalMax == 0)
        syncSharedUpgradeCaps(rdram);

    // Allow ALL sub-screens to yield cleanly (DVD overlay loads spin in cDvd_CheckWait 0x201180;
    // Save/Load McPort.rel waits in WaitSema) so Pause never hits NestedGuestCallScope timeouts!
    const uint32_t entryRa = ctx ? GPR_U32(ctx, 31) : 0u;
    g_subScrYielded    = true;
    g_subScrYieldRa    = entryRa;
    g_subScrYieldSub   = sub;
    g_subScrYieldOwner = owner;
    origFn(rdram, ctx, runtime);
    if (ctx && ctx->pc != entryRa)
        return;
    g_subScrYielded = false;

    if ((rdU32(rdram, kAddrSysState24) & 0x00000002u) != 0u) {
        handleMcLoadDetected(rdram);
        return;
    }

    // Sync any skill/reel buys, upgradeMax changes, combo edits, and settings back into owner profile
    if (!isMcMenu) {
        captureProfileFromRam(rdram, owner, true);
        syncSharedUpgradeCaps(rdram);
        if (owner == 1)
            syncLoadoutToCheckpointP2();
    }
    const bool stillOpen = validRange(sub, 0x54u) && rdS16(rdram, sub + 0x50u) != 0;
    if (!stillOpen) {
        saveSidecar();
        g_menuOwner = 0;
    }

    bindFullContext(rdram, 0, true, true);
}

// -----------------------------------------------------------------------------
// 11. cCockpit::move Hook (0x00140E58) — Per-Player HUD Bars + Roulette Owner
// -----------------------------------------------------------------------------
void ps3_coop_hook_cockpitMove(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !g_coopActive.load(std::memory_order_relaxed) || g_p2 == 0u) {
        origFn(rdram, ctx, runtime);
        return;
    }

    finalizePendingScenarioSlot(rdram, false);
    stepP2CatTailPhysics(rdram, ctx, runtime);
    initHudShadowsIfNeeded(rdram);

    const uint32_t ck = rdU32(rdram, kAddrCockpitPtr);
    const bool validCk = validRange(ck, kCockRouletteStateOff + 2u);
    if (validCk) {
        wrU8(rdram, ck + kCockRouletteHideMoveOff, 0u);
        wrU8(rdram, ck + kCockRouletteHideTransOff, 0u);
    }

    releaseRouletteOwnerIfClosed(rdram);
    const bool rlActive = isRoulettePendingOrOpen(rdram);
    if (rlActive && g_rouletteOwner < 0)
        g_rouletteOwner = detectActiveRouletteOwner(rdram);

    // If P2 owns the active R1 God Reel Roulette wheel:
    //   1) Tick P1's HUD (plBar/rader/actBtn) with cCockRoulette move-hidden (+0x77=1) so P1's top-half
    //      shared cIDBase entries stay P1's exact HP/Tension/radar!
    //   2) Tick ONLY cCockRoulette::move (0x145238) with P2's pad & profile (so P2 selects from P2's
    //      6 reels and spends P2's orbs!).
    //   3) Mark cCockRoulette trans-hidden (+0x78=1) for P1's upcoming cCockpit::trans so the wheel
    //      renders ONLY in P2's bottom split half (unhidden inside buildP2DrawList)!
    if (validCk && rlActive && g_rouletteOwner == 1) {
        // NOTE: cCockpit::move (0x30F034) runs AFTER camPostMove (0x30EFEC)! Keep includeCam=false
        // so P1's bound cPartsCamera pointer (kAddrCamMgr + kPartsCameraOff) stays intact for P1 Trans!
        g_frameAltHalf  = false;
        g_p1HudDeferred = false;
        bindFullContext(rdram, 0, true, false);
        bindHudShadow(rdram, 0);
        wrU8(rdram, ck + kCockRouletteHideMoveOff, 1u);
        const bool okP1 = runOrigSync(rdram, ctx, runtime, origFn);
        wrU8(rdram, ck + kCockRouletteHideMoveOff, 0u);
        if (!okP1)
            return;

        bindFullContext(rdram, 1, true, false);
        callGuest(rdram, ctx, runtime, kFnCockRouletteMove, ck + kCockRouletteOff);
        captureProfileFromRam(rdram, 1, true);
        bindFullContext(rdram, 0, true, false);
        bindHudShadow(rdram, 0);

        if (shouldRenderSplitScreen(rdram))
            wrU8(rdram, ck + kCockRouletteHideTransOff, 1u);
        return;
    }

    // Tick full cCockpit for P1 here (including P1's Roulette if P1 owns it). When adaptive
    // Johnson-rule ordering schedules P2 first in retail Trans, temporarily mask P1's 3 HUD
    // sub-objects (+0x77=1, verified at 0x140EF8) so P1's HUD ticks ONCE right before P1's
    // cCockpit::trans inside postFxAndSplit (after P2 used the shared heap cIDBase arrays).
    // Keep includeCam=false so P1's active cPartsCamera stays intact and cSnd_UpdateListener stays on P1!
    bindFullContext(rdram, 0, true, false);
    bindHudShadow(rdram, 0);
    if (validCk && !rlActive && validRange(ck, 0x1480u)) {
        const bool wantAlt = canUseAltHalf(rdram);
        if (wantAlt) {
            const int altSlot = g_altHalfNextSlot & 1;
            g_frameAltHalf = true;
            g_frameAltSlot = altSlot;
            if (altSlot == 1) {
                const uint8_t sBar = rdU8(rdram, ck + kCockPlBarOff  + 0x77u);
                const uint8_t sRad = rdU8(rdram, ck + kCockRaderOff  + 0x77u);
                const uint8_t sAct = rdU8(rdram, ck + kCockActBtnOff + 0x77u);
                wrU8(rdram, ck + kCockPlBarOff  + 0x77u, 1u);
                wrU8(rdram, ck + kCockRaderOff  + 0x77u, 1u);
                wrU8(rdram, ck + kCockActBtnOff + 0x77u, 1u);
                const bool okCk = runOrigSync(rdram, ctx, runtime, origFn);
                wrU8(rdram, ck + kCockPlBarOff  + 0x77u, sBar);
                wrU8(rdram, ck + kCockRaderOff  + 0x77u, sRad);
                wrU8(rdram, ck + kCockActBtnOff + 0x77u, sAct);
                g_p1HudDeferred = okCk;
                if (!okCk)
                    g_frameAltHalf = false;
                return;
            }
            g_p1HudDeferred = false;
            origFn(rdram, ctx, runtime);
            return;
        }
        g_frameAltHalf = false;
        if (canUseP2First(rdram)) {
            const uint8_t sBar = rdU8(rdram, ck + kCockPlBarOff  + 0x77u);
            const uint8_t sRad = rdU8(rdram, ck + kCockRaderOff  + 0x77u);
            const uint8_t sAct = rdU8(rdram, ck + kCockActBtnOff + 0x77u);
            wrU8(rdram, ck + kCockPlBarOff  + 0x77u, 1u);
            wrU8(rdram, ck + kCockRaderOff  + 0x77u, 1u);
            wrU8(rdram, ck + kCockActBtnOff + 0x77u, 1u);
            const bool okCk = runOrigSync(rdram, ctx, runtime, origFn);
            wrU8(rdram, ck + kCockPlBarOff  + 0x77u, sBar);
            wrU8(rdram, ck + kCockRaderOff  + 0x77u, sRad);
            wrU8(rdram, ck + kCockActBtnOff + 0x77u, sAct);
            g_p1HudDeferred = okCk;
            return;
        }
    }
    g_frameAltHalf  = false;
    g_p1HudDeferred = false;
    origFn(rdram, ctx, runtime);
}

// -----------------------------------------------------------------------------
// 12. cCamManager Pre/Post Move Hooks (0x00138F98 & 0x00138FC8) — P2 Camera
// -----------------------------------------------------------------------------
static void tickP2Camera(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, bool isPostMove) noexcept
{
    if (!rdram || !g_coopActive.load(std::memory_order_relaxed) ||
        g_p2 == 0u || !g_p2CamReady || g_dead[1] ||
        rdU32(rdram, kAddrActiveCamClass) != 0x01u ||
        !isLiveGameplayFrame(rdram))
    {
        return;
    }
    const uint32_t savedCam = rdU32(rdram, kAddrActiveCamPtr);
    const int savedSlot     = g_boundSlot;
    const int savedPad      = g_boundPadSlot;

    bindPlayerPtrs(rdram, 1);
    bindPad(rdram, 1);
    swapPlCameraBodies(rdram);
    wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
    setPlCamTarget(rdram, kAddrCamMgr, g_p2);

    // Tick P2's isolated cCamArea (stage distance/angle zones, verified at 0x138FDC)
    if (isPostMove && validRange(kAddrCamMgr + kCamAreaOff, kCamAreaSize)) {
        if (!g_camAreaInit) {
            std::memcpy(g_camAreaShadow[0], rdram + kAddrCamMgr + kCamAreaOff, kCamAreaSize);
            std::memcpy(g_camAreaShadow[1], rdram + kAddrCamMgr + kCamAreaOff, kCamAreaSize);
            g_camAreaInit = true;
        } else {
            std::memcpy(g_camAreaShadow[0], rdram + kAddrCamMgr + kCamAreaOff, kCamAreaSize);
            std::memcpy(rdram + kAddrCamMgr + kCamAreaOff, g_camAreaShadow[1], kCamAreaSize);
        }
        callGuest(rdram, ctx, runtime, kFnCamAreaMove, kAddrCamMgr + kCamAreaOff, kAddrCamMgr);
        std::memcpy(g_camAreaShadow[1], rdram + kAddrCamMgr + kCamAreaOff, kCamAreaSize);
        std::memcpy(rdram + kAddrCamMgr + kCamAreaOff, g_camAreaShadow[0], kCamAreaSize);
    }

    callGuest(rdram, ctx, runtime, kFnCamMove, kAddrCamMgr);

    // Tick P2's shadowed cPartsCamera (class 0x40: grab/pummel/1-down death camera) if active
    if (isPostMove && g_partsCamActive[1]) {
        std::memcpy(rdram + kAddrCamMgr + kPartsCameraOff, g_partsCamShadow[1], kPartsCameraSize);
        callGuest(rdram, ctx, runtime, kFnCamMove, kAddrCamMgr + kPartsCameraOff);
        std::memcpy(g_partsCamShadow[1], rdram + kAddrCamMgr + kPartsCameraOff, kPartsCameraSize);
    }

    swapPlCameraBodies(rdram);
    setPlCamTarget(rdram, kAddrCamMgr, g_p1);
    setPlCamTarget(rdram, kP2CamGuestAddr, g_p2);

    wrU32(rdram, kAddrActiveCamPtr, savedCam);
    bindPlayerPtrs(rdram, savedSlot);
    bindPad(rdram, savedPad);
}

void ps3_coop_hook_camPreMove(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !g_coopActive.load(std::memory_order_relaxed) || g_p2 == 0u) {
        origFn(rdram, ctx, runtime);
        return;
    }
    // Always guard P1's camera pointer/pad against any prior mid-frame yield in cScenario_move,
    // except during active full-screen soft-events / dialogues triggered by P2 (borrowed P2 camera!).
    promotePartsCamIfFullScreenEvent(rdram);
    ensureSoftEventCamForTriggerSlot(rdram);
    const bool borrowedEvt = g_evtBorrowedCam && isFullScreenEventActive(rdram) &&
                             rdU32(rdram, kAddrActiveCamClass) == 0x01u;
    const int camOwner = borrowedEvt ? 1 : 0;
    bindPlayerPtrs(rdram, camOwner);
    bindPad(rdram, camOwner);
    if (borrowedEvt) {
        wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
        setPlCamTarget(rdram, kAddrCamMgr, g_p2);
    } else if (g_p1 != 0u && rdU32(rdram, kAddrActiveCamClass) == 0x01u && !isFullScreenEventActive(rdram)) {
        wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
        setPlCamTarget(rdram, kAddrCamMgr, g_p1);
    }
    const bool okPre = runOrigSync(rdram, ctx, runtime, origFn);
    if (borrowedEvt) {
        bindPlayerPtrs(rdram, 0);
        bindPad(rdram, 0);
    }
    if (!okPre)
        return;
    // Match retail 0x138F98 exactly: only tick camera in preMove when (camClass & 0x4) != 0!
    if ((rdU32(rdram, kAddrActiveCamClass) & 0x4u) != 0u)
        tickP2Camera(rdram, ctx, runtime, false);
}

void ps3_coop_hook_camPostMove(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !g_coopActive.load(std::memory_order_relaxed) || g_p2 == 0u) {
        origFn(rdram, ctx, runtime);
        return;
    }
    // Finalize any yielded SubScr / DoorExec / cScenario_move / cEvent / SoftEvent before camera & HUD ticks!
    finalizePendingSubScrYield(rdram);
    finalizePendingDoorExec(rdram, ctx, runtime);
    finalizePendingScenarioSlot(rdram, false);
    finalizeCEventEnd(rdram, ctx, runtime);
    finalizeSoftEvtEnd(rdram, ctx, runtime);
    processPendingRegroupAndBarriers(rdram, ctx, runtime);
    replayOtherPlayerScenarioPrompts(rdram, ctx, runtime);
    stepP2CatTailPhysics(rdram, ctx, runtime);
    promotePartsCamIfFullScreenEvent(rdram);
    ensureSoftEventCamForTriggerSlot(rdram);
    const bool borrowedEvt = g_evtBorrowedCam && isFullScreenEventActive(rdram) &&
                             rdU32(rdram, kAddrActiveCamClass) == 0x01u;
    const int camOwner = borrowedEvt ? 1 : 0;
    bindPlayerPtrs(rdram, camOwner);
    bindPad(rdram, camOwner);
    if (borrowedEvt) {
        wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
        setPlCamTarget(rdram, kAddrCamMgr, g_p2);
    } else if (g_p1 != 0u && rdU32(rdram, kAddrActiveCamClass) == 0x01u && !isFullScreenEventActive(rdram)) {
        wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
        setPlCamTarget(rdram, kAddrCamMgr, g_p1);
    }
    const bool okPost = runOrigSync(rdram, ctx, runtime, origFn);
    if (borrowedEvt) {
        bindPlayerPtrs(rdram, 0);
        bindPad(rdram, 0);
    }
    if (!okPost)
        return;
    // Match retail 0x138FC8 exactly: live gameplay cPlCamera (0x01) ticks 1x/frame here!
    if ((rdU32(rdram, kAddrActiveCamClass) & 0x4u) == 0u) {
        const bool splitNow = shouldRenderSplitScreen(rdram);

        // Tick P1's shadowed cPartsCamera (grab/pummel/1-down death) if active
        if (splitNow && g_partsCamActive[0]) {
            std::memcpy(rdram + kAddrCamMgr + kPartsCameraOff, g_partsCamShadow[0], kPartsCameraSize);
            callGuest(rdram, ctx, runtime, kFnCamMove, kAddrCamMgr + kPartsCameraOff);
            std::memcpy(g_partsCamShadow[0], rdram + kAddrCamMgr + kPartsCameraOff, kPartsCameraSize);
        }

        tickP2Camera(rdram, ctx, runtime, true);

        // Bind P1's shadowed cPartsCamera for retail P1 Trans right after camPostMove!
        // (Keep kAddrActiveCamClass = 0x01 so isLiveGameplayFrame stays true for split-screen.)
        if (splitNow && g_partsCamActive[0] && !g_dead[0]) {
            std::memcpy(rdram + kAddrCamMgr + kPartsCameraOff, g_partsCamShadow[0], kPartsCameraSize);
            wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr + kPartsCameraOff);
        }
    }
}

// -----------------------------------------------------------------------------
// 13. cDoor Same-Room Teleport Hook (0x002000F8) — Yield-Safe Warp Both + Respawn Dead
// -----------------------------------------------------------------------------
void ps3_coop_hook_doorExec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !g_coopActive.load(std::memory_order_relaxed) || g_p1 == 0u || g_p2 == 0u) {
        g_doorExecPending = false;
        origFn(rdram, ctx, runtime);
        return;
    }

    finalizePendingSubScrYield(rdram);
    clearScenarioActCache();

    const uint32_t door    = GPR_U32(ctx, 4);
    const bool isSameRoom  = validRange(door, 0x3Cu) && rdU16(rdram, door + 0x14u) == 0xFFFFu;
    const int8_t doorSub   = isSameRoom ? rdS8(rdram, door + 0x38u) : -1;
    float p1x0 = 0.0f, p1y0 = 0.0f, p1z0 = 0.0f;
    getObjPos(rdram, g_p1, p1x0, p1y0, p1z0);

    g_doorExecDoor       = door;
    g_doorExecSameRoom   = isSameRoom;
    g_doorExecSub        = doorSub;
    g_doorExecP1Pos0[0]  = p1x0;
    g_doorExecP1Pos0[1]  = p1y0;
    g_doorExecP1Pos0[2]  = p1z0;
    g_doorExecPrevAct    = g_boundActSlot;
    g_doorExecWarpArmed  = false;
    g_doorExecPending    = true;

    if (isSameRoom && doorSub == 0) {
        g_doorWarpX          = rdF32(rdram, door + 0x04u);
        g_doorWarpY          = rdF32(rdram, door + 0x08u);
        g_doorWarpZ          = rdF32(rdram, door + 0x0Cu);
        g_doorWarpYaw        = rdF32(rdram, door + 0x10u);
        g_inSameRoomDoorWarp = true;
        g_doorExecWarpArmed  = true;
    }

    // Pass 59: Keep func_002000F8 yield-safe (cScenario_release / cScenario_runExitFunc / SubScrOn
    // may yield on DVD/SPU waits; running inside runOrigSync's NestedGuestCallScope could time out
    // mid-white-fade and strand the screen solid white with Start disabled!).
    const uint32_t entryRa = ctx ? GPR_U32(ctx, 31) : 0u;
    bindPlayerPtrs(rdram, 0);
    bindActionBtn(rdram, 0);
    origFn(rdram, ctx, runtime);
    if (ctx && ctx->pc == entryRa)
        finalizePendingDoorExec(rdram, ctx, runtime);
}

// -----------------------------------------------------------------------------
// 14. cScenario_move Wrapper — Test Stage/Door/Building Triggers for Both
// -----------------------------------------------------------------------------
void ps3_coop_on_scenario_move_around(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                      Ps3CoopGuestFn origFn) noexcept
{
    if (!rdram || !g_coopActive.load(std::memory_order_relaxed) || g_p1 == 0u || g_p2 == 0u) {
        origFn(rdram, ctx, runtime);
        return;
    }

    // Alternate checking scenario/door/NPC area triggers between alive players each frame
    // (zero double-stepping of scenario timers/cutscene scripts!). During active full-screen
    // soft-events (e.g. demon eruption), keep the triggering player's slot so indoor/outdoor
    // portal masks stay locked to the event zone.
    const bool freshEntry    = (!ctx || ctx->pc == kFnScenarioMove);
    if (freshEntry) {
        finalizePendingSubScrYield(rdram);
        finalizePendingDoorExec(rdram, ctx, runtime);
    }
    const bool rawEvtBefore = isRawSoftOrFullEvent(rdram) || hasActiveMessage(rdram);
    int slot = 0;
    if (!freshEntry && (g_sceAtPendingSlot == 0 || g_sceAtPendingSlot == 1)) {
        // Resuming mid-function after a WaitSema yield: keep the exact slot that entered!
        slot = g_sceAtPendingSlot;
    } else {
        const bool p1DownScen = g_dead[0] || g_dying[0];
        const bool p2DownScen = g_dead[1] || g_dying[1];
        if (rawEvtBefore)
            slot = g_lastEventSlot;
        else if (g_pendingScenTriggerFrames > 0u &&
                 (g_pendingScenTriggerSlot == 0 || g_pendingScenTriggerSlot == 1) &&
                 !(g_dead[g_pendingScenTriggerSlot] || g_dying[g_pendingScenTriggerSlot]))
            slot = g_pendingScenTriggerSlot;
        else if (p1DownScen && !p2DownScen)
            slot = 1;
        else if (p2DownScen && !p1DownScen)
            slot = 0;
        else if (isLiveGameplayFrame(rdram) && !isRoulettePendingOrOpen(rdram))
            slot = static_cast<int>((++g_scenarioAltern) & 1u);
    }

    const uint32_t scen = rdU32(rdram, kAddrScenarioPtr);
    const uint16_t curRoom = rdU16(rdram, kAddrCurRoomId);
    const uint32_t plSlot  = (slot == 1) ? g_p2 : g_p1;
    const bool scenBit1Before = validRange(scen, 0x4Cu) && (rdU32(rdram, scen + 0x48u) & 0x2u) != 0u;
    bool scenBit1After = scenBit1Before;
    // Mirror cScenario_move (0x2C3694..0x2C3730): toggles scen+0x48 bit 1 from bound player's HP.
    if (curRoom != 0x20u && validRange(plSlot, 0x54Cu)) {
        const int16_t hp = rdS16(rdram, plSlot + 0x54Au);
        if (!scenBit1Before && hp <= 0)
            scenBit1After = true;
        else if (scenBit1Before && hp > 0)
            scenBit1After = false;
    }
    // Mirror cScenario_move (0x2C3738..0x2C379C) + cSceAtManager_clearCursor (0x2C1500) gates.
    const bool sceAtFrozen =
        static_cast<int32_t>(rdU32(rdram, kAddrTransient2C)) < 0 ||
        (rdU32(rdram, kAddrGameFlags)  & 0x08000000u) != 0u ||
        (rdU32(rdram, kAddrSysState24) & 0x00000008u) != 0u ||
        (rdU32(rdram, kAddrStopFlags)  & 0x00110000u) != 0u ||
        (rdU32(rdram, kAddrSysFlags30) & 0x00000001u) != 0u ||
        scenBit1After;
    if (freshEntry) {
        g_scenBoundSlot     = slot;
        g_scenFullEvtBefore = rawEvtBefore;
        if (!sceAtFrozen) {
            prepareSceAtUnitsForSlot(rdram, slot);
            g_sceAtPendingSlot     = slot;
            g_scenActCount[slot]   = 0u;
            g_inScenarioActCapture = true;
            g_scenActCaptureSlot   = slot;
        } else {
            g_inScenarioActCapture = false;
            g_scenActCaptureSlot   = -1;
        }
    }

    // cScenario_move (0x002C3678) calls func_2D5358 which routinely yields cooperatively
    // (DVD/sound/script wait). On resume, the codegen wrapper bypasses this hook, so
    // finalizePendingScenarioSlot runs BOTH here (sync return) AND at camPostMove (0x30EFEC)!
    const uint32_t entryRa = ctx ? GPR_U32(ctx, 31) : 0u;
    bindFullContext(rdram, slot, true, false);
    origFn(rdram, ctx, runtime);
    if (ctx && ctx->pc == entryRa)
        finalizePendingScenarioSlot(rdram, true);
}

// -----------------------------------------------------------------------------
// 15. Shared Move & Roulette Discovery Hooks (0x001FAF20 & 0x001FB8B8)
// -----------------------------------------------------------------------------
void ps3_coop_hook_setSkill(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    const uint32_t skillId = GPR_U32(ctx, 5);
    const int8_t   val     = static_cast<int8_t>(GPR_U32(ctx, 6) & 0xFFu);
    origFn(rdram, ctx, runtime);

    if (g_inSetSkillHook || !g_coopActive.load(std::memory_order_relaxed))
        return;
    if (skillId < 114u && val >= 0) {
        g_inSetSkillHook = true;
        if (g_prof[0].initialized && g_prof[0].unlockedSkills[skillId] < 0)
            g_prof[0].unlockedSkills[skillId] = val;
        if (g_prof[1].initialized && g_prof[1].unlockedSkills[skillId] < 0)
            g_prof[1].unlockedSkills[skillId] = val;
        g_inSetSkillHook = false;
    }
}

void ps3_coop_hook_setGodReel(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    const uint32_t reelId = GPR_U32(ctx, 5);
    origFn(rdram, ctx, runtime);

    if (g_inSetReelHook || !g_coopActive.load(std::memory_order_relaxed))
        return;
    if (reelId < 31u) {
        g_inSetReelHook = true;
        const uint32_t bit = (1u << reelId);
        if (g_prof[0].initialized)
            g_prof[0].unlockedReelsMask |= bit;
        if (g_prof[1].initialized)
            g_prof[1].unlockedReelsMask |= bit;
        g_inSetReelHook = false;
    }
}

// -----------------------------------------------------------------------------
// 16. Checkpoint Save & Retry Hooks (0x002C05B0 & 0x002BF948)
// -----------------------------------------------------------------------------
void ps3_coop_hook_setCheckPoint(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (rdram && g_coopActive.load(std::memory_order_relaxed)) {
        const uint32_t ra     = ctx ? GPR_U32(ctx, 31) : 0u;
        const uint32_t mgr    = ctx ? GPR_U32(ctx, 4)  : 0u;
        const uint32_t origA2 = ctx ? GPR_U32(ctx, 6)  : 0u;
        const uint32_t origA3 = ctx ? GPR_U32(ctx, 7)  : 0u;

        // Reaching a new stage checkpoint revives any dead player!
        const bool p1WasDown = g_dead[0] || g_dying[0];
        const bool p2WasDown = g_dead[1] || g_dying[1];
        reviveDeadPlayersInPlace(rdram, ctx, runtime, "checkpoint");

        // Pass 69: 55 of 67 room-module cSaveManager_setCheckPoint calls pass posPtr==NULL, so retail
        // func_0031C350 reads Getplayer()->pos (g_p1). If P2 triggered the cutscene/checkpoint while P1
        // stood outside a boss room (e.g., r301 Five Dwarves 0x799940), capture P2's position/rotation
        // via $a2/$a3 while keeping bindProfile(0) / gpPlayer==g_p1 for P1's cCoreSave snapshot!
        int cpSlot = 0;
        bool patchedPosArgs = false;
        float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f;
        float p2x = 0.0f, p2y = 0.0f, p2z = 0.0f;
        const bool hasBoth = (g_p1 != 0u && g_p2 != 0u &&
                              getObjPos(rdram, g_p1, p1x, p1y, p1z) &&
                              getObjPos(rdram, g_p2, p2x, p2y, p2z));
        if (ctx && origA2 == 0u && ra < 0x007C0000u && hasBoth) {
            const float dx = p2x - p1x, dy = p2y - p1y, dz = p2z - p1z;
            const float distSq = dx * dx + dy * dy + dz * dz;
            if (p1WasDown && !p2WasDown) {
                cpSlot = 1;
            } else if (p2WasDown && !p1WasDown) {
                cpSlot = 0;
            } else if (g_pendingP1Restore.active) {
                cpSlot = 1;
            } else if (g_lastP2RestoreValid &&
                       (g_aiParityCounter - g_lastP2RestoreTick) <= scaleCoopFrames30(rdram, 180u) &&
                       g_lastEventSlot == 1 && distSq > 36.0f) {
                cpSlot = 1;
            } else if (distSq > 36.0f) {
                int los0 = 0, los1 = 0;
                const int fallback = (g_scenBoundSlot == 1 || g_pendingScenTriggerSlot == 1 ||
                                      (g_lastEventSlot == 1 &&
                                       (g_aiParityCounter - g_lastEventTick) <= scaleCoopFrames30(rdram, 90u)))
                                         ? 1 : 0;
                cpSlot = runtime ? chooseBarrierAnchorSlot(rdram, ctx, runtime,
                                                           p1x, p1y, p1z, p2x, p2y, p2z, fallback, los0, los1)
                                 : fallback;
            }
            if (cpSlot == 1 && validRange(g_p2, 0x10Cu)) {
                const uint32_t p2PosPtr = rdU32(rdram, g_p2 + 0xF0u);
                if (p2PosPtr != 0u && validRange(p2PosPtr, 12u)) {
                    SET_GPR_U32(ctx, 6, p2PosPtr);
                    if (origA3 == 0u)
                        SET_GPR_U32(ctx, 7, g_p2 + 0x100u);
                    patchedPosArgs = true;
                }
            }
        }

        // Always write P1's profile into vanilla checkpoint WorkArea so mc0 stays clean!
        const int prev = g_boundSlot;
        bindProfile(rdram, 0);
        (void)runOrigSync(rdram, ctx, runtime, origFn);
        if (patchedPosArgs) {
            SET_GPR_U32(ctx, 6, origA2);
            SET_GPR_U32(ctx, 7, origA3);
        }
        if (origA2 == 0u && ra < 0x007C0000u && mgr != 0u && validRange(mgr + kCheckPointMgrPosOff, 12u)) {
            const uint32_t mgrPos = mgr + kCheckPointMgrPosOff;
            g_lastNullCpMgr        = mgr;
            g_lastNullCpRoom       = rdU16(rdram, kAddrCurRoomId);
            g_lastNullCpTick       = g_aiParityCounter;
            g_lastNullCpLiveTick   = g_liveGameplayTick;
            g_lastNullCpSlot       = patchedPosArgs ? 1 : 0;
            g_lastNullCpPosBits[0] = rdU32(rdram, mgrPos + 0u);
            g_lastNullCpPosBits[1] = rdU32(rdram, mgrPos + 4u);
            g_lastNullCpPosBits[2] = rdU32(rdram, mgrPos + 8u);
        }
        if (ra < 0x007C0000u && validRange(kAddrCheckPointPos, 12u)) {
            godhand::ps3::ttyLog(
                "[GH-COOP][CHKPT] Saved (slot=P%d explicit=%d pos=%.1f,%.1f,%.1f p1=%.1f,%.1f,%.1f p2=%.1f,%.1f,%.1f ra=0x%X room=0x%04X)",
                (origA2 == 0u && patchedPosArgs) ? 2 : 1, (origA2 != 0u) ? 1 : 0,
                rdF32(rdram, kAddrCheckPointPos + 0u), rdF32(rdram, kAddrCheckPointPos + 4u),
                rdF32(rdram, kAddrCheckPointPos + 8u), p1x, p1y, p1z, p2x, p2y, p2z,
                ra, static_cast<unsigned>(rdU16(rdram, kAddrCurRoomId)));
        }
        // Pass 65: Stage 8-1 Angra Double God Hand refill parity — when retail refills P1 to full
        // TP + 6 Orbs entering Angra, grant P2 the same full Double God Hand refill!
        if (rdU16(rdram, kAddrCurRoomId) == 0x0801u && g_prof[0].initialized && g_prof[1].initialized) {
            captureProfileFromRam(rdram, 0, true);
            const float p1MaxH = ps3::le_load_f32(g_prof[0].heatSysBytes + 0x00u);
            const float p1CurH = ps3::le_load_f32(g_prof[0].heatSysBytes + 0x04u);
            uint32_t p1Orbs = 0u;
            for (uint32_t k = 0u; k < 6u; ++k)
                p1Orbs += (g_prof[0].godItem[k] != 0u) ? 1u : 0u;
            if (p1MaxH >= 120.0f && p1CurH >= p1MaxH - 1.0f && p1Orbs >= 6u) {
                const int32_t maxHp = std::clamp<int32_t>(g_prof[0].vitalMax, 40, 32767);
                g_prof[1].vitalMax = maxHp;
                g_prof[1].vital    = maxHp;
                if (g_p2 != 0u && validRange(g_p2, 0x550u)) {
                    wrS16(rdram, g_p2 + 0x548u, static_cast<int16_t>(maxHp));
                    wrS16(rdram, g_p2 + 0x54Au, static_cast<int16_t>(maxHp));
                }
                g_prof[1].reelItemNum = 6u;
                for (uint32_t k = 0u; k < 6u; ++k)
                    g_prof[1].godItem[k] = 1u;
                ps3::le_store_f32(g_prof[1].heatSysBytes + 0x00u, p1MaxH);
                ps3::le_store_f32(g_prof[1].heatSysBytes + 0x04u, p1MaxH);
                ps3::le_store_u32(g_prof[1].heatSysBytes + 0x14u, computeHeatLv(p1MaxH, p1MaxH));
                g_prof[1].heatValid = true;
                godhand::ps3::ttyLog("[GH-COOP] Stage 8-1 Angra Double God Hand refill mirrored onto P2!");
            }
        }
        g_checkpointP2    = g_prof[1];
        g_hasCheckpointP2 = true;
        saveSidecar();
        bindProfile(rdram, prev);
        return;
    }
    origFn(rdram, ctx, runtime);
}

void ps3_coop_hook_retryCheckPoint(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (rdram && g_coopActive.load(std::memory_order_relaxed)) {
        cancelAsyncP2(runtime);
        bindProfile(rdram, 0);
        captureProfileFromRam(rdram, 0, true);

        // Preserve both players' live technique/combo and roulette customizations across
        // death/retry so editing moves or roulettes in Pause never gets reverted on Continue!
        const bool    hadLiveP1 = g_prof[0].initialized;
        uint8_t       liveP1Combos[sizeof(g_prof[0].equippedCombos)]{};
        uint8_t       liveP1Reels[sizeof(g_prof[0].equippedReels)]{};
        if (hadLiveP1) {
            std::memcpy(liveP1Combos, g_prof[0].equippedCombos, sizeof(liveP1Combos));
            std::memcpy(liveP1Reels, g_prof[0].equippedReels, sizeof(liveP1Reels));
        }

        const bool    hadLiveP2 = g_prof[1].initialized;
        uint8_t       liveP2Combos[sizeof(g_prof[1].equippedCombos)]{};
        uint8_t       liveP2Reels[sizeof(g_prof[1].equippedReels)]{};
        uint8_t       liveP2Costume = g_prof[1].costumeNo;
        uint32_t      liveP2Sound = g_prof[1].soundMode;
        uint32_t      liveP2Vib   = g_prof[1].vibration;
        uint16_t      liveP2Hide  = g_prof[1].hideEnemyHp;
        uint8_t       liveP2InvX  = g_prof[1].invertCamX;
        if (hadLiveP2) {
            std::memcpy(liveP2Combos, g_prof[1].equippedCombos, sizeof(liveP2Combos));
            std::memcpy(liveP2Reels, g_prof[1].equippedReels, sizeof(liveP2Reels));
        }

        ps3_coop_slingshot_reset(rdram);
        (void)runOrigSync(rdram, ctx, runtime, origFn);
        ensureEverythingUnlocked(rdram);
        captureProfileFromRam(rdram, 0, false);

        if (hadLiveP1) {
            const PlayerProfile cpP1Fallback = g_prof[0];
            std::memcpy(g_prof[0].equippedCombos, liveP1Combos, sizeof(g_prof[0].equippedCombos));
            std::memcpy(g_prof[0].equippedReels, liveP1Reels, sizeof(g_prof[0].equippedReels));
            sanitizeLoadoutAgainstUnlocks(g_prof[0], cpP1Fallback);
            const uint32_t cs = getCoreSaveBase(rdram);
            if (cs != 0u) {
                std::memcpy(rdram + cs + 0x1B0u, g_prof[0].equippedCombos, sizeof(g_prof[0].equippedCombos));
                std::memcpy(rdram + cs + 0x98u, g_prof[0].equippedReels, sizeof(g_prof[0].equippedReels));
            }
        }

        if (g_hasCheckpointP2 && g_checkpointP2.initialized) {
            g_prof[1] = g_checkpointP2;
            // Preserve shared skill/reel discoveries across retry
            for (uint32_t i = 0u; i < 114u; ++i) {
                if (g_prof[0].unlockedSkills[i] >= 0 && g_prof[1].unlockedSkills[i] < 0)
                    g_prof[1].unlockedSkills[i] = 0;
            }
            g_prof[1].unlockedReelsMask |= g_prof[0].unlockedReelsMask;
        }
        // Pass 59b: Sync shared upgrade CAPS from restored checkpoint cCoreSave, keeping P2's own live Orbs/TP!
        const int32_t  cpMaxHp  = std::clamp<int32_t>(g_prof[0].vitalMax, 40, 32767);
        const uint8_t  cpReels  = std::clamp<uint8_t>(g_prof[0].reelItemNum, 2u, 6u);
        g_prof[1].vitalMax      = cpMaxHp;
        g_prof[1].vital         = cpMaxHp;
        g_prof[1].vitalItem     = g_prof[0].vitalItem;
        g_prof[1].tensionItem   = g_prof[0].tensionItem;
        g_prof[1].reelItemNum   = cpReels;
        g_prof[1].comboST       = std::clamp<uint8_t>(g_prof[0].comboST, 4u, 6u);
        if (hadLiveP2) {
            const PlayerProfile cpP2Fallback = g_prof[1];
            std::memcpy(g_prof[1].equippedCombos, liveP2Combos, sizeof(g_prof[1].equippedCombos));
            std::memcpy(g_prof[1].equippedReels, liveP2Reels, sizeof(g_prof[1].equippedReels));
            g_prof[1].costumeNo     = (liveP2Costume <= 7u) ? liveP2Costume : 0u;
            g_prof[1].prevCostumeNo = g_prof[1].costumeNo;
            g_prof[1].soundMode     = liveP2Sound;
            g_prof[1].vibration     = liveP2Vib;
            g_prof[1].hideEnemyHp   = liveP2Hide;
            g_prof[1].invertCamX    = liveP2InvX;
            sanitizeLoadoutAgainstUnlocks(g_prof[1], cpP2Fallback);
        }
        propagateComboSlotsToProfile(g_prof[1], g_prof[0].comboST);
        syncLoadoutToCheckpointP2();
        saveSidecar();
        if (!g_hasCheckpointP2 || !g_checkpointP2.initialized) {
            std::memset(g_prof[1].godItem, 0, sizeof(g_prof[1].godItem));
            for (uint8_t k = 0u; k < cpReels && k < 6u; ++k)
                g_prof[1].godItem[k] = 1u;
        } else {
            for (uint8_t k = cpReels; k < 6u; ++k)
                g_prof[1].godItem[k] = 0u;
        }
        const float cpMaxH = 120.0f + 30.0f * static_cast<float>(g_prof[1].tensionItem);
        const float cpCurH = (g_hasCheckpointP2 && g_checkpointP2.initialized && g_prof[1].heatValid)
                                 ? std::clamp(ps3::le_load_f32(g_prof[1].heatSysBytes + 0x04u), 0.0f, cpMaxH)
                                 : 0.0f;
        std::memset(g_prof[1].heatSysBytes, 0, sizeof(g_prof[1].heatSysBytes));
        ps3::le_store_f32(g_prof[1].heatSysBytes + 0x00u, cpMaxH);
        ps3::le_store_f32(g_prof[1].heatSysBytes + 0x04u, cpCurH);
        ps3::le_store_f32(g_prof[1].heatSysBytes + 0x08u, 0.0f);
        ps3::le_store_f32(g_prof[1].heatSysBytes + 0x0Cu, 120.0f);
        g_prof[1].heatSysBytes[0x10u] = 0u;
        ps3::le_store_u32(g_prof[1].heatSysBytes + 0x14u, computeHeatLv(cpCurH, cpMaxH));
        g_prof[1].heatValid   = true;
        g_dead[0]             = false;
        g_dead[1]             = false;
        g_dying[0]            = false;
        g_dying[1]            = false;
        g_dyingTimer[0]       = 0u;
        g_dyingTimer[1]       = 0u;
        g_dyingElapsed[0]     = 0u;
        g_dyingElapsed[1]     = 0u;
        g_bothDeadTriggered   = false;
        resetTrackedUpgradeCaps();
        resetPass65TransientState();
        ps3::pad::setVibration(1u, 0u, 0u);
        clearPartsCamState();
        resetVisPtrShadows();
        setRouletteTransHidden(rdram, false);
        g_rouletteOwner        = -1;
        g_rlOpenBeforeP1ActBtn = false;
        g_maskedType3Mask[0]   = 0u;
        g_maskedType3Mask[1]   = 0u;
        g_inSameRoomDoorWarp   = false;
        wrU32(rdram, kAddrSysState24, rdU32(rdram, kAddrSysState24) & ~0x00000008u);
        clearSoloDeathScenarioMask(rdram);
        {
            const uint32_t ckRetry = rdU32(rdram, kAddrCockpitPtr);
            if (validRange(ckRetry, kCockGameOverStateOff + 1u))
                wrU8(rdram, ckRetry + kCockGameOverStateOff, 0u);
        }
        g_pendingRespawnOnSpawn = true;
        godhand::ps3::ttyLog("[GH-COOP] Restored checkpoint for both P1 & P2 (full HP)");
        return;
    }
    origFn(rdram, ctx, runtime);
}

// -----------------------------------------------------------------------------
// 17. Adaptive Dual-Camera Split-Screen Render Pass (0x0015FBA8 & 0x0015FC10)
//     * 1x world move + 1x bone skinning per frame (already completed!).
//     * Both alive: Johnson-rule adaptive order puts the HEAVIER VU1 viewport async
//       so it overlaps with the long (Move + lighter Trans) EE interval, while the
//       lighter VU1 viewport overlaps with the heavier secondary Trans pass!
//     * 1 player down: skips dead player's 3D pass completely! RSX blits survivor's
//       rendered viewport into dead half with dark constant-color tint!
//     * Cutscenes / menus / FMVs / Roulette / minigames: untouched fullscreen 1P!
// -----------------------------------------------------------------------------
void ps3_coop_hook_trans(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    syncCustomP1UnionModeForFrame(rdram, runtime);
    if (!rdram || !g_coopActive.load(std::memory_order_relaxed) || g_p2 == 0u) {
        g_frameTransSlot = 0;
        g_p1HudDeferred  = false;
        origFn(rdram, ctx, runtime);
        return;
    }

    finalizePendingScenarioSlot(rdram, false);
    stepP2CatTailPhysics(rdram, ctx, runtime);

    const uint64_t t0 = nowUs();
    g_frameTransStartUs = t0;

    const bool splitActive = shouldRenderSplitScreen(rdram);
    if (splitActive)
        ++g_modelFadeEpoch;
    const bool wideAspectGuard = splitActive || (rdF32(rdram, kAddrAspectDiv) > 1.25f);
    const bool altThisFrame = g_frameAltHalf && canUseAltHalf(rdram);
    if (!altThisFrame)
        g_frameAltHalf = false;
    const bool useP2 = altThisFrame
        ? (g_frameAltSlot == 1 && g_p1HudDeferred)
        : (g_p1HudDeferred && canUseP2First(rdram));
    if (!useP2) {
        if (g_p1HudDeferred) {
            // State flipped between cCockpit::move and Trans — finish P1's deferred HUD tick now.
            bindFullContext(rdram, 0, true, false);
            bindHudShadow(rdram, 0);
            tickPlayerHudSubs(rdram, ctx, runtime, rdU32(rdram, kAddrCockpitPtr), 0);
            g_p1HudDeferred = false;
        }
        if (!splitActive)
            ensureSoftEventCamForTriggerSlot(rdram);
        g_frameTransSlot = 0;
        g_curRenderSlot.store((!splitActive && g_evtBorrowedCam) ? 1u : 0u, std::memory_order_relaxed);
        uint32_t savedVis[5]{};
        const bool bindP1Vis = splitActive && validRange(kAddrObjVisMgr + 0x70u, 4u);
        if (bindP1Vis) {
            readVisSlice(rdram, savedVis);
            if (g_visPtrValid[0])
                writeVisSlice(rdram, g_visSlice[0]);
            else
                zeroVisSlice(rdram);
        }
        {
            struct ScopedCockEmBarHide
            {
                uint8_t *mem = nullptr;
                uint32_t addr = 0u;
                uint8_t  saved = 0u;
                bool     active_ = false;
                ScopedCockEmBarHide(uint8_t *r, int slot, bool enabled) noexcept : mem(r)
                {
                    if (!enabled || !mem || (g_prof[slot].hideEnemyHp & 1u) == 0u)
                        return;
                    const uint32_t ck = rdU32(mem, kAddrCockpitPtr);
                    if (!validRange(ck, kCockEmBarHideTransOff + 1u))
                        return;
                    addr    = ck + kCockEmBarHideTransOff;
                    saved   = rdU8(mem, addr);
                    active_ = true;
                    wrU8(mem, addr, 1u);
                }
                ~ScopedCockEmBarHide() noexcept
                {
                    if (active_ && mem)
                        wrU8(mem, addr, saved);
                }
            } emBarHide(rdram, 0, splitActive);
            ScopedViewportHideModel hideScope(rdram, ctx, runtime, 0, splitActive && g_partsCamActive[0]);
            ScopedViewportModelFade fadeScope(rdram, 0, splitActive);
            ScopedViewportGuardBand clipScope(rdram, wideAspectGuard);
            ScopedSplitFogAndFarClip fogScope(rdram, splitActive);
            ScopedScreenEspMask espMask(rdram, 0, splitActive);
            ScopedDialogueMask dlgMask(rdram, 0, splitActive);
            ScopedSubScrPreviewIsolation subScrIso(rdram, splitActive);
            if (emBarHide.active_ || hideScope.active_ || fadeScope.active_ || clipScope.active_ || fogScope.active_ ||
                espMask.any_ || dlgMask.active_ || subScrIso.active_)
                (void)runOrigSync(rdram, ctx, runtime, origFn);
            else
                origFn(rdram, ctx, runtime);
        }
        if (bindP1Vis)
            writeVisSlice(rdram, savedVis);
        g_frameTransUs = nowUs() - t0;
        return;
    }

    // Build P2 inside retail Trans (advancing dying-object 2-frame GC exactly once per frame!)
    // so postFxAndSplit kicks P2 sync while building P1, then runs heavy P1 async over next Move!
    g_frameTransSlot = 1;
    g_curRenderSlot.store(1u, std::memory_order_relaxed);
    uint32_t savedVis[5]{};
    const bool hasVis = validRange(kAddrObjVisMgr + 0x70u, 4u);
    if (hasVis) {
        readVisSlice(rdram, savedVis);
        if (g_visPtrValid[1])
            writeVisSlice(rdram, g_visSlice[1]);
        else
            zeroVisSlice(rdram);
    }

    const uint32_t savedCam = rdU32(rdram, kAddrActiveCamPtr);
    wrF32(rdram, kAddrAspectDiv, splitAspectDivisor());
    bindFullContext(rdram, 1, true, false);
    bindHudShadow(rdram, 1);
    swapPlCameraBodies(rdram);
    setPlCamTarget(rdram, kAddrCamMgr, g_p2);
    if (g_partsCamActive[1]) {
        std::memcpy(rdram + kAddrCamMgr + kPartsCameraOff, g_partsCamShadow[1], kPartsCameraSize);
        wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr + kPartsCameraOff);
    } else {
        wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
    }
    tickPlayerHudSubs(rdram, ctx, runtime, rdU32(rdram, kAddrCockpitPtr), 1);

    {
        const uint32_t ckP2 = rdU32(rdram, kAddrCockpitPtr);
        const bool hideEmP2 = splitActive && (g_prof[1].hideEnemyHp & 1u) != 0u &&
                              validRange(ckP2, kCockEmBarHideTransOff + 1u);
        const uint8_t savedEmHideP2 = hideEmP2 ? rdU8(rdram, ckP2 + kCockEmBarHideTransOff) : 0u;
        if (hideEmP2)
            wrU8(rdram, ckP2 + kCockEmBarHideTransOff, 1u);
        ScopedViewportHideModel hideScope(rdram, ctx, runtime, 1, splitActive);
        ScopedViewportModelFade fadeScope(rdram, 1, splitActive);
        ScopedViewportGuardBand clipScope(rdram, wideAspectGuard);
        ScopedSplitFogAndFarClip fogScope(rdram, splitActive);
        ScopedScreenEspMask espMask(rdram, 1, splitActive);
        ScopedDialogueMask dlgMask(rdram, 1, splitActive);
        (void)runOrigSync(rdram, ctx, runtime, origFn);
        if (hideEmP2)
            wrU8(rdram, ckP2 + kCockEmBarHideTransOff, savedEmHideP2);
    }

    if (hasVis)
        writeVisSlice(rdram, savedVis);
    swapPlCameraBodies(rdram);
    setPlCamTarget(rdram, kAddrCamMgr, g_p1);
    setPlCamTarget(rdram, kP2CamGuestAddr, g_p2);
    wrU32(rdram, kAddrActiveCamPtr, savedCam);
    bindHudShadow(rdram, 0);
    bindFullContext(rdram, 0, true, false);
    g_curRenderSlot.store(0u, std::memory_order_relaxed);
    g_frameTransUs = nowUs() - t0;
}

void ps3_coop_hook_postFxAndSplit(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    const bool splitNow = (!g_inSplitPass && rdram && runtime && shouldRenderSplitScreen(rdram));
    const bool enteringSplit = (!g_prevLoggedSplit && splitNow);
    if (rdram && g_coopActive.load(std::memory_order_relaxed))
        logSplitTransitionIfChanged(rdram, splitNow, "postFx");
    if (!splitNow) {
        g_frameTransSlot = 0;
        g_p1HudDeferred  = false;
        if (rdram && g_coopActive.load(std::memory_order_relaxed)) {
            promotePartsCamIfFullScreenEvent(rdram);
            ensureSoftEventCamForTriggerSlot(rdram);
        }
        if (g_asyncP2Armed) {
            cancelAsyncP2(runtime);
        } else {
            ps2x::asyncvif::setKeepSmtMed(false);
            ps2x::asyncvif::setVblankCatchUpMs(2u);
        }
        resetPerfSchedState();
        if (rdram && g_coopActive.load(std::memory_order_relaxed)) {
            setRouletteTransHidden(rdram, false);
            updateOverlayBadges(rdram, false);
        }
        if (g_splitRendering.load(std::memory_order_relaxed)) {
            ps3RsxCoopCommitFrame(0, 512u, 448u);
            g_splitRendering.store(false, std::memory_order_release);
            g_firstSplitFrame = true;
        }
        origFn(rdram, ctx, runtime);
        return;
    }

    // Always restore P1's stashed cPlCamera immediately if a P2-side soft-event borrowed it,
    // even if the event flag cleared within a single frame before !splitNow was observed.
    if (g_evtBorrowedCam)
        restoreBorrowedEventCam(rdram);

    // Returning from a cutscene / cMotCamera (0x4) / Pause Menu / Roulette wheel:
    // ensure neither alive player was left hidden/suspended (0x8002) or solid-disabled (+0x5A0 & 0xC)
    // and verify both players have active solid collision units in 0x00462FC0.
    if (enteringSplit) {
        finalizeCEventEnd(rdram, ctx, runtime);
        finalizeSoftEvtEnd(rdram, ctx, runtime);
        if (!g_dead[0])
            clearPlayerSuspendAndSolidDisable(rdram, g_p1, g_p1Jacket, 0, "enterSplit");
        if (!g_dead[1]) {
            clearPlayerSuspendAndSolidDisable(rdram, g_p2, g_p2Jacket, 1, "enterSplit");
            setPlCamTarget(rdram, kAddrCamMgr, g_p1);
            setPlCamTarget(rdram, kP2CamGuestAddr, g_p2);
            float p2x = 0.0f, p2y = 0.0f, p2z = 0.0f;
            if (g_p2CamReady && getObjPos(rdram, g_p2, p2x, p2y, p2z)) {
                const float dx = rdF32(rdram, kP2CamGuestAddr + 0x200u) - p2x;
                const float dy = rdF32(rdram, kP2CamGuestAddr + 0x204u) - p2y;
                const float dz = rdF32(rdram, kP2CamGuestAddr + 0x208u) - p2z;
                if (dx * dx + dy * dy + dz * dz > 144.0f)
                    syncP2CameraToPlayer(rdram, ctx, runtime);
            }
        }
        if (!isRoulettePendingOrOpen(rdram) && g_actBtnInit) {
            const int prevAct = g_boundActSlot;
            for (int s = 0; s < 2; ++s) {
                const uint32_t pl = (s == 0) ? g_p1 : g_p2;
                if (g_dead[s] || !validRange(pl, 0x1660u))
                    continue;
                const uint32_t link = rdU32(rdram, pl + 0x165Cu);
                if (link != 0u) {
                    const uint8_t m   = rdU8(rdram, pl + 0x2F4u);
                    const uint8_t sub = rdU8(rdram, pl + 0x2F5u);
                    if (!(m == 0u && sub == 0x2Bu)) {
                        bindPlayerPtrs(rdram, s);
                        bindActionBtn(rdram, s);
                        callGuest(rdram, ctx, runtime, kFnPlClearRouletteLink, pl);
                        if (g_actBtnRepairLogCount < 16u) {
                            ++g_actBtnRepairLogCount;
                            godhand::ps3::ttyLog(
                                "[GH-COOP][ACTBTN] Cleared stale P%d +0x165C=0x%08X on enterSplit (m=%u s=0x%02X)",
                                s + 1, link, static_cast<unsigned>(m), static_cast<unsigned>(sub));
                        }
                    }
                }
            }
            bindPlayerPtrs(rdram, 0);
            bindActionBtn(rdram, prevAct);
        }
        {
            const uint32_t ckSplit = rdU32(rdram, kAddrCockpitPtr);
            if (g_hudShadow[0].valid && g_hudShadow[1].valid &&
                validRange(ckSplit, kCockActBtnOff + kCockActBtnSize))
            {
                const uint8_t hideMove  = (g_boundHudSlot == 0)
                    ? rdU8(rdram, ckSplit + kCockActBtnOff + 0x77u)
                    : g_hudShadow[0].actBtn[0x77u];
                const uint8_t hideTrans = (g_boundHudSlot == 0)
                    ? rdU8(rdram, ckSplit + kCockActBtnOff + 0x78u)
                    : g_hudShadow[0].actBtn[0x78u];
                g_hudShadow[1].actBtn[0x77u] = hideMove;
                g_hudShadow[1].actBtn[0x78u] = hideTrans;
                if (g_boundHudSlot == 1) {
                    wrU8(rdram, ckSplit + kCockActBtnOff + 0x77u, hideMove);
                    wrU8(rdram, ckSplit + kCockActBtnOff + 0x78u, hideTrans);
                }
            }
        }
        ensurePlayersSolidUnits(rdram, ctx, runtime, "enterSplit");
    }

    g_inSplitPass = true;
    const uint32_t renderW = std::clamp<uint32_t>(rdU32(rdram, kAddrRenderWidthU32), 256u, 640u);
    const uint32_t renderH = std::clamp<uint32_t>(rdU32(rdram, kAddrRenderHeightU32), 224u, 448u);
    captureActiveDrawBufferInfo(runtime);

    // Allow 1 full field (19 ms) of VBlank catch-up in 30 FPS (div=2) split-screen so a 17..33 ms
    // dual-viewport frame hits its 33.3 ms VBlank #2 cleanly instead of slipping to 40..45 ms (23.9 FPS).
    ps2x::asyncvif::setVblankCatchUpMs(rdram[kAddrFrameDivider] >= 2u ? 19u : 2u);

    // Drain previous frame's async half (which ran IN PARALLEL with this frame's Move + first Trans!),
    // or drain the previous 1P frame on the very first split frame after fullscreen.
    uint32_t clearedFbp = 0xFFFFFFFEu;
    float drainPrevMs = 0.0f;
    float prevAsyncVuMs = -1.0f;
    const int finishedAsyncSlot = g_prevAsyncSlot;
    if (g_asyncP2Armed) {
        const uint64_t tDrPrev0 = nowUs();
        ps2x::asyncvif::clearNextZeroCopyPostCallback();
        syncGsPathDrain(rdram, ctx, runtime);
        const uint64_t tDrPrev1 = nowUs();
        drainPrevMs = static_cast<float>(tDrPrev1 - tDrPrev0) * 0.001f;
        if (finishedAsyncSlot == 0 || finishedAsyncSlot == 1) {
            const uint64_t exactUs = g_asyncVifRunUs.load(std::memory_order_acquire);
            if (exactUs > 200ull && exactUs < 150000ull) {
                prevAsyncVuMs = static_cast<float>(exactUs) * 0.001f;
            } else if (g_frameStartUs != 0ull) {
                const uint64_t cbUs = g_asyncVifDoneUs.load(std::memory_order_acquire);
                const uint64_t doneUs = (cbUs >= g_frameStartUs && cbUs <= tDrPrev1) ? cbUs : tDrPrev1;
                const float dtMs = static_cast<float>(doneUs - g_frameStartUs) * 0.001f;
                if (dtMs > 0.2f && dtMs < 150.0f)
                    prevAsyncVuMs = dtMs;
            }
        }
        if (!g_asyncP2CallbackDone.load(std::memory_order_acquire)) {
            if (ps3RsxCoopCaptureHalf(g_asyncP2Params.halfIdx, g_asyncP2Params.drawFbp,
                                      g_asyncP2Params.w, g_asyncP2Params.h))
            {
                if (g_asyncP2Params.halfIdx == 0 || g_asyncP2Params.halfIdx == 1)
                    g_halfCapturedMask.fetch_or(static_cast<uint8_t>(1u << g_asyncP2Params.halfIdx),
                                                std::memory_order_release);
                if (g_asyncP2Params.singleHalfCommit)
                    ps3RsxCoopCommitSingleHalf(g_asyncP2Params.halfIdx, g_asyncP2Params.commitMode,
                                               g_asyncP2Params.w, g_asyncP2Params.h);
                else
                    ps3RsxCoopCommitFrame(g_asyncP2Params.commitMode, g_asyncP2Params.w, g_asyncP2Params.h);
                if (g_asyncP2Params.isSpec)
                    g_specFrames.fetch_add(1ull, std::memory_order_relaxed);
                else
                    g_splitFrames.fetch_add(1ull, std::memory_order_relaxed);
            }
            ps3RsxCoopClearCurrentTarget(g_cachedDrawFbp, g_cachedDrawZbp, splitClearRgba());
            clearedFbp = g_cachedDrawFbp;
        } else if (g_asyncP2Params.drawFbp != g_cachedDrawFbp) {
            ps3RsxCoopClearCurrentTarget(g_cachedDrawFbp, g_cachedDrawZbp, splitClearRgba());
            clearedFbp = g_cachedDrawFbp;
        } else {
            clearedFbp = g_asyncP2Params.drawFbp;
        }
        g_asyncP2Armed  = false;
        g_prevAsyncSlot = -1;
        g_firstSplitFrame = false;
    } else if (g_firstSplitFrame) {
        syncGsPathDrain(rdram, ctx, runtime);
        ps3RsxCoopClearCurrentTarget(g_cachedDrawFbp, g_cachedDrawZbp, splitClearRgba());
        clearedFbp = g_cachedDrawFbp;
        g_firstSplitFrame = false;
    }

    const uint32_t parity0 = rdU32(rdram, kAddrParityCounter);
    const uint32_t savedCam = rdU32(rdram, kAddrActiveCamPtr);

    // Filter_main (0x2A0940) hardcodes source TBP=0xE00 (FBP=0x70) and writes one contiguous DIRECT
    // VIF1 packet at kAddrFilterObj (0x586C00), linking it into the active parity's OT 4 bucket 4
    // via func_0031A600 (0x2999B8).
    auto runOptionalFilter = [&]() noexcept -> bool {
        if ((rdU32(rdram, kAddrTransient2C + 4u) & 0x04000000u) == 0u) {
            callGuest(rdram, ctx, runtime, kFnFilterInit, kAddrFilterObj);
            callGuest(rdram, ctx, runtime, kFnFilterMain, kAddrFilterObj);
            return (rdU32(rdram, kAddrFilterObj) & 0xFFFFu) != 0u;
        }
        return false;
    };

    auto runSlotFilter = [&](int slot) noexcept {
        if (slot == 1) {
            bindFullContext(rdram, 1, false, false);
            if (g_partsCamActive[1]) {
                std::memcpy(rdram + kAddrCamMgr + kPartsCameraOff, g_partsCamShadow[1], kPartsCameraSize);
                wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr + kPartsCameraOff);
            } else {
                wrU32(rdram, kAddrActiveCamPtr, kP2CamGuestAddr);
            }
            (void)runOptionalFilter();
            wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
            bindFullContext(rdram, 0, false, true);
        } else {
            if (g_partsCamActive[0]) {
                std::memcpy(rdram + kAddrCamMgr + kPartsCameraOff, g_partsCamShadow[0], kPartsCameraSize);
                wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr + kPartsCameraOff);
            } else {
                wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
            }
            (void)runOptionalFilter();
        }
    };

    auto armAsyncHalf = [&](uint32_t drawFbp, int halfIdx, int commitMode, bool isSpec,
                            bool singleHalfCommit = false) noexcept {
        updateOverlayBadges(rdram, true);
        const uint32_t tok = g_asyncP2Token.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        g_asyncP2Params = AsyncP2Params{ drawFbp, renderW, renderH, tok, halfIdx, commitMode, isSpec, singleHalfCommit };
        g_asyncVifDoneUs.store(0ull, std::memory_order_release);
        g_asyncVifRunUs.store(0ull, std::memory_order_release);
        g_asyncP2CallbackDone.store(false, std::memory_order_release);
        ps2x::asyncvif::setNextZeroCopyPostCallback(&onAsyncP2VifDone, &g_asyncP2Params);
        g_asyncP2Armed  = true;
        g_prevAsyncSlot = isSpec ? -1 : halfIdx;
        g_splitRendering.store(true, std::memory_order_release);
    };

    auto buildSlotDrawList = [&](int slot) noexcept {
        g_curRenderSlot.store(static_cast<uint32_t>(slot & 1), std::memory_order_relaxed);
        fastResetPktArena(rdram);
        callGuest(rdram, ctx, runtime, kFnResetOt, kAddrOtMgr);
        // Reset cTexMgr (0x004664A0) per-frame VRAM bump cursors (DEF/ALPHA/COKPIT -> 0x2800/0x1C20)
        // and 3x150 lookup cache tables natively (skips 5 debug-printf 0x2E0DA8 guest calls!).
        fastResetTexMgr(rdram, kAddrTexMgr);
        // Also reset cMessDrawFont's double-buffered 84 KiB (0x15000 B) font/message DMA arena.
        const uint32_t fontMgr = rdU32(rdram, kAddrFontMgrPtr);
        if (validRange(fontMgr, 0x2A060u))
            fastResetFontArena(rdram, fontMgr);
        wrU32(rdram, 0x005CAFF4u, 0u);

        // Bind exact per-player 20-byte cSceAtManager cursor slice (+0x60..+0x73)
        uint32_t savedVis[5]{};
        const bool hasVis = validRange(kAddrObjVisMgr + 0x70u, 4u);
        if (hasVis) {
            readVisSlice(rdram, savedVis);
            if (g_visPtrValid[slot])
                writeVisSlice(rdram, g_visSlice[slot]);
            else
                zeroVisSlice(rdram);
        }

        wrF32(rdram, kAddrAspectDiv, splitAspectDivisor());
        bindFullContext(rdram, slot, true, false);
        bindHudShadow(rdram, slot);
        if (slot == 1)
            swapPlCameraBodies(rdram);
        setPlCamTarget(rdram, kAddrCamMgr, (slot == 1) ? g_p2 : g_p1);
        if (g_partsCamActive[slot]) {
            std::memcpy(rdram + kAddrCamMgr + kPartsCameraOff, g_partsCamShadow[slot], kPartsCameraSize);
            wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr + kPartsCameraOff);
        } else {
            wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
        }

        {
            ScopedViewportHideModel hideScope(rdram, ctx, runtime, slot, (slot == 1) || g_partsCamActive[slot]);
            ScopedViewportModelFade fadeScope(rdram, slot, true);
            ScopedViewportGuardBand clipScope(rdram, true);
            ScopedSplitFogAndFarClip fogScope(rdram, true);
            callGuest(rdram, ctx, runtime, kFnTransClipMatSet);
            const uint32_t spr = rdU32(rdram, kAddrScrSpritePtr);
            if (spr != 0u)
                callGuest(rdram, ctx, runtime, kFnScrSpriteDrawInit, spr);
            drawNonDyingObjectsPass(rdram, ctx, runtime);
            const uint32_t msg = rdU32(rdram, kAddrMessagePtr);
            const bool skipMsg = shouldMaskDialogueOnOtherHalf(rdram) && (slot != dialogueOwnerSlot());
            if (msg != 0u && !skipMsg)
                callGuest(rdram, ctx, runtime, kFnMessageTrans, msg);
            {
                ScopedScreenEspMask espMask(rdram, slot, true);
                runTransEspFast(rdram, ctx, runtime);
            }
        }
        const uint32_t ck = rdU32(rdram, kAddrCockpitPtr);
        if (validRange(ck, 0x1480u)) {
            if (slot == 1 || g_p1HudDeferred) {
                tickPlayerHudSubs(rdram, ctx, runtime, ck, slot);
                if (slot == 0)
                    g_p1HudDeferred = false;
            }
            // Show Roulette wheel ONLY inside the owning player's split-screen half!
            const bool rlOpen = isRoulettePendingOrOpen(rdram);
            const uint8_t savedRlHide = rdU8(rdram, ck + kCockRouletteHideTransOff);
            if (rlOpen)
                wrU8(rdram, ck + kCockRouletteHideTransOff, (g_rouletteOwner == slot) ? 0u : 1u);
            else
                wrU8(rdram, ck + kCockRouletteHideTransOff, 0u);
            // Isolate per-player Hide Enemy Life Gauge option (cCockEmBar +0xCC0 +0x78)
            const bool hideEm = (g_prof[slot].hideEnemyHp & 1u) != 0u &&
                                validRange(ck, kCockEmBarHideTransOff + 1u);
            const uint8_t savedEmHide = hideEm ? rdU8(rdram, ck + kCockEmBarHideTransOff) : 0u;
            if (hideEm)
                wrU8(rdram, ck + kCockEmBarHideTransOff, 1u);
            callGuest(rdram, ctx, runtime, kFnCockpitTrans, ck);
            if (hideEm)
                wrU8(rdram, ck + kCockEmBarHideTransOff, savedEmHide);
            wrU8(rdram, ck + kCockRouletteHideTransOff, savedRlHide);
        }

        if (hasVis)
            writeVisSlice(rdram, savedVis);
        if (slot == 1)
            swapPlCameraBodies(rdram);
        setPlCamTarget(rdram, kAddrCamMgr, g_p1);
        setPlCamTarget(rdram, kP2CamGuestAddr, g_p2);
        wrU32(rdram, kAddrActiveCamPtr, savedCam);
        bindHudShadow(rdram, 0);
        bindFullContext(rdram, 0, true, false);
        g_curRenderSlot.store(0u, std::memory_order_relaxed);
    };

    if (g_dead[1] && !g_dead[0]) {
        // ---- FAST ASYNC 1-DOWN PATH: P2 dead -> render ONLY P1 overlapped with next frame's EE! ----
        resetPerfSchedState();
        ps2x::asyncvif::setKeepSmtMed(false);
        const uint32_t asyncDrawFbp = getDbuffDrawFbp(rdram, parity0, g_cachedDrawFbp);
        if (clearedFbp != asyncDrawFbp)
            ps3RsxCoopClearCurrentTarget(asyncDrawFbp, g_cachedDrawZbp, splitClearRgba());
        wrU32(rdram, kAddrParityCounter, parity0);
        runSlotFilter(0);
        armAsyncHalf(asyncDrawFbp, 0, 3 /* P2 dead: dark spectate P1 */, true);
    } else if (g_dead[0] && !g_dead[1]) {
        // ---- FAST ASYNC 1-DOWN PATH: P1 dead -> skip P1 draw, render ONLY P2 overlapped with next frame's EE! ----
        resetPerfSchedState();
        ps2x::asyncvif::setKeepSmtMed(false);
        callGuest(rdram, ctx, runtime, kFnResetOt, kAddrOtMgr);
        const uint32_t leaveParity  = parity0 + 1u;
        const uint32_t asyncDrawFbp = getDbuffDrawFbp(rdram, leaveParity, g_cachedDrawFbp);
        wrU32(rdram, kAddrParityCounter, leaveParity);
        buildSlotDrawList(1);
        if (clearedFbp != asyncDrawFbp)
            ps3RsxCoopClearCurrentTarget(asyncDrawFbp, g_cachedDrawZbp, splitClearRgba());
        runSlotFilter(1);
        wrU32(rdram, kAddrParityCounter, leaveParity);
        armAsyncHalf(asyncDrawFbp, 1, 2 /* P1 dead: dark spectate P2 */, true);
    } else if (g_frameAltHalf && canUseAltHalf(rdram)) {
        // ---- PASS 44 FAST ASYNC ALTERNATING-HALF SPLIT-SCREEN (BOTH VIEWPORTS ALWAYS VISIBLE!) ----
        // Matches the 1-down fast async pipeline (1 viewport/frame overlapped with next frame's Move)
        // so game simulation, inputs, combos, dodges, and audio stay locked at 30.0 FPS even in the
        // heaviest outdoor brawls, while the other player's half holds its crisp last completed buffer.
        const int renderedSlot = (g_frameTransSlot == 1) ? 1 : 0;
        g_frameTransSlot  = 0;
        g_frameAltHalf    = false;
        g_p1HudDeferred   = false;
        g_altHalfNextSlot = renderedSlot ^ 1;
        const bool isDiv1 = (rdram[kAddrFrameDivider] == 1u);
        ps2x::asyncvif::setKeepSmtMed(isDiv1);

        const uint32_t asyncDrawFbp = getDbuffDrawFbp(rdram, parity0, g_cachedDrawFbp);
        if (clearedFbp != asyncDrawFbp)
            ps3RsxCoopClearCurrentTarget(asyncDrawFbp, g_cachedDrawZbp, splitClearRgba());
        wrU32(rdram, kAddrParityCounter, parity0);
        runSlotFilter(renderedSlot);
        wrU32(rdram, kAddrParityCounter, parity0);

        const uint64_t tNowPerf = nowUs();
        const float eeMoveMs = (g_frameStartUs != 0ull && g_frameTransStartUs >= g_frameStartUs)
            ? std::min(120.0f, static_cast<float>(g_frameTransStartUs - g_frameStartUs) * 0.001f)
            : g_emaEeMoveMs;
        const float eeTransMs = std::min(120.0f, static_cast<float>(g_frameTransUs) * 0.001f);
        if (g_prevSplitEndUs != 0ull && tNowPerf > g_prevSplitEndUs) {
            const float wallMs = std::clamp(static_cast<float>(tNowPerf - g_prevSplitEndUs) * 0.001f, 8.0f, 120.0f);
            g_emaFrameWallMs += 0.20f * (wallMs - g_emaFrameWallMs);
        }
        g_prevSplitEndUs = tNowPerf;

        constexpr float kAlphaAlt = 0.18f;
        g_emaEeMoveMs               += kAlphaAlt * (eeMoveMs  - g_emaEeMoveMs);
        g_emaEeTransMs[renderedSlot] += kAlphaAlt * (eeTransMs - g_emaEeTransMs[renderedSlot]);
        if (prevAsyncVuMs > 0.0f && (finishedAsyncSlot == 0 || finishedAsyncSlot == 1))
            g_emaVuMs[finishedAsyncSlot] += kAlphaAlt * (prevAsyncVuMs - g_emaVuMs[finishedAsyncSlot]);

        const float predP1First = std::max(g_emaEeMoveMs + g_emaEeTransMs[0], g_emaVuMs[1]) +
                                  std::max(g_emaEeTransMs[1], g_emaVuMs[0]);
        const float predP2First = std::max(g_emaEeMoveMs + g_emaEeTransMs[1], g_emaVuMs[0]) +
                                  std::max(g_emaEeTransMs[0], g_emaVuMs[1]);
        const float bestPredDual = std::min(predP1First, predP2First);

        if (g_splitPaceMode == 1u && !isDiv1) {
            // Compensate for SMT_LOW slowing vu_worker measurements by ~22% while in div=2 ALT.
            const float estDualMed = bestPredDual * 0.78f;
            if (estDualMed < 36.0f) {
                if (++g_altExitStreak >= 30u) {
                    g_altHalfActive  = false;
                    g_altExitStreak  = 0u;
                    g_altEnterStreak = 0u;
                    ++g_altSwitches;
                    if (g_altLogCount < 32u) {
                        ++g_altLogCount;
                        godhand::ps3::ttyLog(
                            "[GH-COOP][PACE] ALT -> DUAL 30/30 (vu=%.1f/%.1f tr=%.1f/%.1f mv=%.1f pred=%.1f est=%.1fms)",
                            g_emaVuMs[0], g_emaVuMs[1], g_emaEeTransMs[0], g_emaEeTransMs[1],
                            g_emaEeMoveMs, bestPredDual, estDualMed);
                    }
                }
            } else {
                g_altExitStreak = 0u;
            }
        }

        if (g_perfWin.startUs == 0ull) {
            g_perfWin.startUs     = tNowPerf;
            g_perfWin.swStart     = g_orderSwitches;
            g_perfWin.altSwStart  = g_altSwitches;
            g_perfWin.fcCullStart = g_ps3CoopFarClipCulled;
            g_perfWin.fcTestStart = g_ps3CoopFarClipTested;
        }
        ++g_perfWin.frames;
        ++g_perfWin.altFrms;
        if (renderedSlot == 1)
            ++g_perfWin.p2FirstFrms;
        g_perfWin.sumMoveMs   += static_cast<double>(eeMoveMs);
        g_perfWin.sumTr1Ms    += static_cast<double>(eeTransMs);
        g_perfWin.sumDrPrevMs += static_cast<double>(drainPrevMs);
        if (prevAsyncVuMs > 0.0f && (finishedAsyncSlot == 0 || finishedAsyncSlot == 1)) {
            g_perfWin.sumVuMs[finishedAsyncSlot] += static_cast<double>(prevAsyncVuMs);
            ++g_perfWin.vuCnt[finishedAsyncSlot];
        }
        const uint64_t winUs = tNowPerf - g_perfWin.startUs;
        if (g_perfWin.frames >= 20u && winUs >= 2000000ull) {
            const double invN = 1.0 / static_cast<double>(g_perfWin.frames);
            const double fps  = static_cast<double>(g_perfWin.frames) * 1e6 / static_cast<double>(winUs);
            const double avgV0 = g_perfWin.vuCnt[0] ? (g_perfWin.sumVuMs[0] / g_perfWin.vuCnt[0]) : 0.0;
            const double avgV1 = g_perfWin.vuCnt[1] ? (g_perfWin.sumVuMs[1] / g_perfWin.vuCnt[1]) : 0.0;
            float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f, p2x = 0.0f, p2y = 0.0f, p2z = 0.0f;
            (void)getObjPos(rdram, g_p1, p1x, p1y, p1z);
            (void)getObjPos(rdram, g_p2, p2x, p2y, p2z);
            godhand::ps3::ttyLog(
                "[GH-COOP][PERF] n=%u dt=%ums fps=%.1f alt=%u/%u asw=%u mode=%s fog=%s fc=%u/%u p2F=%u/%u sw=%u "
                "mv=%.1f tr1=%.1f tr2=%.1f drP=%.1f dr1=%.1f vu1=%.1f vu2=%.1f pred=%.1f/%.1f p1=(%.1f,%.1f) p2=(%.1f,%.1f)",
                g_perfWin.frames, static_cast<unsigned>(winUs / 1000ull), fps,
                g_perfWin.altFrms, g_perfWin.frames, g_altSwitches - g_perfWin.altSwStart,
                splitPaceModeShort(g_splitPaceMode), splitFogPreset(g_splitFogMode).shortName,
                g_ps3CoopFarClipCulled - g_perfWin.fcCullStart,
                g_ps3CoopFarClipTested - g_perfWin.fcTestStart,
                g_perfWin.p2FirstFrms, g_perfWin.frames, g_orderSwitches - g_perfWin.swStart,
                g_perfWin.sumMoveMs * invN, g_perfWin.sumTr1Ms * invN, g_perfWin.sumTr2Ms * invN,
                g_perfWin.sumDrPrevMs * invN, g_perfWin.sumDr1Ms * invN,
                avgV0, avgV1, predP1First, predP2First, p1x, p1z, p2x, p2z);
            g_perfWin = PerfWindowAccum{};
            g_perfWin.startUs     = tNowPerf;
            g_perfWin.swStart     = g_orderSwitches;
            g_perfWin.altSwStart  = g_altSwitches;
            g_perfWin.fcCullStart = g_ps3CoopFarClipCulled;
            g_perfWin.fcTestStart = g_ps3CoopFarClipTested;
        }

        armAsyncHalf(asyncDrawFbp, renderedSlot, 1 /* split both alive */, false, true /* singleHalfCommit */);
    } else {
        // ---- FULL-OVERLAP ADAPTIVE ASYNC DUAL-VIEWPORT SPLIT-SCREEN ----
        //   * firstSlot (0=P1 or 1=P2) built in retail Trans on parity0, kicked sync -> overlaps build(secondSlot)
        //   * secondSlot (firstSlot^1) built here on parity0^1, kicked async by 0x30AF48 -> overlaps Move + Trans(first)
        g_frameAltHalf = false;
        ps2x::asyncvif::setKeepSmtMed(true);

        const int firstSlot  = (g_frameTransSlot == 1) ? 1 : 0;
        const int secondSlot = firstSlot ^ 1;
        g_frameTransSlot = 0;

        static const bool s_objFlickDiag = []() noexcept {
            const char *v = std::getenv("GH_PS3_OBJFLICK");
            return v != nullptr && v[0] == '1' && v[1] == '\0';
        }();
        if (__builtin_expect(s_objFlickDiag, 0))
            scanObjectFlickerDiag(rdram);

        const uint32_t firstDrawFbp = getDbuffDrawFbp(rdram, parity0 - 1u, g_cachedDrawFbp);
        if (clearedFbp != firstDrawFbp)
            ps3RsxCoopClearCurrentTarget(firstDrawFbp, g_cachedDrawZbp, splitClearRgba());

        // 1) Link firstSlot post-FX into parity0 OT and kick asynchronously to VUThread / SPE 0!
        runSlotFilter(firstSlot);
        g_syncVifDoneUs.store(0ull, std::memory_order_release);
        g_syncVifRunUs.store(0ull, std::memory_order_release);
        ps2x::asyncvif::setNextZeroCopyPostCallback(&onSyncFirstVifDone, nullptr);
        const uint64_t tKick1 = nowUs();
        callGuest(rdram, ctx, runtime, kFnKickOtDma, kAddrOtMgr);

        // 2) Flip parity0 -> parity0+1 and build secondSlot's ENTIRE draw list on PPU IN PARALLEL
        //    while SPE 0 + RSX transform & draw firstSlot (double-buffered arena, OT, cTexMgr, font arena)!
        const uint32_t secondParity = parity0 + 1u;
        wrU32(rdram, kAddrParityCounter, secondParity);
        const uint64_t tBuild2Start = nowUs();
        buildSlotDrawList(secondSlot);
        const uint64_t tBuild2End = nowUs();

        // 3) Drain firstSlot -> reset parity0 OT -> capture firstSlot half -> clear real draw buffer (0x70) + ZBP
        wrU32(rdram, kAddrParityCounter, parity0);
        const uint64_t tDrain1Start = nowUs();
        syncGsPathDrain(rdram, ctx, runtime);
        ps2x::asyncvif::clearNextZeroCopyPostCallback();
        const uint64_t tDrain1End = nowUs();
        const uint64_t cb1Us = g_syncVifDoneUs.load(std::memory_order_acquire);
        const uint64_t exactSyncUs = g_syncVifRunUs.load(std::memory_order_acquire);
        const uint64_t vu1DoneUs = (cb1Us >= tKick1 && cb1Us <= tDrain1End) ? cb1Us : tDrain1End;

        callGuest(rdram, ctx, runtime, kFnResetOt, kAddrOtMgr);
        const int okFirst = ps3RsxCoopCaptureHalf(firstSlot, firstDrawFbp, renderW, renderH);
        if (okFirst)
            g_halfCapturedMask.fetch_or(static_cast<uint8_t>(1u << firstSlot), std::memory_order_release);
        const uint32_t asyncDrawFbp = getDbuffDrawFbp(rdram, secondParity, g_cachedDrawFbp);
        ps3RsxCoopClearCurrentTarget(asyncDrawFbp, g_cachedDrawZbp, splitClearRgba());

        // 4) Link secondSlot post-FX directly into secondSlot's OT (secondParity, OT 4 bucket 4)
        wrU32(rdram, kAddrParityCounter, secondParity);
        runSlotFilter(secondSlot);
        wrU32(rdram, kAddrParityCounter, secondParity);

        // 5) Update exact per-phase EMAs, Johnson-rule adaptive order controller, adaptive alternating-half
        //    controller, & ~2s [GH-COOP][PERF] log
        const float eeMoveMs   = (g_frameStartUs != 0ull && g_frameTransStartUs >= g_frameStartUs)
            ? std::min(120.0f, static_cast<float>(g_frameTransStartUs - g_frameStartUs) * 0.001f)
            : g_emaEeMoveMs;
        const float eeTrans1Ms = std::min(120.0f, static_cast<float>(g_frameTransUs) * 0.001f);
        const float eeTrans2Ms = std::min(120.0f, static_cast<float>(tBuild2End - tBuild2Start) * 0.001f);
        const float drain1Ms   = static_cast<float>(tDrain1End - tDrain1Start) * 0.001f;
        const float vuFirstMs  = (exactSyncUs > 200ull && exactSyncUs < 150000ull)
            ? static_cast<float>(exactSyncUs) * 0.001f
            : std::min(150.0f, static_cast<float>(vu1DoneUs - tKick1) * 0.001f);
        if (g_prevSplitEndUs != 0ull && tDrain1End > g_prevSplitEndUs) {
            const float wallMs = std::clamp(static_cast<float>(tDrain1End - g_prevSplitEndUs) * 0.001f, 8.0f, 120.0f);
            g_emaFrameWallMs += 0.20f * (wallMs - g_emaFrameWallMs);
        }
        g_prevSplitEndUs = tDrain1End;
        if (g_splitDualWarmup < 1000u)
            ++g_splitDualWarmup;

        constexpr float kAlpha = 0.20f;
        if (!g_emaInit) {
            g_emaEeMoveMs              = eeMoveMs;
            g_emaEeTransMs[firstSlot]  = eeTrans1Ms;
            g_emaEeTransMs[secondSlot] = eeTrans2Ms;
            g_emaVuMs[firstSlot]       = vuFirstMs;
            if (prevAsyncVuMs > 0.0f && (finishedAsyncSlot == 0 || finishedAsyncSlot == 1))
                g_emaVuMs[finishedAsyncSlot] = prevAsyncVuMs;
            else
                g_emaVuMs[secondSlot] = vuFirstMs;
            g_emaInit = true;
        } else {
            g_emaEeMoveMs              += kAlpha * (eeMoveMs   - g_emaEeMoveMs);
            g_emaEeTransMs[firstSlot]  += kAlpha * (eeTrans1Ms - g_emaEeTransMs[firstSlot]);
            g_emaEeTransMs[secondSlot] += kAlpha * (eeTrans2Ms - g_emaEeTransMs[secondSlot]);
            g_emaVuMs[firstSlot]       += kAlpha * (vuFirstMs  - g_emaVuMs[firstSlot]);
            if (prevAsyncVuMs > 0.0f && (finishedAsyncSlot == 0 || finishedAsyncSlot == 1))
                g_emaVuMs[finishedAsyncSlot] += kAlpha * (prevAsyncVuMs - g_emaVuMs[finishedAsyncSlot]);
        }

        const float predP1First = std::max(g_emaEeMoveMs + g_emaEeTransMs[0], g_emaVuMs[1]) +
                                  std::max(g_emaEeTransMs[1], g_emaVuMs[0]);
        const float predP2First = std::max(g_emaEeMoveMs + g_emaEeTransMs[1], g_emaVuMs[0]) +
                                  std::max(g_emaEeTransMs[0], g_emaVuMs[1]);

        if (!g_preferP2First) {
            if (predP2First + 2.0f < predP1First && g_emaVuMs[0] > g_emaVuMs[1] + 2.5f && predP1First > 31.5f) {
                if (++g_orderSwitchStreak >= 6u) {
                    g_preferP2First     = true;
                    g_orderSwitchStreak = 0u;
                    g_orderRelaxStreak  = 0u;
                    ++g_orderSwitches;
                    if (g_orderLogCount < 24u) {
                        ++g_orderLogCount;
                        godhand::ps3::ttyLog(
                            "[GH-COOP][ORDER] P1->P2 => P2->P1 (vu=%.1f/%.1f tr=%.1f/%.1f mv=%.1f pred=%.1f->%.1fms)",
                            g_emaVuMs[0], g_emaVuMs[1], g_emaEeTransMs[0], g_emaEeTransMs[1],
                            g_emaEeMoveMs, predP1First, predP2First);
                    }
                }
            } else {
                g_orderSwitchStreak = 0u;
            }
        } else {
            if (predP1First + 2.0f < predP2First && g_emaVuMs[1] > g_emaVuMs[0] + 2.5f) {
                g_orderRelaxStreak = 0u;
                if (++g_orderSwitchStreak >= 8u) {
                    g_preferP2First     = false;
                    g_orderSwitchStreak = 0u;
                    ++g_orderSwitches;
                    if (g_orderLogCount < 24u) {
                        ++g_orderLogCount;
                        godhand::ps3::ttyLog(
                            "[GH-COOP][ORDER] P2->P1 => P1->P2 (vu=%.1f/%.1f tr=%.1f/%.1f mv=%.1f pred=%.1f->%.1fms)",
                            g_emaVuMs[0], g_emaVuMs[1], g_emaEeTransMs[0], g_emaEeTransMs[1],
                            g_emaEeMoveMs, predP2First, predP1First);
                    }
                }
            } else if (g_emaVuMs[0] <= g_emaVuMs[1] + 0.5f && predP1First < 29.0f) {
                g_orderSwitchStreak = 0u;
                if (++g_orderRelaxStreak >= 30u) {
                    g_preferP2First    = false;
                    g_orderRelaxStreak = 0u;
                    ++g_orderSwitches;
                    if (g_orderLogCount < 24u) {
                        ++g_orderLogCount;
                        godhand::ps3::ttyLog(
                            "[GH-COOP][ORDER] P2->P1 => P1->P2 [relax] (vu=%.1f/%.1f pred=%.1fms)",
                            g_emaVuMs[0], g_emaVuMs[1], predP1First);
                    }
                }
            } else {
                g_orderSwitchStreak = 0u;
                g_orderRelaxStreak  = 0u;
            }
        }

        const float bestPredDual = std::min(predP1First, predP2First);
        if (g_splitPaceMode == 2u || (g_splitPaceMode == 1u && rdram[kAddrFrameDivider] == 1u)) {
            if (g_splitDualWarmup >= 4u && g_halfCapturedMask.load(std::memory_order_acquire) == 0x3u) {
                g_altHalfActive   = true;
                g_altHalfNextSlot = firstSlot;
            }
        } else if (g_splitPaceMode == 1u &&
                   g_splitDualWarmup >= 12u &&
                   g_halfCapturedMask.load(std::memory_order_acquire) == 0x3u &&
                   !isRoulettePendingOrOpen(rdram) &&
                   !isRawSoftOrFullEvent(rdram) &&
                   !hasActiveMessage(rdram)) {
            // Only fall back from true 30/30 Hz to 15 Hz ALT if dual-viewport severely dips (<20 FPS)
            // for a full second (30 frames), never on minor 24-29 FPS fluctuations!
            if (bestPredDual > 48.0f && g_emaFrameWallMs > 50.0f) {
                if (++g_altEnterStreak >= 30u) {
                    g_altHalfActive   = true;
                    g_altHalfNextSlot = firstSlot;
                    g_altEnterStreak  = 0u;
                    g_altExitStreak   = 0u;
                    ++g_altSwitches;
                    if (g_altLogCount < 32u) {
                        ++g_altLogCount;
                        godhand::ps3::ttyLog(
                            "[GH-COOP][PACE] DUAL -> ALT (vu=%.1f/%.1f tr=%.1f/%.1f mv=%.1f pred=%.1fms wall=%.1fms)",
                            g_emaVuMs[0], g_emaVuMs[1], g_emaEeTransMs[0], g_emaEeTransMs[1],
                            g_emaEeMoveMs, bestPredDual, g_emaFrameWallMs);
                    }
                }
            } else {
                g_altEnterStreak = 0u;
            }
        } else {
            g_altEnterStreak = 0u;
        }

        const uint64_t tNowPerf = tDrain1End;
        if (g_perfWin.startUs == 0ull) {
            g_perfWin.startUs     = tNowPerf;
            g_perfWin.swStart     = g_orderSwitches;
            g_perfWin.altSwStart  = g_altSwitches;
            g_perfWin.fcCullStart = g_ps3CoopFarClipCulled;
            g_perfWin.fcTestStart = g_ps3CoopFarClipTested;
        }
        ++g_perfWin.frames;
        if (firstSlot == 1)
            ++g_perfWin.p2FirstFrms;
        g_perfWin.sumMoveMs   += static_cast<double>(eeMoveMs);
        g_perfWin.sumTr1Ms    += static_cast<double>(eeTrans1Ms);
        g_perfWin.sumTr2Ms    += static_cast<double>(eeTrans2Ms);
        g_perfWin.sumDrPrevMs += static_cast<double>(drainPrevMs);
        g_perfWin.sumDr1Ms    += static_cast<double>(drain1Ms);
        g_perfWin.sumVuMs[firstSlot] += static_cast<double>(vuFirstMs);
        ++g_perfWin.vuCnt[firstSlot];
        if (prevAsyncVuMs > 0.0f && (finishedAsyncSlot == 0 || finishedAsyncSlot == 1)) {
            g_perfWin.sumVuMs[finishedAsyncSlot] += static_cast<double>(prevAsyncVuMs);
            ++g_perfWin.vuCnt[finishedAsyncSlot];
        }
        const uint64_t winUs = tNowPerf - g_perfWin.startUs;
        if (g_perfWin.frames >= 20u && winUs >= 2000000ull) {
            const double invN = 1.0 / static_cast<double>(g_perfWin.frames);
            const double fps  = static_cast<double>(g_perfWin.frames) * 1e6 / static_cast<double>(winUs);
            const double avgV0 = g_perfWin.vuCnt[0] ? (g_perfWin.sumVuMs[0] / g_perfWin.vuCnt[0]) : 0.0;
            const double avgV1 = g_perfWin.vuCnt[1] ? (g_perfWin.sumVuMs[1] / g_perfWin.vuCnt[1]) : 0.0;
            float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f, p2x = 0.0f, p2y = 0.0f, p2z = 0.0f;
            (void)getObjPos(rdram, g_p1, p1x, p1y, p1z);
            (void)getObjPos(rdram, g_p2, p2x, p2y, p2z);
            godhand::ps3::ttyLog(
                "[GH-COOP][PERF] n=%u dt=%ums fps=%.1f alt=%u/%u asw=%u mode=%s fog=%s fc=%u/%u p2F=%u/%u sw=%u "
                "mv=%.1f tr1=%.1f tr2=%.1f drP=%.1f dr1=%.1f vu1=%.1f vu2=%.1f pred=%.1f/%.1f p1=(%.1f,%.1f) p2=(%.1f,%.1f)",
                g_perfWin.frames, static_cast<unsigned>(winUs / 1000ull), fps,
                g_perfWin.altFrms, g_perfWin.frames, g_altSwitches - g_perfWin.altSwStart,
                splitPaceModeShort(g_splitPaceMode), splitFogPreset(g_splitFogMode).shortName,
                g_ps3CoopFarClipCulled - g_perfWin.fcCullStart,
                g_ps3CoopFarClipTested - g_perfWin.fcTestStart,
                g_perfWin.p2FirstFrms, g_perfWin.frames, g_orderSwitches - g_perfWin.swStart,
                g_perfWin.sumMoveMs * invN, g_perfWin.sumTr1Ms * invN, g_perfWin.sumTr2Ms * invN,
                g_perfWin.sumDrPrevMs * invN, g_perfWin.sumDr1Ms * invN,
                avgV0, avgV1, predP1First, predP2First, p1x, p1z, p2x, p2z);
            g_perfWin = PerfWindowAccum{};
            g_perfWin.startUs     = tNowPerf;
            g_perfWin.swStart     = g_orderSwitches;
            g_perfWin.altSwStart  = g_altSwitches;
            g_perfWin.fcCullStart = g_ps3CoopFarClipCulled;
            g_perfWin.fcTestStart = g_ps3CoopFarClipTested;
        }

        if (!g_loggedFirstSplit) {
            g_loggedFirstSplit = true;
            const uint32_t dispFbp = static_cast<uint32_t>(runtime->memory().gs().dispfb1 & 0x1FFu);
            const uint32_t d0 = rdU32(rdram, kAddrDBuffDc + 0x60u)  & 0x1FFu;
            const uint32_t d1 = rdU32(rdram, kAddrDBuffDc + 0x1D0u) & 0x1FFu;
            float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f, p2x = 0.0f, p2y = 0.0f, p2z = 0.0f;
            (void)getObjPos(rdram, g_p1, p1x, p1y, p1z);
            (void)getObjPos(rdram, g_p2, p2x, p2y, p2z);
            godhand::ps3::ttyLog(
                "[GH-COOP] First split render (pass71): dispFbp=0x%X draw0/1=0x%X/0x%X f1/f2Fbp=0x%X/0x%X "
                "zbp=0x%X %ux%u ok1=%d first=%d parity=%u div=%u cam1(t=0x%08X/0x%08X pos=%.1f,%.1f,%.1f) "
                "cam2(t=0x%08X/0x%08X pos=%.1f,%.1f,%.1f) p1=(%.1f,%.1f,%.1f) p2=(%.1f,%.1f,%.1f)",
                dispFbp, d0, d1, firstDrawFbp, asyncDrawFbp, g_cachedDrawZbp, renderW, renderH, okFirst, firstSlot,
                parity0, static_cast<unsigned>(rdram[kAddrFrameDivider]),
                rdU32(rdram, kAddrCamMgr + 0x3F0u), rdU32(rdram, kAddrCamMgr + 0x430u),
                rdF32(rdram, kAddrCamMgr + 0x200u), rdF32(rdram, kAddrCamMgr + 0x204u), rdF32(rdram, kAddrCamMgr + 0x208u),
                rdU32(rdram, kP2CamGuestAddr + 0x3F0u), rdU32(rdram, kP2CamGuestAddr + 0x430u),
                rdF32(rdram, kP2CamGuestAddr + 0x200u), rdF32(rdram, kP2CamGuestAddr + 0x204u), rdF32(rdram, kP2CamGuestAddr + 0x208u),
                p1x, p1y, p1z, p2x, p2y, p2z);
            godhand::ps3::flushTtyLogs();
        }

        // 6) Leave parity = secondParity and OT[secondParity & 1] armed for retail 0x30AF48 KickOtDma!
        if (okFirst) {
            armAsyncHalf(asyncDrawFbp, secondSlot, 1 /* split both alive */, false);
        } else {
            callGuest(rdram, ctx, runtime, kFnResetOt, kAddrOtMgr);
            wrU32(rdram, kAddrParityCounter, parity0);
        }
    }

    setRouletteTransHidden(rdram, false);
    if (rdU32(rdram, kAddrActiveCamClass) == 0x01u)
        wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
    g_inSplitPass = false;
    ctx->pc = GPR_U32(ctx, 31);
}

// -----------------------------------------------------------------------------
// 18. Per-Viewport Camera-Proximity Alpha Isolation (0x2A87E8 / 0x276478 / 0x123160)
//     Evaluates stateless camera-to-object alpha fade against BOTH P1's and P2's
//     cameras during MoveObj so camera-intersecting enemies/objects/players fade
//     ONLY in the intersecting viewport instead of bleeding onto partner's half!
// -----------------------------------------------------------------------------
static void recordVpObjFade(uint32_t obj, float a0, float a1, uint32_t fl0, uint32_t fl1) noexcept
{
    if (obj == 0u)
        return;
    for (uint32_t i = 0u; i < g_vpObjFadeCount; ++i) {
        if (g_vpObjFadeList[i].obj == obj) {
            g_vpObjFadeList[i].alpha[0] = a0;
            g_vpObjFadeList[i].alpha[1] = a1;
            g_vpObjFadeList[i].fl10[0]  = fl0;
            g_vpObjFadeList[i].fl10[1]  = fl1;
            return;
        }
    }
    if (g_vpObjFadeCount < kMaxVpObjFade) {
        VpObjFadeRec &r = g_vpObjFadeList[g_vpObjFadeCount++];
        r.obj      = obj;
        r.alpha[0] = a0;
        r.alpha[1] = a1;
        r.fl10[0]  = fl0;
        r.fl10[1]  = fl1;
    }
}

static void runDualViewportCamFade(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                   Ps3CoopGuestFn origFn, bool isPlayerFade, bool isObjFade) noexcept
{
    if (!rdram || !ctx || !runtime || g_inCamFadeHook || !g_inMoveObjLoop ||
        !g_coopActive.load(std::memory_order_relaxed) ||
        g_p1 == 0u || g_p2 == 0u || !g_p2CamReady || isFullScreenEventActive(rdram))
    {
        origFn(rdram, ctx, runtime);
        return;
    }

    const uint32_t obj = GPR_U32(ctx, 4);
    if (!validRange(obj, 0x254u)) {
        origFn(rdram, ctx, runtime);
        return;
    }

    const bool anyParts = g_partsCamActive[0] || g_partsCamActive[1];
    // Pass 67: func_002A87E8 (camFadeObj) computes alpha = (distXZ - 2.0f)^3 and NEVER fades
    // any object with distXZ >= 3.0f (distSq >= 9.0f). Skip double-eval + 4 KB context/camera swaps
    // when the object is >3.04m from BOTH cameras (80-90% of enemies/props in multi-enemy fights!).
    if (isObjFade && !anyParts && rdU32(rdram, kAddrActiveCamPtr) == kAddrCamMgr) {
        uint32_t posAddr = GPR_U32(ctx, 5);
        if (posAddr == 0u)
            posAddr = rdU32(rdram, obj + 0xF0u);
        if (validRange(posAddr, 12u)) {
            const float ox  = rdF32(rdram, posAddr + 0u);
            const float oz  = rdF32(rdram, posAddr + 8u);
            const float dx0 = rdF32(rdram, kAddrCamMgr + 0x210u) - ox;
            const float dz0 = rdF32(rdram, kAddrCamMgr + 0x218u) - oz;
            const float dx1 = rdF32(rdram, kP2CamGuestAddr + 0x210u) - ox;
            const float dz1 = rdF32(rdram, kP2CamGuestAddr + 0x218u) - oz;
            if ((dx0 * dx0 + dz0 * dz0) >= 9.25f && (dx1 * dx1 + dz1 * dz1) >= 9.25f) {
                wrF32(rdram, obj + 0x24Cu, 1.0f);
                const uint32_t f250 = rdU32(rdram, obj + 0x250u);
                if (f250 & 0x10u)
                    wrU32(rdram, obj + 0x250u, f250 & ~0x10u);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
        }
    }

    const uint32_t jkt = (isPlayerFade && validRange(obj, 0x690u)) ? rdU32(rdram, obj + 0x68Cu) : 0u;
    const bool hasJkt  = (jkt != 0u && validRange(jkt, 0x254u));

    g_inCamFadeHook = true;
    const int sA = (g_moveObjCurCamSlot == 1) ? 1 : 0; // currently in kAddrCamMgr
    const int sB = sA ^ 1;                              // currently in kP2CamGuestAddr

    const uint32_t savedPl     = rdU32(rdram, kAddrPlayerPtr);
    const uint32_t savedCamPtr = rdU32(rdram, kAddrActiveCamPtr);
    const uint32_t savedCamCls = rdU32(rdram, kAddrActiveCamClass);
    uint8_t savedParts[kPartsCameraSize];
    if (anyParts)
        std::memcpy(savedParts, rdram + kAddrCamMgr + kPartsCameraOff, kPartsCameraSize);

    auto bindCamForSlot = [&](int slot) noexcept {
        wrU32(rdram, kAddrPlayerPtr, (slot == 1) ? g_p2 : g_p1);
        if (g_partsCamActive[slot]) {
            std::memcpy(rdram + kAddrCamMgr + kPartsCameraOff, g_partsCamShadow[slot], kPartsCameraSize);
            wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr + kPartsCameraOff);
        } else {
            wrU32(rdram, kAddrActiveCamPtr, kAddrCamMgr);
        }
    };

    // Pass A: evaluate slot currently residing in kAddrCamMgr using a saved context copy
    alignas(16) R5900Context savedCtx;
    std::memcpy(&savedCtx, ctx, sizeof(R5900Context));
    const uint32_t entryPc = ctx->pc;
    bindCamForSlot(sA);
    SET_GPR_U32(ctx, 31, kSentinelRa);
    (void)runGuestUntilRa(rdram, ctx, runtime, origFn, kSentinelRa, entryPc);
    float    a[2]  = {1.0f, 1.0f};
    uint32_t fl[2] = {0u, 0u};
    float    ja[2] = {1.0f, 1.0f};
    uint32_t jfl[2]= {0u, 0u};
    a[sA]  = rdF32(rdram, obj + 0x24Cu);
    fl[sA] = rdU32(rdram, obj + 0x250u) & 0x10u;
    if (hasJkt) {
        ja[sA]  = rdF32(rdram, jkt + 0x24Cu);
        jfl[sA] = rdU32(rdram, jkt + 0x250u) & 0x10u;
    }

    // Pass B: swap camera body and evaluate the alternate viewport's camera using real ctx
    std::memcpy(ctx, &savedCtx, sizeof(R5900Context));
    swapPlCameraBodies(rdram);
    bindCamForSlot(sB);
    const bool okB = runOrigSync(rdram, ctx, runtime, origFn);
    if (okB) {
        a[sB]  = rdF32(rdram, obj + 0x24Cu);
        fl[sB] = rdU32(rdram, obj + 0x250u) & 0x10u;
        if (hasJkt) {
            ja[sB]  = rdF32(rdram, jkt + 0x24Cu);
            jfl[sB] = rdU32(rdram, jkt + 0x250u) & 0x10u;
        }
    } else {
        a[sB]   = a[sA];
        fl[sB]  = fl[sA];
        ja[sB]  = ja[sA];
        jfl[sB] = jfl[sA];
    }

    // Restore camera body & globals exactly as MoveObj expects
    swapPlCameraBodies(rdram);
    if (anyParts)
        std::memcpy(rdram + kAddrCamMgr + kPartsCameraOff, savedParts, kPartsCameraSize);
    wrU32(rdram, kAddrPlayerPtr, savedPl);
    wrU32(rdram, kAddrActiveCamPtr, savedCamPtr);
    wrU32(rdram, kAddrActiveCamClass, savedCamCls);

    // Leave P1 (slot 0) fade in guest RAM and record only when P1 & P2 differ (or faded in either!)
    wrF32(rdram, obj + 0x24Cu, a[0]);
    wrU32(rdram, obj + 0x250u, (rdU32(rdram, obj + 0x250u) & ~0x10u) | fl[0]);
    if (a[0] != a[1] || fl[0] != fl[1])
        recordVpObjFade(obj, a[0], a[1], fl[0], fl[1]);
    if (hasJkt) {
        wrF32(rdram, jkt + 0x24Cu, ja[0]);
        wrU32(rdram, jkt + 0x250u, (rdU32(rdram, jkt + 0x250u) & ~0x10u) | jfl[0]);
        if (ja[0] != ja[1] || jfl[0] != jfl[1])
            recordVpObjFade(jkt, ja[0], ja[1], jfl[0], jfl[1]);
    }
    g_inCamFadeHook = false;
}

void ps3_coop_hook_camFadeObj(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    runDualViewportCamFade(rdram, ctx, runtime, origFn, false, true);
}

void ps3_coop_hook_camFadeBoss(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    runDualViewportCamFade(rdram, ctx, runtime, origFn, false, false);
}

void ps3_coop_hook_camFadePl(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    runDualViewportCamFade(rdram, ctx, runtime, origFn, true, false);
}

void ps3_coop_hook_messageUpdate(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !g_coopActive.load(std::memory_order_relaxed) || !g_padSnapValid || g_p2 == 0u) {
        origFn(rdram, ctx, runtime);
        return;
    }
    const uint32_t msgMgr = GPR_U32(ctx, 4);
    const bool hasMsg = validRange(msgMgr, 0x14u) && rdU32(rdram, msgMgr + 0x10u) != 0u;
    if (!hasMsg) {
        origFn(rdram, ctx, runtime);
        return;
    }
    // Verified across 0x2B3240, 0x2B3D70, 0x2B3EC8, and 0x2B4028: cMessage_updateAll reads ONLY
    // kAddrPad0Action (+0x00 held64 @ 0x747618, +0x28 edge64 @ 0x747640). OR both players' inputs
    // so P2 (or P1) can advance/dismiss door & NPC dialogues and navigate Yes/No choices!
    const uint64_t savedHeld = rdU64(rdram, kAddrPad0Action);
    const uint64_t savedEdge = rdU64(rdram, kAddrPad0ActEdge64);
    const uint64_t p1Held    = ps3::le_load_u64(g_padAction[0] + 0x00u);
    const uint64_t p1Edge    = ps3::le_load_u64(g_padAction[0] + 0x28u);
    const uint64_t p2Held    = ps3::le_load_u64(g_padAction[1] + 0x00u);
    const uint64_t p2Edge    = ps3::le_load_u64(g_padAction[1] + 0x28u);
    wrU64(rdram, kAddrPad0Action,    p1Held | p2Held);
    wrU64(rdram, kAddrPad0ActEdge64, p1Edge | p2Edge);
    (void)runOrigSync(rdram, ctx, runtime, origFn);
    wrU64(rdram, kAddrPad0Action,    savedHeld);
    wrU64(rdram, kAddrPad0ActEdge64, savedEdge);
}

void ps3_coop_hook_espWobbleTrans(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    // Pass 63: Retail core.dat spawns EspWobble (cid=0x12) with obj+0x2E2=0 on right-stick side dodges
    // (effNo 0x15/0x16) and heavy shockwave attacks/hits (0x27/0x29/0x2A/0x2B/0x32), which skips the
    // live scene snapshot and samples RT_0 (TBP0=0x0000) directly. In split-screen, RT_0 is overwritten
    // with splitClearRgba() (black before Pass 62, fog cyan in Pass 62) before 0x30B870 copies FBP=0x70->0x00,
    // turning the subtle transparent air shimmer into a solid black/cyan aura (and risking cross-viewport
    // bleed). Switching obj+0x2E2 0->1 uses EspWobble's built-in live RT_112->RT_480 snapshot path
    // (0x2f0a10/0x2f0e04/0x2f10c0 -> func_002FA620, coalesced by GSRsxBackend) cleanly in both 1P & 2P.
    if (rdram && ctx) {
        const uint32_t obj = GPR_U32(ctx, 4);
        if (validRange(obj, 0x2E4u) && rdU8(rdram, obj + 0x2E2u) == 0u) {
            wrU8(rdram, obj + 0x2E2u, 1u);
        }
    }
    origFn(rdram, ctx, runtime);
}

static void appendFixPoolOverflowSlab(uint8_t *rdram,
                                      uint32_t poolAddr,
                                      uint32_t slabBase,
                                      uint32_t extraCount,
                                      uint32_t expectedElemSize,
                                      uint32_t expectedAlign,
                                      uint32_t expectedStride,
                                      const char *label) noexcept
{
    if (!rdram || extraCount == 0u || !validRange(poolAddr, 0x28u))
        return;
    const uint32_t baseBuf   = rdU32(rdram, poolAddr + 0x00u);
    const uint32_t elemSize  = rdU32(rdram, poolAddr + 0x04u);
    const uint32_t origCount = rdU32(rdram, poolAddr + 0x08u);
    const uint32_t align     = rdU32(rdram, poolAddr + 0x0Cu);
    const uint32_t freeHead  = rdU32(rdram, poolAddr + 0x10u);
    if (baseBuf == 0u || origCount == 0u || freeHead == 0u ||
        elemSize != expectedElemSize || align != expectedAlign)
        return;
    const uint32_t stride = (elemSize + 7u + align) & ~(align - 1u);
    if (stride != expectedStride)
        return;
    const uint32_t slabBytes = extraCount * stride;
    if (!validRange(slabBase, slabBytes))
        return;

    std::memset(rdram + slabBase, 0, slabBytes);
    for (uint32_t i = 0u; i < extraCount; ++i) {
        const uint32_t node     = slabBase + i * stride + elemSize;
        const uint32_t prevNode = (i == 0u) ? 0u : (slabBase + (i - 1u) * stride + elemSize);
        const uint32_t nextNode = (i + 1u < extraCount) ? (slabBase + (i + 1u) * stride + elemSize) : 0u;
        wrU32(rdram, node + 0u, prevNode);
        wrU32(rdram, node + 4u, nextNode);
    }

    const uint32_t firstNode  = slabBase + elemSize;
    const uint32_t lastNode   = slabBase + (extraCount - 1u) * stride + elemSize;
    const uint32_t retailTail = baseBuf + (origCount - 1u) * stride + elemSize;
    if (validRange(retailTail, 8u) && rdU32(rdram, retailTail + 4u) == 0u) {
        // Append after retail tail so normal allocations stay in Heap 2 and only spill past origCount.
        wrU32(rdram, retailTail + 4u, firstNode);
        wrU32(rdram, firstNode + 0u, retailTail);
    } else {
        wrU32(rdram, lastNode + 4u, freeHead);
        wrU32(rdram, freeHead + 0u, lastNode);
        wrU32(rdram, poolAddr + 0x10u, firstNode);
    }

    // Leave pool+0x08 (origCount) untouched so any cFixPool reset (0x2A9708) stays strictly inside baseBuf;
    // update tracking counters (+0x18 total, +0x1C free, +0x24 minFree) maintained by 0x1504B0/0x149400.
    wrU32(rdram, poolAddr + 0x18u, rdU32(rdram, poolAddr + 0x18u) + extraCount);
    wrU32(rdram, poolAddr + 0x1Cu, rdU32(rdram, poolAddr + 0x1Cu) + extraCount);
    wrU32(rdram, poolAddr + 0x24u, rdU32(rdram, poolAddr + 0x24u) + extraCount);

    godhand::ps3::ttyLog("[GH-COOP][POOL] %s extended %u -> %u (+%u overflow @ 0x%08X, 0 B Heap2)",
                         label, origCount, origCount + extraCount, extraCount, slabBase);
}

void ps3_coop_hook_initPartsPool(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (runOrigSync(rdram, ctx, runtime, origFn)) {
        appendFixPoolOverflowSlab(rdram, kAddrPartsPool, kPartsOverflowBase, kPartsOverflowCount,
                                  kPartsElemSize, kPartsAlign, kPartsStride, "cParts");
    }
}

void ps3_coop_hook_initMeshPool(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (runOrigSync(rdram, ctx, runtime, origFn)) {
        appendFixPoolOverflowSlab(rdram, kAddrMeshPool, kMeshOverflowBase, kMeshOverflowCount,
                                  kMeshElemSize, kMeshAlign, kMeshStride, "cMesh");
    }
}

void ps3_coop_hook_heapAlloc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !ctx || !runtime) {
        origFn(rdram, ctx, runtime);
        return;
    }
    const uint32_t heap = GPR_U32(ctx, 4);
    const uint32_t size = GPR_U32(ctx, 5);
    if (__builtin_expect(heap != kAddrHeap2Struct || size == 0u, 1)) {
        origFn(rdram, ctx, runtime);
        return;
    }

    const uint32_t align   = GPR_U32(ctx, 6);
    const uint32_t entryRa = GPR_U32(ctx, 31);

    // Stage 8-6 Azel Layer 2: Anti-fragmentation proactive spill for tiny Heap 2 allocations
    // that would wedge into a narrow (< 4 KiB) pad immediately after a large (>= 512 KiB) block.
    // Refuse to spill if the tracking table is full so no spilled block can ever leak untracked.
    if (__builtin_expect(g_heap2SpillCount < kMaxHeap2Spill &&
                         ps3_azel_should_spill_small_heap2_alloc(rdram, size, align) != 0u, 0))
    {
        const uint32_t spillHeap = ps3_azel_pick_spill_heap(rdram, size, align, 0u);
        if (spillHeap != 0u) {
            SET_GPR_U32(ctx, 4, spillHeap);
            SET_GPR_U32(ctx, 5, size);
            SET_GPR_U32(ctx, 6, align);
            SET_GPR_U32(ctx, 31, entryRa);
            ctx->pc = 0x002A9538u;
            if (runOrigSync(rdram, ctx, runtime, origFn)) {
                const uint32_t ptr = GPR_U32(ctx, 2);
                if (ptr != 0u) {
                    g_heap2SpillPtrs[g_heap2SpillCount++] = Heap2SpillRec{ptr, spillHeap};
                    return;
                }
            }
            // Restore args and fall through to normal Heap 2 alloc if spill failed
            SET_GPR_U32(ctx, 4, kAddrHeap2Struct);
            SET_GPR_U32(ctx, 5, size);
            SET_GPR_U32(ctx, 6, align);
            SET_GPR_U32(ctx, 31, entryRa);
            ctx->pc = 0x002A9538u;
        }
    }

    if (!runOrigSync(rdram, ctx, runtime, origFn))
        return;

    // Pass 64 + Stage 8-6 Azel Layer 2: Emergency Heap 2 spillover fallback (Heap 3 -> Heap 1 -> Heap 0).
    // cHeap_free_0x2a9680 ignores $a0 and unlinks strictly via node = ptr - 0x20, while
    // ps3_coop_on_heap2_reset cleans up any surviving spillover blocks on room unload.
    if (__builtin_expect(GPR_U32(ctx, 2) == 0u &&
                         g_heap2SpillCount < kMaxHeap2Spill &&
                         (rdU32(rdram, kAddrDebugFlags34) & 0x00080000u) == 0u, 0))
    {
        const uint32_t spillHeap = ps3_azel_pick_spill_heap(rdram, size, align, 1u);
        if (spillHeap != 0u) {
            SET_GPR_U32(ctx, 4, spillHeap);
            SET_GPR_U32(ctx, 5, size);
            SET_GPR_U32(ctx, 6, align);
            SET_GPR_U32(ctx, 31, entryRa);
            ctx->pc = 0x002A9538u;
            if (runOrigSync(rdram, ctx, runtime, origFn)) {
                const uint32_t ptr = GPR_U32(ctx, 2);
                if (ptr != 0u) {
                    g_heap2SpillPtrs[g_heap2SpillCount++] = Heap2SpillRec{ptr, spillHeap};
                    if (g_heap2SpillLogCount < 32u) {
                        ++g_heap2SpillLogCount;
                        godhand::ps3::ttyLog(
                            "[GH-COOP][HEAP2] Spillover alloc size=0x%X align=0x%X -> heap=0x%08X ptr=0x%08X (cnt=%u)",
                            size, align, spillHeap, ptr, g_heap2SpillCount);
                        godhand::ps3::flushTtyLogs();
                    }
                }
            }
        }
    }
}

void ps3_coop_hook_heapFree(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (__builtin_expect(g_heap2SpillCount != 0u && ctx != nullptr, 0)) {
        const uint32_t ptr = GPR_U32(ctx, 5);
        for (uint32_t i = 0u; i < g_heap2SpillCount; ++i) {
            if (g_heap2SpillPtrs[i].ptr == ptr) {
                g_heap2SpillPtrs[i] = g_heap2SpillPtrs[--g_heap2SpillCount];
                break;
            }
        }
    }
    origFn(rdram, ctx, runtime);
}

void ps3_coop_on_heap2_reset(uint8_t *rdram, uint32_t heapStruct) noexcept
{
    constexpr uint32_t kAddrHeap0Struct = 0x00754200u;
    constexpr uint32_t kAddrHeap1Struct = 0x00754210u;

    if (heapStruct == kAddrHeap3Struct || heapStruct == kAddrHeap1Struct || heapStruct == kAddrHeap0Struct) {
        // Drop only spill records owned by the resetting heap; keep records on other heaps.
        uint32_t writeIdx = 0u;
        for (uint32_t i = 0u; i < g_heap2SpillCount; ++i) {
            if (g_heap2SpillPtrs[i].ownerHeap != heapStruct)
                g_heap2SpillPtrs[writeIdx++] = g_heap2SpillPtrs[i];
        }
        g_heap2SpillCount = writeIdx;
        return;
    }
    if (heapStruct != kAddrHeap2Struct || !rdram || g_heap2SpillCount == 0u)
        return;

    uint32_t freed = 0u;
    for (uint32_t i = g_heap2SpillCount; i > 0u; --i) {
        const uint32_t ptr       = g_heap2SpillPtrs[i - 1u].ptr;
        const uint32_t ownerHeap = g_heap2SpillPtrs[i - 1u].ownerHeap;
        if (ownerHeap != kAddrHeap3Struct && ownerHeap != kAddrHeap1Struct && ownerHeap != kAddrHeap0Struct)
            continue;
        if (ptr < 0x00010020u || !validRange(ptr - 0x20u, 0x20u))
            continue;
        const uint32_t node = ptr - 0x20u;
        if (rdU32(rdram, node + 0x00u) != ownerHeap)
            continue;
        const uint32_t prev = rdU32(rdram, node + 0x04u);
        if (!validRange(prev, 0x20u))
            continue;
        if (rdU32(rdram, prev + 0x08u) != node)
            continue;
        const uint32_t next     = rdU32(rdram, node + 0x08u);
        const uint32_t prevFree = rdU32(rdram, prev + 0x0Cu);
        const uint32_t nodeUsed = rdU32(rdram, node + 0x10u);
        const uint32_t nodeFree = rdU32(rdram, node + 0x0Cu);
        wrU32(rdram, prev + 0x08u, next);
        wrU32(rdram, prev + 0x0Cu, prevFree + nodeUsed + nodeFree);
        if (next != 0u && validRange(next, 0x20u))
            wrU32(rdram, next + 0x04u, prev);
        wrU32(rdram, node + 0x00u, 0u);
        ++freed;
    }
    g_heap2SpillCount = 0u;
    if (freed > 0u) {
        godhand::ps3::ttyLog("[GH-COOP][HEAP2] Released %u spillover block(s) on Heap2 reset", freed);
        godhand::ps3::flushTtyLogs();
    }
}

// =============================================================================
// Pass 65: Native 2P Co-op Hooks
//   * Universal teleports (pl00::setPos), Cutscenes (cEvent), Soft-Events,
//     and all 31 Gate/Barrier Lockout Setters
//   * Per-Player DualShock 3 Rumble + 60 FPS 30 Hz Cadence
//   * Dual-Listener 3D Audio + P2 Unleash BGM + 1-Down BGM Preservation
//   * Fighting Ring Parity + Anti-Exploit & Item Picker Attribution
// =============================================================================

void ps3_coop_hook_plSetPos(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !ctx || g_inCoopPlace || !g_coopActive.load(std::memory_order_relaxed) ||
        g_p1 == 0u || g_p2 == 0u)
    {
        origFn(rdram, ctx, runtime);
        return;
    }
    const uint32_t pl = GPR_U32(ctx, 4);
    if (pl != g_p1 && pl != g_p2) {
        origFn(rdram, ctx, runtime);
        return;
    }
    if (validRange(pl, 0x2F5u) && rdU8(rdram, pl + 0x2F4u) == 6u) {
        origFn(rdram, ctx, runtime); // CannonGameMode
        return;
    }
    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    const bool hadOld = getObjPos(rdram, pl, ox, oy, oz);
    origFn(rdram, ctx, runtime);
    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
    if (hadOld && getObjPos(rdram, pl, nx, ny, nz)) {
        const float dx = nx - ox, dy = ny - oy, dz = nz - oz;
        if (dx * dx + dy * dy + dz * dz > 12.25f) {
            g_pendingRegroupSlot   = (pl == g_p2) ? 1 : 0;
            g_pendingRegroupReason = "setPos";
            g_pendingRegroupFrames = std::max<uint32_t>(g_pendingRegroupFrames, 12u);
        }
    }
}

void ps3_coop_hook_eventPlayStart(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (rdram && ctx && ctx->pc == 0x00296458u && g_coopActive.load(std::memory_order_relaxed) &&
        g_p1 != 0u && g_p2 != 0u)
    {
        ps3_coop_slingshot_reset(rdram);
        ps3::audio::stopOverlay();
        const bool ok0 = getObjPos(rdram, g_p1, g_preCEventPos[0][0], g_preCEventPos[0][1], g_preCEventPos[0][2]);
        const bool ok1 = getObjPos(rdram, g_p2, g_preCEventPos[1][0], g_preCEventPos[1][1], g_preCEventPos[1][2]);
        g_preCEventYaw[0]      = validRange(g_p1, 0x108u) ? rdF32(rdram, g_p1 + 0x104u) : 0.0f;
        g_preCEventYaw[1]      = validRange(g_p2, 0x108u) ? rdF32(rdram, g_p2 + 0x104u) : 0.0f;
        const uint16_t curRoom = rdU16(rdram, kAddrCurRoomId);
        const bool recentHardLock = g_lastBarrierLockValid && g_lastBarrierLockRoom == curRoom &&
                                    (g_aiParityCounter - g_lastBarrierLockTick) <= scaleCoopFrames30(rdram, 90u);
        g_barrierLockedDuringCEvent = recentHardLock || (g_preSoftEvtValid && g_barrierLockedDuringSoftEvt);
        g_preCEventTriggerSlot = (g_lastEventSlot == 1 || g_scenBoundSlot == 1) ? 1 : 0;
        if (g_pendingP1Restore.active) {
            g_preCEventPos[0][0]   = g_pendingP1Restore.prePos[0];
            g_preCEventPos[0][1]   = g_pendingP1Restore.prePos[1];
            g_preCEventPos[0][2]   = g_pendingP1Restore.prePos[2];
            g_preCEventYaw[0]      = g_pendingP1Restore.preYaw;
            g_preCEventTriggerSlot = 1;
            g_pendingP1Restore     = PendingP1RestoreState{};
        }
        g_preCEventValid       = ok0 && ok1;
        // Hide & suspend P2 during cEvent cutscenes so P2 never photobombs story/boss cinematics!
        hidePlayerForCutscene(rdram, ctx, runtime, g_p2, g_p2Jacket, 1);
        g_eventHiddenP2 = true;
    }
    origFn(rdram, ctx, runtime);
}

void ps3_coop_hook_eventEndPlay(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    const bool fresh = (rdram && ctx && ctx->pc == 0x00297128u && g_coopActive.load(std::memory_order_relaxed));
    const uint32_t entryRa = ctx ? GPR_U32(ctx, 31) : 0u;
    if (fresh)
        g_cEventEndPending = true;
    origFn(rdram, ctx, runtime);
    if (fresh && ctx->pc == entryRa)
        finalizeCEventEnd(rdram, ctx, runtime);
}

void ps3_coop_hook_softEvtStart(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (rdram && ctx && ctx->pc == 0x002C39B0u && g_coopActive.load(std::memory_order_relaxed) &&
        g_p1 != 0u && g_p2 != 0u)
    {
        const uint32_t scen = GPR_U32(ctx, 4);
        const uint32_t type = GPR_U32(ctx, 5);
        if (validRange(scen, 0xECu) && rdU16(rdram, scen + 0xE8u) == 0u && type != 2u && type != 5u) {
            const bool ok0 = getObjPos(rdram, g_p1, g_preSoftEvtPos[0][0], g_preSoftEvtPos[0][1], g_preSoftEvtPos[0][2]);
            const bool ok1 = getObjPos(rdram, g_p2, g_preSoftEvtPos[1][0], g_preSoftEvtPos[1][1], g_preSoftEvtPos[1][2]);
            g_preSoftEvtYaw[0]      = validRange(g_p1, 0x108u) ? rdF32(rdram, g_p1 + 0x104u) : 0.0f;
            g_preSoftEvtYaw[1]      = validRange(g_p2, 0x108u) ? rdF32(rdram, g_p2 + 0x104u) : 0.0f;
            const uint16_t curRoom = rdU16(rdram, kAddrCurRoomId);
            const bool recentHardLock = g_lastBarrierLockValid && g_lastBarrierLockRoom == curRoom &&
                                        (g_aiParityCounter - g_lastBarrierLockTick) <= scaleCoopFrames30(rdram, 90u);
            g_barrierLockedDuringSoftEvt = recentHardLock || (g_preCEventValid && g_barrierLockedDuringCEvent);
            g_preSoftEvtTriggerSlot = (g_lastEventSlot == 1 || g_scenBoundSlot == 1 || g_boundSlot == 1) ? 1 : 0;
            if (g_pendingP1Restore.active) {
                g_preSoftEvtPos[0][0]   = g_pendingP1Restore.prePos[0];
                g_preSoftEvtPos[0][1]   = g_pendingP1Restore.prePos[1];
                g_preSoftEvtPos[0][2]   = g_pendingP1Restore.prePos[2];
                g_preSoftEvtYaw[0]      = g_pendingP1Restore.preYaw;
                g_preSoftEvtTriggerSlot = 1;
                g_pendingP1Restore      = PendingP1RestoreState{};
            }
            g_preSoftEvtValid       = ok0 && ok1;
            g_softEvtType     = type;
            // For cinematic soft-events (0/1/3), suspend partner so enemies can't cheap-shot them off-camera
            if (type == 0u || type == 1u || type == 3u) {
                const int trigSlot  = (g_boundSlot == 1) ? 1 : 0;
                const int otherSlot = trigSlot ^ 1;
                if (!g_dead[otherSlot] && !g_dying[otherSlot]) {
                    const uint32_t otherPl  = (otherSlot == 1) ? g_p2 : g_p1;
                    const uint32_t otherJkt = (otherSlot == 1) ? g_p2Jacket : g_p1Jacket;
                    if (validRange(otherPl, 0x254u))
                        wrU32(rdram, otherPl + 0x250u, rdU32(rdram, otherPl + 0x250u) | 0x00008000u);
                    if (otherJkt != 0u && validRange(otherJkt, 0x254u))
                        wrU32(rdram, otherJkt + 0x250u, rdU32(rdram, otherJkt + 0x250u) | 0x00008000u);
                    g_softEvtSuspendedSlot = otherSlot;
                }
            }
        }
    }
    origFn(rdram, ctx, runtime);
}

void ps3_coop_hook_softEvtEnd(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    const bool fresh = (rdram && ctx && ctx->pc == 0x002C3C10u && g_coopActive.load(std::memory_order_relaxed));
    const uint32_t entryRa = ctx ? GPR_U32(ctx, 31) : 0u;
    if (fresh) {
        const uint32_t scen = GPR_U32(ctx, 4);
        if (validRange(scen, 0xECu) && rdS16(rdram, scen + 0xE8u) == 1) {
            g_softEvtEndPending = true;
            g_softEvtEndType    = rdU32(rdram, scen + 0xE0u);
        }
    }
    origFn(rdram, ctx, runtime);
    if (fresh && ctx->pc == entryRa)
        finalizeSoftEvtEnd(rdram, ctx, runtime);
}

static inline void armBarrierCheck(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                   uint32_t callerRa, bool hardLockout) noexcept
{
    if (!rdram || !ctx || !runtime || !g_coopActive.load(std::memory_order_relaxed) ||
        g_p1 == 0u || g_p2 == 0u)
    {
        return;
    }
    // Pass 70: Record hard lockouts for pre-event lookback and flag any barrier closing mid-event
    // so scripts locking gates BEFORE/DURING a cutscene (r501, r408, r304, r206) never snap P1 back out.
    if (hardLockout) {
        g_lastBarrierLockValid = true;
        g_lastBarrierLockRoom  = rdU16(rdram, kAddrCurRoomId);
        g_lastBarrierLockTick  = g_aiParityCounter;
    }
    if (g_preCEventValid)
        g_barrierLockedDuringCEvent = true;
    if (g_preSoftEvtValid)
        g_barrierLockedDuringSoftEvt = true;

    // Pass 69: If a hard lock or overlay-scripted arena door closes right after a P2-triggered
    // cutscene ended, cancel the deferred P1 restore so both players stay cleanly inside the fight
    // without ping-ponging P1 back outside (and offset P1 slightly if stacked onto P2's coords).
    if (g_pendingP1Restore.active) {
        const char *tag = g_pendingP1Restore.tag;
        g_pendingP1Restore = PendingP1RestoreState{};
        keepP1InsideArenaBesideP2(rdram, ctx, runtime);
        godhand::ps3::ttyLog(
            "[GH-COOP][%s] Kept P1 inside arena beside P2 (barrier ra=0x%X hard=%d cancelled restore)",
            tag, callerRa, hardLockout ? 1 : 0);
        godhand::ps3::flushTtyLogs();
    }
    // Pass 68: Only hard arena lockouts (setCloseFix / barrierLockA1 / barrierCollA2) arm the tight
    // 2-frame LOS-transition proof (`barrier-los`). Soft overlay door closes only arm `barrier-arena`
    // (asymmetric live-enemy LOS), and base-ELF proximity auto-closers are filtered out before entry.
    if (hardLockout) {
        bool clearBefore = false;
        float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f;
        float p2x = 0.0f, p2y = 0.0f, p2z = 0.0f;
        if (getObjPos(rdram, g_p1, p1x, p1y, p1z) && getObjPos(rdram, g_p2, p2x, p2y, p2z)) {
            float hx = 0.0f, hy = 0.0f, hz = 0.0f;
            clearBefore = !callGuestChkLine(rdram, ctx, runtime, p1x, p1y + 0.7f, p1z,
                                            p2x, p2y + 0.7f, p2z, 0x7u, hx, hy, hz);
        }
        if (clearBefore)
            g_barrierLosProofFrames = 2u;
        else if (g_pendingBarrierCheckFrames == 0u)
            g_barrierLosProofFrames = 0u;
    } else if (g_pendingBarrierCheckFrames == 0u) {
        g_barrierLosProofFrames = 0u;
    }
    g_barrierAllowEnemyProof    = true;
    g_barrierCallerVa           = callerRa;
    g_pendingBarrierAnchorSlot  = (g_scenBoundSlot == 1 || g_lastEventSlot == 1) ? 1 : 0;
    g_pendingBarrierCheckFrames = std::max<uint32_t>(g_pendingBarrierCheckFrames, 10u);
}

void ps3_coop_hook_barrierCloseHard(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    const uint32_t ra = ctx ? GPR_U32(ctx, 31) : 0u;
    armBarrierCheck(rdram, ctx, runtime, ra, true);
    origFn(rdram, ctx, runtime);
}

void ps3_coop_hook_barrierCloseSoft(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    const uint32_t ra = ctx ? GPR_U32(ctx, 31) : 0u;
    const bool fromRoomOverlay = (ra >= 0x00798000u && ra < 0x007C0000u);
    const bool fromSyncDoor    = (ra >= 0x001A4F38u && ra < 0x001A5040u);
    if (fromRoomOverlay || fromSyncDoor)
        armBarrierCheck(rdram, ctx, runtime, ra, false);
    origFn(rdram, ctx, runtime);
}

void ps3_coop_hook_barrierLockA1(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (ctx && GPR_U32(ctx, 5) != 0u)
        armBarrierCheck(rdram, ctx, runtime, GPR_U32(ctx, 31), true);
    origFn(rdram, ctx, runtime);
}

void ps3_coop_hook_barrierCollA2(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (ctx && GPR_U32(ctx, 6) != 0u)
        armBarrierCheck(rdram, ctx, runtime, GPR_U32(ctx, 31), true);
    origFn(rdram, ctx, runtime);
}

// Per-player DualShock 3 vibration queue routing (0x0031BB08)
void ps3_coop_hook_padActSet(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !ctx || !g_coopActive.load(std::memory_order_relaxed) || g_p2 == 0u) {
        origFn(rdram, ctx, runtime);
        return;
    }
    const uint32_t padWork = GPR_U32(ctx, 4);
    if (!validRange(padWork, 0x364u)) {
        origFn(rdram, ctx, runtime);
        return;
    }
    const uint32_t a1 = GPR_U32(ctx, 5);
    const uint32_t a2 = GPR_U32(ctx, 6);
    const uint32_t a3 = GPR_U32(ctx, 7);
    const bool isFullEvt = isFullScreenEventActive(rdram);
    const bool isP2Ctx   = (rdU32(rdram, kAddrPlayerPtr) == g_p2);

    if (isFullEvt) {
        // Cutscenes / boss shakes / global quakes rumble BOTH controllers!
        (void)runOrigSync(rdram, ctx, runtime, origFn);
        uint8_t savedQ[0x200u];
        std::memcpy(savedQ, rdram + padWork + 0x160u, sizeof(savedQ));
        std::memcpy(rdram + padWork + 0x160u, g_p2ActQueue, sizeof(g_p2ActQueue));
        (void)callOrigIsolated(rdram, ctx, runtime, origFn, 0x0031BB08u, padWork, a1, a2, a3);
        std::memcpy(g_p2ActQueue, rdram + padWork + 0x160u, sizeof(g_p2ActQueue));
        std::memcpy(rdram + padWork + 0x160u, savedQ, sizeof(savedQ));
        return;
    }
    if (isP2Ctx) {
        uint8_t savedQ[0x200u];
        std::memcpy(savedQ, rdram + padWork + 0x160u, sizeof(savedQ));
        std::memcpy(rdram + padWork + 0x160u, g_p2ActQueue, sizeof(g_p2ActQueue));
        (void)runOrigSync(rdram, ctx, runtime, origFn);
        std::memcpy(g_p2ActQueue, rdram + padWork + 0x160u, sizeof(g_p2ActQueue));
        std::memcpy(rdram + padWork + 0x160u, savedQ, sizeof(savedQ));
        return;
    }
    origFn(rdram, ctx, runtime);
}

// DualShock 3 Port 0 + Port 1 rumble driver & 60 FPS 30 Hz cadence parity (0x0031BB80)
void ps3_coop_hook_padActUpdate(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !ctx) {
        origFn(rdram, ctx, runtime);
        return;
    }
    // 60 FPS rumble cadence parity (both 1P & 2P): step waveforms at stock 30 Hz instead of 2x fast!
    if (rdram[kAddrFrameDivider] == 1u) {
        const uint32_t f2c = rdU32(rdram, kAddrTransient2C);
        const uint32_t f78 = rdU32(rdram, 0x00747A78u);
        if ((f2c & 0x08000000u) == 0u && (f78 & 0x04000000u) == 0u && ((++g_rumble60Tick) & 1u) != 0u) {
            ctx->pc = GPR_U32(ctx, 31);
            return;
        }
    }
    if (!g_coopActive.load(std::memory_order_relaxed) || g_p2 == 0u) {
        origFn(rdram, ctx, runtime);
        return;
    }
    const uint32_t padWork = GPR_U32(ctx, 4);
    if (!validRange(padWork, 0x4BCu)) {
        origFn(rdram, ctx, runtime);
        return;
    }

    // 1) Update Port 0 (P1) using retail waveform engine + scePadSetActDirect(0,0)
    const bool okP1 = runOrigSync(rdram, ctx, runtime, origFn);
    if (!okP1)
        return;

    // 2) Update Port 1 (P2) using exact retail waveform engine with Port 0 ioctl masked via s24 |= 0x20000000
    uint8_t savedQ[0x200u];
    std::memcpy(savedQ, rdram + padWork + 0x160u, sizeof(savedQ));
    const uint8_t  savedOut0 = rdU8(rdram, padWork + 0x360u);
    const uint8_t  savedOut1 = rdU8(rdram, padWork + 0x361u);
    const uint8_t  savedVib  = rdU8(rdram, padWork + 0x4B8u);
    const uint32_t savedS24  = rdU32(rdram, kAddrSysState24);

    std::memcpy(rdram + padWork + 0x160u, g_p2ActQueue, sizeof(g_p2ActQueue));
    wrU8(rdram, padWork + 0x4B8u, g_atomicVib[1].load(std::memory_order_relaxed));
    wrU32(rdram, kAddrSysState24, savedS24 | 0x20000000u);

    (void)callOrigIsolated(rdram, ctx, runtime, origFn, 0x0031BB80u, padWork);

    const uint8_t p2Small = rdU8(rdram, padWork + 0x360u);
    const uint8_t p2Large = rdU8(rdram, padWork + 0x361u);
    std::memcpy(g_p2ActQueue, rdram + padWork + 0x160u, sizeof(g_p2ActQueue));

    std::memcpy(rdram + padWork + 0x160u, savedQ, sizeof(savedQ));
    wrU8(rdram, padWork + 0x360u, savedOut0);
    wrU8(rdram, padWork + 0x361u, savedOut1);
    wrU8(rdram, padWork + 0x4B8u, savedVib);
    wrU32(rdram, kAddrSysState24, savedS24);

    ps3::pad::setVibration(1u, p2Small, p2Large);
}

// 1-down BGM preservation: never mute stage/boss BGM while one player is still alive (0x002CA718)
void ps3_coop_hook_sndDieDemoStart(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (ctx && g_coopActive.load(std::memory_order_relaxed) && !g_bothDeadTriggered &&
        (!g_dead[0] || !g_dead[1]))
    {
        ctx->pc = GPR_U32(ctx, 31);
        return;
    }
    origFn(rdram, ctx, runtime);
}

// P2 God Hand Unleash BGM parity: expose OR'd heatMode while cSnd::Main runs (0x002CA518)
void ps3_coop_hook_sndMain(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !ctx || !g_coopActive.load(std::memory_order_relaxed) || g_p2 == 0u ||
        !g_prof[1].heatValid || !validRange(kAddrHeatSys, 0x18u))
    {
        origFn(rdram, ctx, runtime);
        return;
    }
    const uint8_t savedMode = rdram[kAddrHeatSys + 0x10u];
    const uint8_t p2Mode    = g_prof[1].heatSysBytes[0x10u];
    if (p2Mode != 0u && savedMode == 0u) {
        rdram[kAddrHeatSys + 0x10u] = p2Mode;
        (void)runOrigSync(rdram, ctx, runtime, origFn);
        rdram[kAddrHeatSys + 0x10u] = savedMode;
        return;
    }
    origFn(rdram, ctx, runtime);
}

// Dual-listener 3D audio update: track both P1 & P2 listeners (and follow P2 while P1 is dead!) (0x002CC150)
void ps3_coop_hook_sndUpdateListener(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !ctx || !g_coopActive.load(std::memory_order_relaxed) || g_p2 == 0u || !g_p2CamReady ||
        isFullScreenEventActive(rdram) || !validRange(kAddrSndWork, 0x114u))
    {
        g_p2ListenerValid = false;
        origFn(rdram, ctx, runtime);
        return;
    }
    const uint32_t sndObj  = GPR_U32(ctx, 4);
    const uint32_t savedPl = rdU32(rdram, kAddrPlayerPtr);
    const uint32_t savedCam = rdU32(rdram, kAddrActiveCamPtr);

    // P1 dead & P2 alive: update the single active listener straight from P2 + P2's camera!
    if (g_dead[0] && !g_dead[1]) {
        g_p2ListenerValid = false;
        wrU32(rdram, kAddrPlayerPtr, g_p2);
        wrU32(rdram, kAddrActiveCamPtr, kP2CamGuestAddr);
        (void)runOrigSync(rdram, ctx, runtime, origFn);
        wrU32(rdram, kAddrPlayerPtr, savedPl);
        wrU32(rdram, kAddrActiveCamPtr, savedCam);
        return;
    }

    // P2 dead & P1 alive: pure P1 listener
    if (g_dead[1] && !g_dead[0]) {
        g_p2ListenerValid = false;
        origFn(rdram, ctx, runtime);
        return;
    }

    // Both alive: compute P1's listener first, snapshot it, then compute P2's listener & snapshot it!
    const bool ok1 = runOrigSync(rdram, ctx, runtime, origFn);
    if (!ok1) {
        g_p2ListenerValid = false;
        return;
    }
    std::memcpy(g_p1Listener, rdram + kAddrSndWork + 0xC0u, 0x50u);

    wrU32(rdram, kAddrPlayerPtr, g_p2);
    wrU32(rdram, kAddrActiveCamPtr, kP2CamGuestAddr);
    (void)callOrigIsolated(rdram, ctx, runtime, origFn, 0x002CC150u, sndObj);
    std::memcpy(g_p2Listener, rdram + kAddrSndWork + 0xC0u, 0x50u);
    g_p2ListenerValid = true;

    std::memcpy(rdram + kAddrSndWork + 0xC0u, g_p1Listener, 0x50u);
    wrU32(rdram, kAddrPlayerPtr, savedPl);
    wrU32(rdram, kAddrActiveCamPtr, savedCam);
}

static inline bool isCloserToP2Listener(const uint8_t *rdram, uint32_t posAddr) noexcept
{
    if (!g_p2ListenerValid || !validRange(posAddr, 12u))
        return false;
    const float sx = rdF32(rdram, posAddr + 0u);
    const float sy = rdF32(rdram, posAddr + 4u);
    const float sz = rdF32(rdram, posAddr + 8u);
    const float p1x = ps3::le_load_f32(g_p1Listener + 0u);
    const float p1y = ps3::le_load_f32(g_p1Listener + 4u);
    const float p1z = ps3::le_load_f32(g_p1Listener + 8u);
    const float p2x = ps3::le_load_f32(g_p2Listener + 0u);
    const float p2y = ps3::le_load_f32(g_p2Listener + 4u);
    const float p2z = ps3::le_load_f32(g_p2Listener + 8u);
    const float d1 = (sx - p1x) * (sx - p1x) + (sy - p1y) * (sy - p1y) + (sz - p1z) * (sz - p1z);
    const float d2 = (sx - p2x) * (sx - p2x) + (sy - p2y) * (sy - p2y) + (sz - p2z) * (sz - p2z);
    return d2 < d1;
}

// 3D SE wall occlusion & play with nearer P1/P2 listener (0x002CE588)
void ps3_coop_hook_sndSeVoicePlay(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !ctx || !g_p2ListenerValid) {
        origFn(rdram, ctx, runtime);
        return;
    }
    const uint32_t voice = GPR_U32(ctx, 4);
    if (validRange(voice, 0x50u) && (rdU32(rdram, voice + 0x18u) & 0x101u) != 0u &&
        isCloserToP2Listener(rdram, voice + 0x40u))
    {
        std::memcpy(rdram + kAddrSndWork + 0xC0u, g_p2Listener, 0x50u);
        (void)runOrigSync(rdram, ctx, runtime, origFn);
        std::memcpy(rdram + kAddrSndWork + 0xC0u, g_p1Listener, 0x50u);
        return;
    }
    origFn(rdram, ctx, runtime);
}

// 3D SE stereo pan & distance attenuation with nearer P1/P2 listener (0x002CF058)
void ps3_coop_hook_sndCalcPanDist(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !ctx || !g_p2ListenerValid) {
        origFn(rdram, ctx, runtime);
        return;
    }
    const uint32_t posAddr = GPR_U32(ctx, 5); // $a1 = sound world pos vec4*
    if (isCloserToP2Listener(rdram, posAddr)) {
        std::memcpy(rdram + kAddrSndWork + 0xC0u, g_p2Listener, 0x50u);
        (void)runOrigSync(rdram, ctx, runtime, origFn);
        std::memcpy(rdram + kAddrSndWork + 0xC0u, g_p1Listener, 0x50u);
        return;
    }
    origFn(rdram, ctx, runtime);
}

// Fighting Ring handicap parity & pre-ring backup (0x001EFA50)
void ps3_coop_hook_ringApplyRules(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !ctx || !g_coopActive.load(std::memory_order_relaxed) || g_p2 == 0u) {
        origFn(rdram, ctx, runtime);
        return;
    }
    const uint32_t rulePtr = GPR_U32(ctx, 4);
    // Snapshot P2 pre-ring stats so ending the Ring challenge restores P2 cleanly (anti-exploit!)
    if (!g_ringSavedP2.valid && g_prof[1].initialized) {
        g_ringSavedP2.valid     = true;
        g_ringSavedP2.vitalMax  = g_prof[1].vitalMax;
        g_ringSavedP2.vital     = g_prof[1].vital;
        std::memcpy(g_ringSavedP2.godItem, g_prof[1].godItem, sizeof(g_ringSavedP2.godItem));
        std::memcpy(g_ringSavedP2.heatSysBytes, g_prof[1].heatSysBytes, sizeof(g_ringSavedP2.heatSysBytes));
        g_ringSavedP2.heatValid = g_prof[1].heatValid;
    }
    // 1) Apply Ring handicap rules to P1
    bindFullContext(rdram, 0, true, false);
    const bool ok1 = runOrigSync(rdram, ctx, runtime, origFn);
    if (!ok1)
        return;
    captureProfileFromRam(rdram, 0, true);

    // 2) Apply identical Ring handicap rules to P2
    bindFullContext(rdram, 1, true, false);
    (void)callOrigIsolated(rdram, ctx, runtime, origFn, 0x001EFA50u, rulePtr);
    captureProfileFromRam(rdram, 1, true);

    bindFullContext(rdram, 0, true, false);
    resetTrackedUpgradeCaps();
    godhand::ps3::ttyLog("[GH-COOP][RING] Applied Fighting Ring handicap rules symmetrically to P1 & P2");
}

// Fighting Ring exit cleanup: restore P2 pre-ring HP/TP/Orbs cleanly (0x002C4A18)
void ps3_coop_hook_ringEndBattle(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (!rdram || !ctx || !g_coopActive.load(std::memory_order_relaxed)) {
        g_ringSavedP2.valid = false;
        origFn(rdram, ctx, runtime);
        return;
    }
    bindFullContext(rdram, 0, true, false);
    const bool ok = runOrigSync(rdram, ctx, runtime, origFn);
    if (!ok)
        return;
    captureProfileFromRam(rdram, 0, true);
    if (g_ringSavedP2.valid && g_prof[1].initialized) {
        g_prof[1].vitalMax = g_ringSavedP2.vitalMax;
        g_prof[1].vital    = g_ringSavedP2.vital;
        std::memcpy(g_prof[1].godItem, g_ringSavedP2.godItem, sizeof(g_prof[1].godItem));
        std::memcpy(g_prof[1].heatSysBytes, g_ringSavedP2.heatSysBytes, sizeof(g_prof[1].heatSysBytes));
        g_prof[1].heatValid = g_ringSavedP2.heatValid;
        if (g_p2 != 0u && validRange(g_p2, 0x550u) && !g_dead[1] && !g_dying[1]) {
            wrS16(rdram, g_p2 + 0x548u, static_cast<int16_t>(std::clamp<int32_t>(g_prof[1].vitalMax, 40, 32767)));
            wrS16(rdram, g_p2 + 0x54Au, static_cast<int16_t>(std::clamp<int32_t>(g_prof[1].vital, 1, g_prof[1].vitalMax)));
        }
        g_ringSavedP2.valid = false;
        godhand::ps3::ttyLog("[GH-COOP][RING] Restored P2 pre-ring HP/TP/Orbs on Ring exit");
    }
    resetTrackedUpgradeCaps();
}

// Item pickup attribution (0x001C20C8): latch exact player slot who picked up cOmItem
void ps3_coop_hook_itemSetPicked(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, Ps3CoopGuestFn origFn)
{
    if (rdram && ctx && g_coopActive.load(std::memory_order_relaxed) && g_p2 != 0u) {
        const uint32_t itemObj = GPR_U32(ctx, 4);
        const int slot = (rdU32(rdram, kAddrPlayerPtr) == g_p2) ? 1 : 0;
        recordRecentOwner(g_itemPickerTbl, kMaxItemPickers, g_itemPickerCursor, itemObj, slot, g_aiParityCounter);
    }
    origFn(rdram, ctx, runtime);
}

// Independent P2 MOT/SEQ Moveset Streaming (called before setMotionInfo_0x157568)
void ps3_coop_on_setMotionInfo_before(uint8_t *rdram, R5900Context *ctx) noexcept
{
    if (__builtin_expect(!rdram || !ctx, 0))
        return;
    const uint32_t obj = GPR_U32(ctx, 4);
    if (__builtin_expect(g_p2 == 0u || obj != g_p2 || !g_p2Moveset.valid || g_p2ActiveCostume == g_p1ActiveCostume, 1))
        return;

    uint32_t p1DatBase = rdU32(rdram, g_p2 + 0x304u);
    if (!validRange(p1DatBase, 0x100u))
        p1DatBase = rdU32(rdram, kAddrPlDatBufPtr);
    if (!ensureP1DatOffTable(rdram, p1DatBase))
        return;

    const uint32_t datEnd = p1DatBase + g_p1DatCacheSpan;
    const uint32_t motPtr = GPR_U32(ctx, 5);
    const uint32_t seqPtr = GPR_U32(ctx, 6);

    uint32_t newMotPtr = motPtr;
    int32_t  motSubIdx = -1;
    if (motPtr >= p1DatBase && motPtr < datEnd) {
        motSubIdx = lookupP1DatSubIdx(motPtr - p1DatBase);
        if (motSubIdx >= 0 && static_cast<size_t>(motSubIdx) < g_p2Moveset.subs.size()) {
            const PlDatSubEntry &e = g_p2Moveset.subs[static_cast<size_t>(motSubIdx)];
            if (e.len > 0u && e.len <= kP2MotSlotSize &&
                static_cast<uint64_t>(e.off) + static_cast<uint64_t>(e.len) <= g_p2Moveset.dat.size())
            {
                if (motSubIdx == g_p2StagedMotIdx) {
                    newMotPtr = (g_p2StagedMotSlot == 0u) ? kP2MotSlot0 : kP2MotSlot1;
                } else {
                    g_p2StagedMotSlot ^= 1u;
                    const uint32_t dstAddr = (g_p2StagedMotSlot == 0u) ? kP2MotSlot0 : kP2MotSlot1;
                    std::memcpy(rdram + dstAddr, g_p2Moveset.dat.data() + e.off, e.len);
                    g_p2StagedMotIdx = motSubIdx;
                    newMotPtr        = dstAddr;
                }
                SET_GPR_U32(ctx, 5, newMotPtr);
            }
        }
    }

    int32_t seqSubIdx = -1;
    if (seqPtr == motPtr) {
        // Handle pl02.dat aliasing where sub[539] (MOT) & sub[540] (SEQ) share an offset:
        // if P2's own archive has a real SEQ\0 at motSubIdx+1, stage that SEQ instead of passing MOT!
        if (motSubIdx >= 0 && static_cast<size_t>(motSubIdx + 1) < g_p2Moveset.subs.size() &&
            g_p2Moveset.subs[static_cast<size_t>(motSubIdx + 1)].type == 2u)
        {
            seqSubIdx = motSubIdx + 1;
        } else if (newMotPtr != motPtr) {
            SET_GPR_U32(ctx, 6, newMotPtr);
        }
    } else if (seqPtr >= p1DatBase && seqPtr < datEnd) {
        seqSubIdx = lookupP1DatSubIdx(seqPtr - p1DatBase);
    }

    if (seqSubIdx >= 0 && static_cast<size_t>(seqSubIdx) < g_p2Moveset.subs.size()) {
        const PlDatSubEntry &e = g_p2Moveset.subs[static_cast<size_t>(seqSubIdx)];
        if (e.len > 0u && e.len <= kP2SeqSlotSize &&
            static_cast<uint64_t>(e.off) + static_cast<uint64_t>(e.len) <= g_p2Moveset.dat.size())
        {
            uint32_t newSeqPtr = 0u;
            if (seqSubIdx == g_p2StagedSeqIdx) {
                newSeqPtr = (g_p2StagedSeqSlot == 0u) ? kP2SeqSlot0 : kP2SeqSlot1;
            } else {
                g_p2StagedSeqSlot ^= 1u;
                const uint32_t dstAddr = (g_p2StagedSeqSlot == 0u) ? kP2SeqSlot0 : kP2SeqSlot1;
                std::memcpy(rdram + dstAddr, g_p2Moveset.dat.data() + e.off, e.len);
                g_p2StagedSeqIdx = seqSubIdx;
                newSeqPtr        = dstAddr;
            }
            SET_GPR_U32(ctx, 6, newSeqPtr);
        }
    }
}

} // extern "C"
