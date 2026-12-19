#pragma once

// God Hand Premium Mod runtime asset pack + ELF patch module for PS3 (Cell PPU big-endian safe).
//
// Responsibilities:
//   1. Mounts `USRDIR/mods/gh_premium_afs.pack` (GHMP v1, all header/table fields explicitly
//      little-endian decoded for Cell PPU big-endian safety).
//   2. Provides a seamless ISO byte-range overlay (`ps3_premium_mod_overlay_iso_read`) intended
//      to be called right after `PS2CdImage::readUnlocked()` reads from the retail ISO:
//        - Intercepts the `_DATA.AFS` TOC header (updating modified entry sizes).
//        - Intercepts every read overlapping any of the 76 modified `_DATA.AFS` entries
//          (including `bgm00.afs` sub-AFS TOC + modified ADX tracks 10 & 16).
//        - Works identically for `sceCdRead`, `cDvd_ReadAlloc`, ADX streaming, and host-cached
//          costume loaders with zero ISO modification.
//   3. Applies the 82 modified `.data` technique damage bytes (`0x003BC914..0x003BD054`) to EE
//      RDRAM immediately after `SLUS_215.03` loads (`ps3_premium_mod_apply_elf_data_patches`).
//   4. Intercepts the 103 modified `.text` hit-reaction `addiu` immediates via around-hooks on
//      `0x0010A408` and `0x0010A420` keyed by exact MIPS `$ra` return address (all 103 call
//      sites have unique `$ra` values — zero collisions, zero recompiled `.cpp` edits needed!).

#include <cstddef>
#include <cstdint>

struct R5900Context;
class PS2Runtime;

using Ps3PremiumModGuestFn = void (*)(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

struct Ps3PremiumModElfDataPatch
{
    uint32_t eeAddr;
    uint8_t  vanillaByte;
    uint8_t  modByte;
};

struct Ps3PremiumModHitReactionPatch
{
    uint32_t returnAddress; // $ra at entry to 0x0010A408 / 0x0010A420 (strictly sorted, unique)
    uint32_t instrPc;       // Original MIPS PC of the patched `addiu` instruction
    uint32_t targetFn;      // 0x0010A408 or 0x0010A420
    uint8_t  gprReg;        // 6 ($a2) or 7 ($a3)
    uint16_t vanillaImm;    // Original immediate in retail SLUS_215.03
    uint16_t modImm;        // Modded immediate in Premium Mod SLUS_215.03
};

struct Ps3PremiumModStats
{
    bool     packLoaded;
    bool     enabled;
    uint32_t packRangeCount;
    uint32_t logicalAfsCount;
    uint64_t totalPayloadBytes;
    uint64_t overlayHitCount;
    uint64_t overlayBytesServed;
    uint32_t elfDataPatchesApplied;
    uint64_t hitReactionOverrides;
};

#ifdef __cplusplus
extern "C" {
#endif

// Initializes and mounts `gh_premium_afs.pack`.
// If `explicitPackPath` is non-null and readable, opens that path; otherwise searches:
//   1) /dev_hdd0/game/GHPORT001/USRDIR/mods/gh_premium_afs.pack
//   2) /app_home/mods/gh_premium_afs.pack
//   3) /dev_usb000/gh_premium_afs.pack
// Returns 1 if mounted and enabled, 0 if pack not found (vanilla fallback).
uint8_t ps3_premium_mod_init(const char *explicitPackPath) noexcept;

// Cleanly closes the pack file handle.
void ps3_premium_mod_shutdown(void) noexcept;

// Query / toggle runtime activation (0 = vanilla passthrough, 1 = Premium Mod active).
uint8_t ps3_premium_mod_is_enabled(void) noexcept;
void    ps3_premium_mod_set_enabled(uint8_t enabled) noexcept;

// Overlays any modified bytes from `gh_premium_afs.pack` onto `dst` for an ISO byte read
// covering `[isoOffset, isoOffset + len)`.
// Call this immediately AFTER reading vanilla bytes into `dst` from the retail ISO.
// Thread-safe (internal mutex around pack fseeko/fread).
// Returns 1 if at least one byte was overlaid, 0 if untouched (or disabled/unloaded).
uint8_t ps3_premium_mod_overlay_iso_read(uint64_t isoOffset, void *dst, size_t len) noexcept;

// Applies all 82 modified `.data` technique damage table bytes (`0x003BC914..0x003BD054`)
// into EE RDRAM. Call once after `SLUS_215.03` is loaded into `rdram`.
// If `enabled == 0`, does nothing. Returns number of bytes patched (82 when active, 0 otherwise).
uint32_t ps3_premium_mod_apply_elf_data_patches(uint8_t *rdram) noexcept;

// Reverts the 82 `.data` bytes back to vanilla retail values (useful for live toggling).
uint32_t ps3_premium_mod_revert_elf_data_patches(uint8_t *rdram) noexcept;

// Around-hooks for `0x0010A408` (Obj0000_Set_Fields_1668_1660_1670_1678_1680_10A408) and
// `0x0010A420` (Obj0000_Set_Fields_166C_1664_1674_167C_Short_1682_10A420).
// Checks `$ra` against the sorted 103-entry table via binary search; if matched (and enabled),
// overrides `$a2` (reg 6) or `$a3` (reg 7) to the modded immediate before invoking `origFn`.
void ps3_premium_mod_hook_set_hit_reaction_a(uint8_t *rdram, R5900Context *ctx,
                                             PS2Runtime *runtime,
                                             Ps3PremiumModGuestFn origFn) noexcept;
void ps3_premium_mod_hook_set_hit_reaction_b(uint8_t *rdram, R5900Context *ctx,
                                             PS2Runtime *runtime,
                                             Ps3PremiumModGuestFn origFn) noexcept;

// Direct lookup helper for Phase 2 or tooling (returns nullptr if `$ra` is not patched).
const Ps3PremiumModHitReactionPatch *ps3_premium_mod_find_hit_reaction_patch(uint32_t returnAddress) noexcept;

// Read-only accessors to the static patch tables.
const Ps3PremiumModElfDataPatch     *ps3_premium_mod_get_elf_data_table(size_t *outCount) noexcept;
const Ps3PremiumModHitReactionPatch *ps3_premium_mod_get_hit_reaction_table(size_t *outCount) noexcept;

// Snapshot runtime counters for diagnostics / heartbeat logs.
void ps3_premium_mod_get_stats(Ps3PremiumModStats *outStats) noexcept;

#ifdef __cplusplus
}
#endif
