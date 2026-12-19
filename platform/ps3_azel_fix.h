#pragma once

// =============================================================================
// God Hand (SLUS-21503) PS3 3-Layer Stage 8-6 (r806.rel) Azel Heap 2 OOM Fix
// =============================================================================
// Big-endian Cell PPU port of the proven 3-layer Stage 8-6 Heap 2 stability fix:
//
//   Layer 1 — ps3_azel_hook_heapShrink (around-wrap on cHeap_shrink 0x002A9648):
//     Skips cDvd's <= 4 KiB DVD-sector-tail shrink on large (>= 256 KiB) Heap 2
//     buffers (e.g. em/em56.dat 0x444800 -> 0x444680) so unloading and reloading
//     a boss/enemy archive across cutscenes retains its full sector-aligned hole.
//
//   Layer 2 — ps3_azel_should_spill_small_heap2_alloc (called in Heap 2 alloc
//             hook at 0x002A9538 before calling origFn):
//     Anti-fragmentation guard that detects when a tiny (<= 512 B) Heap 2
//     allocation would first-fit into a narrow (< 4 KiB) alignment pad right
//     after a large (>= 512 KiB) non-tail block (e.g. the 0x60-byte pad between
//     em/em56.dat and em/em20.dat in r806.rel), signaling the caller to spill it
//     to Heap 3 / Heap 1 / Heap 0 so adjacent archives coalesce cleanly.
//
//   Layer 3 — ps3_azel_hook_dvdReadAlloc_oom (called when cDvd_ReadAlloc at
//             0x00200CB0 returns 0 on a whole-file Heap 2 read):
//     Reads the exact unpadded file bytes from _DATA.AFS via a caller-provided
//     callback (routing through PS2CdImage + ps3_premium_mod overrides),
//     allocates exact fileSize in Heap 2 (align 0x80 -> 0x40 -> 0x10), copies
//     into EE RDRAM, writes *outPtr (LE), and returns a synthetic completed
//     handle (0x7FFF0001+) that cDvd_Check (0x00201098) naturally reports as 0
//     (DONE).
//
// Endianness invariant:
//   All EE RDRAM accesses go through ps3::le_load_u32 / ps3::le_store_u32
//   (big-endian Cell PPU host <-> little-endian PS2 RDRAM).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <vector>

struct R5900Context;
class PS2Runtime;

using Ps3AzelGuestFn = void (*)(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);

// Callback used by Layer 3 OOM rescue to read an exact unpadded file from
// _DATA.AFS (including any active ps3_premium_mod overrides).
// `afsPath` is the guest path string passed to cDvd_ReadAlloc (e.g. "em/em56.dat").
// Returns true and populates `outBytes` on success.
using Ps3AzelReadAfsFileFn = bool (*)(const char *afsPath, std::vector<uint8_t> &outBytes);

// Register the _DATA.AFS reader callback (called once at startup after disc &
// ps3_premium_mod initialization).
void ps3_azel_set_read_afs_callback(Ps3AzelReadAfsFileFn fn) noexcept;

extern "C" {
// Layer 1: Around-wrap for cHeap_shrink (0x002A9648).
// Register in tools/optimize_ee_codegen.py COOP_AROUND_WRAPS:
//   0x002A9648: "ps3_azel_hook_heapShrink"
void ps3_azel_hook_heapShrink(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                              Ps3AzelGuestFn origFn);

// Layer 2: Anti-fragmentation predicate for Heap 2 (0x00754220) allocations
// inside ps3_coop_hook_heapAlloc (0x002A9538).
// Returns 1 if `size <= 512` would first-fit into a `< 4 KiB` pad immediately
// after a `>= 512 KiB` non-tail Heap 2 block (meaning caller should spill this
// allocation to Heap 3 / Heap 1 / Heap 0 instead of placing it in Heap 2).
uint8_t ps3_azel_should_spill_small_heap2_alloc(const uint8_t *rdram,
                                                uint32_t reqSize,
                                                uint32_t reqAlign) noexcept;

// Layer 2 helper: Inspect a PS2 cHeap free list (max contiguous free block,
// total free bytes, node count) using endian-safe reads.
void ps3_azel_inspect_heap_free(const uint8_t *rdram, uint32_t heapStruct,
                                uint32_t *outNodes, uint32_t *outMaxFree,
                                uint32_t *outTotalFree) noexcept;

// Layer 2 helper: Choose a safe spill target heap (Heap 3 -> Heap 1 -> Heap 0)
// respecting per-heap headroom reserves (Pause/Shop UI on Heap 3, CRI ADX
// audio on Heap 1, system on Heap 0). Returns 0 if no spill heap has headroom.
uint32_t ps3_azel_pick_spill_heap(const uint8_t *rdram, uint32_t reqSize,
                                  uint32_t reqAlign, uint8_t isOomFallback) noexcept;

// Layer 3: OOM rescue for cDvd_ReadAlloc (0x00200CB0).
// Call after orig cDvd_ReadAlloc returns with v0 == 0 on a whole-file Heap 2
// read, passing the entry-captured arguments (`pathPtr`=$a1, `outPtrAddr`=$a2,
// `heapPtr`=$a3, `customHandle`=$t0, `customBytes`=$t1, `seekSectors`=$t2,
// `entryRa`=$ra) and the raw unhooked cHeap_allocFirstFit (0x002A9538) or
// runtime->lookupFunction(0x002A9538) to allocate exact fileSize in Heap 2.
// Returns 1 if rescued (writes *outPtrAddr, sets $v0=handle, ctx->pc=entryRa),
// 0 if not applicable or rescue failed.
uint8_t ps3_azel_hook_dvdReadAlloc_oom(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                       uint32_t pathPtr, uint32_t outPtrAddr, uint32_t heapPtr,
                                       uint32_t customHandle, uint32_t customBytes,
                                       uint32_t seekSectors, uint32_t entryRa) noexcept;

// Optional around-wrap entry point for cDvd_ReadAlloc (0x00200CB0) if wired
// via COOP_AROUND_WRAPS or FunctionHooks::replace instead of inline call.
// Calls `origFn` synchronously; if it returns v0 == 0 on Heap 2, runs Layer 3.
void ps3_azel_hook_dvdReadAlloc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                Ps3AzelGuestFn origFn);
}
