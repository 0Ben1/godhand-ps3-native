// =============================================================================
// God Hand (SLUS-21503) PS3 3-Layer Stage 8-6 (r806.rel) Azel Heap 2 OOM Fix
// =============================================================================
// Ported from path-b/compat/StickmanMod.cpp (HookHeapShrink, HookHeapAllocSpill
// anti-fragmentation guard, and HookDvdReadAlloc OOM rescue) for big-endian
// Cell PPU reading/writing little-endian PS2 EE RDRAM.
// =============================================================================

#include "ps3_azel_fix.h"
#include "ps3_endian.h"
#include "ps3_godhand_hooks.h"

#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include "runtime/ee_scheduler.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

namespace
{
    // Verified SLUS-21503 EE RDRAM addresses & heap layout
    constexpr uint32_t kRdramSize         = 0x02000000u;
    constexpr uint32_t kSentinelRa        = 0x00100004u;

    constexpr uint32_t kAddrHeap0Struct   = 0x00754200u; // System heap
    constexpr uint32_t kAddrHeap1Struct   = 0x00754210u; // Audio / CRI ADX heap
    constexpr uint32_t kAddrHeap2Struct   = 0x00754220u; // Room / cDataManager heap (14.23 MiB)
    constexpr uint32_t kAddrHeap3Struct   = 0x00754230u; // UI / Pause / Shop heap

    constexpr uint32_t kHeap2Base         = 0x011C0000u;
    constexpr uint32_t kHeap2End          = 0x01FFB000u; // kHeap2Base + 0x00E3B000

    constexpr uint32_t kAddrHeapLockFlags = 0x00747A34u; // bit 0x00080000 = Capcom heap lock
    constexpr uint32_t kFnHeapAllocDirect = 0x002A9538u; // cHeap_allocFirstFit_0x2a9538

    // cHeap 0x20-byte node header layout in SLUS-21503 (all fields little-endian u32):
    //   +0x00 : ownerHeap (pointer to cHeap struct, e.g. 0x00754220)
    //   +0x04 : prevNode
    //   +0x08 : nextNode
    //   +0x0C : freeGap   (free bytes immediately following this node's allocated block)
    //   +0x10 : blockSize (total bytes including 0x20-byte header)
    constexpr uint32_t kHeapNodeHdrSize   = 0x20u;

    // Layer 1 thresholds: preserve full sector-aligned block size on large Heap 2 buffers
    constexpr uint32_t kShrinkMinBlockSz  = 0x40000u;    // >= 256 KiB
    constexpr uint32_t kShrinkMaxTrim     = 0x1000u;     // <= 4 KiB sector-tail trim

    // Layer 2 thresholds: keep tiny objects out of narrow pads after large non-tail blocks
    constexpr uint32_t kFragMaxSmallReq   = 0x200u;      // <= 512 B
    constexpr uint32_t kFragMinHugeBlock  = 0x80000u;    // >= 512 KiB
    constexpr uint32_t kFragMaxNarrowPad  = 0x1000u;     // < 4 KiB pad

    // Maximum cHeap list walk steps (guards against corrupt/cyclic lists)
    constexpr uint32_t kMaxHeapWalkNodes  = 4096u;

    std::atomic<Ps3AzelReadAfsFileFn> g_readAfsFileFn{nullptr};
    uint32_t g_shrinkSkipLogCount = 0u;
    uint32_t g_fragGuardLogCount  = 0u;
    uint32_t g_rescueHandleSeq    = 0u;

    static inline bool validRdram(uint32_t addr, uint32_t len) noexcept
    {
        return addr >= 0x00001000u && len <= kRdramSize && addr <= (kRdramSize - len);
    }

    static inline uint32_t rdU32(const uint8_t *rdram, uint32_t addr) noexcept
    {
        return validRdram(addr, 4u) ? ps3::le_load_u32(rdram + addr) : 0u;
    }

    static inline void wrU32(uint8_t *rdram, uint32_t addr, uint32_t val) noexcept
    {
        if (validRdram(addr, 4u))
            ps3::le_store_u32(rdram + addr, val);
    }

    // Synchronous nested guest call helper (mirrors ps3_coop.cpp runGuestUntilRa).
    static bool runGuestUntilRa(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                Ps3AzelGuestFn firstFn, uint32_t targetRa) noexcept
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
            if (!runtime->hasFunction(stepPc))
                return false;
            auto stepFn = runtime->lookupFunction(stepPc);
            if (!stepFn)
                return false;
            stepFn(rdram, ctx, runtime);
            if (ctx->pc == stepPc && !sched.transferPending() && !sched.nestedTimedOut() && !runtime->isStopRequested())
                ctx->pc = GPR_U32(ctx, 31);
            ++hops;
        }
        return ctx->pc == targetRa;
    }

    // Isolated guest call to cHeap_allocFirstFit (0x002A9538) preserving full R5900Context.
    static uint32_t callHeapAllocIsolated(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                          uint32_t heapStruct, uint32_t size, uint32_t align) noexcept
    {
        if (!rdram || !ctx || !runtime || !runtime->hasFunction(kFnHeapAllocDirect))
            return 0u;
        if (runtime->eeScheduler().transferPending() || runtime->isStopRequested())
            return 0u;

        auto allocFn = runtime->lookupFunction(kFnHeapAllocDirect);
        if (!allocFn)
            return 0u;

        alignas(16) R5900Context saved;
        std::memcpy(&saved, ctx, sizeof(R5900Context));

        const uint32_t sp = (GPR_U32(ctx, 29) - 0x40u) & ~0xFu;
        SET_GPR_U32(ctx, 29, sp);
        SET_GPR_U32(ctx, 4, heapStruct);
        SET_GPR_U32(ctx, 5, size);
        SET_GPR_U32(ctx, 6, align);
        SET_GPR_U32(ctx, 7, 0u);
        SET_GPR_U32(ctx, 31, kSentinelRa);
        ctx->pc            = kFnHeapAllocDirect;
        ctx->in_delay_slot = false;
        ctx->branch_pc     = 0u;

        const bool ok      = runGuestUntilRa(rdram, ctx, runtime, allocFn, kSentinelRa);
        const uint32_t ret = ok ? GPR_U32(ctx, 2) : 0u;

        std::memcpy(ctx, &saved, sizeof(R5900Context));
        return ret;
    }
} // namespace

void ps3_azel_set_read_afs_callback(Ps3AzelReadAfsFileFn fn) noexcept
{
    g_readAfsFileFn.store(fn, std::memory_order_release);
}

extern "C" void ps3_azel_inspect_heap_free(const uint8_t *rdram, uint32_t heapStruct,
                                           uint32_t *outNodes, uint32_t *outMaxFree,
                                           uint32_t *outTotalFree) noexcept
{
    uint32_t nodes = 0u;
    uint32_t maxFree = 0u;
    uint32_t totalFree = 0u;

    if (rdram && validRdram(heapStruct, 16u)) {
        uint32_t node = rdU32(rdram, heapStruct);
        for (uint32_t i = 0u; i < kMaxHeapWalkNodes && validRdram(node, kHeapNodeHdrSize); ++i) {
            const uint32_t gap  = rdU32(rdram, node + 0x0Cu);
            const uint32_t next = rdU32(rdram, node + 0x08u);
            ++nodes;
            if (gap > maxFree)
                maxFree = gap;
            totalFree += gap;
            if (next == 0u || next == node)
                break;
            node = next;
        }
    }

    if (outNodes)     *outNodes     = nodes;
    if (outMaxFree)   *outMaxFree   = maxFree;
    if (outTotalFree) *outTotalFree = totalFree;
}

// =============================================================================
// Layer 1: cHeap_shrink (0x002A9648) — Preserve sector-aligned large Heap 2 holes
// =============================================================================
extern "C" void ps3_azel_hook_heapShrink(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                         Ps3AzelGuestFn origFn)
{
    if (rdram && ctx) {
        const uint32_t heapPtr = GPR_U32(ctx, 4);
        const uint32_t ptr     = GPR_U32(ctx, 5);
        const uint32_t newSize = GPR_U32(ctx, 6);

        if (heapPtr == kAddrHeap2Struct &&
            ptr >= (kHeap2Base + kHeapNodeHdrSize) &&
            ptr < kHeap2End &&
            validRdram(ptr - kHeapNodeHdrSize, kHeapNodeHdrSize))
        {
            const uint32_t node   = ptr - kHeapNodeHdrSize;
            const uint32_t owner  = rdU32(rdram, node + 0x00u);
            const uint32_t oldBsz = rdU32(rdram, node + 0x10u);
            const uint32_t newBsz = newSize + kHeapNodeHdrSize;

            if (owner == kAddrHeap2Struct &&
                oldBsz >= kShrinkMinBlockSz &&
                oldBsz > newBsz &&
                (oldBsz - newBsz) <= kShrinkMaxTrim)
            {
                // Return `ptr` unchanged without shaving the <= 4 KiB DVD-sector tail.
                SET_GPR_U64(ctx, 2, static_cast<uint64_t>(ptr));
                ctx->pc = GPR_U32(ctx, 31);
                if (g_shrinkSkipLogCount < 16u) {
                    ++g_shrinkSkipLogCount;
                    godhand::ps3::ttyLog(
                        "[GH-AZEL][L1] Skip Heap2 sector-tail shrink ptr=0x%08X old=0x%X new=0x%X (saved=%u B)",
                        ptr, oldBsz, newBsz, oldBsz - newBsz);
                }
                return;
            }
        }
    }

    origFn(rdram, ctx, runtime);
}

// =============================================================================
// Layer 2: Anti-Fragmentation Guard (called from 0x002A9538 Heap 2 alloc hook)
// =============================================================================
extern "C" uint8_t ps3_azel_should_spill_small_heap2_alloc(const uint8_t *rdram,
                                                           uint32_t reqSize,
                                                           uint32_t reqAlign) noexcept
{
    if (!rdram || reqSize == 0u || reqSize > kFragMaxSmallReq)
        return 0u;
    if (!validRdram(kAddrHeap2Struct, 16u))
        return 0u;
    // Honor Capcom's intentional heap lock bit (0x00080000).
    if ((rdU32(rdram, kAddrHeapLockFlags) & 0x00080000u) != 0u)
        return 0u;

    uint32_t node = rdU32(rdram, kAddrHeap2Struct);
    const uint32_t effAlign =
        (reqAlign >= 4u && (reqAlign & (reqAlign - 1u)) == 0u) ? reqAlign : 16u;
    const uint32_t mask = ~(effAlign - 1u);

    for (uint32_t i = 0u; i < kMaxHeapWalkNodes && validRdram(node, kHeapNodeHdrSize); ++i) {
        const uint32_t gap  = rdU32(rdram, node + 0x0Cu);
        const uint32_t bsz  = rdU32(rdram, node + 0x10u);
        const uint32_t next = rdU32(rdram, node + 0x08u);

        if (gap >= reqSize + kHeapNodeHdrSize) {
            const uint32_t end       = node + bsz;
            const uint32_t userPtr   = (end + (kHeapNodeHdrSize - 1u) + effAlign) & mask;
            const uint32_t newNode   = userPtr - kHeapNodeHdrSize;
            const uint32_t totalNeed = (reqSize + kHeapNodeHdrSize) + (newNode - end);
            if (gap >= totalNeed) {
                // First-fit lands here: block it if it wedges into a narrow (< 4 KiB)
                // alignment pad immediately after a large (>= 512 KiB) non-tail block!
                if (next != 0u && bsz >= kFragMinHugeBlock && gap < kFragMaxNarrowPad) {
                    if (g_fragGuardLogCount < 24u) {
                        ++g_fragGuardLogCount;
                        godhand::ps3::ttyLog(
                            "[GH-AZEL][L2] Spill tiny Heap2 alloc sz=%u align=%u off huge-block pad (node=0x%08X bsz=0x%X gap=0x%X)",
                            reqSize, reqAlign, node, bsz, gap);
                    }
                    return 1u;
                }
                return 0u;
            }
        }
        if (next == 0u || next == node)
            break;
        node = next;
    }
    return 0u;
}

extern "C" uint32_t ps3_azel_pick_spill_heap(const uint8_t *rdram, uint32_t reqSize,
                                             uint32_t reqAlign, uint8_t isOomFallback) noexcept
{
    if (!rdram || reqSize == 0u)
        return 0u;

    const uint32_t alignPad = (reqAlign > 16u && reqAlign <= 0x4000u) ? reqAlign : 16u;
    const uint32_t needGap  = reqSize + kHeapNodeHdrSize + alignPad;

    struct Cand {
        uint32_t heap;
        uint32_t reserve;
        uint32_t maxReq;
    };

    // Proactive spill MUST NEVER target Heap 3 (0x00754230)!
    // Heap 3 is the transient SubScr/Pause/Techniques/Shop UI heap and is bulk-wiped
    // (func_00161590 -> func_002A94F0(0x00754230)) every time the player exits Techniques/
    // God Reel/Shop! Spilling live Heap 2 objects (such as cCollisionSolidUnit nodes from
    // cCollisionSolidManage::CreateUnit 0x001346F8) into Heap 3 causes SubScr UI allocations
    // to overwrite their linked-list `next` pointers (+0x10), creating cycles in
    // cCollisionSolidManage::ChkHit (0x001348E8 -> 0x00134B20 / 0x00135250) and tanking the
    // game to 1.5 FPS inside and after Techniques!
    // Proactive spill therefore uses ONLY persistent heaps (Heap 1 with 512 KiB CRI ADX
    // headroom, then Heap 0). OOM fallback keeps Heap 1 -> Heap 0 first and only touches
    // Heap 3 as a last-resort emergency when Heap 2/1/0 are all exhausted.
    const Cand proactiveCands[2] = {
        {kAddrHeap1Struct, 0x80000u, 0xB0000u},
        {kAddrHeap0Struct, 0x01000u, 0x10000u},
    };
    const Cand oomCands[3] = {
        {kAddrHeap1Struct, 0x80000u, 0xFFFFFFu},
        {kAddrHeap0Struct, 0x00200u, 0xFFFFFFu},
        {kAddrHeap3Struct, 0x00100u, 0xFFFFFFu},
    };
    const Cand *cands = isOomFallback ? oomCands : proactiveCands;
    const int   nCand = isOomFallback ? 3 : 2;

    for (int i = 0; i < nCand; ++i) {
        if (reqSize > cands[i].maxReq)
            continue;
        if (rdU32(rdram, cands[i].heap) == 0u)
            continue;
        uint32_t n = 0u, maxFree = 0u, totFree = 0u;
        ps3_azel_inspect_heap_free(rdram, cands[i].heap, &n, &maxFree, &totFree);
        if (maxFree >= needGap + cands[i].reserve)
            return cands[i].heap;
    }
    return 0u;
}

// =============================================================================
// Layer 3: cDvd_ReadAlloc (0x00200CB0) — Exact-size _DATA.AFS OOM Rescue
// =============================================================================
extern "C" uint8_t ps3_azel_hook_dvdReadAlloc_oom(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                                  uint32_t pathPtr, uint32_t outPtrAddr, uint32_t heapPtr,
                                                  uint32_t customHandle, uint32_t customBytes,
                                                  uint32_t seekSectors, uint32_t entryRa) noexcept
{
    if (!rdram || !ctx || !runtime)
        return 0u;
    if (ctx->pc != entryRa || GPR_U32(ctx, 2) != 0u)
        return 0u;
    if (heapPtr != kAddrHeap2Struct || customBytes != 0u || seekSectors != 0u)
        return 0u;
    if (!validRdram(pathPtr, 1u) || !validRdram(outPtrAddr, 4u))
        return 0u;

    char pathBuf[128] = {};
    {
        size_t n = 0u;
        while (n + 1u < sizeof(pathBuf) && validRdram(pathPtr + static_cast<uint32_t>(n), 1u)) {
            const char ch = static_cast<char>(rdram[pathPtr + n]);
            pathBuf[n] = ch;
            if (ch == '\0')
                break;
            ++n;
        }
        pathBuf[sizeof(pathBuf) - 1u] = '\0';
    }
    if (pathBuf[0] == '\0')
        return 0u;

    // Diagnostic dump of Heap 2 free state when OOM triggers
    {
        uint32_t n2 = 0u, m2 = 0u, t2 = 0u;
        ps3_azel_inspect_heap_free(rdram, kAddrHeap2Struct, &n2, &m2, &t2);
        godhand::ps3::ttyLog(
            "[GH-AZEL][L3] cDvd_ReadAlloc(\"%s\", heap=0x%08X) OOM (h2Nodes=%u h2Max=%u h2Tot=%u)",
            pathBuf, heapPtr, n2, m2, t2);
        godhand::ps3::flushTtyLogs();
    }

    const Ps3AzelReadAfsFileFn readFn = g_readAfsFileFn.load(std::memory_order_acquire);
    if (!readFn) {
        godhand::ps3::ttyLog("[GH-AZEL][L3] WARN: no _DATA.AFS reader callback registered for \"%s\"", pathBuf);
        godhand::ps3::flushTtyLogs();
        return 0u;
    }

    std::vector<uint8_t> blob;
    if (!readFn(pathBuf, blob) || blob.empty()) {
        godhand::ps3::ttyLog("[GH-AZEL][L3] WARN: _DATA.AFS lookup failed for \"%s\"", pathBuf);
        godhand::ps3::flushTtyLogs();
        return 0u;
    }

    const uint32_t exactSize = static_cast<uint32_t>(blob.size());
    uint32_t buf = 0u;
    static constexpr uint32_t kAligns[3] = {0x80u, 0x40u, 0x10u};
    for (uint32_t al : kAligns) {
        const uint32_t p = callHeapAllocIsolated(rdram, ctx, runtime, heapPtr, exactSize, al);
        if (p != 0u && validRdram(p, exactSize)) {
            buf = p;
            break;
        }
    }

    if (buf == 0u) {
        godhand::ps3::ttyLog("[GH-AZEL][L3] FAILED exact alloc (%u B) for \"%s\"", exactSize, pathBuf);
        godhand::ps3::flushTtyLogs();
        return 0u;
    }

    std::memcpy(rdram + buf, blob.data(), exactSize);
    wrU32(rdram, outPtrAddr, buf);

    // Return a synthetic non-zero handle; cDvd_Check (0x00201098) searches its active
    // job queue, finds no entry matching 0x7FFFxxxx, and immediately returns 0 (DONE).
    g_rescueHandleSeq = (g_rescueHandleSeq % 0xFFFEu) + 1u;
    const uint32_t handle = (customHandle != 0u) ? customHandle : (0x7FFF0000u | g_rescueHandleSeq);
    SET_GPR_U64(ctx, 2, static_cast<uint64_t>(handle));
    ctx->pc = entryRa;

    godhand::ps3::ttyLog(
        "[GH-AZEL][L3] RESCUED \"%s\" directly from _DATA.AFS -> ptr=0x%08X sz=%u B (handle=0x%08X)",
        pathBuf, buf, exactSize, handle);
    godhand::ps3::flushTtyLogs();
    return 1u;
}

extern "C" void ps3_azel_hook_dvdReadAlloc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
                                           Ps3AzelGuestFn origFn)
{
    if (!rdram || !ctx || !runtime) {
        origFn(rdram, ctx, runtime);
        return;
    }

    const uint32_t pathPtr      = GPR_U32(ctx, 5);  // $a1
    const uint32_t outPtrAddr   = GPR_U32(ctx, 6);  // $a2
    const uint32_t heapPtr      = GPR_U32(ctx, 7);  // $a3
    const uint32_t customHandle = GPR_U32(ctx, 8);  // $t0
    const uint32_t customBytes  = GPR_U32(ctx, 9);  // $t1
    const uint32_t seekSectors  = GPR_U32(ctx, 10); // $t2
    const uint32_t entryRa      = GPR_U32(ctx, 31); // $ra

    // Fast path: non-Heap-2 or partial/seek reads pass straight through with zero sync overhead.
    if (heapPtr != kAddrHeap2Struct || customBytes != 0u || seekSectors != 0u) {
        origFn(rdram, ctx, runtime);
        return;
    }

    if (!runGuestUntilRa(rdram, ctx, runtime, origFn, entryRa))
        return;

    if (__builtin_expect(GPR_U32(ctx, 2) == 0u, 0)) {
        (void)ps3_azel_hook_dvdReadAlloc_oom(rdram, ctx, runtime,
                                             pathPtr, outPtrAddr, heapPtr,
                                             customHandle, customBytes, seekSectors,
                                             entryRa);
    }
}
