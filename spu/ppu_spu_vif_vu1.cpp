// Cell PPU Host Manager & Concurrent Output Ring Consumer for SPE 0 VIF1/VU1 Offload.

#include "ppu_spu_vif_vu1.h"
#include "spu_vif_vu1_shared.h"

#include "ps2_endian.h"
#include "ps3_audio.h"
#include "ps3_vsync.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/ps2_async_vif.h"
#include "runtime/ps2_memory.h"
#include "runtime/ps2_vu1.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wregister"
#include <lv2/spu.h>
#include <sys/spu.h>
#include <sys/systime.h>
#include <sys/thread.h>
#pragma GCC diagnostic pop
#endif

struct Ps2Vif1Slice
{
    const uint8_t *data;
    uint32_t size;
};

void ps2xProcessVif1Slices(PS2Memory &memory, const Ps2Vif1Slice *slices, size_t sliceCount);
void ps2xGsSetNextDirectRsxTailPair(const Vu1DirectVert *pair) noexcept;
void ps2xGsFlushDeferredRingRefs(void *gsPtr) noexcept;

namespace ps2x::iop::detail
{
    extern std::atomic<bool> g_ps2xIopWorkerBusy;
}

// Minimal C-linkage hooks in ps2_vu1_core.cpp, ps2_vif1_interpreter.cpp, ps2_runtime.cpp.
extern "C"
{
    struct Ps3SpuVu1Binding
    {
        VU1Interpreter *vu1;
        GS *gs;
        int8_t lowOvrSlot;
        int8_t highOvrSlot;
        uint32_t lowLen;
        uint32_t highLen;
    };

    uint32_t g_ps3SpuVu1DataDirty = 1u;

    extern uint64_t g_ps2Vu1XgkickFastTicks;
    extern uint64_t g_ps2Vu1LastKickEndTb;

    bool ps2xVu1QuerySpuBinding(PS2Memory *memory, Ps3SpuVu1Binding *out) noexcept;
    void ps2xVu1RefreshOvrSlotsForSpu(PS2Memory *memory,
                                      int8_t *outLowSlot, uint32_t *outLowLen,
                                      int8_t *outHighSlot, uint32_t *outHighLen) noexcept;
    void ps2xVu1CommitSpuState(PS2Memory *memory,
                               uint64_t waitPlusXgTicks,
                               const uint64_t slotCalls[4],
                               const uint64_t slotTicks[4],
                               bool syncCycleNow) noexcept;
    void ps2xVu1SyncPostFastKickVpuStat(PS2Memory *memory) noexcept;

    void ps2xVif1ExecuteMpgFromSpu(PS2Memory *mem, uint16_t imm, uint8_t num, const uint8_t *payload) noexcept;
    void ps2xVif1ExecuteDirectFromSpu(PS2Memory *mem, uint8_t opcode, uint32_t qwCount, const uint8_t *payload) noexcept;
    void ps2xVif1AddProfNsFromSpu(uint64_t ns) noexcept;
    void ps2xVif1InvalidateMaskCache(void) noexcept;

    void    *ps3RsxGetSpuVtxRing(uint32_t *outCapVerts);
    uint32_t ps3RsxQueryRetiredSpuVtxTail(uint32_t curPpuVtxTail);
    void     ps3RsxForceFlushSpuVtxFence(void);

#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
    // Embedded SPU ELF binary assembled via bin2s -a 64 + ppu-as from spu_vif_vu1_worker.elf.
    extern const uint8_t spu_vif_vu1_worker_elf[];
    extern const uint32_t spu_vif_vu1_worker_elf_size;
#endif
}

// Verify ABI match between SpuDirectVert and Vu1DirectVert on PPU.
static_assert(sizeof(ps3::spu::SpuDirectVert) == sizeof(Vu1DirectVert), "SpuDirectVert size mismatch");
static_assert(alignof(ps3::spu::SpuDirectVert) == alignof(Vu1DirectVert), "SpuDirectVert align mismatch");
static_assert(offsetof(ps3::spu::SpuDirectVert, x) == offsetof(Vu1DirectVert, x));
static_assert(offsetof(ps3::spu::SpuDirectVert, y) == offsetof(Vu1DirectVert, y));
static_assert(offsetof(ps3::spu::SpuDirectVert, z) == offsetof(Vu1DirectVert, z));
static_assert(offsetof(ps3::spu::SpuDirectVert, q) == offsetof(Vu1DirectVert, q));
static_assert(offsetof(ps3::spu::SpuDirectVert, s) == offsetof(Vu1DirectVert, s));
static_assert(offsetof(ps3::spu::SpuDirectVert, t) == offsetof(Vu1DirectVert, t));
static_assert(offsetof(ps3::spu::SpuDirectVert, r) == offsetof(Vu1DirectVert, r));
static_assert(offsetof(ps3::spu::SpuDirectVert, g) == offsetof(Vu1DirectVert, g));
static_assert(offsetof(ps3::spu::SpuDirectVert, b) == offsetof(Vu1DirectVert, b));
static_assert(offsetof(ps3::spu::SpuDirectVert, a) == offsetof(Vu1DirectVert, a));
static_assert(offsetof(ps3::spu::SpuDirectVert, fog) == offsetof(Vu1DirectVert, fog));
static_assert(offsetof(ps3::spu::SpuDirectVert, adc) == offsetof(Vu1DirectVert, adc));

namespace
{
    using namespace ps3::spu;

    static inline __attribute__((always_inline)) uint64_t readPpuTb() noexcept
    {
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
        uint64_t tb = 0u;
        asm volatile("mftb %0" : "=r"(tb));
        return tb;
#else
        return ps3::vsync::monotonicNs();
#endif
    }

    static inline __attribute__((always_inline)) void ppuLwsync() noexcept
    {
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
        asm volatile("lwsync" ::: "memory");
#else
        __sync_synchronize();
#endif
    }

    static inline __attribute__((always_inline)) void ppuSmtLowPrio() noexcept
    {
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
        asm volatile("or 1,1,1" ::: "memory");
#endif
    }

    static inline __attribute__((always_inline)) void ppuSmtMedPrio() noexcept
    {
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
        asm volatile("or 2,2,2" ::: "memory");
#endif
    }

    static inline void copyVifToSpu(const VIFRegisters &src, SpuVifRegs &dst) noexcept
    {
        dst.stat  = src.stat;
        dst.fbrst = src.fbrst;
        dst.err   = src.err;
        dst.mark  = src.mark;
        dst.cycle = src.cycle;
        dst.mode  = src.mode;
        dst.num   = src.num;
        dst.mask  = src.mask;
        dst.code  = src.code;
        dst.itops = src.itops;
        dst.base  = src.base;
        dst.ofst  = src.ofst;
        dst.tops  = src.tops;
        dst.itop  = src.itop;
        dst.top   = src.top;
        dst.pad0  = 0u;
        dst.row[0] = src.row[0];
        dst.row[1] = src.row[1];
        dst.row[2] = src.row[2];
        dst.row[3] = src.row[3];
        dst.col[0] = src.col[0];
        dst.col[1] = src.col[1];
        dst.col[2] = src.col[2];
        dst.col[3] = src.col[3];
    }

    static inline void copyVifFromSpu(const SpuVifRegs &src, VIFRegisters &dst) noexcept
    {
        dst.stat  = src.stat;
        dst.fbrst = src.fbrst;
        dst.err   = src.err;
        dst.mark  = src.mark;
        dst.cycle = src.cycle;
        dst.mode  = src.mode;
        dst.num   = src.num;
        dst.mask  = src.mask;
        dst.code  = src.code;
        dst.itops = src.itops;
        dst.base  = src.base;
        dst.ofst  = src.ofst;
        dst.tops  = src.tops;
        dst.itop  = src.itop;
        dst.top   = src.top;
        dst.row[0] = src.row[0];
        dst.row[1] = src.row[1];
        dst.row[2] = src.row[2];
        dst.row[3] = src.row[3];
        dst.col[0] = src.col[0];
        dst.col[1] = src.col[1];
        dst.col[2] = src.col[2];
        dst.col[3] = src.col[3];
    }

    static inline void copyVu1ToSpu(const VU1State &src, SpuVu1Regs &dst) noexcept
    {
        std::memcpy(dst.vf, src.vf, sizeof(dst.vf));
        std::memcpy(dst.vi, src.vi, sizeof(dst.vi));
        std::memcpy(dst.acc, src.acc, sizeof(dst.acc));
        dst.q      = src.q;
        dst.p      = src.p;
        dst.i      = src.i;
        dst.r      = src.r;
        dst.pc     = src.pc;
        dst.mac    = src.mac;
        dst.clip   = src.clip;
        dst.status = src.status;
        dst.top    = src.top;
        dst.itop   = src.itop;
        dst.cycles = src.cycles;
    }

    static inline void copyVu1FromSpu(const SpuVu1Regs &src, VU1State &dst) noexcept
    {
        std::memcpy(dst.vf, src.vf, sizeof(dst.vf));
        std::memcpy(dst.vi, src.vi, sizeof(dst.vi));
        std::memcpy(dst.acc, src.acc, sizeof(dst.acc));
        dst.q      = src.q;
        dst.p      = src.p;
        dst.i      = src.i;
        dst.r      = src.r;
        dst.pc     = src.pc;
        dst.mac    = src.mac;
        dst.clip   = src.clip;
        dst.status = src.status;
        dst.top    = src.top;
        dst.itop   = src.itop;
        dst.cycles = src.cycles;
    }

    // Cold bit-exact PACKED STQ/RGBAQ/XYZF2 GIF fallback if GS::trySubmitDirectVu1Strip declines.
    // Materializes into a local PPU buffer without clobbering PS2Memory::m_vu1Data.
    [[gnu::noinline, gnu::cold]]
    static void fallbackEmitGifPackedFromDirectPpu(
        uint64_t tagLo, uint64_t tagHi,
        const Vu1DirectVert *verts, uint32_t vertCount,
        GS &gs, PS2Memory &mem, uint64_t &ioXgTicks) noexcept
    {
        alignas(16) static uint8_t s_packBuf[16u + 256u * 48u];
        const uint32_t clampedVerts = (vertCount <= 256u) ? vertCount : 256u;

        ps2x::endian::le_store_u64_aligned(s_packBuf + 0u, tagLo);
        ps2x::endian::le_store_u64_aligned(s_packBuf + 8u, tagHi);

        uint8_t *outP = s_packBuf + 16u;
        for (uint32_t i = 0u; i < clampedVerts; ++i, outP += 48u)
        {
            const Vu1DirectVert &v = verts[i];

            // Qword 0: STQ (reg 0x2)
            ps2x::endian::le_store_u32_aligned(outP + 0u,  std::bit_cast<uint32_t>(v.s));
            ps2x::endian::le_store_u32_aligned(outP + 4u,  std::bit_cast<uint32_t>(v.t));
            ps2x::endian::le_store_u32_aligned(outP + 8u,  std::bit_cast<uint32_t>(v.q));
            ps2x::endian::le_store_u32_aligned(outP + 12u, 0u);

            // Qword 1: RGBAQ (reg 0x1)
            ps2x::endian::le_store_u32_aligned(outP + 16u, static_cast<uint32_t>(v.r));
            ps2x::endian::le_store_u32_aligned(outP + 20u, static_cast<uint32_t>(v.g));
            ps2x::endian::le_store_u32_aligned(outP + 24u, static_cast<uint32_t>(v.b));
            ps2x::endian::le_store_u32_aligned(outP + 28u, static_cast<uint32_t>(v.a));

            // Qword 2: XYZF2 (reg 0x4)
            const uint32_t x16 = static_cast<uint32_t>(v.x * 16.0f) & 0xFFFFu;
            const uint32_t y16 = static_cast<uint32_t>(v.y * 16.0f) & 0xFFFFu;
            const uint32_t z24 = static_cast<uint32_t>(v.z) & 0xFFFFFFu;
            const uint32_t w3  = (static_cast<uint32_t>(v.fog) << 4u) |
                                 (static_cast<uint32_t>(v.adc & 1u) << 15u);
            ps2x::endian::le_store_u32_aligned(outP + 32u, x16);
            ps2x::endian::le_store_u32_aligned(outP + 36u, y16);
            ps2x::endian::le_store_u32_aligned(outP + 40u, z24 << 4u);
            ps2x::endian::le_store_u32_aligned(outP + 44u, w3);
        }

        const uint32_t totalBytes = 16u + clampedVerts * 48u;
        const uint64_t t0 = readPpuTb();
        mem.submitGifPacket(GifPathId::Path1, s_packBuf, totalBytes);
        const uint64_t t1 = readPpuTb();
        const uint64_t dt = t1 - t0;
        ioXgTicks += dt;
        g_ps2Vu1XgkickFastTicks += dt;
        g_ps2Vu1LastKickEndTb = t1;
        (void)gs;
    }

    // Matches canTryDirectInline() in ps3_vu1_overrides.cpp so declined/non-standard tags
    // (e.g. clipped fans with FST=1 or PRE=0) cleanly route to fallbackEmitGifPackedFromDirectPpu.
    static inline __attribute__((always_inline)) bool canTryDirectTagPpu(
        uint64_t tagLo, uint64_t tagHi, uint32_t vertCount) noexcept
    {
        if (__builtin_expect(!g_gsDirectVu1StripCallback || vertCount == 0u, 0))
            return false;
        constexpr uint64_t kTagMask = (0xFull << 60u) | (0x3ull << 58u) | (1ull << 15u) | 0x7FFFull;
        const uint64_t kTagExpect   = (3ull << 60u) | (1ull << 15u) | static_cast<uint64_t>(vertCount);
        if (__builtin_expect((tagLo & kTagMask) != kTagExpect || (tagHi & 0xFFFull) != 0x412ull, 0))
            return false;
        if (__builtin_expect(((tagLo >> 46u) & 1ull) != 0ull, 1))
        {
            const uint32_t primType = static_cast<uint32_t>((tagLo >> 47u) & 7ull);
            const bool fst = ((tagLo >> 55u) & 1ull) != 0ull;
            return !fst && (primType - 3u <= 2u);
        }
        return true;
    }

    struct SpuVifEngine
    {
        int initState = 0; // 0 = uninitialized, 1 = active, -1 = disabled/failed

#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
        sysSpuImage image{};
        bool imageImported = false;
        sys_spu_group_t group = 0;
        bool groupCreated = false;
        sys_spu_thread_t thread = 0;
        bool threadStarted = false;
#endif

        SpuControlBlock *ctrl = nullptr;
        SpuOutCmd       *cmdRing = nullptr;
        SpuDirectVert   *vtxRing = nullptr;
        SpuDirectVert   *tailRing = nullptr;
        uint8_t         *mpgRing = nullptr;
        SpuSliceDesc    *slicesBuf = nullptr;
        uint32_t         slicesCap = 0u;

        uint32_t         cmdReadIdx = 0u;
        uint32_t         vtxSubmitted = 0u;
        uint32_t         vtxConsumed = 0u;
        SpuDirectVert   *activeVtxRing = nullptr;
        uint32_t         activeVtxRingCap = kSpuVtxRingCapacity;
        bool             usingRsxVtxRing = false;
        uint32_t         chainSeq = 0u;
        uint32_t         expectedSyncSeqAck = 0u;
        bool             vuDataDirtyOnSpu = false;
        const uint8_t   *lastVuDataPtr = nullptr;
        const uint8_t   *lastVuCodePtr = nullptr;
        uint64_t         lastVuCodeGen = ~0ull;
        uint32_t         idleSpinMs = 36u;

        // Cached eligibility/binding between beginDirectVif1SpuChain() and submitDirectVif1SpuChain().
        PS2Memory       *directMem = nullptr;
        uint8_t         *directVuData = nullptr;
        uint8_t         *directVuCode = nullptr;
        Ps3SpuVu1Binding directBind{};

        std::atomic<uint64_t> profTotalTicks{0u};
        std::atomic<uint64_t> profDmaWalkTicks{0u};
        std::atomic<uint64_t> profInWaitTicks{0u};
        std::atomic<uint64_t> profOutWaitTicks{0u};
        std::atomic<uint64_t> profUnpackTicks{0u};
        std::atomic<uint64_t> profDmaTagMisses{0u};
        std::atomic<uint64_t> profSeekCount{0u};
        std::atomic<uint64_t> profDirectCount{0u};

        inline void accumSpuProf(const SpuSyncOut &so) noexcept
        {
            profTotalTicks.fetch_add(so.profTotalTicks, std::memory_order_relaxed);
            profDmaWalkTicks.fetch_add(so.profDmaWalkTicks, std::memory_order_relaxed);
            profInWaitTicks.fetch_add(so.profInWaitTicks, std::memory_order_relaxed);
            profOutWaitTicks.fetch_add(so.profOutWaitTicks, std::memory_order_relaxed);
            profUnpackTicks.fetch_add(so.profUnpackTicks, std::memory_order_relaxed);
            profDmaTagMisses.fetch_add(so.profDmaTagMisses, std::memory_order_relaxed);
            profSeekCount.fetch_add(so.profSeekCount, std::memory_order_relaxed);
            profDirectCount.fetch_add(so.profDirectCount, std::memory_order_relaxed);
        }

#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
        [[gnu::noinline, gnu::cold]] void syncVuDataFromSpu(uint8_t *vuData) noexcept
        {
            if (__builtin_expect(!vuDataDirtyOnSpu || initState <= 0 || !ctrl || !vuData, 1))
                return;
            if (vuData != lastVuDataPtr)
            {
                vuDataDirtyOnSpu = false;
                return;
            }
            ctrl->request.vuDataEa = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vuData));
            const uint32_t targetAck = ++expectedSyncSeqAck;
            ppuLwsync();
            sysSpuThreadWriteSignal(thread, 0u, kSpuSigSyncVuData);
            const volatile uint32_t *const ackPtr = &ctrl->producer.syncSeqAck;
            ppuSmtLowPrio();
            while (*ackPtr != targetAck)
                ;
            ppuSmtMedPrio();
            ppuLwsync();
            vuDataDirtyOnSpu = false;
        }
#endif

        bool ensureSliceCap(uint32_t needed) noexcept
        {
            if (__builtin_expect(needed <= slicesCap, 1))
                return true;
            uint32_t nextCap = (slicesCap != 0u) ? (slicesCap * 2u) : 16384u;
            while (nextCap < needed)
                nextCap *= 2u;
            auto *nextBuf = new (std::align_val_t{128}, std::nothrow) SpuSliceDesc[nextCap];
            if (!nextBuf)
                return false;
            if (slicesBuf)
                ::operator delete[](slicesBuf, std::align_val_t{128});
            slicesBuf = nextBuf;
            slicesCap = nextCap;
            return true;
        }

        void freeBuffers() noexcept
        {
            if (ctrl)      { ::operator delete(ctrl, std::align_val_t{128}); ctrl = nullptr; }
            if (cmdRing)   { ::operator delete[](cmdRing, std::align_val_t{128}); cmdRing = nullptr; }
            if (vtxRing)   { ::operator delete[](vtxRing, std::align_val_t{128}); vtxRing = nullptr; }
            if (tailRing)  { ::operator delete[](tailRing, std::align_val_t{128}); tailRing = nullptr; }
            if (mpgRing)   { ::operator delete[](mpgRing, std::align_val_t{128}); mpgRing = nullptr; }
            if (slicesBuf) { ::operator delete[](slicesBuf, std::align_val_t{128}); slicesBuf = nullptr; }
            slicesCap = 0u;
        }

        bool init() noexcept
        {
            if (initState != 0)
                return initState > 0;

            // Runtime kill switches (default ON unless explicitly set to "0").
            if (const char *v = std::getenv("PS2X_SPU_VU1"); v && v[0] == '0' && v[1] == '\0')
            {
                initState = -1;
                std::fprintf(stderr, "[SPU-VIF1] Disabled via PS2X_SPU_VU1=0; using PPU path\n");
                return false;
            }
            if (const char *v = std::getenv("PS2X_VU1_OVERRIDES"); v && v[0] == '0' && v[1] == '\0')
            {
                initState = -1;
                return false;
            }

#if !(defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__))
            initState = -1;
            return false;
#else
            ctrl     = new (std::align_val_t{128}, std::nothrow) SpuControlBlock();
            cmdRing  = new (std::align_val_t{128}, std::nothrow) SpuOutCmd[kSpuCmdRingCapacity];
            vtxRing  = new (std::align_val_t{128}, std::nothrow) SpuDirectVert[kSpuVtxRingCapacity];
            tailRing = new (std::align_val_t{128}, std::nothrow) SpuDirectVert[kSpuCmdRingCapacity * 2u];
            mpgRing  = new (std::align_val_t{128}, std::nothrow) uint8_t[kSpuMpgRingSlots * kSpuMpgSlotBytes];
            if (!ctrl || !cmdRing || !vtxRing || !tailRing || !mpgRing || !ensureSliceCap(16384u))
            {
                std::fprintf(stderr, "[SPU-VIF1] WARN: XDR buffer allocation failed; falling back to PPU\n");
                freeBuffers();
                initState = -1;
                return false;
            }

            // SPE 0 local LS idle-spin window before blocking LV2 signal1 sleep (default 36 ms).
            idleSpinMs = 36u;
            if (const char *v = std::getenv("PS2X_SPU0_IDLE_SPIN_MS"); v && v[0] != '\0')
            {
                char *endp = nullptr;
                const unsigned long parsed = std::strtoul(v, &endp, 10);
                if (endp != v)
                    idleSpinMs = static_cast<uint32_t>((parsed > 1000ul) ? 1000ul : parsed);
            }
            const uint32_t idleSpinTicks = idleSpinMs * 80000u; // 36 ms = 2,880,000 ticks @ ~79.8 MHz

            std::memset(ctrl, 0, sizeof(SpuControlBlock));
            std::memset(cmdRing, 0, sizeof(SpuOutCmd) * kSpuCmdRingCapacity);
            ppuLwsync();

            // Initialize LV2 SPU management (ignore already-initialized error gracefully).
            const s32 initRet = sysSpuInitialize(6u, 0u);
            if (initRet != 0)
            {
                std::fprintf(stderr, "[SPU-VIF1] NOTE: sysSpuInitialize(6,0) returned 0x%08x (may already be initialized)\n",
                             static_cast<unsigned int>(initRet));
            }

            const s32 impRet = sysSpuImageImport(&image, spu_vif_vu1_worker_elf, SPU_IMAGE_PROTECT);
            if (impRet != 0)
            {
                std::fprintf(stderr, "[SPU-VIF1] WARN: sysSpuImageImport failed (0x%08x, elfSize=%u); falling back to PPU\n",
                             static_cast<unsigned int>(impRet),
                             static_cast<unsigned int>(spu_vif_vu1_worker_elf_size));
                freeBuffers();
                initState = -1;
                return false;
            }
            imageImported = true;

            sysSpuThreadGroupAttribute grpAttr{};
            sysSpuThreadGroupAttributeInitialize(grpAttr);
            sysSpuThreadGroupAttributeName(grpAttr, "gh_vif_vu1_grp");
            sysSpuThreadGroupAttributeType(grpAttr, SPU_THREAD_GROUP_TYPE_NORMAL);

            const s32 grpRet = sysSpuThreadGroupCreate(&group, 1u, 100u, &grpAttr);
            if (grpRet != 0)
            {
                std::fprintf(stderr, "[SPU-VIF1] WARN: sysSpuThreadGroupCreate failed (0x%08x); falling back to PPU\n",
                             static_cast<unsigned int>(grpRet));
                shutdown();
                initState = -1;
                return false;
            }
            groupCreated = true;

            sysSpuThreadAttribute thrAttr{};
            sysSpuThreadAttributeInitialize(thrAttr);
            sysSpuThreadAttributeName(thrAttr, "gh_vif_vu1_spu0");
            sysSpuThreadAttributeOption(thrAttr, SPU_THREAD_ATTR_NONE);

            sysSpuThreadArgument thrArg{};
            sysSpuThreadArgumentInitialize(thrArg);
            thrArg.arg0 = static_cast<u64>(reinterpret_cast<uintptr_t>(ctrl));
            thrArg.arg1 = static_cast<u64>(idleSpinTicks);

            const s32 thrRet = sysSpuThreadInitialize(&thread, group, 0u, &image, &thrAttr, &thrArg);
            if (thrRet != 0)
            {
                std::fprintf(stderr, "[SPU-VIF1] WARN: sysSpuThreadInitialize failed (0x%08x); falling back to PPU\n",
                             static_cast<unsigned int>(thrRet));
                shutdown();
                initState = -1;
                return false;
            }

            sysSpuThreadSetConfiguration(thread, SPU_SIGNAL1_OVERWRITE);

            const s32 startRet = sysSpuThreadGroupStart(group);
            if (startRet != 0)
            {
                std::fprintf(stderr, "[SPU-VIF1] WARN: sysSpuThreadGroupStart failed (0x%08x); falling back to PPU\n",
                             static_cast<unsigned int>(startRet));
                shutdown();
                initState = -1;
                return false;
            }
            threadStarted = true;

            // Cold RPCS3 SPU cache compilation can delay worker startup substantially.
            // Use the monotonic Cell timebase so the wait has a real 30 second bound.
            const volatile uint32_t *readyPtr = &ctrl->producer.readyMagic;
            bool ready = false;
            const uint64_t readyDeadlineNs = ps3::vsync::monotonicNs() + 30000000000ULL;
            for (;;)
            {
                if (*readyPtr == 0x53505531u)
                {
                    ready = true;
                    break;
                }
                if (ps3::vsync::monotonicNs() >= readyDeadlineNs)
                    break;
                sysUsleep(100u);
            }
            if (!ready)
            {
                std::fprintf(stderr, "[SPU-VIF1] WARN: SPE 0 worker handshake timed out; falling back to PPU\n");
                shutdown();
                initState = -1;
                return false;
            }

            std::atexit(&ps3::spu::shutdownVif1Spu);
            initState = 1;

            const double xdrMiB = static_cast<double>(
                sizeof(SpuControlBlock) +
                sizeof(SpuOutCmd) * kSpuCmdRingCapacity +
                sizeof(SpuDirectVert) * kSpuVtxRingCapacity +
                kSpuMpgRingSlots * kSpuMpgSlotBytes +
                sizeof(SpuSliceDesc) * slicesCap) / (1024.0 * 1024.0);
            std::fprintf(stderr,
                         "[SPU-VIF1] SPE 0 Streaming VIF1+VU1 Offload Engine ONLINE "
                         "(elf=%u B, cmdRing=%u, vtxRing=%u, slicesCap=%u, idleSpin=%ums, XDR=%.2f MiB)\n",
                         static_cast<unsigned int>(spu_vif_vu1_worker_elf_size),
                         static_cast<unsigned int>(kSpuCmdRingCapacity),
                         static_cast<unsigned int>(kSpuVtxRingCapacity),
                         static_cast<unsigned int>(slicesCap),
                         static_cast<unsigned int>(idleSpinMs),
                         xdrMiB);
            return true;
#endif
        }

        void shutdown() noexcept
        {
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
            if (threadStarted)
            {
                sysSpuThreadWriteSignal(thread, 0u, kSpuSigShutdown);
                u32 cause = 0u, status = 0u;
                sysSpuThreadGroupJoin(group, &cause, &status);
                threadStarted = false;
            }
            if (groupCreated)
            {
                sysSpuThreadGroupDestroy(group);
                groupCreated = false;
            }
            if (imageImported)
            {
                sysSpuImageClose(&image);
                imageImported = false;
            }
#endif
            freeBuffers();
            if (initState == 1)
                initState = -1;
        }
    };

    SpuVifEngine g_spuEngine{};

    // Reconstructs remaining Ps2Vif1Slice entries directly from g_spuEngine.slicesBuf
    // (including inline <= 8B BE raw slices stored inside SpuSliceDesc::ea) for rare mid-chain fallback.
    [[gnu::noinline, gnu::cold]]
    static void finishRemainingSpuSlicesOnPpu(
        PS2Memory &mem, const SpuSliceDesc *descs, size_t sliceCount,
        uint32_t startSliceIdx, uint32_t startSliceOff) noexcept
    {
        if (!descs || startSliceIdx >= sliceCount)
            return;
        const size_t remCount = sliceCount - startSliceIdx;
        std::vector<Ps2Vif1Slice> rem;
        rem.reserve(remCount);
        for (size_t i = static_cast<size_t>(startSliceIdx); i < sliceCount; ++i)
        {
            const uint32_t rawSz = descs[i].size;
            const bool isInline  = (rawSz & kSpuSliceFlagInline) != 0u;
            const uint32_t len   = rawSz & kSpuSliceSizeMask;
            const uint8_t *base  = isInline
                                       ? reinterpret_cast<const uint8_t *>(&descs[i].ea)
                                       : reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(descs[i].ea));
            const uint32_t off   = (i == static_cast<size_t>(startSliceIdx)) ? startSliceOff : 0u;
            if (off < len)
                rem.push_back(Ps2Vif1Slice{ base + off, len - off });
        }
        if (!rem.empty())
            ps2xProcessVif1Slices(mem, rem.data(), rem.size());
    }

#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
    static inline bool checkSpuChainEligibility(
        PS2Memory &mem, Ps3SpuVu1Binding &outBind,
        uint8_t *&outVuData, uint8_t *&outVuCode) noexcept
    {
        if (__builtin_expect(g_spuEngine.initState < 0, 0))
            return false;

        // When asyncvif (MTVU) is active, only VUThread (where active(mem)==false && onWorker()==true)
        // owns SPE 0 + VU1 Data Memory; reject direct calls from GameThread so SPE 0 is single-owner!
        if (__builtin_expect(ps2x::asyncvif::active(mem), 0))
        {
            g_spuEngine.syncVuDataFromSpu(mem.getVU1Data());
            return false;
        }

        if (__builtin_expect(!g_gsDirectVu1StripCallback, 0))
        {
            g_spuEngine.syncVuDataFromSpu(mem.getVU1Data());
            return false;
        }

        uint8_t *const vuData = mem.getVU1Data();
        uint8_t *const vuCode = mem.getVU1Code();
        if (__builtin_expect(!vuData || (reinterpret_cast<uintptr_t>(vuData) & 15u) != 0u ||
                             !vuCode || (reinterpret_cast<uintptr_t>(vuCode) & 15u) != 0u, 0))
        {
            g_spuEngine.syncVuDataFromSpu(vuData);
            return false;
        }

        if (__builtin_expect(!ps2xVu1QuerySpuBinding(&mem, &outBind), 0))
        {
            g_spuEngine.syncVuDataFromSpu(vuData);
            return false;
        }

        if (__builtin_expect(g_spuEngine.initState == 0, 0))
        {
            if (!g_spuEngine.init())
                return false;
        }

        outVuData = vuData;
        outVuCode = vuCode;
        return true;
    }

    static bool executePreparedSpuChain(
        PS2Memory &mem, Ps3SpuVu1Binding &bind,
        uint8_t *vuData, uint8_t *vuCode,
        const SpuSliceDesc *desc,
        size_t sliceCount, uint64_t chainT0Ticks,
        SpuDmaWalkParams *dmaWalkRegs = nullptr) noexcept
    {
        const bool isDmaWalk = (dmaWalkRegs != nullptr);
        SpuControlBlock *const ctrl = g_spuEngine.ctrl;

        // Bind RSX-mapped 8 MiB XDR vertex ring once RSX initializes (before frame 0!).
        if (__builtin_expect(!g_spuEngine.usingRsxVtxRing, 0))
        {
            uint32_t rsxCap = 0u;
            void *const rsxRing = ps3RsxGetSpuVtxRing(&rsxCap);
            if (rsxRing != nullptr && rsxCap >= kSpuVtxRingCapacity && (rsxCap & (rsxCap - 1u)) == 0u)
            {
                g_spuEngine.activeVtxRing    = static_cast<SpuDirectVert *>(rsxRing);
                g_spuEngine.activeVtxRingCap = rsxCap;
                g_spuEngine.usingRsxVtxRing  = true;
                g_spuEngine.vtxSubmitted     = 0u;
                g_spuEngine.vtxConsumed      = 0u;
                ctrl->consumer.vtxConsumed   = 0u;
            }
            else if (!g_spuEngine.activeVtxRing)
            {
                g_spuEngine.activeVtxRing    = g_spuEngine.vtxRing;
                g_spuEngine.activeVtxRingCap = kSpuVtxRingCapacity;
            }
        }

        const bool usingRsxRing      = g_spuEngine.usingRsxVtxRing;
        const bool directRsxEnabled  = usingRsxRing &&
                                       (g_gsDirectRsxTrisCallback != nullptr) &&
                                       bind.gs->isPrmodeContEnabled();
        const uint32_t vtxRingCap    = g_spuEngine.activeVtxRingCap;
        const uint32_t vtxRingMask   = vtxRingCap - 1u;

        SpuChainRequest &req = ctrl->request;
        req.slicesEa    = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(desc));
        req.vuDataEa    = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vuData));
        req.vuCodeEa    = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vuCode));
        req.cmdRingEa   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(g_spuEngine.cmdRing));
        req.vtxRingEa   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(g_spuEngine.activeVtxRing));
        req.mpgRingEa   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(g_spuEngine.mpgRing));
        req.sliceCount  = static_cast<uint32_t>(sliceCount);
        req.chainSeq    = ++g_spuEngine.chainSeq;

        // Lazy VU1 Data Memory sync: keep the 16 KiB vuData resident in SPE 0 LS across chains
        // instead of DMAing 16 KiB back to XDR on every chain end! SPE 0 automatically flushes
        // g_lsVuData before kSpuCmdFallbackVu1 / kSpuCmdFallbackRest, and PPU calls
        // syncVuDataFromSpu() on any early fallback out of runVif1ChainOnSpu().
        const bool vuDataDirty = (g_ps3SpuVu1DataDirty != 0u) || (g_spuEngine.lastVuDataPtr != vuData);
        const uint64_t curVuCodeGen = mem.getVU1CodeGeneration();
        const bool vuCodeDirty = (g_spuEngine.lastVuCodePtr != vuCode) || (g_spuEngine.lastVuCodeGen != curVuCodeGen);
        req.flags = (vuDataDirty      ? kSpuReqFlagVuDataDirtyFromPpu : 0u) |
                    (vuCodeDirty      ? kSpuReqFlagVuCodeDirtyFromPpu : 0u) |
                    (isDmaWalk        ? kSpuReqFlagWalkDmaChain       : 0u) |
                    (directRsxEnabled ? kSpuReqFlagDirectRsxVtx       : 0u);
        if (vuDataDirty)
            g_spuEngine.vuDataDirtyOnSpu = false;
        g_ps3SpuVu1DataDirty = 0u;
        g_spuEngine.lastVuDataPtr = vuData;
        g_spuEngine.lastVuCodePtr = vuCode;

        req.lowOvrSlot  = bind.lowOvrSlot;
        req.lowLen      = bind.lowLen;
        req.highOvrSlot = bind.highOvrSlot;
        req.highLen     = bind.highLen;
        req.vtxRingCap  = vtxRingCap;
        req.padAlign    = 0ull;
        if (isDmaWalk)
        {
            req.rdramEa    = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mem.getRDRAM()));
            req.sprEa      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mem.getScratchpad()));
            req.dmaTagAddr = dmaWalkRegs->tagAddr;
            req.dmaChcr    = dmaWalkRegs->chcr;
            req.dmaAsr0    = dmaWalkRegs->asr0;
            req.dmaAsr1    = dmaWalkRegs->asr1;
        }
        else
        {
            req.rdramEa    = 0ull;
            req.sprEa      = 0ull;
            req.dmaTagAddr = 0u;
            req.dmaChcr    = 0u;
            req.dmaAsr0    = 0u;
            req.dmaAsr1    = 0u;
        }
        req.tailRingEa = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(g_spuEngine.tailRing));
        copyVifToSpu(mem.vif1_regs, req.vif);
        copyVu1ToSpu(bind.vu1->state(), req.vu1);

        if (usingRsxRing)
        {
            const uint32_t retired = ps3RsxQueryRetiredSpuVtxTail(g_spuEngine.vtxSubmitted);
            if (static_cast<int32_t>(retired - g_spuEngine.vtxConsumed) > 0)
                g_spuEngine.vtxConsumed = retired;
            ctrl->consumer.vtxConsumed = g_spuEngine.vtxConsumed;
        }

        ppuLwsync();
        sysSpuThreadWriteSignal(g_spuEngine.thread, 0u, kSpuSigStartChain);

        // Concurrent output ring consumer loop.
        const volatile uint32_t *const prodWriteIdxPtr = &ctrl->producer.cmdWriteIdx;
        SpuConsumerState &cons = ctrl->consumer;
        const SpuOutCmd *const cmdRing = g_spuEngine.cmdRing;
        const SpuDirectVert *const vtxRing = g_spuEngine.activeVtxRing;
        const SpuDirectVert *const tailRing = g_spuEngine.tailRing;

        uint32_t cmdReadIdx   = g_spuEngine.cmdReadIdx;
        uint32_t vtxSubmitted = g_spuEngine.vtxSubmitted;
        uint32_t vtxConsumed  = g_spuEngine.vtxConsumed;

        auto advanceVtxSubmitted = [&](uint32_t vtxStartSlot, uint32_t slotCount) noexcept
        {
            const uint32_t curMod = vtxSubmitted & vtxRingMask;
            if (vtxStartSlot < curMod)
                vtxSubmitted = (vtxSubmitted - curMod) + vtxRingCap + vtxStartSlot;
            else
                vtxSubmitted = (vtxSubmitted - curMod) + vtxStartSlot;
            vtxSubmitted += slotCount;
        };

        auto refreshVtxConsumed = [&]() noexcept
        {
            if (usingRsxRing)
            {
                const uint32_t retired = ps3RsxQueryRetiredSpuVtxTail(vtxSubmitted);
                if (static_cast<int32_t>(retired - vtxConsumed) > 0)
                    vtxConsumed = retired;
            }
            else
            {
                vtxConsumed = vtxSubmitted;
            }
        };
        uint64_t waitTicks   = 0u;
        uint64_t xgTicks     = 0u;
        uint32_t totalOvrKicks = 0u;
        bool anyFallbackRan  = false;
        bool waitingSpillAbort = false;
        const bool onAsyncVu = ps2x::asyncvif::onWorker();
        bool smtLowActive    = false;
        auto updateSmtPrio = [&](bool forceLow) noexcept
        {
            if (!onAsyncVu)
                return;
            const bool wantLow = forceLow ||
                (!ps2x::asyncvif::eeWaitingOnWorker() && !ps2x::asyncvif::keepSmtMed());
            if (wantLow && !smtLowActive)
            {
                ppuSmtLowPrio();
                smtLowActive = true;
            }
            else if (!wantLow && smtLowActive)
            {
                ppuSmtMedPrio();
                smtLowActive = false;
            }
        };
        struct SmtPrioRestoreGuard
        {
            bool &low;
            ~SmtPrioRestoreGuard() noexcept
            {
                if (low)
                {
                    ppuSmtMedPrio();
                    low = false;
                }
            }
        } smtRestoreGuard{smtLowActive};
        updateSmtPrio(false);

        for (;;)
        {
            uint32_t writeIdx = *prodWriteIdxPtr;
            if (writeIdx == cmdReadIdx)
            {
                const uint64_t w0 = readPpuTb();
                uint32_t spins = 0u;
                bool droppedPrio = false;
                if (onAsyncVu)
                {
                    // Immediately yield SMT issue slots to GameThread while waiting for SPE 0.
                    updateSmtPrio(true);
                }
                while ((writeIdx = *prodWriteIdxPtr) == cmdReadIdx)
                {
                    ++spins;
                    if (__builtin_expect(usingRsxRing && (spins & 255u) == 0u && vtxConsumed != vtxSubmitted, 0))
                    {
                        if (__builtin_expect(spins == 2048u || (spins >= 4096u && (spins & 4095u) == 0u), 0))
                        {
                            if ((vtxSubmitted - vtxConsumed) >= (vtxRingCap >> 2u))
                                ps3RsxForceFlushSpuVtxFence();
                        }
                        const uint32_t prev = vtxConsumed;
                        refreshVtxConsumed();
                        if (vtxConsumed != prev)
                        {
                            ppuLwsync();
                            cons.vtxConsumed = vtxConsumed;
                        }
                    }
                    if (!onAsyncVu)
                    {
                        if (__builtin_expect(spins == 512u, 0))
                        {
                            ppuSmtLowPrio();
                            droppedPrio = true;
                        }
                        else if (__builtin_expect(spins >= 0x40000u && (spins & 0x3FFFFu) == 0u, 0))
                        {
                            ppuSmtMedPrio();
                            sysThreadYield();
                            ppuSmtLowPrio();
                        }
                    }
                    else if (__builtin_expect((spins & 0xFFu) == 0u, 0))
                    {
                        if (!ps2x::asyncvif::eeWaitingOnWorker())
                        {
                            if (ps2x::asyncvif::keepSmtMed())
                            {
                                // 2P DUAL: spin cleanly at SMT_LOW to avoid LV2 timer-tick oversleep
                                // (~60-500us) from sysUsleep(25) on normal 2-30us SPE 0 waits.
                                // Pass 57: when audio ring dips under 36 ms AND iop_worker actually has
                                // pending work, yield free SPE-0 wait cycles early (~20us) so iop_worker
                                // stays fed without wasting sleeps when EE is the bottleneck.
                                if (__builtin_expect(spins >= 2048u && (spins & 0x7FFu) == 0u, 0))
                                {
                                    const uint32_t qMs = ps3::audio::queuedMs();
                                    if (__builtin_expect(qMs < 36u &&
                                                         ps2x::iop::detail::g_ps2xIopWorkerBusy.load(std::memory_order_relaxed), 0))
                                    {
                                        if (qMs < 20u)
                                            sysUsleep(25u);
                                        else
                                            sysThreadYield();
                                        ppuSmtLowPrio();
                                        smtLowActive = true;
                                    }
                                    else if (__builtin_expect(spins >= 16384u && (spins & 0x3FFFu) == 0u, 0))
                                    {
                                        if (spins >= 131072u && (spins & 0x1FFFFu) == 0u)
                                            sysUsleep(25u);
                                        else
                                            sysThreadYield();
                                        ppuSmtLowPrio();
                                        smtLowActive = true;
                                    }
                                }
                            }
                            else
                            {
                                if (spins >= 1024u && (spins & 0x1FFu) == 0u)
                                    sysUsleep(25u);
                                else
                                    sysThreadYield();
                                ppuSmtLowPrio();
                                smtLowActive = true;
                            }
                        }
                    }
                }
                if (droppedPrio)
                    ppuSmtMedPrio();
                else if (onAsyncVu)
                    updateSmtPrio(false);
                waitTicks += (readPpuTb() - w0);
            }

            ppuLwsync(); // Acquire before reading ring entries & vertex payloads written by SPU.

            bool publishedProgress = false;
            while (cmdReadIdx != writeIdx)
            {
                if (onAsyncVu && (cmdReadIdx & 15u) == 0u)
                    updateSmtPrio(false);
                const SpuOutCmd cmd = cmdRing[cmdReadIdx & kSpuCmdRingMask];
                ++cmdReadIdx;
                publishedProgress = false;

                // Overlap the next Path 2 packet's first XDR line with this command.
                // Stay inside the acquired producer range, including across ring wrap.
                if (cmdReadIdx != writeIdx)
                {
                    const SpuOutCmd &next = cmdRing[cmdReadIdx & kSpuCmdRingMask];
                    if (next.op == kSpuCmdDirectGifEa)
                        __builtin_prefetch(reinterpret_cast<const void *>(static_cast<uintptr_t>(next.u64_0)), 0, 0);
                }

                switch (cmd.op)
                {
                case kSpuCmdDirectStrip:
                {
                    const uint32_t vertCount    = cmd.arg0;
                    const uint32_t vtxStartSlot = cmd.arg1;
                    const Vu1DirectVert *const verts =
                        reinterpret_cast<const Vu1DirectVert *>(vtxRing + vtxStartSlot);

                    // Prefetch next 1-2 DirectStrip vertex payloads (128B Cell lines = 4 verts each)
                    // so XDR vertex cache lines arrive in PPU L1/L2 while the current strip submits.
                    for (uint32_t look = 0u; look < 2u; ++look)
                    {
                        const uint32_t peekIdx = cmdReadIdx + look;
                        if (peekIdx >= writeIdx)
                            break;
                        const SpuOutCmd &nextCmd = cmdRing[peekIdx & kSpuCmdRingMask];
                        if (__builtin_expect(nextCmd.op == kSpuCmdDirectStrip, 1))
                        {
                            const SpuDirectVert *const nv = vtxRing + nextCmd.arg1;
                            const uint32_t nCnt = nextCmd.arg0;
                            __builtin_prefetch(nv + 0u, 0, 0);
                            if (nCnt > 4u)  __builtin_prefetch(nv + 4u, 0, 0);
                            if (nCnt > 8u)  __builtin_prefetch(nv + 8u, 0, 0);
                            if (nCnt > 12u) __builtin_prefetch(nv + 12u, 0, 0);
                        }
                    }

                    bool accepted = false;
                    if (__builtin_expect(canTryDirectTagPpu(cmd.u64_0, cmd.u64_1, vertCount), 1))
                    {
                        // 1-in-64 sampled timebase measurement (cuts slow Cell PPU mftb SPR reads 4x!).
                        if (__builtin_expect((cmdReadIdx & 63u) == 0u, 0))
                        {
                            const uint64_t t0 = readPpuTb();
                            accepted = bind.gs->trySubmitDirectVu1Strip(cmd.u64_0, cmd.u64_1, verts, vertCount, &mem);
                            const uint64_t dt = (readPpuTb() - t0) << 6u;
                            xgTicks += dt;
                            g_ps2Vu1XgkickFastTicks += dt;
                        }
                        else
                        {
                            accepted = bind.gs->trySubmitDirectVu1Strip(cmd.u64_0, cmd.u64_1, verts, vertCount, &mem);
                        }
                    }
                    if (__builtin_expect(!accepted, 0))
                    {
                        fallbackEmitGifPackedFromDirectPpu(
                            cmd.u64_0, cmd.u64_1, verts, vertCount, *bind.gs, mem, xgTicks);
                    }

                    // Advance monotonic vtxSubmitted matching SPU's contiguous wrap-padding rule.
                    advanceVtxSubmitted(vtxStartSlot, vertCount);

                    if ((cmdReadIdx & 15u) == 0u)
                    {
                        refreshVtxConsumed();
                        ppuLwsync();
                        cons.vtxConsumed = vtxConsumed;
                        cons.cmdReadIdx  = cmdReadIdx;
                        publishedProgress = true;
                    }
                    break;
                }

                case kSpuCmdDirectRsxTris:
                {
                    const uint32_t triVertCount = cmd.arg0;
                    const uint32_t vtxStartSlot = cmd.arg1;
                    const uint32_t ringSlots    = cmd.arg2 & kRsxTriSlotsMask;
                    const bool     hasLowAlpha  = (cmd.arg2 & kRsxTriFlagHasLowAlpha) != 0u;
                    const bool     hasTail      = (cmd.arg2 & kRsxTriFlagHasTail) != 0u;
                    const bool     isLastChunk  = (cmd.arg2 & kRsxTriFlagLastChunk) != 0u;

                    if (ringSlots != 0u)
                        advanceVtxSubmitted(vtxStartSlot, ringSlots);
                    const Vu1DirectVert *const ringBase = reinterpret_cast<const Vu1DirectVert *>(vtxRing);
                    const uint32_t cmdSlot = (cmdReadIdx - 1u) & kSpuCmdRingMask;
                    const Vu1DirectVert *const tailPair =
                        hasTail ? reinterpret_cast<const Vu1DirectVert *>(tailRing + cmdSlot * 2u) : nullptr;
                    ::ps2xGsSetNextDirectRsxTailPair(tailPair);

                    // ZERO PPU vertex prefetch/reads! RSX fetches triangles directly from spu_vtx_mem!
                    bool accepted = false;
                    if (__builtin_expect((cmdReadIdx & 63u) == 0u, 0))
                    {
                        const uint64_t t0 = readPpuTb();
                        accepted = bind.gs->trySubmitDirectRsxTris(
                            cmd.u64_0, cmd.u64_1, vtxStartSlot, triVertCount,
                            vtxSubmitted, hasLowAlpha, isLastChunk, ringBase, &mem);
                        const uint64_t dt = (readPpuTb() - t0) << 6u;
                        xgTicks += dt;
                        g_ps2Vu1XgkickFastTicks += dt;
                    }
                    else
                    {
                        accepted = bind.gs->trySubmitDirectRsxTris(
                            cmd.u64_0, cmd.u64_1, vtxStartSlot, triVertCount,
                            vtxSubmitted, hasLowAlpha, isLastChunk, ringBase, &mem);
                    }
                    if (__builtin_expect(!accepted && triVertCount != 0u, 0))
                    {
                        const uint64_t triTagLo =
                            (cmd.u64_0 & ~(0x7FFFull | (0x7ull << 47u))) |
                            static_cast<uint64_t>(triVertCount & 0x7FFFu) |
                            (static_cast<uint64_t>(GS_PRIM_TRIANGLE) << 47u);
                        fallbackEmitGifPackedFromDirectPpu(
                            triTagLo, cmd.u64_1, ringBase + vtxStartSlot, triVertCount, *bind.gs, mem, xgTicks);
                    }

                    if ((cmdReadIdx & 1023u) == 0u)
                    {
                        ::ps2xGsFlushDeferredRingRefs(bind.gs);
                    }
                    if ((cmdReadIdx & 31u) == 0u)
                    {
                        // Refresh retired RSX vertex tail when ring is >= 25% full so SPE 0
                        // never stalls on vtxConsumed, without hammering RSX query every 32 cmds.
                        if (__builtin_expect(!usingRsxRing || (vtxSubmitted - vtxConsumed) >= (vtxRingCap >> 2u), 0))
                            refreshVtxConsumed();
                        ppuLwsync();
                        cons.vtxConsumed = vtxConsumed;
                        cons.cmdReadIdx  = cmdReadIdx;
                        publishedProgress = true;
                    }
                    break;
                }

                case kSpuCmdDirectGifEa:
                {
                    const uint8_t *const payload =
                        reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(cmd.u64_0));
                    const uint32_t qwCount = cmd.arg0 >> 4u;
                    const uint8_t op = (cmd.arg1 != 0u) ? 0x51u : 0x50u;
                    ps2xVif1ExecuteDirectFromSpu(&mem, op, qwCount, payload);
                    break;
                }

                case kSpuCmdMskPath3:
                {
                    const bool wasMasked = mem.m_path3Masked;
                    mem.m_path3Masked = (cmd.arg0 & 0x8000u) != 0u;
                    if (wasMasked && !mem.m_path3Masked)
                        mem.flushMaskedPath3Packets();
                    break;
                }

                case kSpuCmdMpg:
                {
                    const uint16_t imm = static_cast<uint16_t>(cmd.arg0 & 0xFFFFu);
                    const uint8_t  num = static_cast<uint8_t>((cmd.arg0 >> 16u) & 0xFFu);
                    const uint8_t *const payload =
                        reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(cmd.u64_0));
                    ps2xVif1ExecuteMpgFromSpu(&mem, imm, num, payload);

                    // SPE 0 resolves override slots locally with zero PPU stall; only ack mpgRing
                    // slots when a rare split/inline MPG used the staging ring (cmd.u64_1 != 0).
                    if (__builtin_expect(cmd.u64_1 != 0ull, 0))
                    {
                        refreshVtxConsumed();
                        cons.vtxConsumed = vtxConsumed;
                        cons.cmdReadIdx  = cmdReadIdx;
                        ppuLwsync();
                        cons.ackedMpgSeq = cmd.arg2;
                        publishedProgress = true;
                    }
                    break;
                }

                case kSpuCmdFallbackVu1:
                {
                    g_spuEngine.vuDataDirtyOnSpu = false;
                    copyVifFromSpu(ctrl->syncOut.vif, mem.vif1_regs);
                    copyVu1FromSpu(ctrl->syncOut.vu1, bind.vu1->state());
                    totalOvrKicks += ctrl->syncOut.totalOvrKicks;

                    g_spuEngine.accumSpuProf(ctrl->syncOut);
                    ps2xVu1CommitSpuState(&mem, waitTicks + xgTicks,
                                          ctrl->syncOut.slotCalls, ctrl->syncOut.slotTicks,
                                          /*syncCycleNow=*/true);
                    waitTicks = 0u;
                    xgTicks   = 0u;

                    refreshVtxConsumed();
                    ppuLwsync();
                    cons.vtxConsumed = vtxConsumed;
                    cons.cmdReadIdx  = cmdReadIdx;
                    g_spuEngine.cmdReadIdx   = cmdReadIdx;
                    g_spuEngine.vtxSubmitted = vtxSubmitted;
                    g_spuEngine.vtxConsumed  = vtxConsumed;
                    ps2xVif1InvalidateMaskCache();

                    const uint32_t runTop  = cmd.arg2 & 0xFFFFu;
                    const uint32_t runItop = (cmd.arg2 >> 16u) & 0xFFFFu;
                    if (cmd.arg1 != 0u)
                    {
                        if (mem.m_vu1MscntCallback)
                            mem.m_vu1MscntCallback(runTop, runItop);
                    }
                    else
                    {
                        if (mem.m_vu1MscalCallback)
                            mem.m_vu1MscalCallback(cmd.arg0, runTop, runItop);
                    }
                    anyFallbackRan = true;

                    // Resume SPU immediately if VU1 finished cleanly; otherwise finish tail on PPU.
                    Ps3SpuVu1Binding nextBind{};
                    if (__builtin_expect(ps2xVu1QuerySpuBinding(&mem, &nextBind), 1))
                    {
                        bind = nextBind;
                        req.lowOvrSlot  = bind.lowOvrSlot;
                        req.lowLen      = bind.lowLen;
                        req.highOvrSlot = bind.highOvrSlot;
                        req.highLen     = bind.highLen;
                        copyVu1ToSpu(bind.vu1->state(), req.vu1);
                        g_ps3SpuVu1DataDirty = 0u;
                        g_spuEngine.lastVuCodeGen = mem.getVU1CodeGeneration();
                        ppuLwsync();
                        sysSpuThreadWriteSignal(g_spuEngine.thread, 0u, kSpuSigResumeAfterFallback);
                        publishedProgress = true;
                        break;
                    }
                    else if (isDmaWalk)
                    {
                        waitingSpillAbort = true;
                        sysSpuThreadWriteSignal(g_spuEngine.thread, 0u, kSpuSigSpillAndAbort);
                        publishedProgress = true;
                        break;
                    }
                    else
                    {
                        sysSpuThreadWriteSignal(g_spuEngine.thread, 0u, kSpuSigAbortChain);
                        g_ps3SpuVu1DataDirty = 1u;
                        g_spuEngine.lastVuCodeGen = ~0ull;
                        ps2xVif1AddProfNsFromSpu(ps3::vsync::ticksToNs(ps3::vsync::fastTicks() - chainT0Ticks));
                        const uint32_t nextSliceIdx = static_cast<uint32_t>(cmd.u64_1 >> 32u);
                        const uint32_t nextSliceOff = static_cast<uint32_t>(cmd.u64_1 & 0xFFFFFFFFull);
                        finishRemainingSpuSlicesOnPpu(mem, desc, sliceCount, nextSliceIdx, nextSliceOff);
                        return true;
                    }
                }

                case kSpuCmdFallbackRest:
                {
                    g_spuEngine.vuDataDirtyOnSpu = false;
                    if (!waitingSpillAbort)
                    {
                        copyVifFromSpu(ctrl->syncOut.vif, mem.vif1_regs);
                        copyVu1FromSpu(ctrl->syncOut.vu1, bind.vu1->state());
                        totalOvrKicks += ctrl->syncOut.totalOvrKicks;

                        g_spuEngine.accumSpuProf(ctrl->syncOut);
                        ps2xVu1CommitSpuState(&mem, waitTicks + xgTicks,
                                              ctrl->syncOut.slotCalls, ctrl->syncOut.slotTicks,
                                              /*syncCycleNow=*/true);
                    }
                    if (isDmaWalk)
                    {
                        dmaWalkRegs->tagAddr = ctrl->syncOut.dmaTagAddr;
                        dmaWalkRegs->chcr    = ctrl->syncOut.dmaChcr;
                        dmaWalkRegs->asr0    = ctrl->syncOut.dmaAsr0;
                        dmaWalkRegs->asr1    = ctrl->syncOut.dmaAsr1;
                    }
                    const size_t fallbackCount =
                        isDmaWalk ? static_cast<size_t>(ctrl->syncOut.fallbackSpillCount) : sliceCount;

                    refreshVtxConsumed();
                    ppuLwsync();
                    cons.vtxConsumed = vtxConsumed;
                    cons.cmdReadIdx  = cmdReadIdx;
                    g_spuEngine.cmdReadIdx   = cmdReadIdx;
                    g_spuEngine.vtxSubmitted = vtxSubmitted;
                    g_spuEngine.vtxConsumed  = vtxConsumed;
                    ps2xVif1InvalidateMaskCache();

                    sysSpuThreadWriteSignal(g_spuEngine.thread, 0u, kSpuSigAbortChain);
                    g_ps3SpuVu1DataDirty = 1u;
                    g_spuEngine.lastVuCodeGen = ~0ull;

                    if (!waitingSpillAbort && totalOvrKicks > 0u && !anyFallbackRan)
                        ps2xVu1SyncPostFastKickVpuStat(&mem);

                    ps2xVif1AddProfNsFromSpu(ps3::vsync::ticksToNs(ps3::vsync::fastTicks() - chainT0Ticks));
                    finishRemainingSpuSlicesOnPpu(mem, desc, fallbackCount, cmd.arg0, cmd.arg1);
                    return true;
                }

                case kSpuCmdChainDone:
                {
                    g_spuEngine.vuDataDirtyOnSpu = (cmd.arg2 == 2u);
                    copyVifFromSpu(ctrl->syncOut.vif, mem.vif1_regs);
                    copyVu1FromSpu(ctrl->syncOut.vu1, bind.vu1->state());
                    totalOvrKicks += ctrl->syncOut.totalOvrKicks;
                    if (isDmaWalk)
                    {
                        dmaWalkRegs->tagAddr = ctrl->syncOut.dmaTagAddr;
                        dmaWalkRegs->chcr    = ctrl->syncOut.dmaChcr;
                        dmaWalkRegs->asr0    = ctrl->syncOut.dmaAsr0;
                        dmaWalkRegs->asr1    = ctrl->syncOut.dmaAsr1;
                    }

                    g_spuEngine.accumSpuProf(ctrl->syncOut);
                    ps2xVu1CommitSpuState(&mem, waitTicks + xgTicks,
                                          ctrl->syncOut.slotCalls, ctrl->syncOut.slotTicks,
                                          /*syncCycleNow=*/false);

                    refreshVtxConsumed();
                    ppuLwsync();
                    cons.vtxConsumed = vtxConsumed;
                    cons.cmdReadIdx  = cmdReadIdx;
                    g_spuEngine.cmdReadIdx   = cmdReadIdx;
                    g_spuEngine.vtxSubmitted = vtxSubmitted;
                    g_spuEngine.vtxConsumed  = vtxConsumed;
                    g_spuEngine.lastVuCodeGen = mem.getVU1CodeGeneration();
                    ps2xVif1InvalidateMaskCache();

                    if (totalOvrKicks > 0u && !anyFallbackRan)
                        ps2xVu1SyncPostFastKickVpuStat(&mem);

                    ps2xVif1AddProfNsFromSpu(ps3::vsync::ticksToNs(ps3::vsync::fastTicks() - chainT0Ticks));
                    return true;
                }

                default:
                    break;
                }
            }

            if (!publishedProgress)
            {
                if (__builtin_expect(!usingRsxRing || (vtxSubmitted - vtxConsumed) >= (vtxRingCap >> 2u), 0))
                    refreshVtxConsumed();
                ppuLwsync();
                cons.vtxConsumed = vtxConsumed;
                cons.cmdReadIdx  = cmdReadIdx;
            }
        }
    }
#endif

} // namespace

namespace ps3::spu
{
    void shutdownVif1Spu() noexcept
    {
        g_spuEngine.shutdown();
    }

    SpuSliceDesc *beginDirectVif1SpuChain(PS2Memory &mem, size_t *outCapacity) noexcept
    {
        if (outCapacity)
            *outCapacity = 0u;
#if !(defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__))
        (void)mem;
        return nullptr;
#else
        Ps3SpuVu1Binding bind{};
        uint8_t *vuData = nullptr;
        uint8_t *vuCode = nullptr;
        if (__builtin_expect(!checkSpuChainEligibility(mem, bind, vuData, vuCode), 0))
            return nullptr;
        if (__builtin_expect(!g_spuEngine.slicesBuf && !g_spuEngine.ensureSliceCap(16384u), 0))
        {
            g_spuEngine.syncVuDataFromSpu(vuData);
            return nullptr;
        }
        g_spuEngine.directMem    = &mem;
        g_spuEngine.directVuData = vuData;
        g_spuEngine.directVuCode = vuCode;
        g_spuEngine.directBind   = bind;
        if (outCapacity)
            *outCapacity = g_spuEngine.slicesCap;
        return g_spuEngine.slicesBuf;
#endif
    }

    bool submitDirectVif1SpuChain(PS2Memory &mem, size_t sliceCount) noexcept
    {
#if !(defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__))
        (void)mem;
        (void)sliceCount;
        return false;
#else
        if (__builtin_expect(sliceCount == 0u, 0))
            return true;
        if (__builtin_expect(g_spuEngine.initState <= 0 || !g_spuEngine.slicesBuf ||
                             sliceCount > g_spuEngine.slicesCap, 0))
            return false;

        Ps3SpuVu1Binding bind{};
        uint8_t *vuData = nullptr;
        uint8_t *vuCode = nullptr;
        if (__builtin_expect(g_spuEngine.directMem == &mem, 1))
        {
            bind   = g_spuEngine.directBind;
            vuData = g_spuEngine.directVuData;
            vuCode = g_spuEngine.directVuCode;
            g_spuEngine.directMem = nullptr;
        }
        else if (__builtin_expect(!checkSpuChainEligibility(mem, bind, vuData, vuCode), 0))
        {
            return false;
        }

        const uint64_t chainT0Ticks = ps3::vsync::fastTicks();
        return executePreparedSpuChain(mem, bind, vuData, vuCode, g_spuEngine.slicesBuf, sliceCount, chainT0Ticks);
#endif
    }

    bool runPreparedSpuSlicesOnSpu(PS2Memory &mem, const SpuSliceDesc *descs, size_t sliceCount) noexcept
    {
#if !(defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__))
        (void)mem;
        (void)descs;
        (void)sliceCount;
        return false;
#else
        if (__builtin_expect(!descs || sliceCount == 0u, 0))
            return true;
        if (__builtin_expect((reinterpret_cast<uintptr_t>(descs) & 127u) != 0u, 0))
            return false;

        Ps3SpuVu1Binding bind{};
        uint8_t *vuData = nullptr;
        uint8_t *vuCode = nullptr;
        if (__builtin_expect(!checkSpuChainEligibility(mem, bind, vuData, vuCode), 0))
            return false;

        const uint64_t chainT0Ticks = ps3::vsync::fastTicks();
        return executePreparedSpuChain(mem, bind, vuData, vuCode, descs, sliceCount, chainT0Ticks);
#endif
    }

    bool runDmaWalkVif1ChainOnSpu(
        PS2Memory &mem,
        SpuDmaWalkParams &inOutRegs,
        SpuSliceDesc *spillBuf,
        size_t spillCap) noexcept
    {
#if !(defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__))
        (void)mem;
        (void)inOutRegs;
        (void)spillBuf;
        (void)spillCap;
        return false;
#else
        if (__builtin_expect(!spillBuf || spillCap == 0u ||
                             (reinterpret_cast<uintptr_t>(spillBuf) & 127u) != 0u, 0))
            return false;

        Ps3SpuVu1Binding bind{};
        uint8_t *vuData = nullptr;
        uint8_t *vuCode = nullptr;
        if (__builtin_expect(!checkSpuChainEligibility(mem, bind, vuData, vuCode), 0))
            return false;

        const uint64_t chainT0Ticks = ps3::vsync::fastTicks();
        return executePreparedSpuChain(mem, bind, vuData, vuCode, spillBuf, spillCap, chainT0Ticks, &inOutRegs);
#endif
    }

    bool runVif1ChainOnSpu(PS2Memory &mem, const Ps2Vif1Slice *slices, size_t sliceCount) noexcept
    {
#if !(defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__))
        (void)mem;
        (void)slices;
        (void)sliceCount;
        return false;
#else
        if (__builtin_expect(!slices || sliceCount == 0u, 0))
            return true;

        Ps3SpuVu1Binding bind{};
        uint8_t *vuData = nullptr;
        uint8_t *vuCode = nullptr;
        if (__builtin_expect(!checkSpuChainEligibility(mem, bind, vuData, vuCode), 0))
            return false;

        if (__builtin_expect(!g_spuEngine.ensureSliceCap(static_cast<uint32_t>(sliceCount)), 0))
        {
            g_spuEngine.syncVuDataFromSpu(vuData);
            return false;
        }

        const uint64_t chainT0Ticks = ps3::vsync::fastTicks();

        // Populate 128-byte aligned XDR slice descriptors.
        // Inline <= 8 B slices (every CHCR=0x145 TTE slice!) directly into desc[i].ea so SPE 0
        // avoids ~600K tiny MFC DMA requests per 2s. Both Cell PPU and SPU are Big-Endian, so
        // memcpy(&raw, ptr, sz) places byte 0 at offset 0 of desc[i].ea identically on both sides.
        SpuSliceDesc *const desc = g_spuEngine.slicesBuf;
        for (size_t i = 0u; i < sliceCount; ++i)
        {
            const uint32_t sz = slices[i].size;
            if (__builtin_expect(sz == 8u, 1))
            {
                uint64_t raw;
                std::memcpy(&raw, slices[i].data, 8u);
                desc[i].ea   = raw;
                desc[i].size = kSpuSliceFlagInline | 8u;
                desc[i].pad  = 0u;
            }
            else if (__builtin_expect(sz < 8u, 0))
            {
                uint64_t raw = 0ull;
                if (sz != 0u)
                    std::memcpy(&raw, slices[i].data, sz);
                desc[i].ea   = raw;
                desc[i].size = kSpuSliceFlagInline | sz;
                desc[i].pad  = 0u;
            }
            else
            {
                desc[i].ea   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(slices[i].data));
                desc[i].size = sz;
                desc[i].pad  = 0u;
            }
        }

        return executePreparedSpuChain(mem, bind, vuData, vuCode, g_spuEngine.slicesBuf, sliceCount, chainT0Ticks);
#endif
    }

} // namespace ps3::spu

extern "C" void ps2_prof_spu_breakdown_summary(char *buf, size_t bufSize)
{
    if (!buf || bufSize == 0u)
        return;
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
    static uint64_t s_prevTot = 0u, s_prevDma = 0u, s_prevIn = 0u, s_prevOut = 0u;
    static uint64_t s_prevUnp = 0u, s_prevTm = 0u, s_prevSk = 0u, s_prevDir = 0u;
    const uint64_t tot = g_spuEngine.profTotalTicks.load(std::memory_order_relaxed);
    const uint64_t dma = g_spuEngine.profDmaWalkTicks.load(std::memory_order_relaxed);
    const uint64_t inw = g_spuEngine.profInWaitTicks.load(std::memory_order_relaxed);
    const uint64_t out = g_spuEngine.profOutWaitTicks.load(std::memory_order_relaxed);
    const uint64_t unp = g_spuEngine.profUnpackTicks.load(std::memory_order_relaxed);
    const uint64_t tm  = g_spuEngine.profDmaTagMisses.load(std::memory_order_relaxed);
    const uint64_t sk  = g_spuEngine.profSeekCount.load(std::memory_order_relaxed);
    const uint64_t dir = g_spuEngine.profDirectCount.load(std::memory_order_relaxed);
    auto toMs = [](uint64_t ticks) noexcept -> double {
        return static_cast<double>(ps3::vsync::ticksToNs(ticks)) * 1.0e-6;
    };
    std::snprintf(
        buf, bufSize,
        "tot=%.1f dmaW=%.1f inW=%.1f outW=%.1f unpk=%.1f tM=%llu sk=%llu dir=%llu",
        toMs(tot - s_prevTot), toMs(dma - s_prevDma), toMs(inw - s_prevIn),
        toMs(out - s_prevOut), toMs(unp - s_prevUnp),
        static_cast<unsigned long long>(tm - s_prevTm),
        static_cast<unsigned long long>(sk - s_prevSk),
        static_cast<unsigned long long>(dir - s_prevDir));
    s_prevTot = tot; s_prevDma = dma; s_prevIn = inw; s_prevOut = out;
    s_prevUnp = unp; s_prevTm = tm; s_prevSk = sk; s_prevDir = dir;
#else
    buf[0] = '\0';
#endif
}
