// Cell PPU Host Manager for SPE 2 IOP MIPS-I R3000A Offload Engine.

#include "ppu_spu_iop.h"
#include "ps3_vsync.h"

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wregister"
#include <lv2/spu.h>
#include <sys/event_queue.h>
#include <sys/spu.h>
#include <sys/systime.h>
#include <sys/thread.h>
#pragma GCC diagnostic pop

extern "C"
{
    // Embedded SPU ELF binary assembled via bin2s -a 64 + ppu-as from spu_iop_worker.elf.
    extern const uint8_t  spu_iop_worker_elf[];
    extern const uint32_t spu_iop_worker_elf_size;
}
#endif

namespace godhand::ps3
{
    // Weak symbol resolved to ps3_godhand_hooks.cpp in godhand_ps3.elf; falls back to stderr if standalone.
    __attribute__((weak)) void ttyLog(const char *fmt, ...) noexcept;
}

namespace ps3::spu
{
    bool g_iopSpuActive      = false;
    bool g_iopSpuDcacheDirty = false;
}

namespace
{
    using namespace ps3::spu;

    static void spuIopLog(const char *fmt, ...) noexcept
    {
        char buf[512];
        va_list ap;
        va_start(ap, fmt);
        const int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
        va_end(ap);
        if (n < 0)
            return;
        if (godhand::ps3::ttyLog)
            godhand::ps3::ttyLog("%s", buf);
        else
            std::fprintf(stderr, "%s\n", buf);
    }

    static inline __attribute__((always_inline)) void ppuLwsync() noexcept
    {
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
        asm volatile("lwsync" ::: "memory");
#else
        __sync_synchronize();
#endif
    }

    struct IopSpuEngine
    {
        int initState = 0; // 0 = uninitialized, 1 = active, -1 = disabled/failed

#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
        sysSpuImage       image{};
        bool              imageImported  = false;
        sys_spu_group_t   group          = 0;
        bool              groupCreated   = false;
        sys_spu_thread_t  thread         = 0;
        bool              threadStarted  = false;
        sys_event_queue_t evQueue        = 0;
        bool              evQueueCreated = false;
        bool              evConnected    = false;
#endif

        SpuIopControlBlock   *ctrl           = nullptr;
        SpuIopFastImportSlot *fastImportsBuf = nullptr;
        uint8_t              *scratchBuf     = nullptr;
        SpuIopMmioWrite      *mmioBuf        = nullptr;

        uint64_t attachedRamEa           = 0ull;
        uint32_t cmdSeq                  = 0u;
        uint32_t icacheEpoch             = 1u;
        uint32_t dcacheEpoch             = 1u;
        uint32_t lastSyncedFastImportGen = 0xFFFFFFFFu;
        bool     scratchPpuDirty         = true;

        void freeBuffers() noexcept
        {
            if (ctrl)           { ::operator delete(ctrl, std::align_val_t{128}); ctrl = nullptr; }
            if (fastImportsBuf) { ::operator delete[](fastImportsBuf, std::align_val_t{128}); fastImportsBuf = nullptr; }
            if (scratchBuf)     { ::operator delete[](scratchBuf, std::align_val_t{128}); scratchBuf = nullptr; }
            if (mmioBuf)        { ::operator delete[](mmioBuf, std::align_val_t{128}); mmioBuf = nullptr; }
        }

        bool sendCmdAndWait(uint32_t cmd, uint32_t flags, uint64_t newRamEa = 0ull) noexcept
        {
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
            if (__builtin_expect(initState <= 0 || !ctrl, 0))
                return false;
            const uint32_t seq = ++cmdSeq;
            ctrl->req.cmd         = cmd;
            ctrl->req.seq         = seq;
            ctrl->req.flags       = flags;
            ctrl->req.newRamEa    = newRamEa;
            ctrl->req.icacheEpoch = icacheEpoch;
            ctrl->req.dcacheEpoch = dcacheEpoch;
            ppuLwsync();

            sysSpuThreadWriteSignal(thread, 0u, kIopSpuSigCmd);

            sys_event_t ev{};
            for (;;)
            {
                const s32 ret = sysEventQueueReceive(evQueue, &ev, 0ull);
                if (__builtin_expect(ret != 0, 0))
                    return false;
                if (__builtin_expect(static_cast<uint32_t>(ev.data_3) == seq, 1))
                    break;
            }
            ppuLwsync();
            g_iopSpuDcacheDirty = (ctrl->reply.dcacheDirty != 0u);
            return true;
#else
            (void)cmd;
            (void)flags;
            (void)newRamEa;
            return false;
#endif
        }

        bool init(uint8_t *ramPtr) noexcept
        {
            if (initState != 0)
            {
                if (initState > 0 && ramPtr &&
                    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ramPtr)) != attachedRamEa)
                {
                    updateRamEa(ramPtr);
                }
                return initState > 0;
            }

            // SPE 2 IOP MIPS-I Offload Engine: opt-in only (set PS2X_SPU_IOP=1).
            // Real-hardware profiling proved SPE 2 IOP runs at ~65% audio speed under 2P split-screen
            // (saturating SPE 2 at 1981ms/2s and causing EE sceSifCallRpc iopJ stalls up to 852ms/2s),
            // whereas the PPU IOP interpreter keeps iopJ at ~5ms avg and 100% audio rate.
            if (const char *v = std::getenv("PS2X_SPU_IOP"); !(v && v[0] == '1' && v[1] == '\0'))
            {
                initState = -1;
                g_iopSpuActive = false;
                spuIopLog("[SPU-IOP] Default PPU IOP interpreter active (set PS2X_SPU_IOP=1 to opt into SPE 2)");
                return false;
            }
            // Fall back cleanly to PPU diagnostic interpreter when PC tracing/histogramming is enabled.
            if (const char *v = std::getenv("PS2X_IOP_TRACE_PC"); v && *v)
            {
                initState = -1;
                return false;
            }
            if (const char *v = std::getenv("PS2X_IOP_PC_HIST"); v && *v && std::strtod(v, nullptr) > 0.0)
            {
                initState = -1;
                return false;
            }

            if (!ramPtr || (reinterpret_cast<uintptr_t>(ramPtr) & 127u) != 0u)
            {
                spuIopLog("[SPU-IOP] WARN: IOP RAM not 128B-aligned (%p); using PPU path",
                          static_cast<const void *>(ramPtr));
                initState = -1;
                return false;
            }

#if !(defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__))
            initState = -1;
            return false;
#else
            ctrl           = new (std::align_val_t{128}, std::nothrow) SpuIopControlBlock();
            fastImportsBuf = new (std::align_val_t{128}, std::nothrow) SpuIopFastImportSlot[kIopSpuFastImportCap];
            scratchBuf     = new (std::align_val_t{128}, std::nothrow) uint8_t[kIopSpuScratchSize];
            mmioBuf        = new (std::align_val_t{128}, std::nothrow) SpuIopMmioWrite[kIopSpuMmioBufCap];
            if (!ctrl || !fastImportsBuf || !scratchBuf || !mmioBuf)
            {
                spuIopLog("[SPU-IOP] WARN: XDR buffer allocation failed; falling back to PPU");
                freeBuffers();
                initState = -1;
                return false;
            }

            std::memset(ctrl, 0, sizeof(SpuIopControlBlock));
            std::memset(fastImportsBuf, 0xFF, sizeof(SpuIopFastImportSlot) * kIopSpuFastImportCap);
            for (uint32_t i = 0u; i < kIopSpuFastImportCap; ++i)
                fastImportsBuf[i].kind = kIopFastImpNone;
            std::memset(scratchBuf, 0, kIopSpuScratchSize);
            std::memset(mmioBuf, 0, sizeof(SpuIopMmioWrite) * kIopSpuMmioBufCap);

            attachedRamEa = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ramPtr));
            ctrl->initCfg.ramEa         = attachedRamEa;
            ctrl->initCfg.fastImportsEa = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fastImportsBuf));
            ctrl->initCfg.scratchEa     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(scratchBuf));
            ctrl->initCfg.mmioBufEa     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mmioBuf));
            ctrl->initCfg.abiVersion    = kIopSpuAbiVersion;
            ctrl->initCfg.spup          = kIopSpuEventPort;

            cmdSeq                  = 0u;
            icacheEpoch             = 1u;
            dcacheEpoch             = 1u;
            lastSyncedFastImportGen = 0xFFFFFFFFu;
            scratchPpuDirty         = true;
            g_iopSpuDcacheDirty     = false;
            ppuLwsync();

            // Initialize LV2 SPU subsystem (gracefully ignore already-initialized return code).
            (void)sysSpuInitialize(6u, 0u);

            sys_event_queue_attr_t evAttr{};
            evAttr.attr_protocol = SYS_EVENT_QUEUE_FIFO;
            evAttr.type          = SYS_EVENT_QUEUE_PPU;
            std::memcpy(evAttr.name, "iop_evq", 8);
            const s32 evRet = sysEventQueueCreate(&evQueue, &evAttr, SYS_EVENT_QUEUE_KEY_LOCAL, 8);
            if (evRet != 0)
            {
                spuIopLog("[SPU-IOP] WARN: sysEventQueueCreate failed (0x%08x); falling back to PPU",
                          static_cast<unsigned int>(evRet));
                freeBuffers();
                initState = -1;
                return false;
            }
            evQueueCreated = true;

            const s32 impRet = sysSpuImageImport(&image, spu_iop_worker_elf, SPU_IMAGE_PROTECT);
            if (impRet != 0)
            {
                spuIopLog("[SPU-IOP] WARN: sysSpuImageImport failed (0x%08x, elfSize=%u); falling back to PPU",
                          static_cast<unsigned int>(impRet),
                          static_cast<unsigned int>(spu_iop_worker_elf_size));
                shutdown();
                initState = -1;
                return false;
            }
            imageImported = true;

            sysSpuThreadGroupAttribute grpAttr{};
            sysSpuThreadGroupAttributeInitialize(grpAttr);
            sysSpuThreadGroupAttributeName(grpAttr, "gh_iop_cpu_grp");
            sysSpuThreadGroupAttributeType(grpAttr, SPU_THREAD_GROUP_TYPE_NORMAL);

            // Independent SPU thread group at priority 120 (concurrent with SPE 0 VIF1 and SPE 1 SPU2).
            const s32 grpRet = sysSpuThreadGroupCreate(&group, 1u, 120u, &grpAttr);
            if (grpRet != 0)
            {
                spuIopLog("[SPU-IOP] WARN: sysSpuThreadGroupCreate failed (0x%08x); falling back to PPU",
                          static_cast<unsigned int>(grpRet));
                shutdown();
                initState = -1;
                return false;
            }
            groupCreated = true;

            sysSpuThreadAttribute thrAttr{};
            sysSpuThreadAttributeInitialize(thrAttr);
            sysSpuThreadAttributeName(thrAttr, "gh_iop_spu2");
            sysSpuThreadAttributeOption(thrAttr, SPU_THREAD_ATTR_NONE);

            sysSpuThreadArgument thrArg{};
            sysSpuThreadArgumentInitialize(thrArg);
            thrArg.arg0 = static_cast<u64>(reinterpret_cast<uintptr_t>(ctrl));

            const s32 thrRet = sysSpuThreadInitialize(&thread, group, 0u, &image, &thrAttr, &thrArg);
            if (thrRet != 0)
            {
                spuIopLog("[SPU-IOP] WARN: sysSpuThreadInitialize failed (0x%08x); falling back to PPU",
                          static_cast<unsigned int>(thrRet));
                shutdown();
                initState = -1;
                return false;
            }

            sysSpuThreadSetConfiguration(thread, SPU_SIGNAL1_OVERWRITE);

            const s32 connRet = sysSpuThreadConnectEvent(thread, evQueue, SPU_THREAD_EVENT_USER, kIopSpuEventPort);
            if (connRet != 0)
            {
                spuIopLog("[SPU-IOP] WARN: sysSpuThreadConnectEvent failed (0x%08x); falling back to PPU",
                          static_cast<unsigned int>(connRet));
                shutdown();
                initState = -1;
                return false;
            }
            evConnected = true;

            const s32 startRet = sysSpuThreadGroupStart(group);
            if (startRet != 0)
            {
                spuIopLog("[SPU-IOP] WARN: sysSpuThreadGroupStart failed (0x%08x); falling back to PPU",
                          static_cast<unsigned int>(startRet));
                shutdown();
                initState = -1;
                return false;
            }
            threadStarted = true;

            // Cold RPCS3 SPU cache compilation can delay worker startup substantially.
            // Use the monotonic Cell timebase and bounded event waits for a real 30 second limit.
            sys_event_t ev{};
            s32 waitRet = 0;
            const uint64_t readyDeadlineNs = ps3::vsync::monotonicNs() + 30000000000ULL;
            bool ready = false;
            do
            {
                waitRet = sysEventQueueReceive(evQueue, &ev, 1000000ull);
                ppuLwsync();
                if (waitRet == 0 && ctrl->reply.readyMagic == kIopSpuReadyMagic)
                {
                    ready = true;
                    break;
                }
            } while (ps3::vsync::monotonicNs() < readyDeadlineNs);
            if (!ready)
            {
                spuIopLog("[SPU-IOP] WARN: SPE 2 worker handshake failed (ret=0x%08x, magic=0x%08x); falling back to PPU",
                          static_cast<unsigned int>(waitRet),
                          static_cast<unsigned int>(ctrl->reply.readyMagic));
                shutdown();
                initState = -1;
                return false;
            }

            std::atexit(&ps3::spu::shutdownIopSpu);
            initState = 1;
            g_iopSpuActive = true;

            spuIopLog("[SPU-IOP] SPE 2 IOP MIPS-I Engine ONLINE "
                      "(grp=gh_iop_cpu_grp, prio=120, elf=%u B, icache=64 KiB 4-way, dcache=64 KiB 4-way WB, mmioBuf=%u, eventPort=%u)",
                      static_cast<unsigned int>(spu_iop_worker_elf_size),
                      static_cast<unsigned int>(kIopSpuMmioBufCap),
                      static_cast<unsigned int>(kIopSpuEventPort));
            return true;
#endif
        }

        void updateRamEa(uint8_t *ramPtr) noexcept
        {
            if (initState <= 0 || !ramPtr)
                return;
            const uint64_t newEa = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ramPtr));
            if (newEa == attachedRamEa)
                return;
            if ((newEa & 127ull) != 0ull)
            {
                spuIopLog("[SPU-IOP] WARN: new IOP RAM EA 0x%llx not 128B-aligned; shutting down SPE 2",
                          static_cast<unsigned long long>(newEa));
                shutdown();
                return;
            }
            ++icacheEpoch;
            ++dcacheEpoch;
            attachedRamEa = newEa;
            scratchPpuDirty = true;
            sendCmdAndWait(kIopSpuCmdUpdateRamEa, kIopSpuFlagInvalidateIcache, newEa);
        }

        const SpuIopReply *execSlice(const IopSpuSliceParams &params,
                                     const SpuIopMmioWrite *&mmioWritesOut,
                                     uint32_t &mmioCountOut) noexcept
        {
            mmioWritesOut = nullptr;
            mmioCountOut  = 0u;
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
            if (__builtin_expect(initState <= 0 || !ctrl, 0))
                return nullptr;

            uint32_t flags = 0u;
            if (params.checkIntrEnableBreak)
                flags |= kIopSpuFlagCheckIntrEnableBreak;
            if (params.criBase != 0xFFFFFFFFu)
                flags |= kIopSpuFlagCriHleEnabled;
            if (params.spu2DmaProgressEnabled)
                flags |= kIopSpuFlagSpu2DmaProgressOn;

            if (__builtin_expect(params.fastImports && params.fastImportsGen != lastSyncedFastImportGen, 0))
            {
                std::memcpy(fastImportsBuf, params.fastImports, sizeof(SpuIopFastImportSlot) * kIopSpuFastImportCap);
                lastSyncedFastImportGen = params.fastImportsGen;
                flags |= kIopSpuFlagSyncFastImports;
            }
            if (__builtin_expect(scratchPpuDirty && params.scratchPtr != nullptr, 0))
            {
                std::memcpy(scratchBuf, params.scratchPtr, kIopSpuScratchSize);
                scratchPpuDirty = false;
                flags |= kIopSpuFlagSyncScratchIn;
            }

            SpuIopRequest &r = ctrl->req;
            r.maxSteps        = params.maxSteps;
            r.baseTotalCycles = params.baseTotalCycles;
            r.criBase         = params.criBase;
            r.currentThreadId = params.currentThreadId;
            std::memcpy(r.gpr, params.gpr, sizeof(r.gpr));
            r.hi              = params.hi;
            r.lo              = params.lo;
            r.pc              = params.pc;
            r.cop0Status      = params.cop0Status;
            r.branchPending   = params.branchPending;
            r.branchTarget    = params.branchTarget;
            r.pendingLoadReg  = params.pendingLoadReg;
            r.pendingLoadVal  = params.pendingLoadVal;
            r.iStat           = params.iStat;
            r.iMask           = params.iMask;
            r.iCtrl           = params.iCtrl;
            r.reserved0       = 0u;
            r.spu2Dma[0]      = params.spu2Dma[0];
            r.spu2Dma[1]      = params.spu2Dma[1];

            if (__builtin_expect(!sendCmdAndWait(kIopSpuCmdExecSlice, flags), 0))
                return nullptr;

            const SpuIopReply &rep = ctrl->reply;
            if (__builtin_expect(rep.scratchDirty != 0u && params.scratchPtr != nullptr, 0))
                std::memcpy(params.scratchPtr, scratchBuf, kIopSpuScratchSize);
            if (__builtin_expect(rep.mmioWriteCount != 0u, 0))
            {
                mmioWritesOut = mmioBuf;
                mmioCountOut  = (rep.mmioWriteCount <= kIopSpuMmioBufCap) ? rep.mmioWriteCount : kIopSpuMmioBufCap;
            }
            return &rep;
#else
            (void)params;
            return nullptr;
#endif
        }

        void shutdown() noexcept
        {
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
            if (threadStarted)
            {
                sysSpuThreadWriteSignal(thread, 0u, kIopSpuSigShutdown);
                u32 cause = 0u, status = 0u;
                sysSpuThreadGroupJoin(group, &cause, &status);
                threadStarted = false;
            }
            if (evConnected)
            {
                sysSpuThreadDisconnectEvent(thread, SPU_THREAD_EVENT_USER, kIopSpuEventPort);
                evConnected = false;
            }
            if (groupCreated)
            {
                sysSpuThreadGroupDestroy(group);
                groupCreated = false;
            }
            if (evQueueCreated)
            {
                sysEventQueueDestroy(evQueue, SYS_EVENT_QUEUE_FORCE_DESTROY);
                evQueueCreated = false;
            }
            if (imageImported)
            {
                sysSpuImageClose(&image);
                imageImported = false;
            }
#endif
            freeBuffers();
            attachedRamEa       = 0ull;
            g_iopSpuActive      = false;
            g_iopSpuDcacheDirty = false;
            if (initState == 1)
                initState = -1;
        }
    };

    IopSpuEngine g_iopSpuEngine{};
} // namespace

namespace ps3::spu
{
    bool initIopSpu(uint8_t *ramPtr) noexcept
    {
        return g_iopSpuEngine.init(ramPtr);
    }

    void shutdownIopSpu() noexcept
    {
        g_iopSpuEngine.shutdown();
    }

    void updateIopSpuRamEa(uint8_t *ramPtr) noexcept
    {
        g_iopSpuEngine.updateRamEa(ramPtr);
    }

    void flushIopSpuDcacheSlow() noexcept
    {
        if (__builtin_expect(g_iopSpuEngine.initState <= 0 || !g_iopSpuDcacheDirty, 0))
            return;
        g_iopSpuEngine.sendCmdAndWait(kIopSpuCmdFlushDirty, 0u);
    }

    void notifyIopSpuPpuRamWriteSlow() noexcept
    {
        if (__builtin_expect(g_iopSpuEngine.initState <= 0, 0))
            return;
        if (__builtin_expect(g_iopSpuDcacheDirty, 0))
        {
            ++g_iopSpuEngine.dcacheEpoch;
            g_iopSpuEngine.sendCmdAndWait(kIopSpuCmdFlushAndInvalidate, 0u);
        }
        else
        {
            ++g_iopSpuEngine.dcacheEpoch;
        }
    }

    void invalidateIopSpuDcacheSlow() noexcept
    {
        if (__builtin_expect(g_iopSpuEngine.initState <= 0, 0))
            return;
        ++g_iopSpuEngine.dcacheEpoch;
    }

    void flushAndInvalidateIopSpuAllSlow() noexcept
    {
        if (__builtin_expect(g_iopSpuEngine.initState <= 0, 0))
            return;
        ++g_iopSpuEngine.icacheEpoch;
        ++g_iopSpuEngine.dcacheEpoch;
        g_iopSpuEngine.scratchPpuDirty = true;
        if (g_iopSpuDcacheDirty)
            g_iopSpuEngine.sendCmdAndWait(kIopSpuCmdFlushAndInvalidate, kIopSpuFlagInvalidateIcache);
    }

    void discardAndInvalidateIopSpuAllSlow() noexcept
    {
        if (__builtin_expect(g_iopSpuEngine.initState <= 0, 0))
            return;
        ++g_iopSpuEngine.icacheEpoch;
        ++g_iopSpuEngine.dcacheEpoch;
        g_iopSpuEngine.scratchPpuDirty = true;
        if (g_iopSpuDcacheDirty)
            g_iopSpuEngine.sendCmdAndWait(kIopSpuCmdInvalidateDcache, kIopSpuFlagInvalidateIcache);
    }

    void markIopSpuScratchDirtyOnPpuSlow() noexcept
    {
        g_iopSpuEngine.scratchPpuDirty = true;
    }

    const SpuIopReply *execIopSpuSlice(const IopSpuSliceParams &params,
                                       const SpuIopMmioWrite *&mmioWritesOut,
                                       uint32_t &mmioCountOut) noexcept
    {
        return g_iopSpuEngine.execSlice(params, mmioWritesOut, mmioCountOut);
    }

} // namespace ps3::spu
