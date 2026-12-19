// Cell PPU Host Manager for SPE 1 Asynchronous SPU2 Audio Synthesizer.

#include "ppu_spu_spu2.h"
#include "ps3_vsync.h"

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
    // Embedded SPU ELF binary assembled via bin2s -a 64 + ppu-as from spu_spu2_worker.elf.
    extern const uint8_t  spu_spu2_worker_elf[];
    extern const uint32_t spu_spu2_worker_elf_size;
}
#endif

namespace
{
    using namespace ps3::spu2;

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

    struct Spu2SpuEngine
    {
        int initState = 0; // 0 = uninitialized, 1 = active, -1 = disabled/failed

#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
        sysSpuImage       image{};
        bool              imageImported  = false;
        sys_spu_group_t   group          = 0;
        bool              groupCreated   = false;
        sys_spu_thread_t  thread         = 0;
        bool              threadStarted  = false;
        sys_event_queue_t syncEvQueue    = 0;
        bool              syncEvCreated  = false;
        bool              syncEvConnected = false;
#endif

        Spu2ControlBlock *ctrl      = nullptr;
        Spu2Cmd          *cmdRing   = nullptr;
        uint32_t         *pcmRing   = nullptr; // Packed BE { int16_t L, int16_t R }
        uint8_t          *admaRing  = nullptr;
        Spu2FullState    *fullState = nullptr;
        int16_t          *interpBuf = nullptr; // 256 * 4 int16_t = 2048 B

        uint64_t          attachedRamEa = 0ull;
        uint32_t          pendingCmdWriteIdx   = 0u;
        uint32_t          publishedCmdWriteIdx = 0u;
        uint32_t          pendingSamples       = 0u;
        uint32_t          pcmReadIdx           = 0u;
        uint32_t          admaWriteIdx         = 0u;
        uint32_t          syncSeq              = 0u;

        void freeBuffers() noexcept
        {
            if (ctrl)      { ::operator delete(ctrl, std::align_val_t{128}); ctrl = nullptr; }
            if (cmdRing)   { ::operator delete[](cmdRing, std::align_val_t{128}); cmdRing = nullptr; }
            if (pcmRing)   { ::operator delete[](pcmRing, std::align_val_t{128}); pcmRing = nullptr; }
            if (admaRing)  { ::operator delete[](admaRing, std::align_val_t{128}); admaRing = nullptr; }
            if (fullState) { ::operator delete(fullState, std::align_val_t{128}); fullState = nullptr; }
            if (interpBuf) { ::operator delete[](interpBuf, std::align_val_t{128}); interpBuf = nullptr; }
        }

        void drainPcm(PcmSinkFn sink, void *sinkCtx, uint32_t minFrames = 0u) noexcept
        {
            if (__builtin_expect(initState <= 0 || !ctrl, 0))
                return;

            const volatile uint32_t *const writeIdxPtr = &ctrl->producer.pcmWriteIdx;
            const uint32_t writeIdx = *writeIdxPtr;
            uint32_t remaining = writeIdx - pcmReadIdx;
            if (remaining == 0u || remaining < minFrames)
                return;

            ppuLwsync(); // Acquire before reading PCM frames written by SPE 1.

            if (__builtin_expect(remaining > kSpu2PcmRingFrames, 0))
                remaining = kSpu2PcmRingFrames;

            uint32_t curRead = pcmReadIdx;
            while (remaining != 0u)
            {
                const uint32_t pos = curRead & kSpu2PcmRingMask;
                const uint32_t toWrap = kSpu2PcmRingFrames - pos;
                const uint32_t take = (remaining < toWrap) ? remaining : toWrap;
                if (sink)
                {
                    const int16_t *const samples = reinterpret_cast<const int16_t *>(pcmRing + pos);
                    sink(sinkCtx, samples, static_cast<size_t>(take) * 2u);
                }
                curRead   += take;
                remaining -= take;
            }

            pcmReadIdx = curRead;
            ppuLwsync();
            ctrl->consumer.pcmReadIdx = pcmReadIdx;
        }

        void publishAndWake(bool forceSignal = false) noexcept
        {
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
            if (pendingCmdWriteIdx == publishedCmdWriteIdx)
                return;
            ppuLwsync();
            ctrl->consumer.cmdWriteIdx = pendingCmdWriteIdx;
            publishedCmdWriteIdx = pendingCmdWriteIdx;
            pendingSamples = 0u;
            // Full StoreLoad barrier (Dekker): ensures cmdWriteIdx is visible to SPE 1 before
            // reading producer.sleeping so SPE 1 can never miss a wakeup.
            __asm__ volatile("sync" ::: "memory");
            const volatile uint32_t *const sleepingPtr = &ctrl->producer.sleeping;
            if (forceSignal || *sleepingPtr != 0u)
                sysSpuThreadWriteSignal(thread, 0u, kSpu2SigWake);
#else
            (void)forceSignal;
#endif
        }

        void waitCmdSpace(uint32_t needed, PcmSinkFn sink, void *sinkCtx) noexcept
        {
            const volatile uint32_t *const readIdxPtr = &ctrl->producer.cmdReadIdx;
            if (__builtin_expect((pendingCmdWriteIdx - *readIdxPtr) + needed <= kSpu2CmdRingCap, 1))
                return;

            publishAndWake();
            uint32_t spins = 0u;
            for (;;)
            {
                drainPcm(sink, sinkCtx);
                if ((pendingCmdWriteIdx - *readIdxPtr) + needed <= kSpu2CmdRingCap)
                    return;
                ppuSmtLowPrio();
                for (uint32_t k = 0u; k < 64u; ++k)
                {
                    if ((pendingCmdWriteIdx - *readIdxPtr) + needed <= kSpu2CmdRingCap)
                    {
                        ppuSmtMedPrio();
                        return;
                    }
                }
                ppuSmtMedPrio();
                if ((++spins & 63u) == 0u)
                {
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
                    sysSpuThreadWriteSignal(thread, 0u, kSpu2SigWake);
                    sysThreadYield();
#endif
                }
            }
        }

        void waitAdmaSpace(PcmSinkFn sink, void *sinkCtx) noexcept
        {
            const volatile uint32_t *const admaReadPtr = &ctrl->producer.admaReadIdx;
            if (__builtin_expect((admaWriteIdx - *admaReadPtr) < kSpu2AdmaRingSlots, 1))
                return;

            publishAndWake();
            uint32_t spins = 0u;
            for (;;)
            {
                drainPcm(sink, sinkCtx);
                if ((admaWriteIdx - *admaReadPtr) < kSpu2AdmaRingSlots)
                    return;
                ppuSmtLowPrio();
                for (uint32_t k = 0u; k < 64u; ++k)
                {
                    if ((admaWriteIdx - *admaReadPtr) < kSpu2AdmaRingSlots)
                    {
                        ppuSmtMedPrio();
                        return;
                    }
                }
                ppuSmtMedPrio();
                if ((++spins & 63u) == 0u)
                {
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
                    sysSpuThreadWriteSignal(thread, 0u, kSpu2SigWake);
                    sysThreadYield();
#endif
                }
            }
        }

        void pushCmd(const Spu2Cmd &cmd, PcmSinkFn sink, void *sinkCtx) noexcept
        {
            waitCmdSpace(1u, sink, sinkCtx);
            cmdRing[pendingCmdWriteIdx & kSpu2CmdRingMask] = cmd;
            ++pendingCmdWriteIdx;
            if (__builtin_expect((pendingCmdWriteIdx - publishedCmdWriteIdx) >= 256u, 0))
                publishAndWake();
        }

        bool init(uint16_t *ramPtr, const int16_t (*interpTable)[4], uint32_t configFlags) noexcept
        {
            if (initState != 0)
            {
                if (initState > 0 && ramPtr && static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ramPtr)) != attachedRamEa)
                    updateRamEa(ramPtr, nullptr, nullptr);
                return initState > 0;
            }

            // Runtime kill switch (default ON on PS3 unless PS2X_SPU_AUDIO=0).
            if (const char *v = std::getenv("PS2X_SPU_AUDIO"); v && v[0] == '0' && v[1] == '\0')
            {
                initState = -1;
                std::fprintf(stderr, "[SPU-SPU2] Disabled via PS2X_SPU_AUDIO=0; using PPU SPU2 path\n");
                return false;
            }
            // Fall back cleanly to PPU diagnostic path when verbose SPU2 logs or ADMA dump are requested.
            if (const char *v = std::getenv("PS2X_AUDIO_OFF"); v && *v && *v != '0')
            {
                initState = -1;
                return false;
            }
            if (const char *v = std::getenv("PS2X_SPU2_LOG"); v && *v && *v != '0')
            {
                initState = -1;
                return false;
            }
            if (const char *v = std::getenv("PS2X_ADMA_DUMP"); v && *v)
            {
                initState = -1;
                return false;
            }

            if (!ramPtr || !interpTable || (reinterpret_cast<uintptr_t>(ramPtr) & 127u) != 0u)
            {
                std::fprintf(stderr, "[SPU-SPU2] WARN: SPU2 RAM not 128B-aligned (%p); using PPU path\n",
                             static_cast<const void *>(ramPtr));
                initState = -1;
                return false;
            }

#if !(defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__))
            (void)configFlags;
            initState = -1;
            return false;
#else
            ctrl      = new (std::align_val_t{128}, std::nothrow) Spu2ControlBlock();
            cmdRing   = new (std::align_val_t{128}, std::nothrow) Spu2Cmd[kSpu2CmdRingCap];
            pcmRing   = new (std::align_val_t{128}, std::nothrow) uint32_t[kSpu2PcmRingFrames];
            admaRing  = new (std::align_val_t{128}, std::nothrow) uint8_t[kSpu2AdmaRingSlots * kSpu2AdmaBlockBytes];
            fullState = new (std::align_val_t{128}, std::nothrow) Spu2FullState();
            interpBuf = new (std::align_val_t{128}, std::nothrow) int16_t[256u * 4u];
            if (!ctrl || !cmdRing || !pcmRing || !admaRing || !fullState || !interpBuf)
            {
                std::fprintf(stderr, "[SPU-SPU2] WARN: XDR buffer allocation failed; using PPU path\n");
                freeBuffers();
                initState = -1;
                return false;
            }

            std::memset(ctrl, 0, sizeof(Spu2ControlBlock));
            std::memset(cmdRing, 0, sizeof(Spu2Cmd) * kSpu2CmdRingCap);
            std::memset(pcmRing, 0, sizeof(uint32_t) * kSpu2PcmRingFrames);
            std::memset(admaRing, 0, kSpu2AdmaRingSlots * kSpu2AdmaBlockBytes);
            std::memset(fullState, 0, sizeof(Spu2FullState));
            std::memcpy(interpBuf, interpTable, 256u * 4u * sizeof(int16_t));

            attachedRamEa = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ramPtr));
            ctrl->initCfg.ramEa         = attachedRamEa;
            ctrl->initCfg.cmdRingEa     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cmdRing));
            ctrl->initCfg.pcmRingEa     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pcmRing));
            ctrl->initCfg.admaRingEa    = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(admaRing));
            ctrl->initCfg.fullStateEa   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fullState));
            ctrl->initCfg.interpTableEa = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(interpBuf));
            ctrl->initCfg.configFlags   = configFlags;
            ctrl->initCfg.abiVersion    = kSpu2AbiVersion;

            pendingCmdWriteIdx   = 0u;
            publishedCmdWriteIdx = 0u;
            pendingSamples       = 0u;
            pcmReadIdx           = 0u;
            admaWriteIdx         = 0u;
            syncSeq              = 0u;
            ppuLwsync();

            // Initialize LV2 SPU subsystem (gracefully ignore already-initialized return code).
            const s32 initRet = sysSpuInitialize(6u, 0u);
            if (initRet != 0)
            {
                std::fprintf(stderr, "[SPU-SPU2] NOTE: sysSpuInitialize(6,0) returned 0x%08x (may already be initialized)\n",
                             static_cast<unsigned int>(initRet));
            }

            const s32 impRet = sysSpuImageImport(&image, spu_spu2_worker_elf, SPU_IMAGE_PROTECT);
            if (impRet != 0)
            {
                std::fprintf(stderr, "[SPU-SPU2] WARN: sysSpuImageImport failed (0x%08x, elfSize=%u); falling back to PPU\n",
                             static_cast<unsigned int>(impRet),
                             static_cast<unsigned int>(spu_spu2_worker_elf_size));
                freeBuffers();
                initState = -1;
                return false;
            }
            imageImported = true;

            sysSpuThreadGroupAttribute grpAttr{};
            sysSpuThreadGroupAttributeInitialize(grpAttr);
            sysSpuThreadGroupAttributeName(grpAttr, "gh_spu2_audio_grp");
            sysSpuThreadGroupAttributeType(grpAttr, SPU_THREAD_GROUP_TYPE_NORMAL);

            // Independent SPU thread group at priority 110 (runs concurrently with SPE 0 VIF1 group).
            const s32 grpRet = sysSpuThreadGroupCreate(&group, 1u, 110u, &grpAttr);
            if (grpRet != 0)
            {
                std::fprintf(stderr, "[SPU-SPU2] WARN: sysSpuThreadGroupCreate failed (0x%08x); falling back to PPU\n",
                             static_cast<unsigned int>(grpRet));
                shutdown();
                initState = -1;
                return false;
            }
            groupCreated = true;

            sysSpuThreadAttribute thrAttr{};
            sysSpuThreadAttributeInitialize(thrAttr);
            sysSpuThreadAttributeName(thrAttr, "gh_spu2_spu1");
            sysSpuThreadAttributeOption(thrAttr, SPU_THREAD_ATTR_NONE);

            sysSpuThreadArgument thrArg{};
            sysSpuThreadArgumentInitialize(thrArg);
            thrArg.arg0 = static_cast<u64>(reinterpret_cast<uintptr_t>(ctrl));

            const s32 thrRet = sysSpuThreadInitialize(&thread, group, 0u, &image, &thrAttr, &thrArg);
            if (thrRet != 0)
            {
                std::fprintf(stderr, "[SPU-SPU2] WARN: sysSpuThreadInitialize failed (0x%08x); falling back to PPU\n",
                             static_cast<unsigned int>(thrRet));
                shutdown();
                initState = -1;
                return false;
            }

            sysSpuThreadSetConfiguration(thread, SPU_SIGNAL1_OVERWRITE);

            // Connect LV2 event queue on SPU event port 3 so sync() sleeps with 0% PPU SMT CPU
            // instead of busy-spinning on ctrl->producer.syncSeqAck.
            {
                sys_event_queue_attr_t evAttr{};
                evAttr.attr_protocol = SYS_EVENT_QUEUE_FIFO;
                evAttr.type          = SYS_EVENT_QUEUE_PPU;
                std::memcpy(evAttr.name, "spu2evq", 8);
                if (sysEventQueueCreate(&syncEvQueue, &evAttr, SYS_EVENT_QUEUE_KEY_LOCAL, 8) == 0)
                {
                    syncEvCreated = true;
                    if (sysSpuThreadConnectEvent(thread, syncEvQueue, SPU_THREAD_EVENT_USER, 3u) == 0)
                    {
                        syncEvConnected = true;
                    }
                    else
                    {
                        sysEventQueueDestroy(syncEvQueue, SYS_EVENT_QUEUE_FORCE_DESTROY);
                        syncEvCreated = false;
                    }
                }
            }

            const s32 startRet = sysSpuThreadGroupStart(group);
            if (startRet != 0)
            {
                std::fprintf(stderr, "[SPU-SPU2] WARN: sysSpuThreadGroupStart failed (0x%08x); falling back to PPU\n",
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
                if (*readyPtr == kSpu2ReadyMagic)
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
                std::fprintf(stderr, "[SPU-SPU2] WARN: SPE 1 worker handshake timed out; falling back to PPU\n");
                shutdown();
                initState = -1;
                return false;
            }

            std::atexit(&ps3::spu2::shutdownSpu2Spu);
            initState = 1;

            const double xdrKiB = static_cast<double>(
                sizeof(Spu2ControlBlock) +
                sizeof(Spu2Cmd) * kSpu2CmdRingCap +
                sizeof(uint32_t) * kSpu2PcmRingFrames +
                kSpu2AdmaRingSlots * kSpu2AdmaBlockBytes +
                sizeof(Spu2FullState) +
                256u * 4u * sizeof(int16_t)) / 1024.0;
            std::fprintf(stderr,
                         "[SPU-SPU2] SPE 1 Audio Synthesizer ONLINE "
                         "(elf=%u B, cmdRing=%u, pcmRing=%u frames, admaRing=%u KiB, lsCache=64 KiB 4-way, XDR=%.1f KiB)\n",
                         static_cast<unsigned int>(spu_spu2_worker_elf_size),
                         static_cast<unsigned int>(kSpu2CmdRingCap),
                         static_cast<unsigned int>(kSpu2PcmRingFrames),
                         static_cast<unsigned int>((kSpu2AdmaRingSlots * kSpu2AdmaBlockBytes) / 1024u),
                         xdrKiB);
            return true;
#endif
        }

        void updateRamEa(uint16_t *ramPtr, PcmSinkFn sink, void *sinkCtx) noexcept
        {
            if (initState <= 0 || !ramPtr)
                return;
            const uint64_t newEa = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ramPtr));
            if (newEa == attachedRamEa)
                return;
            attachedRamEa = newEa;
            Spu2Cmd cmd{};
            cmd.op   = kSpu2CmdSetRamEa;
            cmd.arg0 = static_cast<uint32_t>(newEa & 0xFFFFFFFFull);
            cmd.arg1 = static_cast<uint32_t>(newEa >> 32u);
            cmd.arg2 = 0u;
            pushCmd(cmd, sink, sinkCtx);
        }

        void sync(uint32_t syncFlags, Spu2StatusSnapshot *outSnapshot, PcmSinkFn sink, void *sinkCtx) noexcept
        {
            if (initState <= 0 || !ctrl)
                return;

            const uint32_t seq = ++syncSeq;
            Spu2Cmd cmd{};
            cmd.op   = kSpu2CmdSync;
            cmd.arg0 = seq;
            cmd.arg1 = syncFlags;
            cmd.arg2 = 0u;
            pushCmd(cmd, sink, sinkCtx);
            publishAndWake();

            const volatile uint32_t *const ackPtr = &ctrl->producer.syncSeqAck;
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
            if (__builtin_expect(syncEvConnected, 1))
            {
                // Event-driven wait via LV2 sysEventQueueReceive (0% PPU SMT CPU burn while SPE 1
                // finishes mixing and writes snapshot). Timeout safety net of 2000 us drains PCM
                // if pcmRing ever backpressures SPE 1 during a huge sync batch.
                // Every kSpu2CmdSync sends exactly 1 event with data_3 == seq, so we always
                // consume that event to keep the 8-slot LV2 queue strictly balanced.
                for (;;)
                {
                    drainPcm(sink, sinkCtx);
                    sys_event_t ev{};
                    const s32 ret = sysEventQueueReceive(syncEvQueue, &ev, 2000ull);
                    if (ret == 0 && static_cast<uint32_t>(ev.data_3) == seq)
                        break;
                    if (*ackPtr == seq)
                    {
                        sysEventQueueDrain(syncEvQueue);
                        break;
                    }
                }
            }
            else
#endif
            {
                uint32_t spins = 0u;
                while (*ackPtr != seq)
                {
                    drainPcm(sink, sinkCtx);
                    if (*ackPtr == seq)
                        break;
                    ppuSmtLowPrio();
                    for (uint32_t k = 0u; k < 64u; ++k)
                    {
                        if (*ackPtr == seq)
                        {
                            ppuSmtMedPrio();
                            goto done_wait;
                        }
                    }
                    ppuSmtMedPrio();
                    if ((++spins & 63u) == 0u)
                    {
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
                        sysSpuThreadWriteSignal(thread, 0u, kSpu2SigWake);
                        sysThreadYield();
#endif
                    }
                }
            }
        done_wait:
            ppuLwsync();
            drainPcm(sink, sinkCtx);
            if (outSnapshot)
                std::memcpy(outSnapshot, &ctrl->snapshot, sizeof(Spu2StatusSnapshot));
        }

        void shutdown() noexcept
        {
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
            if (threadStarted)
            {
                if (ctrl)
                {
                    ctrl->consumer.shutdownReq = 1u;
                    ppuLwsync();
                }
                sysSpuThreadWriteSignal(thread, 0u, kSpu2SigShutdown);
                u32 cause = 0u, status = 0u;
                sysSpuThreadGroupJoin(group, &cause, &status);
                threadStarted = false;
            }
            if (syncEvConnected)
            {
                sysSpuThreadDisconnectEvent(thread, SPU_THREAD_EVENT_USER, 3u);
                syncEvConnected = false;
            }
            if (groupCreated)
            {
                sysSpuThreadGroupDestroy(group);
                groupCreated = false;
            }
            if (syncEvCreated)
            {
                sysEventQueueDestroy(syncEvQueue, SYS_EVENT_QUEUE_FORCE_DESTROY);
                syncEvCreated = false;
            }
            if (imageImported)
            {
                sysSpuImageClose(&image);
                imageImported = false;
            }
#endif
            freeBuffers();
            attachedRamEa = 0ull;
            if (initState == 1)
                initState = -1;
        }
    };

    Spu2SpuEngine g_spu2Engine{};
} // namespace

namespace ps3::spu2
{
    bool initSpu2Spu(uint16_t *ramPtr, const int16_t (*interpTable)[4], uint32_t configFlags) noexcept
    {
        return g_spu2Engine.init(ramPtr, interpTable, configFlags);
    }

    bool isSpu2SpuActive() noexcept
    {
        return g_spu2Engine.initState > 0;
    }

    void shutdownSpu2Spu() noexcept
    {
        g_spu2Engine.shutdown();
    }

    void spu2EnqueueReset(uint16_t *ramPtr, PcmSinkFn sink, void *sinkCtx) noexcept
    {
        if (g_spu2Engine.initState <= 0)
            return;
        g_spu2Engine.updateRamEa(ramPtr, sink, sinkCtx);
        Spu2Cmd cmd{kSpu2CmdReset, 0u, 0u, 0u};
        g_spu2Engine.pushCmd(cmd, sink, sinkCtx);
        g_spu2Engine.sync(0u, nullptr, sink, sinkCtx);
    }

    void spu2EnqueueWrite16(uint32_t offset, uint16_t value, PcmSinkFn sink, void *sinkCtx) noexcept
    {
        if (g_spu2Engine.initState <= 0)
            return;
        Spu2Cmd cmd{kSpu2CmdWrite16, offset & 0x7FEu, value, 0u};
        g_spu2Engine.pushCmd(cmd, sink, sinkCtx);
    }

    void spu2EnqueueAdvance(uint32_t samples, PcmSinkFn sink, void *sinkCtx) noexcept
    {
        if (g_spu2Engine.initState <= 0 || samples == 0u)
            return;

        g_spu2Engine.pendingSamples += samples;

        // Coalesce into an unpublished trailing kSpu2CmdAdvance when safe (zero visibility race).
        if (g_spu2Engine.pendingCmdWriteIdx > g_spu2Engine.publishedCmdWriteIdx)
        {
            Spu2Cmd &prev = g_spu2Engine.cmdRing[(g_spu2Engine.pendingCmdWriteIdx - 1u) & kSpu2CmdRingMask];
            if (prev.op == kSpu2CmdAdvance && prev.arg0 + samples <= 4096u)
            {
                prev.arg0 += samples;
                return;
            }
        }

        while (samples > 4096u)
        {
            Spu2Cmd cmd{kSpu2CmdAdvance, 4096u, 0u, 0u};
            g_spu2Engine.pushCmd(cmd, sink, sinkCtx);
            samples -= 4096u;
        }
        if (samples != 0u)
        {
            Spu2Cmd cmd{kSpu2CmdAdvance, samples, 0u, 0u};
            g_spu2Engine.pushCmd(cmd, sink, sinkCtx);
        }
    }

    void spu2EnqueueAdmaBlock(uint32_t core, const uint8_t *block1024, PcmSinkFn sink, void *sinkCtx) noexcept
    {
        if (g_spu2Engine.initState <= 0 || !block1024)
            return;
        g_spu2Engine.waitAdmaSpace(sink, sinkCtx);
        const uint32_t slot = g_spu2Engine.admaWriteIdx & kSpu2AdmaRingMask;
        std::memcpy(g_spu2Engine.admaRing + static_cast<size_t>(slot) * kSpu2AdmaBlockBytes,
                    block1024, kSpu2AdmaBlockBytes);
        ++g_spu2Engine.admaWriteIdx;
        Spu2Cmd cmd{kSpu2CmdAdmaBlock, core & 1u, slot, 0u};
        g_spu2Engine.pushCmd(cmd, sink, sinkCtx);
    }

    void spu2EnqueueAdmaActive(uint32_t core, bool active, PcmSinkFn sink, void *sinkCtx) noexcept
    {
        if (g_spu2Engine.initState <= 0)
            return;
        Spu2Cmd cmd{kSpu2CmdAdmaActive, core & 1u, active ? 1u : 0u, 0u};
        g_spu2Engine.pushCmd(cmd, sink, sinkCtx);
    }

    void spu2EnqueueSetTransferAddr(uint32_t core, uint32_t addr, PcmSinkFn sink, void *sinkCtx) noexcept
    {
        if (g_spu2Engine.initState <= 0)
            return;
        Spu2Cmd cmd{kSpu2CmdSetTransferAddr, core & 1u, addr & 0xFFFFFu, 0u};
        g_spu2Engine.pushCmd(cmd, sink, sinkCtx);
    }

    void spu2UpdateRamEa(uint16_t *ramPtr, PcmSinkFn sink, void *sinkCtx) noexcept
    {
        g_spu2Engine.updateRamEa(ramPtr, sink, sinkCtx);
    }

    void spu2PublishAndDrain(PcmSinkFn sink, void *sinkCtx) noexcept
    {
        if (g_spu2Engine.initState <= 0)
            return;
        if (g_spu2Engine.pendingSamples >= 128u ||
            (g_spu2Engine.pendingCmdWriteIdx - g_spu2Engine.publishedCmdWriteIdx) >= 256u)
        {
            g_spu2Engine.publishAndWake();
        }
        g_spu2Engine.drainPcm(sink, sinkCtx, 128u);
    }

    void spu2DrainPcm(PcmSinkFn sink, void *sinkCtx) noexcept
    {
        g_spu2Engine.drainPcm(sink, sinkCtx);
    }

    void spu2Sync(uint32_t syncFlags, Spu2StatusSnapshot *outSnapshot, PcmSinkFn sink, void *sinkCtx) noexcept
    {
        g_spu2Engine.sync(syncFlags, outSnapshot, sink, sinkCtx);
    }

    Spu2FullState *spu2FullStateBuffer() noexcept
    {
        return g_spu2Engine.fullState;
    }

} // namespace ps3::spu2
