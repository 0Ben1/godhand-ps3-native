// PlayStation 3 Big-Endian-safe port of God Hand game hooks, disc verification,
// HLE bindings, SNR2 DLL slot manager, movie watchdog, and TTY logging.

#include "ps3_godhand_hooks.h"
#include "ps3_azel_fix.h"
#include "ps3_coop.h"
#include "ps3_endian.h"
#include "ps3_fast_hooks_decl.h"

#include "godhand/sha256.h"
#include "ps2_module_table.h"
#include "ps2_runtime.h"
#include "ps2_runtime_calls.h"
#include "ps2_runtime_macros.h"
#include "ps2_stubs.h"
#include "ps2_syscalls.h"
#include "runtime/ee_scheduler.h"
#include "runtime/ps2_async_vif.h"
#include "runtime/ps2_cd_image.h"
#include "runtime/ps2_memory.h"
#include "runtime/ps2_save_state.h"
#include "GuestKernelMemory.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(__PS3__) || defined(__PPU__)
#include <sys/file.h>
#include <sys/tty.h>
#endif

extern "C" uint64_t ps2_ipu_macroblocks(void);
extern "C" uint32_t ps2_ipu_read32(uint32_t);
extern "C" int ps2_ipu_try_fast_fdec(uint32_t advance_bits, uint32_t *out_val);
extern "C" int ps2_ipu_try_fast_vdec_motion(uint32_t *out_val);

// =============================================================================
// 1. PS3 TTY + godhand::log implementation
// =============================================================================

namespace godhand::ps3
{
    namespace
    {
        std::mutex g_ttyMutex;
        std::mutex g_usbIoMutex;
        std::FILE *g_fileLogHdd = nullptr;
#if defined(__PS3__) || defined(__PPU__)
        s32 g_fileLogUsbFd = -1;
        char g_fileLogUsbPath[96]{};
        std::string g_usbLogBuf;
#endif
        bool g_fileLogInitDone = false;

        void ensureFileLogOpenLocked() noexcept
        {
            if (g_fileLogInitDone)
                return;
            g_fileLogInitDone = true;
#if defined(__PS3__) || defined(__PPU__)
            // Pass 59: rotate previous session log so XMB exits after a freeze keep the prior run's log.
            std::remove("/dev_hdd0/game/GHPORT001/USRDIR/gh_ps3_prev.log");
            std::rename("/dev_hdd0/game/GHPORT001/USRDIR/gh_ps3.log",
                        "/dev_hdd0/game/GHPORT001/USRDIR/gh_ps3_prev.log");
            g_fileLogHdd = std::fopen("/dev_hdd0/game/GHPORT001/USRDIR/gh_ps3.log", "wb");
            static const char *const kUsbRoots[] = {
                "/dev_usb000", "/dev_usb001", "/dev_usb002", "/dev_usb003",
            };
            for (const char *root : kUsbRoots)
            {
                char probe[96];
                std::snprintf(probe, sizeof(probe), "%s/godhand_usa.iso", root);
                s32 probeFd = -1;
                if (sysLv2FsOpen(probe, SYS_O_RDONLY, &probeFd, 0, nullptr, 0) == 0 && probeFd >= 0)
                {
                    (void)sysLv2FsClose(probeFd);
                    char logPath[96];
                    char prevPath[96];
                    std::snprintf(logPath, sizeof(logPath), "%s/gh_ps3.log", root);
                    std::snprintf(prevPath, sizeof(prevPath), "%s/gh_ps3_prev.log", root);
                    (void)sysLv2FsUnlink(prevPath);
                    (void)sysLv2FsRename(logPath, prevPath);
                    s32 logFd = -1;
                    if (sysLv2FsOpen(logPath, SYS_O_WRONLY | SYS_O_CREAT | SYS_O_TRUNC,
                                     &logFd, 0666, nullptr, 0) == 0 && logFd >= 0)
                    {
                        g_fileLogUsbFd = logFd;
                        std::snprintf(g_fileLogUsbPath, sizeof(g_fileLogUsbPath), "%s", logPath);
                        g_usbLogBuf.reserve(8192u);
                    }
                    break;
                }
            }
#endif
        }

        void writeTtyRaw(const char *data, size_t len) noexcept
        {
            if (!data || len == 0u)
                return;
#if defined(__PS3__) || defined(__PPU__)
            u32 written = 0;
            sysTtyWrite(0, data, static_cast<u32>(len), &written);
            ensureFileLogOpenLocked();
            if (g_fileLogHdd)
            {
                std::fwrite(data, 1u, len, g_fileLogHdd);
            }
            if (g_fileLogUsbFd >= 0 || g_fileLogUsbPath[0] != '\0')
            {
                if (g_usbLogBuf.size() + len <= 262144u)
                    g_usbLogBuf.append(data, len);
            }
#else
            std::fwrite(data, 1u, len, stdout);
            std::fflush(stdout);
#endif
        }

        void setDefaultEnvVar(const char *name, const char *value) noexcept
        {
            if (!name || !value)
                return;
            if (std::getenv(name) != nullptr)
                return;
            setenv(name, value, 0);
        }
    } // namespace

    void ttyLog(const char *fmt, ...) noexcept
    {
        char buf[768];
        va_list ap;
        va_start(ap, fmt);
        int n = std::vsnprintf(buf, sizeof(buf) - 2u, fmt, ap);
        va_end(ap);
        if (n < 0)
            return;
        if (n >= static_cast<int>(sizeof(buf) - 2u))
            n = static_cast<int>(sizeof(buf) - 2u);
        buf[n++] = '\n';
        buf[n] = '\0';

        std::lock_guard<std::mutex> lock(g_ttyMutex);
        writeTtyRaw(buf, static_cast<size_t>(n));
    }

    void flushTtyLogs() noexcept
    {
#if defined(__PS3__) || defined(__PPU__)
        // Fast internal-HDD flush only: never stall EE/IOP gameplay threads on USB FAT32 fsync.
        std::lock_guard<std::mutex> lock(g_ttyMutex);
        if (g_fileLogHdd)
            std::fflush(g_fileLogHdd);
#else
        std::lock_guard<std::mutex> lock(g_ttyMutex);
        std::fflush(stdout);
#endif
    }

    void flushTtyLogsIncludingUsb() noexcept
    {
#if defined(__PS3__) || defined(__PPU__)
        std::string pendingUsb;
        char usbPath[96]{};
        {
            std::lock_guard<std::mutex> lock(g_ttyMutex);
            if (g_fileLogHdd)
                std::fflush(g_fileLogHdd);
            if (g_fileLogUsbPath[0] != '\0' && !g_usbLogBuf.empty())
            {
                std::memcpy(usbPath, g_fileLogUsbPath, sizeof(usbPath));
                pendingUsb.swap(g_usbLogBuf);
                g_usbLogBuf.reserve(8192u);
            }
        }
        if (usbPath[0] != '\0' && !pendingUsb.empty())
        {
            std::lock_guard<std::mutex> ioLock(g_usbIoMutex);
            auto tryReopenUsb = [&]() noexcept -> bool {
                s32 oldFd = -1;
                {
                    std::lock_guard<std::mutex> lock(g_ttyMutex);
                    oldFd = g_fileLogUsbFd;
                    g_fileLogUsbFd = -1;
                }
                if (oldFd >= 0)
                    (void)sysLv2FsClose(oldFd);
                s32 newFd = -1;
                if (sysLv2FsOpen(usbPath, SYS_O_WRONLY | SYS_O_CREAT | SYS_O_APPEND,
                                 &newFd, 0666, nullptr, 0) == 0 && newFd >= 0)
                {
                    std::lock_guard<std::mutex> lock(g_ttyMutex);
                    g_fileLogUsbFd = newFd;
                    return true;
                }
                return false;
            };
            auto writeAll = [&](s32 fd, size_t &off) noexcept -> bool {
                while (off < pendingUsb.size())
                {
                    u64 nwritten = 0u;
                    const s32 rc = sysLv2FsWrite(fd, pendingUsb.data() + off,
                                                 static_cast<u64>(pendingUsb.size() - off),
                                                 &nwritten);
                    if (rc != 0 || nwritten == 0u)
                        return false;
                    off += static_cast<size_t>(nwritten);
                }
                return sysLv2FsFsync(fd) == 0;
            };

            s32 usbFd = -1;
            {
                std::lock_guard<std::mutex> lock(g_ttyMutex);
                usbFd = g_fileLogUsbFd;
            }
            if (usbFd < 0 && tryReopenUsb())
            {
                std::lock_guard<std::mutex> lock(g_ttyMutex);
                usbFd = g_fileLogUsbFd;
            }
            if (usbFd >= 0)
            {
                size_t off = 0u;
                if (!writeAll(usbFd, off))
                {
                    // LV2 USB mass-storage reset invalidated usbFd: reopen O_APPEND and retry once.
                    if (tryReopenUsb())
                    {
                        {
                            std::lock_guard<std::mutex> lock(g_ttyMutex);
                            usbFd = g_fileLogUsbFd;
                        }
                        if (usbFd >= 0)
                            (void)writeAll(usbFd, off);
                    }
                }
            }
        }
#else
        std::lock_guard<std::mutex> lock(g_ttyMutex);
        std::fflush(stdout);
#endif
    }

    void closeTtyLogs() noexcept
    {
        flushTtyLogsIncludingUsb();
#if defined(__PS3__) || defined(__PPU__)
        std::lock_guard<std::mutex> ioLock(g_usbIoMutex);
        std::lock_guard<std::mutex> lock(g_ttyMutex);
        if (g_fileLogUsbFd >= 0)
        {
            (void)sysLv2FsFsync(g_fileLogUsbFd);
            (void)sysLv2FsClose(g_fileLogUsbFd);
            g_fileLogUsbFd = -1;
        }
        if (g_fileLogHdd)
        {
            std::fflush(g_fileLogHdd);
            std::fclose(g_fileLogHdd);
            g_fileLogHdd = nullptr;
        }
#endif
    }

    void applyDefaultConfig() noexcept
    {
        // Offload IOP + SPU2 onto the dedicated async IOP worker thread with 393216-cycle batches
        // (~750 wakeups/s, ~1.33 ms granularity) to cut PPU wakeup overhead while SifCheckStatRpc
        // explicitly syncs blocking spin-pollers without inflating emulated EE cycles.
        setDefaultEnvVar("PS2X_IOP_THREAD", "1");
        setDefaultEnvVar("PS2X_IOP_BATCH_CYCLES", "393216");
        // Disable synthetic VU1 busy-wait EE cycle stalls on PS3 (real SPE 0 + RSX pacing).
        setDefaultEnvVar("PS2X_VU1_TIMING", "0");
        // Reduce EE backward-branch / checkpoint overhead on Cell PPU (4x fewer spin iterations).
        setDefaultEnvVar("PS2X_EE_LOOP_CYCLES", "128");
        setDefaultEnvVar("PS2X_EE_DEFER_CYCLES", "1024");
        // Critical God Hand PADMAN quirk: PS2X_SIO2_RECV1=2 allows libpad to reach STABLE.
        setDefaultEnvVar("PS2X_SIO2_RECV1", "2");
        // Keep WSOLA audio time-stretch disabled on PS3 (direct 48 kHz libaudio output).
        setDefaultEnvVar("PS2X_AUDIO_STRETCH", "0");
        // Native 1x PS2 resolution on RSX (avoids DoF misalignment + keeps 60 Hz headroom).
        setDefaultEnvVar("PS2X_GS_SCALE", "1");
        setDefaultEnvVar("PS2X_GS_RENDERER", "rsx");
        // Native DualShock 3 / PlayStation button art — no PC/Xbox prompt patching.
        setDefaultEnvVar("GODHAND_PROMPTS", "0");
        // Keep runtime stop policy clear during bring-up unless overridden.
        setDefaultEnvVar("GODHAND_MISSING_FUNCTION", "stop");
        // Dump any uncompiled VU1 microprogram hashes for offline AOT compilation.
        setDefaultEnvVar("PS2X_VU1_MISS_DIR", "/dev_hdd0/game/GHPORT001/USRDIR/vu1_missing");
    }

    std::filesystem::path findPs3DiscImage(const char *cliOrEnvOverride)
    {
        std::vector<std::filesystem::path> candidates;
        if (cliOrEnvOverride && *cliOrEnvOverride)
            candidates.emplace_back(cliOrEnvOverride);
        if (const char *envIso = std::getenv("GODHAND_ISO"); envIso && *envIso)
            candidates.emplace_back(envIso);

        // Required PS3 search order (HDD first, then any USB port)
        candidates.emplace_back("/dev_hdd0/game/GHPORT001/USRDIR/godhand_usa.iso");
        candidates.emplace_back("/dev_usb000/godhand_usa.iso");
        candidates.emplace_back("/dev_usb001/godhand_usa.iso");
        candidates.emplace_back("/dev_usb002/godhand_usa.iso");
        candidates.emplace_back("/dev_usb003/godhand_usa.iso");
        candidates.emplace_back("/dev_usb000/PS2ISO/godhand_usa.iso");
        candidates.emplace_back("/dev_usb001/PS2ISO/godhand_usa.iso");
        candidates.emplace_back("/app_home/godhand_usa.iso");
        // Secondary convenience fallbacks
        candidates.emplace_back("/dev_hdd0/game/SLUS21503/USRDIR/godhand_usa.iso");
        candidates.emplace_back("/dev_hdd0/game/GHPORT001/USRDIR/godhand.iso");
        candidates.emplace_back("/dev_usb000/godhand.iso");
        candidates.emplace_back("/dev_usb001/godhand.iso");

        for (const auto &path : candidates)
        {
            std::FILE *fp = std::fopen(path.c_str(), "rb");
            if (fp)
            {
                std::fclose(fp);
                return path;
            }
        }
        return {};
    }

    void verifyRuntimeRelocationInvariants(const uint8_t *rdram) noexcept
    {
        if (!rdram)
            return;
        // Spot-check representative boot ELF runtime-relocation placeholder instructions
        // from recomp/godhand_runtime_relocations.csv using explicit little-endian reads.
        struct SiteCheck
        {
            uint32_t addr;
            uint32_t expectedPlaceholder;
            const char *symbol;
        };
        static constexpr SiteCheck kSpotChecks[] = {
            {0x00296B4Cu, 0x3C040000u, "EventActor hi16"},
            {0x00296B50u, 0x0C000000u, "isEndNormal__C11cEventActor j26"},
            {0x00296B54u, 0x24840000u, "EventActor lo16"},
        };

        uint32_t matched = 0u;
        for (const SiteCheck &site : kSpotChecks)
        {
            const uint32_t word = ::ps3::le_load_u32(rdram + (site.addr & PS2_RAM_MASK));
            if (word == site.expectedPlaceholder)
                ++matched;
            else
                ttyLog("[GH-PS3] RELOC_SITE 0x%08X (%s): live=0x%08X (placeholder=0x%08X)",
                       site.addr, site.symbol, word, site.expectedPlaceholder);
        }
        ttyLog("[GH-PS3] RELOC_CHECK: %u/%lu boot ELF SNR2 placeholder sites verified (LE via ps3_endian.h)",
               matched, static_cast<unsigned long>(sizeof(kSpotChecks) / sizeof(kSpotChecks[0])));
    }

    namespace
    {
        struct DataAfsIndexCache
        {
            std::mutex mutex;
            bool loaded = false;
            uint64_t afsBaseOffset = 0u;
            uint32_t entryCount = 0u;
            std::unordered_map<std::string, uint32_t> nameToIdx;

            static std::string normName(std::string_view raw)
            {
                const size_t slash = raw.find_last_of("/\\");
                if (slash != std::string_view::npos)
                    raw.remove_prefix(slash + 1u);
                std::string out;
                out.reserve(raw.size());
                for (char c : raw)
                    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
                return out;
            }

            bool ensureLoadedLocked() noexcept
            {
                if (loaded)
                    return entryCount > 0u;
                auto &cd = PS2CdImage::instance();
                if (!cd.ensureOpenFromIoPaths())
                    return false;
                PS2CdImage::Entry afsEntry{};
                if (!cd.find("_DATA.AFS", afsEntry) || afsEntry.directory)
                    return false;
                afsBaseOffset = static_cast<uint64_t>(afsEntry.lba) * PS2CdImage::kSectorSize;
                uint8_t hdr[8]{};
                if (!cd.read(afsBaseOffset, hdr, sizeof(hdr)) || std::memcmp(hdr, "AFS\0", 4u) != 0)
                    return false;
                entryCount = ::ps3::le_load_u32(hdr + 4u);
                if (entryCount == 0u || entryCount > 16384u)
                {
                    entryCount = 0u;
                    return false;
                }
                // Filename directory entry lives immediately after the N file TOC entries (8 bytes each).
                uint8_t dirEntry[8]{};
                if (cd.read(afsBaseOffset + 8ull + static_cast<uint64_t>(entryCount) * 8ull, dirEntry, sizeof(dirEntry)))
                {
                    const uint32_t dirOff = ::ps3::le_load_u32(dirEntry + 0u);
                    const uint32_t dirSize = ::ps3::le_load_u32(dirEntry + 4u);
                    if (dirOff != 0u && dirSize >= static_cast<uint64_t>(entryCount) * 48u && dirSize <= (4u << 20))
                    {
                        std::vector<uint8_t> dirBuf(dirSize);
                        if (cd.read(afsBaseOffset + dirOff, dirBuf.data(), dirSize))
                        {
                            nameToIdx.reserve(entryCount);
                            for (uint32_t i = 0u; i < entryCount; ++i)
                            {
                                const char *raw = reinterpret_cast<const char *>(dirBuf.data() + static_cast<size_t>(i) * 48u);
                                size_t len = 0u;
                                while (len < 32u && raw[len] != '\0')
                                    ++len;
                                if (len > 0u)
                                    nameToIdx.emplace(normName(std::string_view(raw, len)), i);
                            }
                        }
                    }
                }
                loaded = true;
                return true;
            }
        };

        DataAfsIndexCache &dataAfsCache() noexcept
        {
            static DataAfsIndexCache c;
            return c;
        }
    } // namespace

    bool readDataAfsEntryByIndex(uint32_t afsIndex, std::vector<uint8_t> &outBytes) noexcept
    {
        outBytes.clear();
        auto &cache = dataAfsCache();
        uint64_t baseOff = 0u;
        {
            std::lock_guard<std::mutex> lock(cache.mutex);
            if (!cache.ensureLoadedLocked() || afsIndex >= cache.entryCount)
                return false;
            baseOff = cache.afsBaseOffset;
        }
        auto &cd = PS2CdImage::instance();
        uint8_t toc[8]{};
        if (!cd.read(baseOff + 8ull + static_cast<uint64_t>(afsIndex) * 8ull, toc, sizeof(toc)))
            return false;
        const uint32_t relOff = ::ps3::le_load_u32(toc + 0u);
        const uint32_t fileSize = ::ps3::le_load_u32(toc + 4u);
        if (fileSize == 0u || fileSize > (32u << 20))
            return false;
        outBytes.resize(fileSize);
        if (!cd.read(baseOff + relOff, outBytes.data(), fileSize))
        {
            outBytes.clear();
            return false;
        }
        return true;
    }

    bool readDataAfsFile(const char *afsPath, std::vector<uint8_t> &outBytes) noexcept
    {
        outBytes.clear();
        if (!afsPath || !*afsPath)
            return false;
        auto &cache = dataAfsCache();
        uint32_t afsIndex = 0xFFFFFFFFu;
        {
            std::lock_guard<std::mutex> lock(cache.mutex);
            if (!cache.ensureLoadedLocked())
                return false;
            const std::string key = DataAfsIndexCache::normName(afsPath);
            const auto it = cache.nameToIdx.find(key);
            if (it == cache.nameToIdx.end())
                return false;
            afsIndex = it->second;
        }
        return readDataAfsEntryByIndex(afsIndex, outBytes);
    }

    namespace
    {
        constexpr uint32_t kPollBusyWait    = 0x2B4BC0u;
        constexpr uint32_t kEventLoopPollRa = 0x30ADA0u; // 0x30AD98: jal 0x2B4BC0 (Event/gameplay wait)
        constexpr uint32_t kMainLoopPollRa  = 0x30ADE0u; // 0x30ADD8: jal 0x2B4BC0
        constexpr uint32_t kWaitLoop3PollRa = 0x30AE40u; // 0x30AE38: jal 0x2B4BC0
        constexpr uint32_t kWaitLoop4PollRa = 0x30AE80u; // 0x30AE78: jal 0x2B4BC0
        constexpr uint32_t kVSync           = 0x3B0130u; // libgraph VSync() INTC_STAT busy-spin
        constexpr uint32_t kVSync2          = 0x3B01C0u; // libgraph VSync2() SetVSyncFlag + INTC_STAT busy-spin
        constexpr uint32_t kGsSyncPathLoop  = 0x3950F8u; // sceGsSyncPath(0, 0) D1/D2/VIF1/VU1/GIF busy-spin
        constexpr uint32_t kFilterMain      = 0x2A0940u; // classCFILTER_TAG_Filter_main (post-process filter)
        GuestFunction g_origPollBusyWait    = nullptr;
        GuestFunction g_origVSync           = nullptr;
        GuestFunction g_origVSync2          = nullptr;
        GuestFunction g_origGsSyncPathLoop  = nullptr;
        GuestFunction g_origFilterMain      = nullptr;

        void vsyncIdleSkipHook(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t a0 = GPR_U32(ctx, 4);
            const uint32_t ra = GPR_U32(ctx, 31);
            if (rdram[(a0 + 0x14u) & PS2_RAM_MASK] != 0u)
            {
                g_origPollBusyWait(rdram, ctx, runtime);
                return;
            }
            ctx->pc = ra;
            if ((ra == kMainLoopPollRa || ra == kEventLoopPollRa ||
                 ra == kWaitLoop3PollRa || ra == kWaitLoop4PollRa) && runtime)
            {
                if (runtime->eeScheduler().skipIdleCycles() == 0u)
                {
                    (void)runtime->eeScheduler().consumeCycles(1024u);
                    runtime->m_eeFast.deferBudget.store(0u, std::memory_order_relaxed);
                }
            }
        }

        // Native scheduler sleep for libgraph VSync (0x3B0130) instead of busy-polling INTC_STAT (0x1000F000).
        void vsyncSleepHook(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            if (!runtime || !ctx || ctx->pc != kVSync)
            {
                g_origVSync(rdram, ctx, runtime);
                return;
            }
            EeScheduler &ee = runtime->eeScheduler();
            const GuestThread *cur = ee.currentThread();
            if (!ee.isExecutingGuest() || !cur || !cur->invocations.empty() || ee.currentContext() != ctx)
            {
                g_origVSync(rdram, ctx, runtime);
                return;
            }
            if (runtime->m_eeFast.deferred != 0u)
            {
                ee.accountCycles(0u);
            }
            // In heavy 2P split-screen, if a frame took > 1 emulated VBlank (> 4.915M cycles),
            // 0x30ADC4 skips the wait loop leaving 0x753D84 != 0, causing 0x30AE00 -> sceGsSyncV(0)
            // -> VSync() (ra == 0x3953C4) to sleep an unconditional extra 16.7 ms (halving FPS to 12.5 Hz!).
            const uint32_t callerRa = GPR_U32(ctx, 31);
            if (callerRa == 0x3953C4u && ps3_coop_is_split_rendering())
            {
                const uint32_t div = rdram[0x747A09u];
                const uint32_t vbc = ::ps3::le_load_u32(rdram + 0x753D80u);
                if (div != 0u && vbc >= div)
                {
                    ::ps3::le_store_u32(rdram + 0x753D84u, 0u);
                    runtime->memory().writeIORegister(0x1000F000u, 4u);
                    SET_GPR_U64(ctx, 2, ee.currentVSyncTick());
                    ctx->pc = callerRa;
                    return;
                }
            }
            runtime->memory().writeIORegister(0x1000F000u, 4u);
            ctx->pc = callerRa;
            ee.waitVSync(ee.currentVSyncTick(), 0,
                         [runtime](R5900Context &)
                         {
                             runtime->memory().writeIORegister(0x1000F000u, 4u);
                         });
        }

        // Native scheduler sleep for libgraph VSync2 (0x3B01C0) instead of SetVSyncFlag + INTC_STAT busy-spin.
        void vsync2SleepHook(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            if (!runtime || !ctx || ctx->pc != kVSync2)
            {
                g_origVSync2(rdram, ctx, runtime);
                return;
            }
            EeScheduler &ee = runtime->eeScheduler();
            const GuestThread *cur = ee.currentThread();
            if (!ee.isExecutingGuest() || !cur || !cur->invocations.empty() || ee.currentContext() != ctx)
            {
                g_origVSync2(rdram, ctx, runtime);
                return;
            }
            if (runtime->m_eeFast.deferred != 0u)
            {
                ee.accountCycles(0u);
            }
            ee.setVSyncFlag(0u, 0u);
            runtime->memory().writeIORegister(0x1000F000u, 4u);
            ctx->pc = GPR_U32(ctx, 31);
            ee.waitVSync(ee.currentVSyncTick(), 0,
                         [runtime](R5900Context &wokeCtx)
                         {
                             runtime->memory().writeIORegister(0x1000F000u, 4u);
                             SET_GPR_U64(&wokeCtx, 2, runtime->eeScheduler().currentVSyncTick());
                         });
        }

        // Native async-VIF condvar wait for func_003950F8 (sceGsSyncPath blocking wait loop)
        // so GameThread yields Cell PPU SMT cycles to VUThread instead of spinning on D1_CHCR.
        void gsSyncPathSleepHook(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            if (!runtime || !ctx || ctx->pc != kGsSyncPathLoop)
            {
                g_origGsSyncPathLoop(rdram, ctx, runtime);
                return;
            }
            PS2Memory &mem = runtime->memory();
            mem.processPendingTransfers();
            ps2x::asyncvif::sync(mem);
            const uint32_t busy =
                (mem.readIORegister(0x10009000u) & 0x100u) |
                (mem.readIORegister(0x1000A000u) & 0x100u) |
                (mem.readIORegister(0x10003C00u) & 0x3u)   |
                (ctx->vu0_vpu_stat & 0x100u)               |
                (mem.readIORegister(0x10003020u) & 0xC00u);
            if (busy != 0u)
            {
                g_origGsSyncPathLoop(rdram, ctx, runtime);
                return;
            }
            SET_GPR_U64(ctx, 2, 0ull);
            ctx->pc = GPR_U32(ctx, 31);
        }

        // Skip PS2 background Z-buffer DoF blur passes (bit 0x08 -> func_0029E8E0, 1024 SW divides;
        // bit 0x4000 -> func_002A39A8, 1792 SW divides) during live non-cutscene gameplay while
        // preserving 100% of bloom, glow, God Hand aura, fades, flashes, and cutscene DoF.
        // Tracks pending state across mid-function eeCheckpointDue() preemptions and logs unique masks.
        void filterMainHook(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            static constexpr uint64_t kDofSkipMask = 0x4008ull; // bit 0x08 (0x29E8E0) | bit 0x4000 (0x2A39A8)
            static const bool s_keepDof = []() noexcept
            {
                const char *v = std::getenv("PS2X_KEEP_DOF");
                return (v != nullptr && v[0] == '1' && v[1] == '\0');
            }();
            static uint64_t s_seenF1[24]{};
            static uint64_t s_seenF2[24]{};
            static uint32_t s_seenCnt = 0u;
            static bool s_dofPending = false;
            static uint32_t s_dofRa = 0u;
            static uint32_t s_dofPhys = 0u;
            static uint64_t s_dofMasked = 0ull;
            static uint64_t s_dofOrig = 0ull;

            auto restorePending = [rdram]() noexcept
            {
                if (!s_dofPending)
                    return;
                if (::ps3::le_load_u64(rdram + s_dofPhys) == s_dofMasked)
                    ::ps3::le_store_u64(rdram + s_dofPhys, s_dofOrig);
                s_dofPending = false;
            };

            if (!ctx || s_keepDof)
            {
                restorePending();
                g_origFilterMain(rdram, ctx, runtime);
                return;
            }

            if (ctx->pc != kFilterMain)
            {
                // Resuming after an internal eeCheckpointDue() yield inside Filter_main.
                g_origFilterMain(rdram, ctx, runtime);
                if (s_dofPending && ctx->pc == s_dofRa)
                    restorePending();
                return;
            }

            // Fresh call to Filter_main: restore any stale pending mask from an aborted invocation first.
            restorePending();

            const bool inCutscene = (::ps3::le_load_u32(rdram + 0x747A84u) & 0x20000000u) != 0u;
            if (!inCutscene)
            {
                const uint32_t filterAddr = GPR_U32(ctx, 4);
                const uint32_t flagAddr = filterAddr + 0x140C8u;
                if ((flagAddr & 0xD0000000u) == 0u)
                {
                    const uint32_t phys = flagAddr & PS2_RAM_MASK;
                    if (phys <= PS2_RAM_SIZE - 8u)
                    {
                        const uint64_t orig = ::ps3::le_load_u64(rdram + phys);
                        const uint32_t f2Phys = (filterAddr + 0x14098u) & PS2_RAM_MASK;
                        const uint64_t flags2 = (f2Phys <= PS2_RAM_SIZE - 8u)
                                                    ? ::ps3::le_load_u64(rdram + f2Phys)
                                                    : 0ull;
                        if (__builtin_expect(s_seenCnt < 24u, 0))
                        {
                            bool found = false;
                            for (uint32_t i = 0u; i < s_seenCnt; ++i)
                            {
                                if (s_seenF1[i] == orig && s_seenF2[i] == flags2)
                                {
                                    found = true;
                                    break;
                                }
                            }
                            if (!found)
                            {
                                s_seenF1[s_seenCnt] = orig;
                                s_seenF2[s_seenCnt] = flags2;
                                ++s_seenCnt;
                                ttyLog("[GH-PS3] OPT: Filter_main gameplay mask #%u flags=0x%016llx flags2=0x%016llx (skip=0x%llx)",
                                       s_seenCnt,
                                       static_cast<unsigned long long>(orig),
                                       static_cast<unsigned long long>(flags2),
                                       static_cast<unsigned long long>(orig & kDofSkipMask));
                            }
                        }
                        if ((orig & kDofSkipMask) != 0ull)
                        {
                            const uint32_t savedRa = GPR_U32(ctx, 31);
                            const uint64_t masked = orig & ~kDofSkipMask;
                            ::ps3::le_store_u64(rdram + phys, masked);
                            s_dofPending = true;
                            s_dofRa = savedRa;
                            s_dofPhys = phys;
                            s_dofMasked = masked;
                            s_dofOrig = orig;
                            g_origFilterMain(rdram, ctx, runtime);
                            if (ctx->pc == savedRa)
                                restorePending();
                            return;
                        }
                    }
                }
            }

            g_origFilterMain(rdram, ctx, runtime);
        }
    } // namespace

    void installVSyncIdleSkip(PS2Runtime &runtime)
    {
        if (!runtime.hasFunction(kPollBusyWait) || !(g_origPollBusyWait = runtime.lookupFunction(kPollBusyWait)) ||
            !FunctionHooks::instance().replace(kPollBusyWait, "ps3_vsync_idle_skip", &vsyncIdleSkipHook,
                                               ReplacementStatus::Native,
                                               "Skip empty EE spin-wait cycles in VSync loops (0x30AD98, 0x30ADD8, 0x30AE38, 0x30AE78)"))
        {
            ttyLog("[GH-PS3] WARN: VSync idle-skip hook inactive (0x2B4BC0 not hookable)");
        }
        else
        {
            ttyLog("[GH-PS3] HOOK: VSync idle-skip installed on 0x2B4BC0 (ra=0x30ADA0, 0x30ADE0, 0x30AE40, 0x30AE80)");
        }

        if (runtime.hasFunction(kVSync) && (g_origVSync = runtime.lookupFunction(kVSync)) &&
            FunctionHooks::instance().replace(kVSync, "ps3_vsync_sleep", &vsyncSleepHook,
                                              ReplacementStatus::Native,
                                              "Sleep in EeScheduler::waitVSync instead of spinning INTC_STAT in VSync (0x3B0130)"))
        {
            ttyLog("[GH-PS3] HOOK: VSync native sleep installed on 0x3B0130");
        }
        else
        {
            ttyLog("[GH-PS3] WARN: VSync native sleep inactive (0x3B0130 not hookable)");
        }

        if (runtime.hasFunction(kVSync2) && (g_origVSync2 = runtime.lookupFunction(kVSync2)) &&
            FunctionHooks::instance().replace(kVSync2, "ps3_vsync2_sleep", &vsync2SleepHook,
                                              ReplacementStatus::Native,
                                              "Sleep in EeScheduler::waitVSync instead of spinning INTC_STAT in VSync2 (0x3B01C0)"))
        {
            ttyLog("[GH-PS3] HOOK: VSync2 native sleep installed on 0x3B01C0");
        }
        else
        {
            ttyLog("[GH-PS3] WARN: VSync2 native sleep inactive (0x3B01C0 not hookable)");
        }

        if (runtime.hasFunction(kGsSyncPathLoop) && (g_origGsSyncPathLoop = runtime.lookupFunction(kGsSyncPathLoop)) &&
            FunctionHooks::instance().replace(kGsSyncPathLoop, "ps3_gs_syncpath_sleep", &gsSyncPathSleepHook,
                                              ReplacementStatus::Native,
                                              "Wait on asyncvif::sync condvar instead of spinning D1_CHCR in func_003950F8"))
        {
            ttyLog("[GH-PS3] HOOK: sceGsSyncPath native condvar wait installed on 0x3950F8");
        }
        else
        {
            ttyLog("[GH-PS3] WARN: sceGsSyncPath native wait inactive (0x3950F8 not hookable)");
        }

        if (runtime.hasFunction(kFilterMain) && (g_origFilterMain = runtime.lookupFunction(kFilterMain)) &&
            FunctionHooks::instance().replace(kFilterMain, "ps3_filter_main_skip_dof", &filterMainHook,
                                              ReplacementStatus::Native,
                                              "Skip gameplay background DoF (bit 0x08) in classCFILTER_TAG_Filter_main (0x2A0940)"))
        {
            ttyLog("[GH-PS3] HOOK: Filter_main gameplay DoF-skip installed on 0x2A0940 (bloom/aura/cutscene DoF kept)");
        }
        else
        {
            ttyLog("[GH-PS3] WARN: Filter_main DoF-skip inactive (0x2A0940 not hookable)");
        }
        ttyLog("[GH-PS3] OPT: Inline-entry native wrappers active for 0x1F8AD8, 0x158328, 0x31A650, 0x2BA250, 0x14EFA8, 0x155D60, 0x14B6F8, 0x319D60, 0x2AD748, 0x14D828");
    }
} // namespace godhand::ps3

namespace godhand::log
{
    namespace
    {
        std::atomic<uint32_t> g_traceMask{0u};
        const auto g_start = std::chrono::steady_clock::now();

        struct NamedCategory
        {
            Category category;
            std::string_view name;
        };

        constexpr NamedCategory kCategories[] = {
            {Category::Boot, "BOOT"},   {Category::Loader, "LOADER"}, {Category::File, "FILE"},
            {Category::Ee, "EE"},       {Category::Iop, "IOP"},       {Category::Gs, "GS"},
            {Category::Vu, "VU"},       {Category::Spu2, "SPU2"},     {Category::Input, "INPUT"},
            {Category::Game, "GAME"},   {Category::Hook, "HOOK"},     {Category::Dll, "DLL"},
        };
    } // namespace

    std::string_view name(Category category)
    {
        for (const auto &entry : kCategories)
        {
            if (entry.category == category)
                return entry.name;
        }
        return "?";
    }

    void configureFromEnvironment()
    {
        const char *value = std::getenv("GODHAND_TRACE");
        if (!value)
            return;
        uint32_t mask = 0u;
        std::string_view list(value);
        while (!list.empty())
        {
            const size_t comma = list.find(',');
            const std::string_view token = list.substr(0, comma);
            for (const auto &entry : kCategories)
            {
                if (token == entry.name || token == "ALL")
                    mask |= static_cast<uint32_t>(entry.category);
            }
            list = (comma == std::string_view::npos) ? std::string_view() : list.substr(comma + 1u);
        }
        g_traceMask.store(mask, std::memory_order_relaxed);
    }

    void setTraceMask(uint32_t mask)
    {
        g_traceMask.store(mask, std::memory_order_relaxed);
    }

    bool traceEnabled(Category category)
    {
        return (g_traceMask.load(std::memory_order_relaxed) & static_cast<uint32_t>(category)) != 0u;
    }

    double elapsedSeconds()
    {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - g_start).count();
    }

    void write(Category category, Level level, std::string_view message)
    {
        const double seconds = elapsedSeconds();
        const char *prefix = (level == Level::Error) ? " ERROR" : (level == Level::Warn ? " WARN" : "");
        const std::string_view cat = name(category);
        godhand::ps3::ttyLog("[%9.4f][%.*s]%s %.*s",
                             seconds,
                             static_cast<int>(cat.size()), cat.data(),
                             prefix,
                             static_cast<int>(message.size()), message.data());
    }
} // namespace godhand::log

// =============================================================================
// 2. Big-Endian-Safe Game Disc & ISO9660 Verification (game_disc.cpp port)
// =============================================================================

namespace godhand
{
    namespace
    {
        bool readWholeFile(const PS2CdImage &image, std::string_view ps2Path, std::vector<uint8_t> &out)
        {
            PS2CdImage::Entry entry{};
            if (!image.find(ps2Path, entry) || entry.directory)
                return false;
            out.resize(static_cast<size_t>(entry.size));
            return image.read(static_cast<uint64_t>(entry.lba) * PS2CdImage::kSectorSize, out.data(), out.size());
        }

        std::string lowerStr(std::string s)
        {
            std::transform(s.begin(), s.end(), s.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return s;
        }

        bool cnfBootsGodHand(const std::vector<uint8_t> &cnf)
        {
            const std::string text(cnf.begin(), cnf.end());
            return text.find("BOOT2") != std::string::npos && text.find(kSystemCnfBoot) != std::string::npos;
        }

        bool bootsGodHand(const std::filesystem::path &path)
        {
            PS2CdImage &probe = PS2CdImage::instance();
            if (!probe.open(path))
                return false;
            std::vector<uint8_t> cnf;
            return readWholeFile(probe, "SYSTEM.CNF", cnf) && cnfBootsGodHand(cnf);
        }

        bool checkDiscFiles(const PS2CdImage &image, std::string &error)
        {
            for (const DiscFile &file : kDiscFiles)
            {
                PS2CdImage::Entry entry{};
                if (!image.find(file.path, entry) || entry.directory)
                {
                    if (file.required)
                    {
                        error = std::string(file.path) + " (" + file.what + ") not found on disc; expected " + kSerial;
                        return false;
                    }
                    GH_WARN(Boot, file.path << " (" << file.what << ") not found on disc");
                    continue;
                }
                if (entry.size != file.size)
                    GH_WARN(Boot, file.path << " is " << entry.size << " bytes; expected " << file.size);
                else
                    GH_INFO(Boot, file.path << " " << entry.size << " bytes, lba " << entry.lba << " (" << file.what << ")");
            }

            // _DATA.AFS header: "AFS\0" + uint32_t little-endian entry count (FIXED FOR BIG-ENDIAN!)
            PS2CdImage::Entry afs{};
            uint8_t header[8]{};
            if (image.find("_DATA.AFS", afs) &&
                image.read(static_cast<uint64_t>(afs.lba) * PS2CdImage::kSectorSize, header, sizeof(header)))
            {
                const uint32_t entries = ::ps3::le_load_u32(header + 4u);
                if (std::memcmp(header, "AFS\0", 4u) != 0)
                    GH_WARN(Boot, "_DATA.AFS does not start with \"AFS\\0\"");
                else if (entries != kDataAfsEntries)
                    GH_WARN(Boot, "_DATA.AFS has " << entries << " entries; expected " << kDataAfsEntries);
                else
                    GH_INFO(Boot, "_DATA.AFS header valid (" << entries << " entries)");
            }
            return true;
        }
    } // namespace

    std::filesystem::path findDiscImage(const std::vector<std::filesystem::path> &searchRoots)
    {
        for (const auto &root : searchRoots)
        {
            std::error_code error;
            if (!std::filesystem::is_directory(root, error))
                continue;
            for (const auto &entry : std::filesystem::directory_iterator(root, error))
            {
                if (entry.is_regular_file(error) &&
                    lowerStr(entry.path().extension().string()) == ".iso" &&
                    bootsGodHand(entry.path()))
                {
                    return entry.path();
                }
            }
        }
        return {};
    }

    DiscCheckResult verifyDiscAndPrepare(const std::filesystem::path &imagePath, const std::filesystem::path &cacheDir)
    {
        DiscCheckResult result;
        PS2CdImage &image = PS2CdImage::instance();
        if (!image.open(imagePath))
        {
            result.error = "cannot mount " + imagePath.string() + " as an ISO9660 disc image";
            return result;
        }

        std::vector<uint8_t> systemCnf;
        if (!readWholeFile(image, "SYSTEM.CNF", systemCnf))
        {
            result.error = "SYSTEM.CNF not found; not a PS2 game disc";
            return result;
        }
        if (!cnfBootsGodHand(systemCnf))
        {
            result.error = std::string("SYSTEM.CNF does not boot ") + kSystemCnfBoot + "; expected " + kGameTitle + " (" + kSerial + ")";
            return result;
        }
        if (!checkDiscFiles(image, result.error))
            return result;

        std::vector<uint8_t> bootElf;
        if (!readWholeFile(image, kBootElfPath, bootElf))
        {
            result.error = std::string("boot executable ") + kBootElfPath + " missing from ISO";
            return result;
        }

        const std::string bootHash = Sha256::hex(bootElf.data(), bootElf.size());
        if (bootHash != kBootElfSha256)
        {
            result.error = std::string("boot ELF SHA-256 mismatch (") + bootHash + "); expected " + kBootElfSha256;
            return result;
        }
        GH_INFO(Boot, kBootElfPath << " sha256 " << bootHash << " (VERIFIED " << kSerial << ")");

        std::error_code error;
        std::filesystem::create_directories(cacheDir, error);
        result.bootElfPath = cacheDir / kBootElfPath;

        // Avoid redundant HDD writes when the cached boot ELF is already intact.
        bool needWrite = true;
        if (std::FILE *existing = std::fopen(result.bootElfPath.c_str(), "rb"))
        {
            std::fseek(existing, 0, SEEK_END);
            const long existingLen = std::ftell(existing);
            if (existingLen == static_cast<long>(bootElf.size()))
            {
                std::fseek(existing, 0, SEEK_SET);
                std::vector<uint8_t> cached(bootElf.size());
                if (std::fread(cached.data(), 1u, cached.size(), existing) == cached.size() &&
                    Sha256::hex(cached.data(), cached.size()) == kBootElfSha256)
                {
                    needWrite = false;
                }
            }
            std::fclose(existing);
        }

        if (needWrite)
        {
            std::ofstream out(result.bootElfPath, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char *>(bootElf.data()), static_cast<std::streamsize>(bootElf.size()));
            if (!out)
            {
                // Fallback to /dev_hdd0/tmp if cacheDir was on a read-only mount (e.g. /app_home).
                const std::filesystem::path fallbackDir("/dev_hdd0/tmp/ghport_cache");
                std::filesystem::create_directories(fallbackDir, error);
                result.bootElfPath = fallbackDir / kBootElfPath;
                std::ofstream fallbackOut(result.bootElfPath, std::ios::binary | std::ios::trunc);
                fallbackOut.write(reinterpret_cast<const char *>(bootElf.data()), static_cast<std::streamsize>(bootElf.size()));
                if (!fallbackOut)
                {
                    result.error = "cannot write cached boot ELF to " + result.bootElfPath.string();
                    return result;
                }
            }
        }

        result.ok = true;
        return result;
    }
} // namespace godhand

// =============================================================================
// 3. Big-Endian-Safe Function Hooks & SNR2 Module Slot Manager
// =============================================================================

namespace godhand
{
    namespace
    {
        struct Hook
        {
            FunctionBinding binding;
            GuestFunction original = nullptr;
            std::vector<EntryObserver> observers;
            std::shared_ptr<const std::vector<EntryObserver>> snapshot;
        };

        std::mutex g_hookMutex;
        std::unordered_map<uint32_t, Hook> g_hooks;

        const char *statusName(ReplacementStatus status) noexcept
        {
            switch (status)
            {
            case ReplacementStatus::Recompiled:    return "recomp";
            case ReplacementStatus::Observed:      return "recomp+observed";
            case ReplacementStatus::Native:        return "native";
            case ReplacementStatus::Hle:           return "hle";
            case ReplacementStatus::TemporaryStub: return "TEMPORARY-STUB";
            }
            return "?";
        }
    } // namespace

    FunctionHooks &FunctionHooks::instance()
    {
        static FunctionHooks hooks;
        return hooks;
    }

    void FunctionHooks::attach(PS2Runtime &runtime)
    {
        m_runtime = &runtime;
    }

    GuestFunction FunctionHooks::original(uint32_t address) const
    {
        std::lock_guard<std::mutex> lock(g_hookMutex);
        const auto it = g_hooks.find(address);
        return (it == g_hooks.end()) ? nullptr : it->second.original;
    }

    bool FunctionHooks::observeEntry(uint32_t address, std::string name, EntryObserver observer)
    {
        if (!m_runtime)
            return false;
        std::lock_guard<std::mutex> lock(g_hookMutex);
        auto it = g_hooks.find(address);
        if (it == g_hooks.end())
        {
            if (!m_runtime->hasFunction(address))
            {
                GH_ERROR(Hook, "cannot observe 0x" << std::hex << address << " (" << name << "): no recompiled function");
                return false;
            }
            GuestFunction orig = m_runtime->lookupFunction(address);
            if (!orig)
            {
                GH_ERROR(Hook, "cannot observe 0x" << std::hex << address << " (" << name << "): null function");
                return false;
            }
            Hook hook;
            hook.binding = FunctionBinding{address, name, ReplacementStatus::Observed, "entry observer"};
            hook.original = orig;
            it = g_hooks.emplace(address, std::move(hook)).first;
            if (!m_runtime->replaceFunction(address, &FunctionHooks::observedTrampoline))
            {
                g_hooks.erase(it);
                return false;
            }
        }
        it->second.observers.push_back(std::move(observer));
        it->second.snapshot = std::make_shared<const std::vector<EntryObserver>>(it->second.observers);
        return true;
    }

    bool FunctionHooks::replace(uint32_t address, std::string name, GuestFunction implementation,
                                ReplacementStatus status, std::string reason)
    {
        if (!m_runtime)
            return false;
        std::lock_guard<std::mutex> lock(g_hookMutex);
        GuestFunction orig = m_runtime->hasFunction(address) ? m_runtime->lookupFunction(address) : nullptr;
        auto &hook = g_hooks[address];
        if (!hook.original)
            hook.original = orig;
        hook.binding = FunctionBinding{address, std::move(name), status, std::move(reason)};
        return m_runtime->replaceFunction(address, implementation);
    }

    void FunctionHooks::observedTrampoline(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t address = ctx->pc;
        GuestFunction orig = nullptr;
        std::shared_ptr<const std::vector<EntryObserver>> snapshot;
        {
            std::lock_guard<std::mutex> lock(g_hookMutex);
            const auto it = g_hooks.find(address);
            if (it == g_hooks.end())
            {
                GH_ERROR(Hook, "trampoline entered with unknown pc 0x" << std::hex << address);
                runtime->requestStop();
                return;
            }
            orig = it->second.original;
            snapshot = it->second.snapshot;
        }
        if (snapshot)
        {
            for (const auto &observer : *snapshot)
                observer(rdram, ctx, runtime);
        }
        orig(rdram, ctx, runtime);
    }

    void FunctionHooks::logBindings() const
    {
        std::map<uint32_t, FunctionBinding> sorted;
        {
            std::lock_guard<std::mutex> lock(g_hookMutex);
            for (const auto &[address, hook] : g_hooks)
                sorted.emplace(address, hook.binding);
        }
        GH_INFO(Hook, "installed " << sorted.size() << " function hooks/HLE bindings");
        for (const auto &[address, binding] : sorted)
        {
            GH_TRACE(Hook, "0x" << std::hex << std::setw(8) << std::setfill('0') << address << std::dec
                                << " " << binding.name << " [" << statusName(binding.status) << "] " << binding.reason);
        }
    }

    // ---- SNR2 DLL Loader & Fixed Slot Redirector (Big-Endian Safe!) ---------
    namespace
    {
        constexpr uint32_t kSnr2LinkEntry = 0x00394DD8u;
        constexpr uint32_t kSnr2RegisterEntry = 0x00394C18u;
        constexpr uint32_t kSnr2UnregisterEntry = 0x00394D00u;
        constexpr uint32_t kSnr2Magic24 = 0x00524E53u; // "SNR"

        struct Snr2Header
        {
            uint32_t magic;       // +0x00
            uint32_t relocTable;  // +0x04
            uint32_t relocCount;  // +0x08
            uint32_t funcTable;   // +0x0C
            uint32_t funcCount;   // +0x10
            uint32_t imageName;   // +0x14
            uint32_t ctors;       // +0x18
            uint32_t dtors;       // +0x1C
            uint32_t exports;     // +0x20
            uint32_t exportCount; // +0x24
            uint32_t align;       // +0x28
            uint32_t fileSize;    // +0x2C
        };
        static_assert(sizeof(Snr2Header) == 0x30u, "SNR2 header size mismatch");

        bool toPhysical(uint32_t address, uint32_t size, uint32_t &physical) noexcept
        {
            switch (address >> 28)
            {
            case 0x0:
            case 0x2:
            case 0x3:
            case 0x8:
            case 0x9:
            case 0xA:
            case 0xB:
                break;
            default:
                return false;
            }
            physical = address & 0x0FFFFFFFu;
            return physical < PS2_RAM_SIZE && size <= PS2_RAM_SIZE - physical;
        }

        // BIG-ENDIAN FIX: decode all 12 u32 fields of Snr2Header from LE guest RAM.
        bool readHeader(const uint8_t *rdram, uint32_t base, Snr2Header &header, uint8_t &version) noexcept
        {
            uint32_t physical = 0u;
            if (!toPhysical(base, sizeof(Snr2Header), physical))
                return false;
            const uint8_t *p = rdram + physical;
            header.magic       = ::ps3::le_load_u32(p + 0x00u);
            header.relocTable  = ::ps3::le_load_u32(p + 0x04u);
            header.relocCount  = ::ps3::le_load_u32(p + 0x08u);
            header.funcTable   = ::ps3::le_load_u32(p + 0x0Cu);
            header.funcCount   = ::ps3::le_load_u32(p + 0x10u);
            header.imageName   = ::ps3::le_load_u32(p + 0x14u);
            header.ctors       = ::ps3::le_load_u32(p + 0x18u);
            header.dtors       = ::ps3::le_load_u32(p + 0x1Cu);
            header.exports     = ::ps3::le_load_u32(p + 0x20u);
            header.exportCount = ::ps3::le_load_u32(p + 0x24u);
            header.align       = ::ps3::le_load_u32(p + 0x28u);
            header.fileSize    = ::ps3::le_load_u32(p + 0x2Cu);
            version = p[3u];
            return true;
        }

        std::string readGuestString(const uint8_t *rdram, uint32_t address, size_t maxLength = 160u)
        {
            uint32_t physical = 0u;
            if (address == 0u)
                return "";
            if (!toPhysical(address, 1u, physical))
                return "<bad pointer>";
            std::string text;
            for (size_t i = 0u; i < maxLength && physical + i < PS2_RAM_SIZE; ++i)
            {
                const char c = static_cast<char>(rdram[physical + i]);
                if (c == '\0')
                    return text;
                text.push_back((c >= 0x20 && c < 0x7F) ? c : '?');
            }
            return text + "...";
        }

        uint32_t resolveSnrOffset(uint32_t base, const Snr2Header &header, uint32_t value) noexcept
        {
            if (value == 0u)
                return 0u;
            return (value < header.fileSize) ? (base + value) : value;
        }

        uint32_t headerCheck(uint32_t base, const Snr2Header &header, uint8_t version) noexcept
        {
            if ((header.magic & 0x00FFFFFFu) != kSnr2Magic24)
                return 1u;
            if (static_cast<uint32_t>(version) - 0x31u >= 2u)
                return 2u;
            return ((header.align - 1u) & base) != 0u ? 4u : 0u;
        }

        const char *checkName(uint32_t check) noexcept
        {
            switch (check)
            {
            case 0u: return "ok";
            case 1u: return "bad magic";
            case 2u: return "bad version";
            case 4u: return "misaligned";
            }
            return "?";
        }

        struct LoadedImage
        {
            std::string name;
            uint32_t size = 0u;
        };

        std::mutex g_dllMutex;
        std::map<uint32_t, LoadedImage> g_dllImages;
        std::map<uint32_t, const ModulePack *> g_installedModules;
        std::atomic<uint32_t> g_dllSequence{0u};

        std::string hex32(uint32_t value)
        {
            std::ostringstream text;
            text << "0x" << std::hex << std::setw(8) << std::setfill('0') << value;
            return text.str();
        }

        const ModulePack *findModulePack(const std::string &imageName, uint32_t base, const ModulePack **sameName)
        {
            size_t count = 0u;
            const ModulePack *const *packs = modulePacks(count);
            for (size_t i = 0u; i < count; ++i)
            {
                if (!packs[i] || imageName != packs[i]->imageName)
                    continue;
                if (sameName)
                    *sameName = packs[i];
                if (packs[i]->base == base)
                    return packs[i];
            }
            return nullptr;
        }

        std::string moduleTextSha256(const uint8_t *rdram, const ModulePack &pack)
        {
            std::vector<uint8_t> text(rdram + pack.textBegin, rdram + pack.textEnd);
            for (size_t i = 0u; i < pack.liveSiteCount; ++i)
                std::memset(text.data() + (pack.liveSites[i] - pack.textBegin), 0, 4u);
            return Sha256::hex(text.data(), text.size());
        }

        void evictModulesLocked(uint32_t begin, uint32_t end, const char *why)
        {
            for (auto it = g_installedModules.begin(); it != g_installedModules.end();)
            {
                const uint32_t moduleBegin = it->first;
                const uint32_t moduleEnd = moduleBegin + it->second->size;
                if (moduleBegin < end && begin < moduleEnd)
                {
                    ps2x::clearModuleFunctions(moduleBegin, moduleEnd);
                    GH_INFO(Dll, "module removed (" << why << "): " << it->second->imageName << " base " << hex32(moduleBegin));
                    it = g_installedModules.erase(it);
                }
                else
                {
                    ++it;
                }
            }
        }

        void recheckInstalledLocked(const uint8_t *rdram)
        {
            for (auto it = g_installedModules.begin(); it != g_installedModules.end();)
            {
                const ModulePack &pack = *it->second;
                if (moduleTextSha256(rdram, pack) != pack.maskedTextSha256)
                {
                    GH_ERROR(Dll, "installed module " << pack.imageName << " base " << hex32(it->first)
                                                      << " modified in RAM; removing");
                    ps2x::clearModuleFunctions(it->first, it->first + pack.size);
                    it = g_installedModules.erase(it);
                }
                else
                {
                    ++it;
                }
            }
        }

        void installModuleCode(const uint8_t *rdram, PS2Runtime *runtime, const std::string &name,
                               uint32_t base, uint32_t size)
        {
            uint32_t physical = 0u;
            if (!toPhysical(base, size ? size : 4u, physical))
                return;
            std::lock_guard<std::mutex> lock(g_dllMutex);
            evictModulesLocked(physical, physical + (size ? size : 4u), "overlapped by new link");
            recheckInstalledLocked(rdram);
            const ModulePack *sameName = nullptr;
            const ModulePack *pack = findModulePack(name, physical, &sameName);
            if (!pack)
            {
                if (sameName)
                    GH_WARN(Dll, "module pack for " << name << " built for base " << hex32(sameName->base)
                                                    << ", not " << hex32(physical));
                else
                    GH_WARN(Dll, "no linked module pack for " << name << " at " << hex32(physical)
                                                              << " (build with -DGH_PS3_ALL_MODULES=ON)");
                return;
            }
            const std::string digest = moduleTextSha256(rdram, *pack);
            if (pack->size != size || digest != pack->maskedTextSha256)
            {
                GH_ERROR(Dll, name << " at " << hex32(physical) << " hash/size mismatch (0x" << std::hex << size
                                   << " vs 0x" << pack->size << "); stopping");
                runtime->requestStop();
                return;
            }
            size_t installed = 0u;
            for (size_t i = 0u; i < pack->entryCount; ++i)
                installed += ps2x::setModuleFunction(pack->entries[i].address, pack->entries[i].function) ? 1u : 0u;
            g_installedModules[physical] = pack;
            GH_INFO(Dll, "module installed: " << name << " base " << hex32(physical) << " entries " << std::dec
                                              << installed << "/" << pack->entryCount << " sha256 ok");
        }

        // Fixed DLL slot heaps in the unused EE RAM hole 0x7957C0..0x8A0000
        constexpr uint32_t kReadAllocEntry = 0x00200CB0u;
        constexpr uint32_t kHeapResetEntry = 0x002A94F0u;
        constexpr uint32_t kRoomHeap = 0x00754220u;
        constexpr uint32_t kMcHeap = 0x00754230u;
        constexpr uint32_t kSnr2Registry = 0x003F5520u;
        constexpr uint32_t kSnr2RegistryEntries = 0x400u;
        constexpr uint32_t kHoleBegin = 0x007957C0u;
        constexpr uint32_t kHoleEnd = 0x008A0000u;
        constexpr uint32_t kSlotDescBegin = 0x00798000u;
        constexpr uint32_t kSlotDescEnd = 0x00798030u;
        static_assert(kHoleBegin >= ps2x::kernel_memory::kCallbackStackTop, "slot hole overlaps callback stacks");
        static_assert(kHoleEnd <= ps2x::kernel_memory::kLegacyRpcServerPoolBase, "slot hole overlaps RPC pools");

        struct DllSlot
        {
            const char *cls;
            uint32_t ra;
            uint32_t heap;
            uint32_t desc;
            uint32_t heapBase;
            uint32_t heapSize;
            uint32_t highWater;
            bool releasePending = false;
        };

        DllSlot g_slots[] = {
            {"room",   0x002BE5A0u, kRoomHeap, 0x00798000u, 0x00799000u, 0x0000F000u, 0u},
            {"event",  0x00297410u, kRoomHeap, 0x00798010u, 0x007A8000u, 0x00018000u, 0u},
            {"mcport", 0x002AE540u, kMcHeap,   0x00798020u, 0x007C0000u, 0x00020000u, 0u},
        };

        std::mutex g_slotMutex;
        int g_slotCheck = 0;
        std::set<uint32_t> g_guardReported;
        std::set<uint32_t> g_heapWarned;

        // BIG-ENDIAN FIX: explicit little-endian guest RDRAM u32 load/store!
        uint32_t ramU32(const uint8_t *rdram, uint32_t address) noexcept
        {
            return ::ps3::le_load_u32(rdram + (address & PS2_RAM_MASK));
        }

        void setRamU32(uint8_t *rdram, uint32_t address, uint32_t value) noexcept
        {
            ::ps3::le_store_u32(rdram + (address & PS2_RAM_MASK), value);
        }

        uint32_t slotDllBase(const DllSlot &slot) noexcept
        {
            return (slot.heapBase + 0x20u + 0x1Fu + 0x80u) & ~0x7Fu;
        }

        bool slotInitialized(const uint8_t *rdram, const DllSlot &slot) noexcept
        {
            return ramU32(rdram, slot.desc) == slot.heapBase &&
                   ramU32(rdram, slot.desc + 4u) == slot.heapSize &&
                   ramU32(rdram, slot.desc + 8u) == 0u;
        }

        bool slotBusy(const uint8_t *rdram, const DllSlot &slot) noexcept
        {
            return ramU32(rdram, slot.heapBase + 8u) != 0u;
        }

        void resetSlotHeap(uint8_t *rdram, const DllSlot &slot) noexcept
        {
            setRamU32(rdram, slot.heapBase + 0x8u, 0u);
            setRamU32(rdram, slot.heapBase + 0x4u, 0u);
            setRamU32(rdram, slot.heapBase + 0x10u, 0x20u);
            setRamU32(rdram, slot.heapBase + 0xCu, slot.heapSize - 0x20u);
            setRamU32(rdram, slot.heapBase + 0x0u, slot.desc);
        }

        uint32_t firstNonZero(const uint8_t *rdram, uint32_t begin, uint32_t end) noexcept
        {
            for (uint32_t a = begin; a < end; a += 4u)
            {
                if (ramU32(rdram, a) != 0u)
                    return a;
            }
            return 0u;
        }

        struct RegistryEntry
        {
            uint32_t name;
            uint32_t base;
        };

        std::vector<RegistryEntry> registryEntries(const uint8_t *rdram, uint32_t begin = 0u, uint32_t end = 0xFFFFFFFFu)
        {
            std::vector<RegistryEntry> out;
            for (uint32_t i = 0u; i < kSnr2RegistryEntries; ++i)
            {
                const uint32_t entry = kSnr2Registry + 8u + 12u * i;
                const uint32_t base = ramU32(rdram, entry + 4u);
                if (base != 0u && (base & PS2_RAM_MASK) >= begin && (base & PS2_RAM_MASK) < end)
                    out.push_back(RegistryEntry{ramU32(rdram, entry), base});
            }
            return out;
        }

        void checkHoleLocked(const uint8_t *rdram, const char *when)
        {
            std::vector<std::pair<uint32_t, uint32_t>> skip{
                {kSlotDescBegin, kSlotDescEnd},
                {0x007E0000u, 0x008A0000u}, // Reserved by ps3_coop (P2 costume/Cat, cPlCamera, P2 pad, CustomP1 hands/empty)
            };
            for (const DllSlot &slot : g_slots)
            {
                if (!slotInitialized(rdram, slot))
                    continue;
                const uint32_t used = slotBusy(rdram, slot) ? slot.heapSize : std::max(slot.highWater, 0x20u);
                skip.emplace_back(slot.heapBase, slot.heapBase + std::min(used, slot.heapSize));
            }
            std::sort(skip.begin(), skip.end());
            uint32_t at = kHoleBegin;
            auto scan = [&](uint32_t begin, uint32_t end) {
                if (begin >= end)
                    return;
                const uint32_t hit = firstNonZero(rdram, begin, end);
                if (hit && g_guardReported.insert(hit).second)
                    GH_WARN(Dll, "slot hole guard (" << when << "): nonzero word " << hex32(ramU32(rdram, hit))
                                                     << " at " << hex32(hit));
            };
            for (const auto &[begin, end] : skip)
            {
                scan(at, begin);
                at = std::max(at, end);
            }
            scan(at, kHoleEnd);
        }

        void warnLeakedLocked(const uint8_t *rdram, const DllSlot &slot, const char *when)
        {
            for (const RegistryEntry &entry : registryEntries(rdram, slot.heapBase, slot.heapBase + slot.heapSize))
            {
                GH_WARN(Dll, "slot " << slot.cls << " (" << when << "): SNR2 registry still lists "
                                     << readGuestString(rdram, entry.name) << " at " << hex32(entry.base));
            }
        }

        void reportReleasedSlotsLocked(const uint8_t *rdram, const char *when)
        {
            for (DllSlot &slot : g_slots)
            {
                if (!slot.releasePending || !slotInitialized(rdram, slot))
                    continue;
                slot.releasePending = false;
                const size_t listed = registryEntries(rdram, slot.heapBase, slot.heapBase + slot.heapSize).size();
                if (slotBusy(rdram, slot) || listed)
                    GH_WARN(Dll, "slot " << slot.cls << " (" << when << "): still busy after unregister");
            }
        }

        void onReadAlloc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t ra = getRegU32(ctx, 31);
            DllSlot *slot = nullptr;
            for (DllSlot &candidate : g_slots)
            {
                if (candidate.ra == ra)
                    slot = &candidate;
            }
            if (!slot)
                return;
            const uint32_t heap = getRegU32(ctx, 7);
            const std::string path = readGuestString(rdram, getRegU32(ctx, 5));
            std::lock_guard<std::mutex> lock(g_slotMutex);
            if (g_slotCheck == 0)
            {
                const uint32_t limit = runtime->guestHeapLimit();
                if (limit > kSlotDescBegin)
                {
                    GH_ERROR(Dll, "runtime guest heap limit " << hex32(limit) << " overlaps DLL slot hole; slots disabled");
                    g_slotCheck = -1;
                }
                else
                {
                    GH_INFO(Dll, "DLL slots ready: room=" << hex32(slotDllBase(g_slots[0]))
                                                          << " event=" << hex32(slotDllBase(g_slots[1]))
                                                          << " mcport=" << hex32(slotDllBase(g_slots[2])));
                    g_slotCheck = 1;
                }
            }
            if (g_slotCheck < 0 || heap != slot->heap)
                return;
            reportReleasedSlotsLocked(rdram, "before redirect");
            checkHoleLocked(rdram, "before redirect");
            if (!slotInitialized(rdram, *slot))
            {
                if (firstNonZero(rdram, slot->desc, slot->desc + 0x10u) ||
                    firstNonZero(rdram, slot->heapBase, slot->heapBase + slot->heapSize))
                {
                    GH_ERROR(Dll, "slot " << slot->cls << " RAM not empty; skipping redirect for " << path);
                    return;
                }
                setRamU32(rdram, slot->desc + 0x0u, slot->heapBase);
                setRamU32(rdram, slot->desc + 0x4u, slot->heapSize);
                setRamU32(rdram, slot->desc + 0x8u, 0u);
                setRamU32(rdram, slot->desc + 0xCu, 0u);
                resetSlotHeap(rdram, *slot);
            }
            warnLeakedLocked(rdram, *slot, "before redirect");
            if (slotBusy(rdram, *slot))
            {
                GH_ERROR(Dll, "slot " << slot->cls << " is busy; " << path << " stays in heap " << hex32(heap));
                return;
            }
            // Endian-safe GPR low-64 update (preserves upper 64 bits on both BE & LE).
            SET_GPR_S32(ctx, 7, static_cast<int32_t>(slot->desc));
            GH_INFO(Dll, "slot redirect " << slot->cls << ": " << hex32(heap) << " -> " << hex32(slot->desc)
                                          << " (base " << hex32(slotDllBase(*slot)) << ") " << path);
        }

        void onHeapReset(uint8_t *rdram, R5900Context *ctx, PS2Runtime *)
        {
            const uint32_t heap = getRegU32(ctx, 4);
            if (heap != kRoomHeap && heap != kMcHeap)
                return;
            ps3_coop_on_heap2_reset(rdram, heap);
            const char *when = (heap == kRoomHeap) ? "heap D reset" : "heap C reset";
            std::lock_guard<std::mutex> lock(g_slotMutex);
            reportReleasedSlotsLocked(rdram, when);
            for (DllSlot &slot : g_slots)
            {
                if (slot.heap != heap || !slotInitialized(rdram, slot))
                    continue;
                const bool wasBusy = slotBusy(rdram, slot);
                if (heap == kMcHeap)
                {
                    if (!registryEntries(rdram, slot.heapBase, slot.heapBase + slot.heapSize).empty())
                    {
                        warnLeakedLocked(rdram, slot, when);
                        continue;
                    }
                    if (!wasBusy)
                        continue;
                }
                else
                {
                    warnLeakedLocked(rdram, slot, when);
                }
                resetSlotHeap(rdram, slot);
            }
            if (g_slotCheck > 0 && heap == kRoomHeap)
                checkHoleLocked(rdram, when);
        }

        void noteSlotImage(uint32_t base, uint32_t size)
        {
            std::lock_guard<std::mutex> lock(g_slotMutex);
            const uint32_t physical = base & PS2_RAM_MASK;
            for (DllSlot &slot : g_slots)
            {
                if (physical >= slot.heapBase && physical < slot.heapBase + slot.heapSize)
                {
                    const uint32_t span = physical - slot.heapBase + ((size + 0x7FFu) & ~0x7FFu);
                    slot.highWater = std::max(slot.highWater, std::min(slot.heapSize, span));
                }
            }
        }

        void resyncAfterStateLoad(PS2Runtime &runtime)
        {
            const uint8_t *rdram = runtime.memory().getRDRAM();
            size_t reinstalled = 0u, missing = 0u;
            {
                std::lock_guard<std::mutex> lock(g_dllMutex);
                for (const auto &[base, pack] : g_installedModules)
                    ps2x::clearModuleFunctions(base, base + pack->size);
                g_installedModules.clear();
                g_dllImages.clear();
                for (const RegistryEntry &entry : registryEntries(rdram))
                {
                    uint32_t physical = 0u;
                    Snr2Header header{};
                    uint8_t version = 0u;
                    const std::string name = readGuestString(rdram, entry.name);
                    if (!toPhysical(entry.base, 4u, physical) || !readHeader(rdram, entry.base, header, version))
                        continue;
                    g_dllImages[entry.base] = LoadedImage{name, header.fileSize};
                    const ModulePack *pack = findModulePack(name, physical, nullptr);
                    if (!pack || pack->size != header.fileSize || moduleTextSha256(rdram, *pack) != pack->maskedTextSha256)
                    {
                        ++missing;
                        continue;
                    }
                    evictModulesLocked(physical, physical + pack->size, "state load");
                    for (size_t i = 0u; i < pack->entryCount; ++i)
                        ps2x::setModuleFunction(pack->entries[i].address, pack->entries[i].function);
                    g_installedModules[physical] = pack;
                    ++reinstalled;
                }
            }
            {
                std::lock_guard<std::mutex> lock(g_slotMutex);
                for (DllSlot &slot : g_slots)
                {
                    uint32_t last = 0u;
                    for (uint32_t a = slot.heapBase; a < slot.heapBase + slot.heapSize; a += 4u)
                    {
                        if (ramU32(rdram, a) != 0u)
                            last = a + 4u - slot.heapBase;
                    }
                    slot.highWater = last;
                }
                g_guardReported.clear();
            }
            GH_INFO(Dll, "state load: reinstalled " << reinstalled << " module(s), missing " << missing);
        }

        void onUnregister(uint8_t *, R5900Context *ctx, PS2Runtime *)
        {
            const uint32_t image = getRegU32(ctx, 4);
            const uint32_t ra = getRegU32(ctx, 31);
            uint32_t physical = 0u;
            if (!toPhysical(image, 4u, physical))
                return;
            std::string name;
            {
                std::lock_guard<std::mutex> lock(g_dllMutex);
                const auto it = g_dllImages.find(image);
                if (it != g_dllImages.end())
                    name = it->second.name;
                evictModulesLocked(physical, physical + 4u, "unregistered");
            }
            {
                std::lock_guard<std::mutex> lock(g_slotMutex);
                for (DllSlot &slot : g_slots)
                {
                    if (physical >= slot.heapBase && physical < slot.heapBase + slot.heapSize)
                        slot.releasePending = true;
                }
            }
            GH_INFO(Dll, "unregister " << (name.empty() ? std::string("<unknown>") : name)
                                       << " base " << hex32(image) << " ra " << hex32(ra));
        }

        void onLink(uint8_t *rdram, R5900Context *ctx, PS2Runtime *)
        {
            const uint32_t base = getRegU32(ctx, 4);
            const uint32_t ra = getRegU32(ctx, 31);
            const uint32_t seq = ++g_dllSequence;
            Snr2Header header{};
            uint8_t version = 0u;
            if (!readHeader(rdram, base, header, version))
            {
                GH_WARN(Dll, "#" << seq << " link: bad image pointer " << hex32(base) << " ra " << hex32(ra));
                return;
            }
            const uint32_t check = headerCheck(base, header, version);
            const std::string name = readGuestString(rdram, resolveSnrOffset(base, header, header.imageName));
            {
                std::lock_guard<std::mutex> lock(g_dllMutex);
                g_dllImages[base] = LoadedImage{name, header.fileSize};
            }
            GH_INFO(Dll, "#" << seq << " link " << (name.empty() ? std::string("<no name>") : name)
                             << " base " << hex32(base) << " size 0x" << std::hex << header.fileSize
                             << " check " << std::dec << check << " (" << checkName(check) << ")");
        }

        void onRegister(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t nameAddress = getRegU32(ctx, 4);
            const uint32_t base = getRegU32(ctx, 5);
            const uint32_t seq = ++g_dllSequence;
            Snr2Header header{};
            uint8_t version = 0u;
            const bool haveHeader = readHeader(rdram, base, header, version);
            std::string name = readGuestString(rdram, nameAddress);
            uint32_t size = haveHeader ? header.fileSize : 0u;
            {
                std::lock_guard<std::mutex> lock(g_dllMutex);
                const auto it = g_dllImages.find(base);
                if (it != g_dllImages.end())
                {
                    if (name.empty() || name == "<bad pointer>")
                        name = it->second.name;
                    if (!size)
                        size = it->second.size;
                }
            }
            GH_INFO(Dll, "#" << seq << " registered " << (name.empty() ? std::string("<no name>") : name)
                             << " base " << hex32(base) << " size 0x" << std::hex << size);
            installModuleCode(rdram, runtime, name, base, size);
            noteSlotImage(base, size);
        }
        GuestFunction g_origReadAlloc = nullptr;

        void onReadAllocWithAzelRescue(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            onReadAlloc(rdram, ctx, runtime);
            // EE thread only. Capture the arguments before the guest can yield
            // or reuse the path buffer. A returned handle means queued, not done.
            static unsigned bootReads = 0;
            const unsigned seq = bootReads < 8u ? ++bootReads : 0u;
            const uint32_t ra = getRegU32(ctx, 31);
            if (seq)
            {
                const auto path = readGuestString(rdram, getRegU32(ctx, 5));
                ps3::ttyLog("[GH-DVD] cDvd_ReadAlloc #%u %s heap=0x%08X ra=0x%08X",
                            seq, path.c_str(), getRegU32(ctx, 7), ra);
            }
            ps3_azel_hook_dvdReadAlloc(rdram, ctx, runtime, g_origReadAlloc);
            if (seq)
            {
                if (ctx->pc == ra)
                    ps3::ttyLog("[GH-DVD] #%u handle=0x%08X", seq, getRegU32(ctx, 2));
                else
                    ps3::ttyLog("[GH-DVD] #%u yielded pc=0x%08X", seq, ctx->pc);
            }
        }
    } // namespace

    void installDllLoadLogger(PS2Runtime &runtime)
    {
        auto &hooks = FunctionHooks::instance();
        if (!runtime.hasFunction(kSnr2LinkEntry) || !hooks.observeEntry(kSnr2LinkEntry, "snr2_link_log", &onLink))
        {
            GH_WARN(Dll, "SNR2 link step 0x394dd8 not found; DLL loader hooks inactive");
            return;
        }
        if (runtime.hasFunction(kSnr2RegisterEntry))
            hooks.observeEntry(kSnr2RegisterEntry, "snr2_register_log", &onRegister);
        if (runtime.hasFunction(kSnr2UnregisterEntry))
            hooks.observeEntry(kSnr2UnregisterEntry, "snr2_unregister", &onUnregister);

        size_t count = 0u;
        modulePacks(count);
        GH_INFO(Dll, "linked SNR2 overlay module packs: " << count);

        if (!runtime.hasFunction(kReadAllocEntry))
        {
            GH_ERROR(Dll, "cDvd_ReadAlloc 0x200cb0 missing; DLL slots & Azel L3 disabled");
        }
        else
        {
            g_origReadAlloc = runtime.lookupFunction(kReadAllocEntry);
            if (!g_origReadAlloc ||
                !hooks.replace(kReadAllocEntry, "dll_slot_and_azel_oom", &onReadAllocWithAzelRescue,
                               ReplacementStatus::Observed, "DLL slot redirect + Stage 8-6 Azel L3 OOM rescue"))
            {
                GH_ERROR(Dll, "cDvd_ReadAlloc 0x200cb0 hook install failed; DLL slots & Azel L3 disabled");
            }
        }
        if (!runtime.hasFunction(kHeapResetEntry) || !hooks.observeEntry(kHeapResetEntry, "dll_slot_heap_reset", &onHeapReset))
            GH_ERROR(Dll, "heap reset 0x2a94f0 missing; DLL slot reset disabled");

        PS2Runtime *runtimePtr = &runtime;
        ps2x::savestate::registerExtension(
            "godhand.modules",
            [](ps2x::state::Writer &out) {
                uint32_t version = 1u;
                ps2x::state::field(out, version);
            },
            [runtimePtr](ps2x::state::Reader &in) {
                uint32_t version = 0u;
                ps2x::state::field(in, version);
                resyncAfterStateLoad(*runtimePtr);
            });
    }

    void installHiresFlipCopy(PS2Runtime &runtime)
    {
        constexpr uint32_t kFlipChainBuilder = 0x30B870u;
        constexpr uint32_t kFlickerWeight = 0x3C3CCCu;
        const char *scaleValue = std::getenv("PS2X_GS_SCALE");
        const int scale = scaleValue ? std::atoi(scaleValue) : 1;
        if (scale <= 1)
            return;
        if (!runtime.hasFunction(kFlipChainBuilder) ||
            !FunctionHooks::instance().observeEntry(
                kFlipChainBuilder, "hires_flip_copy",
                [](uint8_t *rdram, R5900Context *, PS2Runtime *) {
                    // BIG-ENDIAN FIX: write 0x80 in PS2 little-endian order!
                    ::ps3::le_store_u32(rdram + kFlickerWeight, 0x80u);
                }))
        {
            GH_WARN(Gs, "flip chain builder 0x30b870 missing; flicker filter unchanged");
            return;
        }
        GH_INFO(Gs, "hires flip copy hook installed (" << scale << "x)");
    }
} // namespace godhand

// =============================================================================
// 4. HLE Bindings (hle_bindings.cpp port)
// =============================================================================

namespace godhand
{
    namespace
    {
        constexpr SdkFunction kSdkFunctions[] = {
#define X(address, name, method, score) {address, #name, method, score},
#include "godhand/godhand_sdk_functions.inc"
#undef X
        };

        constexpr std::string_view kHleNames[] = {
            "sceSifStopDma", "sceSifDmaStat", "sceSifSetDma", "isceSifSetDma", "sceSifSetDChain", "isceSifSetDChain",
            "sceSifSetReg", "sceSifGetReg", "sceSifGetSreg", "sceSifSetSreg", "sceSifGetDataTable",
            "sceSifInitCmd", "sceSifExitCmd", "sceSifSetCmdBuffer", "sceSifSetSysCmdBuffer",
            "sceSifAddCmdHandler", "sceSifRemoveCmdHandler", "sceSifSendCmd", "sceSifWriteBackDCache",
            "sceSifInitRpc", "sceSifExitRpc", "sceSifGetOtherData", "sceSifBindRpc", "sceSifCallRpc", "sceSifCheckStatRpc",
            "sceSifSetRpcQueue", "sceSifRegisterRpc", "sceSifRemoveRpc", "sceSifRemoveRpcQueue",
            "sceSifGetNextRequest", "sceSifExecRequest", "sceSifRpcLoop",
            "sceSifInitIopHeap", "sceSifAllocIopHeap", "sceSifAllocSysMemory", "sceSifFreeSysMemory", "sceSifFreeIopHeap",
            "sceSifLoadIopHeap", "sceSifLoadFileReset", "sceSifLoadModuleBuffer", "sceSifLoadModule", "sceSifLoadElfPart",
            "sceSifLoadElf", "sceSifGetIopAddr", "sceSifSetIopAddr", "sceSifResetIop", "sceSifIsAliveIop", "sceSifSyncIop",
            "sceSifRebootIop",
            "sceFsInit", "sceFsReset", "sceOpen", "sceClose", "sceLseek", "sceRead", "sceWrite", "sceIoctl",
            "sceDeci2Open", "sceDeci2Close", "sceDeci2ReqSend", "sceDeci2Poll", "sceDeci2ExRecv", "sceDeci2ExSend",
            "sceDeci2ExReqSend", "sceDeci2ExLock", "sceDeci2ExUnLock",
            "sceTtyWrite", "sceTtyRead", "sceTtyInit", "sceResetttyinit", "scePrintf",
            "sceCdCallback", "sceCdInitEeCB", "sceCdSearchFile", "sceCdNcmdDiskReady", "sceCdSync", "sceCdSyncS", "sceCdInit",
            "sceCdDiskReady", "sceCdMmode", "sceCdRead", "sceCdReadIOPm", "sceCdGetError", "sceCdStatus", "sceCdReadClock",
            "sceCdGetDiskType", "sceCdSeek", "sceCdBreak", "sceCdStandby", "sceCdStop", "sceCdPause", "sceCdTrayReq",
            "sceMpegCreate", "sceMpegInit", "sceMpegDelete", "sceMpegAddBs", "sceMpegGetPicture", "sceMpegGetPictureRAW8",
            "sceMpegReset", "sceMpegIsEnd", "sceMpegIsRefBuffEmpty", "sceMpegSetDecodeMode", "sceMpegGetDecodeMode",
            "sceMpegAddCallback", "sceMpegClearRefBuff", "sceMpegGetPictureRAW8xy", "sceMpegSetDefaultPtsGap",
            "sceMpegResetDefaultPtsGap", "sceMpegSetImageBuff", "sceMpegDispWidth", "sceMpegDispHeight",
            "sceMpegDispCenterOffX", "sceMpegDispCenterOffY", "sceMpegDemuxPssRing", "sceMpegDemuxPss", "sceMpegAddStrCallback",
            "sceIpuStopDMA", "sceIpuRestartDMA", "sceIpuSync", "sceIpuInit",
            "_sceSDC", "_sceIDC",
        };

        struct HleAlias
        {
            std::string_view name;
            std::string_view handler;
            std::string_view why;
        };

        constexpr HleAlias kHleAliases[] = {
            {"sceCdLayerSearchFile", "sceCdSearchFile", "layer argument ignored (single-layer disc)"},
        };

        template <PS2Runtime::RecompiledFunction Handler>
        void hleTrampoline(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            if (log::traceEnabled(log::Category::Hook))
            {
                const SdkFunction *fn = sdkFunctionAt(ctx->pc);
                GH_TRACE(Hook, "HLE " << (fn ? fn->name : std::string_view("?"))
                                      << std::hex << " a0=0x" << getRegU32(ctx, 4)
                                      << " a1=0x" << getRegU32(ctx, 5)
                                      << " ra=0x" << getRegU32(ctx, 31));
            }
            ctx->pc = getRegU32(ctx, 31);
            Handler(rdram, ctx, runtime);
        }

        const std::unordered_map<std::string_view, PS2Runtime::RecompiledFunction> &syscallHandlers()
        {
            static const std::unordered_map<std::string_view, PS2Runtime::RecompiledFunction> handlers = {
#define GODHAND_SYSCALL_ENTRY(name) {#name, &hleTrampoline<&ps2_syscalls::name>},
                PS2_SYSCALL_LIST(GODHAND_SYSCALL_ENTRY)
#undef GODHAND_SYSCALL_ENTRY
            };
            return handlers;
        }

        const std::unordered_map<std::string_view, PS2Runtime::RecompiledFunction> &stubHandlers()
        {
            static const std::unordered_map<std::string_view, PS2Runtime::RecompiledFunction> handlers = {
#define GODHAND_STUB_ENTRY(name) {#name, &hleTrampoline<&ps2_stubs::name>},
                PS2_STUB_LIST(GODHAND_STUB_ENTRY)
#undef GODHAND_STUB_ENTRY
            };
            return handlers;
        }

        PS2Runtime::RecompiledFunction resolveHandler(std::string_view name, std::string &resolvedName)
        {
            if (const std::string_view syscall = ps2_runtime_calls::resolveSyscallName(name); !syscall.empty())
            {
                resolvedName = "ps2_syscalls::" + std::string(syscall);
                return syscallHandlers().at(syscall);
            }
            if (const std::string_view stub = ps2_runtime_calls::resolveStubName(name); !stub.empty())
            {
                resolvedName = "ps2_stubs::" + std::string(stub);
                return stubHandlers().at(stub);
            }
            return nullptr;
        }

        bool mpegHleWanted() noexcept
        {
            const char *ipu = std::getenv("PS2X_IPU");
            const char *hle = std::getenv("GODHAND_MPEG_HLE");
            return (hle && *hle == '1') || (ipu && *ipu == '0');
        }
    } // namespace

    namespace fast_impl
    {
        // =====================================================================
        // Native C++ / AltiVec HLE Overrides for Libc + libvu0 (sceVu0*)
        // =====================================================================
        // All guest pointers support cached/uncached/KSEG0/KSEG1 RDRAM aliases
        // (0x0/0x2/0x3/0x8/0xA) and Scratchpad (0x70000000 / 0xF0000000). Any
        // out-of-range, MMIO, or edge-case invocation falls back cleanly to the
        // saved recompiled GuestFunction for 100% behavioral fidelity.

        enum FastHookId : size_t
        {
            kHkMemcmp = 0,
            kHkMemcpy,
            kHkMemmove,
            kHkMemset,
            kHkStrcmp,
            kHkStrcpy,
            kHkStrlen,
            kHkStrncmp,
            kHkStrncpy,
            kHkVu0ApplyMatrix,
            kHkVu0MulMatrix,
            kHkVu0OuterProduct,
            kHkVu0InnerProduct,
            kHkVu0Normalize,
            kHkVu0TransposeMatrix,
            kHkVu0InversMatrix,
            kHkVu0DivVector,
            kHkVu0AddVector,
            kHkVu0SubVector,
            kHkVu0MulVector,
            kHkVu0ScaleVector,
            kHkVu0TransMatrix,
            kHkVu0CopyVector,
            kHkVu0CopyMatrix,
            kHkVu0FTOI4Vector,
            kHkVu0UnitMatrix,
            kHkVu0RotMatrixZ,
            kHkVu0RotMatrixX,
            kHkVu0RotMatrixY,
            kHkVu0RotMatrix,
            kHkVu0CameraMatrix,
            kHkVu0NormalLightMatrix,
            kHkVu0RotTransPers,
            kHkVu0ScaleVectorXYZ,
            kHkEspTransEarlyExit,
            kHkCount
        };

        GuestFunction g_fastOrig[kHkCount] = {};
        uint32_t g_fastEntryPc[kHkCount] = {};

        [[gnu::noinline, gnu::cold]] void callFastFallback(
            FastHookId id, uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            ctx->pc = g_fastEntryPc[id];
            g_fastOrig[id](rdram, ctx, runtime);
        }

        static inline __attribute__((always_inline)) uint8_t *resolveFastGuestRange(
            uint8_t *rdram, PS2Runtime *runtime, uint32_t addr, uint32_t size,
            size_t *availOut = nullptr) noexcept
        {
            if (__builtin_expect(addr < PS2_RAM_SIZE && size <= PS2_RAM_SIZE - addr, 1))
            {
                if (availOut)
                    *availOut = PS2_RAM_SIZE - addr;
                return rdram + addr;
            }
            const uint32_t top = addr >> 28;
            if (top == 0x2u || top == 0x3u || top == 0x8u || top == 0xAu)
            {
                const uint32_t phys = addr & 0x0FFFFFFFu;
                if (phys < PS2_RAM_SIZE && size <= PS2_RAM_SIZE - phys)
                {
                    if (availOut)
                        *availOut = PS2_RAM_SIZE - phys;
                    return rdram + phys;
                }
                return nullptr;
            }
            const uint32_t spOff = (addr & 0x7FFFFFFFu) - PS2_SCRATCHPAD_BASE;
            if (spOff < PS2_SCRATCHPAD_SIZE && size <= PS2_SCRATCHPAD_SIZE - spOff)
            {
                if (uint8_t *sp = runtime ? runtime->memory().getScratchpad() : nullptr)
                {
                    if (availOut)
                        *availOut = PS2_SCRATCHPAD_SIZE - spOff;
                    return sp + spOff;
                }
            }
            return nullptr;
        }

        static inline __attribute__((always_inline)) uint8_t *resolveFastGuestVec(
            uint8_t *rdram, PS2Runtime *runtime, uint32_t addr, uint32_t size) noexcept
        {
            uint8_t *p = resolveFastGuestRange(rdram, runtime, addr & ~0xFu, size);
            if (__builtin_expect((reinterpret_cast<uintptr_t>(p) & 15u) != 0u, 0))
                return nullptr;
            return p;
        }

        static inline __attribute__((always_inline)) uint8_t *resolveFastGuestAligned(
            uint8_t *rdram, PS2Runtime *runtime, uint32_t addr, uint32_t size) noexcept
        {
            if (__builtin_expect((addr & 0xFu) != 0u, 0))
                return nullptr;
            uint8_t *p = resolveFastGuestRange(rdram, runtime, addr, size);
            if (__builtin_expect((reinterpret_cast<uintptr_t>(p) & 15u) != 0u, 0))
                return nullptr;
            return p;
        }

        static inline __attribute__((always_inline)) int32_t exactMemcmpBytes(
            const uint8_t *a, const uint8_t *b, size_t n) noexcept
        {
            if (std::memcmp(a, b, n) == 0)
                return 0;
            size_t i = 0u;
            while (i + 8u <= n)
            {
                uint64_t wa = 0u, wb = 0u;
                std::memcpy(&wa, a + i, 8u);
                std::memcpy(&wb, b + i, 8u);
                if (wa != wb)
                    break;
                i += 8u;
            }
            for (; i < n; ++i)
            {
                if (a[i] != b[i])
                    return static_cast<int32_t>(a[i]) - static_cast<int32_t>(b[i]);
            }
            return 0;
        }

        // ---- Libc native overrides ------------------------------------------

        void fast_memcmp(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint64_t n64 = GPR_U64(ctx, 6);
            if (n64 == 0u)
            {
                SET_GPR_S32(ctx, 2, 0);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            if (__builtin_expect(n64 <= PS2_RAM_SIZE, 1))
            {
                const uint32_t n = static_cast<uint32_t>(n64);
                const uint8_t *p0 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), n);
                const uint8_t *p1 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), n);
                if (__builtin_expect(p0 != nullptr && p1 != nullptr, 1))
                {
                    SET_GPR_S32(ctx, 2, exactMemcmpBytes(p0, p1, n));
                    ctx->pc = GPR_U32(ctx, 31);
                    return;
                }
            }
            callFastFallback(kHkMemcmp, rdram, ctx, runtime);
        }

        void fast_memcpy(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint64_t dstRet = GPR_U64(ctx, 4);
            const uint64_t n64 = GPR_U64(ctx, 6);
            if (n64 == 0u)
            {
                SET_GPR_U64(ctx, 2, dstRet);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            if (__builtin_expect(n64 <= PS2_RAM_SIZE, 1))
            {
                const uint32_t n = static_cast<uint32_t>(n64);
                uint8_t *dst = resolveFastGuestRange(rdram, runtime, static_cast<uint32_t>(dstRet), n);
                const uint8_t *src = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), n);
                if (__builtin_expect(dst != nullptr && src != nullptr, 1))
                {
                    if (dst == src)
                    {
                        SET_GPR_U64(ctx, 2, dstRet);
                        ctx->pc = GPR_U32(ctx, 31);
                        return;
                    }
                    const uintptr_t d = reinterpret_cast<uintptr_t>(dst);
                    const uintptr_t s = reinterpret_cast<uintptr_t>(src);
                    if (__builtin_expect(d + n <= s || s + n <= d, 1))
                    {
                        std::memcpy(dst, src, n);
                        SET_GPR_U64(ctx, 2, dstRet);
                        ctx->pc = GPR_U32(ctx, 31);
                        return;
                    }
                }
            }
            callFastFallback(kHkMemcpy, rdram, ctx, runtime);
        }

        void fast_memmove(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint64_t dstRet = GPR_U64(ctx, 4);
            const uint64_t n64 = GPR_U64(ctx, 6);
            if (n64 == 0u)
            {
                SET_GPR_U64(ctx, 2, dstRet);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            if (__builtin_expect(n64 <= PS2_RAM_SIZE, 1))
            {
                const uint32_t n = static_cast<uint32_t>(n64);
                uint8_t *dst = resolveFastGuestRange(rdram, runtime, static_cast<uint32_t>(dstRet), n);
                const uint8_t *src = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), n);
                if (__builtin_expect(dst != nullptr && src != nullptr, 1))
                {
                    std::memmove(dst, src, n);
                    SET_GPR_U64(ctx, 2, dstRet);
                    ctx->pc = GPR_U32(ctx, 31);
                    return;
                }
            }
            callFastFallback(kHkMemmove, rdram, ctx, runtime);
        }

        void fast_memset(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint64_t dstRet = GPR_U64(ctx, 4);
            const uint64_t n64 = GPR_U64(ctx, 6);
            if (n64 == 0u)
            {
                SET_GPR_U64(ctx, 2, dstRet);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            if (__builtin_expect(n64 <= PS2_RAM_SIZE, 1))
            {
                const uint32_t n = static_cast<uint32_t>(n64);
                uint8_t *dst = resolveFastGuestRange(rdram, runtime, static_cast<uint32_t>(dstRet), n);
                if (__builtin_expect(dst != nullptr, 1))
                {
                    std::memset(dst, static_cast<int>(GPR_U32(ctx, 5) & 0xFFu), n);
                    SET_GPR_U64(ctx, 2, dstRet);
                    ctx->pc = GPR_U32(ctx, 31);
                    return;
                }
            }
            callFastFallback(kHkMemset, rdram, ctx, runtime);
        }

        void fast_strcmp(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            size_t avail0 = 0u, avail1 = 0u;
            const uint8_t *p0 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 1u, &avail0);
            const uint8_t *p1 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 1u, &avail1);
            if (__builtin_expect(p0 != nullptr && p1 != nullptr, 1))
            {
                const size_t limit = std::min(avail0, avail1);
                for (size_t i = 0u; i < limit; ++i)
                {
                    const uint8_t c0 = p0[i];
                    const uint8_t c1 = p1[i];
                    if (c0 != c1 || c0 == 0u)
                    {
                        SET_GPR_S32(ctx, 2, static_cast<int32_t>(c0) - static_cast<int32_t>(c1));
                        ctx->pc = GPR_U32(ctx, 31);
                        return;
                    }
                }
            }
            callFastFallback(kHkStrcmp, rdram, ctx, runtime);
        }

        void fast_strcpy(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint64_t dstRet = GPR_U64(ctx, 4);
            size_t availD = 0u, availS = 0u;
            uint8_t *dst = resolveFastGuestRange(rdram, runtime, static_cast<uint32_t>(dstRet), 1u, &availD);
            const uint8_t *src = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 1u, &availS);
            if (__builtin_expect(dst != nullptr && src != nullptr, 1))
            {
                if (const void *nul = std::memchr(src, 0, availS))
                {
                    const size_t len = static_cast<size_t>(static_cast<const uint8_t *>(nul) - src) + 1u;
                    if (len <= availD)
                    {
                        const uintptr_t d = reinterpret_cast<uintptr_t>(dst);
                        const uintptr_t s = reinterpret_cast<uintptr_t>(src);
                        if (__builtin_expect(d + len <= s || s + len <= d, 1))
                        {
                            std::memcpy(dst, src, len);
                            SET_GPR_U64(ctx, 2, dstRet);
                            ctx->pc = GPR_U32(ctx, 31);
                            return;
                        }
                    }
                }
            }
            callFastFallback(kHkStrcpy, rdram, ctx, runtime);
        }

        void fast_strlen(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            size_t avail = 0u;
            const uint8_t *p = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 1u, &avail);
            if (__builtin_expect(p != nullptr, 1))
            {
                if (const void *nul = std::memchr(p, 0, avail))
                {
                    SET_GPR_S32(ctx, 2, static_cast<int32_t>(static_cast<const uint8_t *>(nul) - p));
                    ctx->pc = GPR_U32(ctx, 31);
                    return;
                }
            }
            callFastFallback(kHkStrlen, rdram, ctx, runtime);
        }

        void fast_strncmp(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint64_t n64 = GPR_U64(ctx, 6);
            if (n64 == 0u)
            {
                SET_GPR_S32(ctx, 2, 0);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            if (__builtin_expect(n64 <= PS2_RAM_SIZE, 1))
            {
                const size_t n = static_cast<size_t>(n64);
                size_t avail0 = 0u, avail1 = 0u;
                const uint8_t *p0 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 1u, &avail0);
                const uint8_t *p1 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 1u, &avail1);
                if (__builtin_expect(p0 != nullptr && p1 != nullptr, 1))
                {
                    const size_t limit = std::min(n, std::min(avail0, avail1));
                    for (size_t i = 0u; i < limit; ++i)
                    {
                        const uint8_t c0 = p0[i];
                        const uint8_t c1 = p1[i];
                        if (c0 != c1 || c0 == 0u)
                        {
                            SET_GPR_S32(ctx, 2, static_cast<int32_t>(c0) - static_cast<int32_t>(c1));
                            ctx->pc = GPR_U32(ctx, 31);
                            return;
                        }
                    }
                    if (limit == n)
                    {
                        SET_GPR_S32(ctx, 2, 0);
                        ctx->pc = GPR_U32(ctx, 31);
                        return;
                    }
                }
            }
            callFastFallback(kHkStrncmp, rdram, ctx, runtime);
        }

        void fast_strncpy(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint64_t dstRet = GPR_U64(ctx, 4);
            const uint64_t n64 = GPR_U64(ctx, 6);
            if (n64 == 0u)
            {
                SET_GPR_U64(ctx, 2, dstRet);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            if (__builtin_expect(n64 <= PS2_RAM_SIZE, 1))
            {
                const uint32_t n = static_cast<uint32_t>(n64);
                size_t availS = 0u;
                uint8_t *dst = resolveFastGuestRange(rdram, runtime, static_cast<uint32_t>(dstRet), n);
                const uint8_t *src = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 1u, &availS);
                if (__builtin_expect(dst != nullptr && src != nullptr, 1))
                {
                    const size_t scanMax = std::min<size_t>(n, availS);
                    const void *nul = std::memchr(src, 0, scanMax);
                    if (nul != nullptr || availS >= n)
                    {
                        const size_t copyLen = nul
                            ? static_cast<size_t>(static_cast<const uint8_t *>(nul) - src)
                            : static_cast<size_t>(n);
                        const size_t srcSpan = copyLen + (nul ? 1u : 0u);
                        const uintptr_t d = reinterpret_cast<uintptr_t>(dst);
                        const uintptr_t s = reinterpret_cast<uintptr_t>(src);
                        if (__builtin_expect(d + n <= s || s + srcSpan <= d, 1))
                        {
                            if (copyLen > 0u)
                                std::memcpy(dst, src, copyLen);
                            if (copyLen < n)
                                std::memset(dst + copyLen, 0, n - copyLen);
                            SET_GPR_U64(ctx, 2, dstRet);
                            ctx->pc = GPR_U32(ctx, 31);
                            return;
                        }
                    }
                }
            }
            callFastFallback(kHkStrncpy, rdram, ctx, runtime);
        }

        // ---- libvu0 (sceVu0*) native AltiVec/VMX helpers & overrides --------
        // All guest vectors/matrices are 4-float little-endian columns in RDRAM
        // or Scratchpad. Every function reads all inputs into registers before
        // writing outputs so in-place aliasing (dst == src1 || dst == src2) is
        // always safe.

#if defined(__ALTIVEC__) && PS2X_BIG_ENDIAN
        using VuVecF = __vector float;
        using VuVecU = __vector unsigned int;
        using VuVecS = __vector signed int;
        using VuPerm = __vector unsigned char;

        static inline __attribute__((always_inline)) VuPerm vu0Swap32Perm(const uint8_t *rdramAligned16) noexcept
        {
            VuPerm id;
            __asm__("lvsl %0, 0, %1" : "=v"(id) : "r"(rdramAligned16));
            return vec_xor(id, vec_splat_u8(3));
        }

        // Zero-branch 16-byte-aligned AltiVec loads/stores for pointers validated by
        // resolveFastGuestVec() or resolveFastGuestAligned() (single entry check instead
        // of repeating (ptr & 15) == 0 + memcpy fallback on every column!).
        static inline __attribute__((always_inline)) VuVecU vu0LoadRawAlignedU(const uint8_t *p) noexcept
        {
            return reinterpret_cast<VuVecU>(vec_ld(0, p));
        }

        static inline __attribute__((always_inline)) void vu0StoreRawAlignedU(uint8_t *p, VuVecU v) noexcept
        {
            vec_st(reinterpret_cast<__vector unsigned char>(v), 0, p);
        }

        static inline __attribute__((always_inline)) VuVecF vu0LoadAlignedF(const uint8_t *p, VuPerm swapPerm) noexcept
        {
            const __vector unsigned char raw = vec_ld(0, p);
            return reinterpret_cast<VuVecF>(vec_perm(raw, raw, swapPerm));
        }

        static inline __attribute__((always_inline)) void vu0StoreAlignedF(uint8_t *p, VuVecF v, VuPerm swapPerm) noexcept
        {
            const __vector unsigned char raw = reinterpret_cast<__vector unsigned char>(v);
            vec_st(vec_perm(raw, raw, swapPerm), 0, p);
        }

        static inline __attribute__((always_inline)) void vu0StoreAlignedS(uint8_t *p, VuVecS v, VuPerm swapPerm) noexcept
        {
            const __vector unsigned char raw = reinterpret_cast<__vector unsigned char>(v);
            vec_st(vec_perm(raw, raw, swapPerm), 0, p);
        }

        static inline __attribute__((always_inline)) VuVecU vu0LoadRawU(const uint8_t *p) noexcept
        {
            if (__builtin_expect((reinterpret_cast<uintptr_t>(p) & 15u) == 0u, 1))
            {
                return reinterpret_cast<VuVecU>(vec_ld(0, p));
            }
            uint32_t w[4];
            std::memcpy(w, p, 16u);
            return VuVecU{w[0], w[1], w[2], w[3]};
        }

        static inline __attribute__((always_inline)) void vu0StoreRawU(uint8_t *p, VuVecU v) noexcept
        {
            if (__builtin_expect((reinterpret_cast<uintptr_t>(p) & 15u) == 0u, 1))
            {
                vec_st(reinterpret_cast<__vector unsigned char>(v), 0, p);
                return;
            }
            alignas(16) VuVecU tmp = v;
            std::memcpy(p, &tmp, 16u);
        }

        static inline __attribute__((always_inline)) VuVecF vu0LoadF(const uint8_t *p, VuPerm swapPerm) noexcept
        {
            const __vector unsigned char raw = reinterpret_cast<__vector unsigned char>(vu0LoadRawU(p));
            return reinterpret_cast<VuVecF>(vec_perm(raw, raw, swapPerm));
        }

        // Branchless, zero-LHS AltiVec load of 3 contiguous little-endian floats (12 bytes)
        // from any alignment inside 16B-aligned RDRAM. Only touches quadwords containing [p..p+11].
        static inline __attribute__((always_inline)) VuVecF vu0LoadUnaligned3F(const uint8_t *p, VuPerm swapPerm) noexcept
        {
            const __vector unsigned char lo  = vec_ld(0, p);
            const __vector unsigned char hi  = vec_ld(11, p);
            const __vector unsigned char raw = vec_perm(lo, hi, vec_lvsl(0, p));
            return reinterpret_cast<VuVecF>(vec_perm(raw, raw, swapPerm));
        }

        static inline __attribute__((always_inline)) void vu0StoreF(uint8_t *p, VuVecF v, VuPerm swapPerm) noexcept
        {
            const __vector unsigned char raw = reinterpret_cast<__vector unsigned char>(v);
            const VuVecU swapped = reinterpret_cast<VuVecU>(vec_perm(raw, raw, swapPerm));
            vu0StoreRawU(p, swapped);
        }

        static inline __attribute__((always_inline)) void vu0StoreS(uint8_t *p, VuVecS v, VuPerm swapPerm) noexcept
        {
            const __vector unsigned char raw = reinterpret_cast<__vector unsigned char>(v);
            const VuVecU swapped = reinterpret_cast<VuVecU>(vec_perm(raw, raw, swapPerm));
            vu0StoreRawU(p, swapped);
        }

        // GCC 13 on PPC64 lowers vec_splat(v, i) through a stack stvx/lwz/stw/
        // lvewx round-trip; direct __builtin_altivec_vspltw emits a single
        // 1-cycle AltiVec `vspltw` with zero stack LHS stalls.
        template <int Lane>
        static inline __attribute__((always_inline)) VuVecF vu0SplatLaneF(VuVecF v) noexcept
        {
            VuVecF out;
            __asm__("vspltw %0, %1, %2" : "=v"(out) : "v"(v), "i"(Lane));
            return out;
        }

        static inline __attribute__((always_inline)) VuVecF vu0SplatF(float s) noexcept
        {
            return VuVecF{s, s, s, s};
        }

        static inline __attribute__((always_inline)) VuVecF vu0MulMatVec(
            VuVecF m0, VuVecF m1, VuVecF m2, VuVecF m3, VuVecF v) noexcept
        {
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            VuVecF r = vec_madd(m0, vu0SplatLaneF<0>(v), negZero);
            r = vec_madd(m1, vu0SplatLaneF<1>(v), r);
            r = vec_madd(m2, vu0SplatLaneF<2>(v), r);
            r = vec_madd(m3, vu0SplatLaneF<3>(v), r);
            return r;
        }

        static inline __attribute__((always_inline)) VuVecF vu0OuterProdVec(VuVecF a, VuVecF b) noexcept
        {
            static constexpr VuPerm kYzx = {4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 12, 13, 14, 15};
            static constexpr VuPerm kZxy = {8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15};
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            const VuVecF p0 = vec_madd(vec_perm(a, a, kYzx), vec_perm(b, b, kZxy), negZero);
            const VuVecF cross = vec_nmsub(vec_perm(a, a, kZxy), vec_perm(b, b, kYzx), p0);
            const VuVecU maskXYZ = VuVecU{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u};
            return reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(cross), maskXYZ));
        }

        static inline __attribute__((always_inline)) void vu0Transpose4x4U(
            VuVecU r0, VuVecU r1, VuVecU r2, VuVecU r3,
            VuVecU &o0, VuVecU &o1, VuVecU &o2, VuVecU &o3) noexcept
        {
            const VuVecU t0 = vec_mergeh(r0, r2);
            const VuVecU t1 = vec_mergel(r0, r2);
            const VuVecU t2 = vec_mergeh(r1, r3);
            const VuVecU t3 = vec_mergel(r1, r3);
            o0 = vec_mergeh(t0, t2);
            o1 = vec_mergel(t0, t2);
            o2 = vec_mergeh(t1, t3);
            o3 = vec_mergel(t1, t3);
        }

        static inline __attribute__((always_inline)) void vu0InverseRigid(
            VuVecF c0, VuVecF c1, VuVecF c2, VuVecF c3,
            VuVecF &o0, VuVecF &o1, VuVecF &o2, VuVecF &o3) noexcept
        {
            const VuVecF zero = VuVecF{0.0f, 0.0f, 0.0f, 0.0f};
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            VuVecU u0, u1, u2, u3;
            vu0Transpose4x4U(
                reinterpret_cast<VuVecU>(c0),
                reinterpret_cast<VuVecU>(c1),
                reinterpret_cast<VuVecU>(c2),
                reinterpret_cast<VuVecU>(zero),
                u0, u1, u2, u3);
            (void)u3;
            o0 = reinterpret_cast<VuVecF>(u0);
            o1 = reinterpret_cast<VuVecF>(u1);
            o2 = reinterpret_cast<VuVecF>(u2);
            VuVecF t = vec_madd(o0, vu0SplatLaneF<0>(c3), negZero);
            t = vec_madd(o1, vu0SplatLaneF<1>(c3), t);
            t = vec_madd(o2, vu0SplatLaneF<2>(c3), t);
            const VuVecF negT = vec_sub(zero, t);
            const VuVecU maskW = VuVecU{0u, 0u, 0u, 0xFFFFFFFFu};
            o3 = vec_sel(negT, c3, maskW);
        }

        static inline __attribute__((always_inline)) VuVecF vu0NormalizeVec(
            uint16_t &vu0Status, VuVecF v) noexcept
        {
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            const VuVecF sq = vec_madd(v, v, negZero);
            const VuVecF sumXY = vec_add(sq, vu0SplatLaneF<1>(sq));
            const VuVecF lenSqV = vec_add(sumXY, vu0SplatLaneF<2>(sq));
            alignas(16) float tmp[4];
            vec_st(lenSqV, 0, tmp);
            const float len = ps2VuSqrt(vu0Status, tmp[0]);
            const float inv = ps2VuDivide(vu0Status, 1.0f, len);
            const VuVecF scaled = vec_madd(v, vu0SplatF(inv), negZero);
            const VuVecU maskXYZ = VuVecU{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u};
            return reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(scaled), maskXYZ));
        }

        void fast_sceVu0ApplyMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *v0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            const uint8_t *m = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            const uint8_t *v1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 6), 16u);
            if (__builtin_expect(v0 != nullptr && m != nullptr && v1 != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                const VuVecF m0 = vu0LoadAlignedF(m + 0u, sw);
                const VuVecF m1 = vu0LoadAlignedF(m + 16u, sw);
                const VuVecF m2 = vu0LoadAlignedF(m + 32u, sw);
                const VuVecF m3 = vu0LoadAlignedF(m + 48u, sw);
                const VuVecF vin = vu0LoadAlignedF(v1, sw);
                vu0StoreAlignedF(v0, vu0MulMatVec(m0, m1, m2, m3, vin), sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0ApplyMatrix, rdram, ctx, runtime);
        }

        void fast_sceVu0MulMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *m1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            const uint8_t *m2 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 6), 64u);
            if (__builtin_expect(m0 != nullptr && m1 != nullptr && m2 != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                const VuVecF a0 = vu0LoadAlignedF(m1 + 0u, sw);
                const VuVecF a1 = vu0LoadAlignedF(m1 + 16u, sw);
                const VuVecF a2 = vu0LoadAlignedF(m1 + 32u, sw);
                const VuVecF a3 = vu0LoadAlignedF(m1 + 48u, sw);
                const VuVecF b0 = vu0LoadAlignedF(m2 + 0u, sw);
                const VuVecF b1 = vu0LoadAlignedF(m2 + 16u, sw);
                const VuVecF b2 = vu0LoadAlignedF(m2 + 32u, sw);
                const VuVecF b3 = vu0LoadAlignedF(m2 + 48u, sw);
                const VuVecF c0 = vu0MulMatVec(a0, a1, a2, a3, b0);
                const VuVecF c1 = vu0MulMatVec(a0, a1, a2, a3, b1);
                const VuVecF c2 = vu0MulMatVec(a0, a1, a2, a3, b2);
                const VuVecF c3 = vu0MulMatVec(a0, a1, a2, a3, b3);
                vu0StoreAlignedF(m0 + 0u, c0, sw);
                vu0StoreAlignedF(m0 + 16u, c1, sw);
                vu0StoreAlignedF(m0 + 32u, c2, sw);
                vu0StoreAlignedF(m0 + 48u, c3, sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0MulMatrix, rdram, ctx, runtime);
        }

        void fast_sceVu0OuterProduct(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *v0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            const uint8_t *v1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 16u);
            const uint8_t *v2 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 6), 16u);
            if (__builtin_expect(v0 != nullptr && v1 != nullptr && v2 != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                const VuVecF a = vu0LoadAlignedF(v1, sw);
                const VuVecF b = vu0LoadAlignedF(v2, sw);
                vu0StoreAlignedF(v0, vu0OuterProdVec(a, b), sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0OuterProduct, rdram, ctx, runtime);
        }

        void fast_sceVu0InnerProduct(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint8_t *v0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            const uint8_t *v1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 16u);
            if (__builtin_expect(v0 != nullptr && v1 != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                const VuVecF a = vu0LoadAlignedF(v0, sw);
                const VuVecF b = vu0LoadAlignedF(v1, sw);
                const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
                const VuVecF prod = vec_madd(a, b, negZero);
                const VuVecF sumXY = vec_add(prod, vu0SplatLaneF<1>(prod));
                const VuVecF dot = vec_add(sumXY, vu0SplatLaneF<2>(prod));
                // Match original `qmfc2.ni $v0, $vf5; mtc1 $v0, $f0` with only 1 VMX->FPR transfer.
                SET_GPR_VEC(ctx, 2, reinterpret_cast<__m128i>(dot));
                alignas(16) float out[4];
                vec_st(dot, 0, out);
                ctx->f[0] = out[0];
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0InnerProduct, rdram, ctx, runtime);
        }

        void fast_sceVu0Normalize(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *v0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            const uint8_t *v1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 16u);
            if (__builtin_expect(v0 != nullptr && v1 != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                const VuVecF vin = vu0LoadAlignedF(v1, sw);
                vu0StoreAlignedF(v0, vu0NormalizeVec(ctx->vu0_status, vin), sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0Normalize, rdram, ctx, runtime);
        }

        void fast_sceVu0TransposeMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *m1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            if (__builtin_expect(m0 != nullptr && m1 != nullptr, 1))
            {
                const VuVecU r0 = vu0LoadRawAlignedU(m1 + 0u);
                const VuVecU r1 = vu0LoadRawAlignedU(m1 + 16u);
                const VuVecU r2 = vu0LoadRawAlignedU(m1 + 32u);
                const VuVecU r3 = vu0LoadRawAlignedU(m1 + 48u);
                VuVecU o0, o1, o2, o3;
                vu0Transpose4x4U(r0, r1, r2, r3, o0, o1, o2, o3);
                vu0StoreRawAlignedU(m0 + 0u, o0);
                vu0StoreRawAlignedU(m0 + 16u, o1);
                vu0StoreRawAlignedU(m0 + 32u, o2);
                vu0StoreRawAlignedU(m0 + 48u, o3);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0TransposeMatrix, rdram, ctx, runtime);
        }

        void fast_sceVu0InversMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *m1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            if (__builtin_expect(m0 != nullptr && m1 != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                const VuVecF c0 = vu0LoadAlignedF(m1 + 0u, sw);
                const VuVecF c1 = vu0LoadAlignedF(m1 + 16u, sw);
                const VuVecF c2 = vu0LoadAlignedF(m1 + 32u, sw);
                const VuVecF c3 = vu0LoadAlignedF(m1 + 48u, sw);
                VuVecF o0, o1, o2, o3;
                vu0InverseRigid(c0, c1, c2, c3, o0, o1, o2, o3);
                vu0StoreAlignedF(m0 + 0u, o0, sw);
                vu0StoreAlignedF(m0 + 16u, o1, sw);
                vu0StoreAlignedF(m0 + 32u, o2, sw);
                vu0StoreAlignedF(m0 + 48u, o3, sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0InversMatrix, rdram, ctx, runtime);
        }

        void fast_sceVu0DivVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *v0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            const uint8_t *v1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 16u);
            if (__builtin_expect(v0 != nullptr && v1 != nullptr, 1))
            {
                const float q = ps2VuDivide(ctx->vu0_status, 1.0f, ctx->f[12]);
                const VuPerm sw = vu0Swap32Perm(rdram);
                const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
                const VuVecF vin = vu0LoadAlignedF(v1, sw);
                vu0StoreAlignedF(v0, ps2VuClampVector(vec_madd(vin, vu0SplatF(q), negZero)), sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0DivVector, rdram, ctx, runtime);
        }

        void fast_sceVu0AddVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *v0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            const uint8_t *v1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 16u);
            const uint8_t *v2 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 6), 16u);
            if (__builtin_expect(v0 != nullptr && v1 != nullptr && v2 != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                vu0StoreAlignedF(v0, vec_add(vu0LoadAlignedF(v1, sw), vu0LoadAlignedF(v2, sw)), sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0AddVector, rdram, ctx, runtime);
        }

        void fast_sceVu0SubVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *v0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            const uint8_t *v1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 16u);
            const uint8_t *v2 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 6), 16u);
            if (__builtin_expect(v0 != nullptr && v1 != nullptr && v2 != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                vu0StoreAlignedF(v0, vec_sub(vu0LoadAlignedF(v1, sw), vu0LoadAlignedF(v2, sw)), sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0SubVector, rdram, ctx, runtime);
        }

        void fast_sceVu0MulVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *v0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            const uint8_t *v1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 16u);
            const uint8_t *v2 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 6), 16u);
            if (__builtin_expect(v0 != nullptr && v1 != nullptr && v2 != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
                vu0StoreAlignedF(v0, vec_madd(vu0LoadAlignedF(v1, sw), vu0LoadAlignedF(v2, sw), negZero), sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0MulVector, rdram, ctx, runtime);
        }

        void fast_sceVu0ScaleVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *v0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            const uint8_t *v1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 16u);
            if (__builtin_expect(v0 != nullptr && v1 != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
                vu0StoreAlignedF(v0, vec_madd(vu0LoadAlignedF(v1, sw), vu0SplatF(ctx->f[12]), negZero), sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0ScaleVector, rdram, ctx, runtime);
        }

        void fast_sceVu0ScaleVectorXYZ(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *v0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            const uint8_t *v1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 16u);
            if (__builtin_expect(v0 != nullptr && v1 != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
                const VuVecF vin = vu0LoadAlignedF(v1, sw);
                const VuVecF scaled = vec_madd(vin, vu0SplatF(ctx->f[12]), negZero);
                const VuVecU maskW = VuVecU{0u, 0u, 0u, 0xFFFFFFFFu};
                vu0StoreAlignedF(v0, vec_sel(scaled, vin, maskW), sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0ScaleVectorXYZ, rdram, ctx, runtime);
        }

        void fast_sceVu0TransMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *m1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            const uint8_t *tv = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 6), 16u);
            if (__builtin_expect(m0 != nullptr && m1 != nullptr && tv != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                const VuVecU r0 = vu0LoadRawAlignedU(m1 + 0u);
                const VuVecU r1 = vu0LoadRawAlignedU(m1 + 16u);
                const VuVecU r2 = vu0LoadRawAlignedU(m1 + 32u);
                const VuVecF c3 = vu0LoadAlignedF(m1 + 48u, sw);
                const VuVecF t = vu0LoadAlignedF(tv, sw);
                const VuVecU maskW = VuVecU{0u, 0u, 0u, 0xFFFFFFFFu};
                const VuVecF o3 = vec_sel(vec_add(c3, t), c3, maskW);
                vu0StoreRawAlignedU(m0 + 0u, r0);
                vu0StoreRawAlignedU(m0 + 16u, r1);
                vu0StoreRawAlignedU(m0 + 32u, r2);
                vu0StoreAlignedF(m0 + 48u, o3, sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0TransMatrix, rdram, ctx, runtime);
        }

        void fast_sceVu0CopyVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *v0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            const uint8_t *v1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 16u);
            if (__builtin_expect(v0 != nullptr && v1 != nullptr, 1))
            {
                vu0StoreRawAlignedU(v0, vu0LoadRawAlignedU(v1));
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0CopyVector, rdram, ctx, runtime);
        }

        void fast_sceVu0CopyMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *m1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            if (__builtin_expect(m0 != nullptr && m1 != nullptr, 1))
            {
                const VuVecU r0 = vu0LoadRawAlignedU(m1 + 0u);
                const VuVecU r1 = vu0LoadRawAlignedU(m1 + 16u);
                const VuVecU r2 = vu0LoadRawAlignedU(m1 + 32u);
                const VuVecU r3 = vu0LoadRawAlignedU(m1 + 48u);
                vu0StoreRawAlignedU(m0 + 0u, r0);
                vu0StoreRawAlignedU(m0 + 16u, r1);
                vu0StoreRawAlignedU(m0 + 32u, r2);
                vu0StoreRawAlignedU(m0 + 48u, r3);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0CopyMatrix, rdram, ctx, runtime);
        }

        void fast_sceVu0FTOI4Vector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *iv = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            const uint8_t *fv = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 16u);
            if (__builtin_expect(iv != nullptr && fv != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                const VuVecS out = vec_cts(vu0LoadAlignedF(fv, sw), 4);
                vu0StoreAlignedS(iv, out, sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0FTOI4Vector, rdram, ctx, runtime);
        }

        void fast_sceVu0UnitMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            if (__builtin_expect(m0 != nullptr, 1))
            {
                // 1.0f (0x3F800000) in little-endian byte order is 0x0000803F as BE u32.
                vu0StoreRawAlignedU(m0 + 0u,  VuVecU{0x0000803Fu, 0u, 0u, 0u});
                vu0StoreRawAlignedU(m0 + 16u, VuVecU{0u, 0x0000803Fu, 0u, 0u});
                vu0StoreRawAlignedU(m0 + 32u, VuVecU{0u, 0u, 0x0000803Fu, 0u});
                vu0StoreRawAlignedU(m0 + 48u, VuVecU{0u, 0u, 0u, 0x0000803Fu});
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0UnitMatrix, rdram, ctx, runtime);
        }

        static inline __attribute__((always_inline)) VuVecF vu0LoadVec3F(
            const uint8_t *p, size_t avail, VuPerm swapPerm) noexcept
        {
            if (__builtin_expect(((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) && avail >= 16u, 1))
            {
                const __vector unsigned char raw = vec_ld(0, p);
                return reinterpret_cast<VuVecF>(vec_perm(raw, raw, swapPerm));
            }
            alignas(16) uint32_t w[4];
            std::memcpy(w, p, 12u);
            w[3] = 0u;
            const __vector unsigned char raw = vec_ld(0, reinterpret_cast<const uint8_t *>(w));
            return reinterpret_cast<VuVecF>(vec_perm(raw, raw, swapPerm));
        }

        // Pure-AltiVec 4-wide branchless simultaneous sin & cos (0 libm, 0 LHS).
        // 3-part Cody-Waite reduction mod pi/2 + Cephes degree-7/8 minimax polynomials
        // on [-pi/4, +pi/4]. Verified max abs error < 6e-8 across [-100, +100] rad.
        static inline __attribute__((always_inline)) void vu0SinCos4(
            VuVecF v, VuVecF &sOut, VuVecF &cOut) noexcept
        {
            const VuVecF kInvHalfPi = VuVecF{0.636619772367581343f, 0.636619772367581343f,
                                             0.636619772367581343f, 0.636619772367581343f};
            const VuVecF kNegDP1    = VuVecF{-1.5703125f, -1.5703125f, -1.5703125f, -1.5703125f};
            const VuVecF kNegDP2    = VuVecF{-4.837512969970703125e-4f, -4.837512969970703125e-4f,
                                             -4.837512969970703125e-4f, -4.837512969970703125e-4f};
            const VuVecF kNegDP3    = VuVecF{-7.549789948768648e-8f, -7.549789948768648e-8f,
                                             -7.549789948768648e-8f, -7.549789948768648e-8f};
            const VuVecF kS7        = VuVecF{-1.9515295891e-4f, -1.9515295891e-4f,
                                             -1.9515295891e-4f, -1.9515295891e-4f};
            const VuVecF kS5        = VuVecF{8.3321608736e-3f, 8.3321608736e-3f,
                                             8.3321608736e-3f, 8.3321608736e-3f};
            const VuVecF kS3        = VuVecF{-1.6666654611e-1f, -1.6666654611e-1f,
                                             -1.6666654611e-1f, -1.6666654611e-1f};
            const VuVecF kC8        = VuVecF{2.443315711809948e-5f, 2.443315711809948e-5f,
                                             2.443315711809948e-5f, 2.443315711809948e-5f};
            const VuVecF kC6        = VuVecF{-1.388731625493765e-3f, -1.388731625493765e-3f,
                                             -1.388731625493765e-3f, -1.388731625493765e-3f};
            const VuVecF kC4        = VuVecF{4.166664568298827e-2f, 4.166664568298827e-2f,
                                             4.166664568298827e-2f, 4.166664568298827e-2f};
            const VuVecF kNegHalf   = VuVecF{-0.5f, -0.5f, -0.5f, -0.5f};
            const VuVecF kOne       = VuVecF{1.0f, 1.0f, 1.0f, 1.0f};
            const VuVecF kNegZero   = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            const VuVecU kU1        = VuVecU{1u, 1u, 1u, 1u};
            const VuVecU kU30       = VuVecU{30u, 30u, 30u, 30u};
            const VuVecU kSignMask  = VuVecU{0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};

            const VuVecF qf = vec_round(vec_madd(v, kInvHalfPi, kNegZero));
            const VuVecU qi = reinterpret_cast<VuVecU>(vec_cts(qf, 0));

            VuVecF r = vec_madd(qf, kNegDP1, v);
            r = vec_madd(qf, kNegDP2, r);
            r = vec_madd(qf, kNegDP3, r);
            const VuVecF r2 = vec_madd(r, r, kNegZero);

            VuVecF sp = vec_madd(r2, kS7, kS5);
            sp = vec_madd(r2, sp, kS3);
            sp = vec_madd(r2, sp, kNegZero);
            const VuVecF sinR = vec_madd(r, sp, r);

            VuVecF cp = vec_madd(r2, kC8, kC6);
            cp = vec_madd(r2, cp, kC4);
            cp = vec_madd(r2, cp, kNegHalf);
            const VuVecF cosR = vec_madd(r2, cp, kOne);

            const __vector __bool int swapMask = vec_cmpeq(vec_and(qi, kU1), kU1);
            const VuVecF sBase = vec_sel(sinR, cosR, swapMask);
            const VuVecF cBase = vec_sel(cosR, sinR, swapMask);

            const VuVecU sinSign = vec_and(vec_sl(qi, kU30), kSignMask);
            const VuVecU cosSign = vec_and(vec_sl(vec_add(qi, kU1), kU30), kSignMask);

            sOut = reinterpret_cast<VuVecF>(vec_xor(reinterpret_cast<VuVecU>(sBase), sinSign));
            cOut = reinterpret_cast<VuVecF>(vec_xor(reinterpret_cast<VuVecU>(cBase), cosSign));
        }

        // Pure-AltiVec 3x3 Euler rotation columns (0 libm, 0 LHS) matching MtxInitRotVec (0x147728):
        //   0 -> Rz * Ry * Rx   1 -> Ry * Rz * Rx   2 -> Rz * Rx * Ry
        //   3 -> Rx * Rz * Ry   4 -> Ry * Rx * Rz   5 -> Rx * Ry * Rz (sceVu0RotMatrix)
        //  >=6 -> Identity
        static inline __attribute__((always_inline)) void vu0BuildEulerColsVec(
            VuVecF rot, uint32_t order,
            VuVecF &c0, VuVecF &c1, VuVecF &c2) noexcept
        {
            if (__builtin_expect(order >= 6u, 0))
            {
                c0 = VuVecF{1.0f, 0.0f, 0.0f, 0.0f};
                c1 = VuVecF{0.0f, 1.0f, 0.0f, 0.0f};
                c2 = VuVecF{0.0f, 0.0f, 1.0f, 0.0f};
                return;
            }
            const VuVecF kZero    = VuVecF{0.0f, 0.0f, 0.0f, 0.0f};
            const VuVecF kNegZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            const VuVecU kSignMask = VuVecU{0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};
            const VuVecU kMaskXY   = VuVecU{0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u};

            VuVecF s, c;
            vu0SinCos4(rot, s, c);
            const VuVecF ns = reinterpret_cast<VuVecF>(vec_xor(reinterpret_cast<VuVecU>(s), kSignMask));

            const VuVecF sx  = vu0SplatLaneF<0>(s),  cx  = vu0SplatLaneF<0>(c),  nsx = vu0SplatLaneF<0>(ns);
            const VuVecF sy  = vu0SplatLaneF<1>(s),  cy  = vu0SplatLaneF<1>(c),  nsy = vu0SplatLaneF<1>(ns);
            const VuVecF sz  = vu0SplatLaneF<2>(s),  cz  = vu0SplatLaneF<2>(c),  nsz = vu0SplatLaneF<2>(ns);

            auto initRx = [&]() noexcept {
                static constexpr VuPerm k0A = {0,1,2,3, 16,17,18,19, 0,1,2,3, 0,1,2,3};
                static constexpr VuPerm k0B = {0,1,2,3, 4,5,6,7, 16,17,18,19, 12,13,14,15};
                c0 = VuVecF{1.0f, 0.0f, 0.0f, 0.0f};
                c1 = vec_perm(vec_perm(kZero, c, k0A), s, k0B);
                c2 = vec_perm(vec_perm(kZero, ns, k0A), c, k0B);
            };
            auto initRy = [&]() noexcept {
                static constexpr VuPerm k1A = {4,5,6,7, 16,17,18,19, 16,17,18,19, 16,17,18,19};
                static constexpr VuPerm k1B = {0,1,2,3, 4,5,6,7, 20,21,22,23, 12,13,14,15};
                c0 = vec_perm(vec_perm(c, kZero, k1A), ns, k1B);
                c1 = VuVecF{0.0f, 1.0f, 0.0f, 0.0f};
                c2 = vec_perm(vec_perm(s, kZero, k1A), c, k1B);
            };
            auto initRz = [&]() noexcept {
                static constexpr VuPerm k2AB = {8,9,10,11, 24,25,26,27, 0,1,2,3, 0,1,2,3};
                c0 = reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(vec_perm(c, s, k2AB)), kMaskXY));
                c1 = reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(vec_perm(ns, c, k2AB)), kMaskXY));
                c2 = VuVecF{0.0f, 0.0f, 1.0f, 0.0f};
            };
            auto postRx = [&]() noexcept {
                const VuVecF n1 = vec_madd(sx, c2, vec_madd(cx, c1, kNegZero));
                const VuVecF n2 = vec_madd(nsx, c1, vec_madd(cx, c2, kNegZero));
                c1 = n1; c2 = n2;
            };
            auto postRy = [&]() noexcept {
                const VuVecF n0 = vec_madd(nsy, c2, vec_madd(cy, c0, kNegZero));
                const VuVecF n2 = vec_madd(sy, c0, vec_madd(cy, c2, kNegZero));
                c0 = n0; c2 = n2;
            };
            auto postRz = [&]() noexcept {
                const VuVecF n0 = vec_madd(sz, c1, vec_madd(cz, c0, kNegZero));
                const VuVecF n1 = vec_madd(nsz, c0, vec_madd(cz, c1, kNegZero));
                c0 = n0; c1 = n1;
            };

            switch (order)
            {
            case 0u: initRz(); postRy(); postRx(); break; // Rz * Ry * Rx
            case 1u: initRy(); postRz(); postRx(); break; // Ry * Rz * Rx
            case 2u: initRz(); postRx(); postRy(); break; // Rz * Rx * Ry
            case 3u: initRx(); postRz(); postRy(); break; // Rx * Rz * Ry
            case 4u: initRy(); postRx(); postRz(); break; // Ry * Rx * Rz
            default: initRx(); postRy(); postRz(); break; // Rx * Ry * Rz (sceVu0RotMatrix)
            }
        }

        static inline __attribute__((always_inline)) void vu0ApplyRotZ(
            float r, VuVecF &c0, VuVecF &c1, VuVecF &c2, VuVecF &c3) noexcept
        {
            const VuVecU kSignMask = VuVecU{0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};
            const VuVecU kMaskY    = VuVecU{0u, 0xFFFFFFFFu, 0u, 0u};
            const VuVecU kMaskXY   = VuVecU{0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u};
            VuVecF sv, cv;
            vu0SinCos4(vu0SplatF(r), sv, cv);
            const VuVecF nsv = reinterpret_cast<VuVecF>(vec_xor(reinterpret_cast<VuVecU>(sv), kSignMask));
            const VuVecF r0 = reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(vec_sel(cv, sv, kMaskY)), kMaskXY));
            const VuVecF r1 = reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(vec_sel(nsv, cv, kMaskY)), kMaskXY));
            const VuVecF r2 = VuVecF{0.0f, 0.0f, 1.0f, 0.0f};
            const VuVecF r3 = VuVecF{0.0f, 0.0f, 0.0f, 1.0f};
            c0 = vu0MulMatVec(r0, r1, r2, r3, c0);
            c1 = vu0MulMatVec(r0, r1, r2, r3, c1);
            c2 = vu0MulMatVec(r0, r1, r2, r3, c2);
            c3 = vu0MulMatVec(r0, r1, r2, r3, c3);
        }

        static inline __attribute__((always_inline)) void vu0ApplyRotX(
            float r, VuVecF &c0, VuVecF &c1, VuVecF &c2, VuVecF &c3) noexcept
        {
            const VuVecU kSignMask = VuVecU{0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};
            const VuVecU kMaskZ    = VuVecU{0u, 0u, 0xFFFFFFFFu, 0u};
            const VuVecU kMaskYZ   = VuVecU{0u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u};
            VuVecF sv, cv;
            vu0SinCos4(vu0SplatF(r), sv, cv);
            const VuVecF nsv = reinterpret_cast<VuVecF>(vec_xor(reinterpret_cast<VuVecU>(sv), kSignMask));
            const VuVecF r0 = VuVecF{1.0f, 0.0f, 0.0f, 0.0f};
            const VuVecF r1 = reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(vec_sel(cv, sv, kMaskZ)), kMaskYZ));
            const VuVecF r2 = reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(vec_sel(nsv, cv, kMaskZ)), kMaskYZ));
            const VuVecF r3 = VuVecF{0.0f, 0.0f, 0.0f, 1.0f};
            c0 = vu0MulMatVec(r0, r1, r2, r3, c0);
            c1 = vu0MulMatVec(r0, r1, r2, r3, c1);
            c2 = vu0MulMatVec(r0, r1, r2, r3, c2);
            c3 = vu0MulMatVec(r0, r1, r2, r3, c3);
        }

        static inline __attribute__((always_inline)) void vu0ApplyRotY(
            float r, VuVecF &c0, VuVecF &c1, VuVecF &c2, VuVecF &c3) noexcept
        {
            const VuVecU kSignMask = VuVecU{0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};
            const VuVecU kMaskZ    = VuVecU{0u, 0u, 0xFFFFFFFFu, 0u};
            const VuVecU kMaskXZ   = VuVecU{0xFFFFFFFFu, 0u, 0xFFFFFFFFu, 0u};
            VuVecF sv, cv;
            vu0SinCos4(vu0SplatF(r), sv, cv);
            const VuVecF nsv = reinterpret_cast<VuVecF>(vec_xor(reinterpret_cast<VuVecU>(sv), kSignMask));
            const VuVecF r0 = reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(vec_sel(cv, nsv, kMaskZ)), kMaskXZ));
            const VuVecF r1 = VuVecF{0.0f, 1.0f, 0.0f, 0.0f};
            const VuVecF r2 = reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(vec_sel(sv, cv, kMaskZ)), kMaskXZ));
            const VuVecF r3 = VuVecF{0.0f, 0.0f, 0.0f, 1.0f};
            c0 = vu0MulMatVec(r0, r1, r2, r3, c0);
            c1 = vu0MulMatVec(r0, r1, r2, r3, c1);
            c2 = vu0MulMatVec(r0, r1, r2, r3, c2);
            c3 = vu0MulMatVec(r0, r1, r2, r3, c3);
        }

        void fast_sceVu0RotMatrixZ(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const float r = ctx->f[12];
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *m1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            if (__builtin_expect(m0 != nullptr && m1 != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                VuVecF c0 = vu0LoadAlignedF(m1 + 0u, sw);
                VuVecF c1 = vu0LoadAlignedF(m1 + 16u, sw);
                VuVecF c2 = vu0LoadAlignedF(m1 + 32u, sw);
                VuVecF c3 = vu0LoadAlignedF(m1 + 48u, sw);
                vu0ApplyRotZ(r, c0, c1, c2, c3);
                vu0StoreAlignedF(m0 + 0u, c0, sw);
                vu0StoreAlignedF(m0 + 16u, c1, sw);
                vu0StoreAlignedF(m0 + 32u, c2, sw);
                vu0StoreAlignedF(m0 + 48u, c3, sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0RotMatrixZ, rdram, ctx, runtime);
        }

        void fast_sceVu0RotMatrixX(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const float r = ctx->f[12];
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *m1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            if (__builtin_expect(m0 != nullptr && m1 != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                VuVecF c0 = vu0LoadAlignedF(m1 + 0u, sw);
                VuVecF c1 = vu0LoadAlignedF(m1 + 16u, sw);
                VuVecF c2 = vu0LoadAlignedF(m1 + 32u, sw);
                VuVecF c3 = vu0LoadAlignedF(m1 + 48u, sw);
                vu0ApplyRotX(r, c0, c1, c2, c3);
                vu0StoreAlignedF(m0 + 0u, c0, sw);
                vu0StoreAlignedF(m0 + 16u, c1, sw);
                vu0StoreAlignedF(m0 + 32u, c2, sw);
                vu0StoreAlignedF(m0 + 48u, c3, sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0RotMatrixX, rdram, ctx, runtime);
        }

        void fast_sceVu0RotMatrixY(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const float r = ctx->f[12];
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *m1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            if (__builtin_expect(m0 != nullptr && m1 != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                VuVecF c0 = vu0LoadAlignedF(m1 + 0u, sw);
                VuVecF c1 = vu0LoadAlignedF(m1 + 16u, sw);
                VuVecF c2 = vu0LoadAlignedF(m1 + 32u, sw);
                VuVecF c3 = vu0LoadAlignedF(m1 + 48u, sw);
                vu0ApplyRotY(r, c0, c1, c2, c3);
                vu0StoreAlignedF(m0 + 0u, c0, sw);
                vu0StoreAlignedF(m0 + 16u, c1, sw);
                vu0StoreAlignedF(m0 + 32u, c2, sw);
                vu0StoreAlignedF(m0 + 48u, c3, sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0RotMatrixY, rdram, ctx, runtime);
        }

        void fast_sceVu0RotMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *m1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            size_t rAvail = 0u;
            const uint8_t *rot = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 6), 12u, &rAvail);
            if (__builtin_expect(m0 != nullptr && m1 != nullptr && rot != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                VuVecF r0, r1, r2;
                vu0BuildEulerColsVec(vu0LoadVec3F(rot, rAvail, sw), 5u, r0, r1, r2);
                const VuVecF r3 = VuVecF{0.0f, 0.0f, 0.0f, 1.0f};
                const VuVecF c0 = vu0MulMatVec(r0, r1, r2, r3, vu0LoadAlignedF(m1 + 0u, sw));
                const VuVecF c1 = vu0MulMatVec(r0, r1, r2, r3, vu0LoadAlignedF(m1 + 16u, sw));
                const VuVecF c2 = vu0MulMatVec(r0, r1, r2, r3, vu0LoadAlignedF(m1 + 32u, sw));
                const VuVecF c3 = vu0MulMatVec(r0, r1, r2, r3, vu0LoadAlignedF(m1 + 48u, sw));
                vu0StoreAlignedF(m0 + 0u, c0, sw);
                vu0StoreAlignedF(m0 + 16u, c1, sw);
                vu0StoreAlignedF(m0 + 32u, c2, sw);
                vu0StoreAlignedF(m0 + 48u, c3, sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0RotMatrix, rdram, ctx, runtime);
        }

        void fast_sceVu0CameraMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *p = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 16u);
            const uint8_t *zd = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 6), 16u);
            const uint8_t *yd = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 7), 16u);
            if (__builtin_expect(m != nullptr && p != nullptr && zd != nullptr && yd != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                const VuVecF pos = vu0LoadAlignedF(p, sw);
                const VuVecF zdir = vu0LoadAlignedF(zd, sw);
                const VuVecF ydir = vu0LoadAlignedF(yd, sw);
                const VuVecF c0 = vu0NormalizeVec(ctx->vu0_status, vu0OuterProdVec(ydir, zdir));
                const VuVecF c2 = vu0NormalizeVec(ctx->vu0_status, zdir);
                const VuVecF c1 = vu0OuterProdVec(c2, c0);
                const VuVecU maskW = VuVecU{0u, 0u, 0u, 0xFFFFFFFFu};
                const VuVecF c3 = vec_sel(pos, VuVecF{0.0f, 0.0f, 0.0f, 1.0f}, maskW);
                VuVecF o0, o1, o2, o3;
                vu0InverseRigid(c0, c1, c2, c3, o0, o1, o2, o3);
                vu0StoreAlignedF(m + 0u, o0, sw);
                vu0StoreAlignedF(m + 16u, o1, sw);
                vu0StoreAlignedF(m + 32u, o2, sw);
                vu0StoreAlignedF(m + 48u, o3, sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0CameraMatrix, rdram, ctx, runtime);
        }

        void fast_sceVu0NormalLightMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *l0p = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 16u);
            const uint8_t *l1p = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 6), 16u);
            const uint8_t *l2p = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 7), 16u);
            if (__builtin_expect(m != nullptr && l0p != nullptr && l1p != nullptr && l2p != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                const VuVecF zero = VuVecF{0.0f, 0.0f, 0.0f, 0.0f};
                const VuVecF c0 = vu0NormalizeVec(ctx->vu0_status, vec_sub(zero, vu0LoadAlignedF(l0p, sw)));
                const VuVecF c1 = vu0NormalizeVec(ctx->vu0_status, vec_sub(zero, vu0LoadAlignedF(l1p, sw)));
                const VuVecF c2 = vu0NormalizeVec(ctx->vu0_status, vec_sub(zero, vu0LoadAlignedF(l2p, sw)));
                const VuVecF c3 = VuVecF{0.0f, 0.0f, 0.0f, 1.0f};
                VuVecU o0, o1, o2, o3;
                vu0Transpose4x4U(
                    reinterpret_cast<VuVecU>(c0),
                    reinterpret_cast<VuVecU>(c1),
                    reinterpret_cast<VuVecU>(c2),
                    reinterpret_cast<VuVecU>(c3),
                    o0, o1, o2, o3);
                vu0StoreAlignedF(m + 0u, reinterpret_cast<VuVecF>(o0), sw);
                vu0StoreAlignedF(m + 16u, reinterpret_cast<VuVecF>(o1), sw);
                vu0StoreAlignedF(m + 32u, reinterpret_cast<VuVecF>(o2), sw);
                vu0StoreAlignedF(m + 48u, reinterpret_cast<VuVecF>(o3), sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0NormalLightMatrix, rdram, ctx, runtime);
        }

        void fast_sceVu0RotTransPers(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *v0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            const uint8_t *m = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            const uint8_t *v1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 6), 16u);
            if (__builtin_expect(v0 != nullptr && m != nullptr && v1 != nullptr, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                const VuVecF m0 = vu0LoadAlignedF(m + 0u, sw);
                const VuVecF m1 = vu0LoadAlignedF(m + 16u, sw);
                const VuVecF m2 = vu0LoadAlignedF(m + 32u, sw);
                const VuVecF m3 = vu0LoadAlignedF(m + 48u, sw);
                const VuVecF vin = vu0LoadAlignedF(v1, sw);
                const VuVecF t = ps2VuClampVector(vu0MulMatVec(m0, m1, m2, m3, vin));
                alignas(16) float tf[4];
                vec_st(t, 0, tf);
                const float q = ps2VuDivide(ctx->vu0_status, 1.0f, tf[3]);
                const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
                const VuVecF scaled = ps2VuClampVector(vec_madd(t, vu0SplatF(q), negZero));
                const VuVecU maskW = VuVecU{0u, 0u, 0u, 0xFFFFFFFFu};
                const VuVecF persp = vec_sel(scaled, t, maskW);
                VuVecS out = vec_cts(persp, 4);
                if (GPR_U64(ctx, 7) != 0u)
                {
                    const VuVecU maskZW = VuVecU{0u, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu};
                    out = vec_sel(out, vec_cts(persp, 0), maskZW);
                }
                vu0StoreAlignedS(v0, out, sw);
                ctx->pc = GPR_U32(ctx, 31);
                return;
            }
            callFastFallback(kHkVu0RotTransPers, rdram, ctx, runtime);
        }

        // =====================================================================
        // Pass 14 Native AltiVec/C++ EE HLEs (Zero-PCH Target-Body Wrappers)
        // =====================================================================
        // Every function returns `true` when handled natively (with ctx->pc set
        // to caller $ra), or leaves `ctx` untouched and returns `false` so the
        // target-body wrapper falls right through to original guest MIPS code.

        static inline __attribute__((always_inline)) void vu0StoreIdentity(uint8_t *m0) noexcept
        {
            vu0StoreRawAlignedU(m0 + 0u,  VuVecU{0x0000803Fu, 0u, 0u, 0u});
            vu0StoreRawAlignedU(m0 + 16u, VuVecU{0u, 0x0000803Fu, 0u, 0u});
            vu0StoreRawAlignedU(m0 + 32u, VuVecU{0u, 0u, 0x0000803Fu, 0u});
            vu0StoreRawAlignedU(m0 + 48u, VuVecU{0u, 0u, 0u, 0x0000803Fu});
        }

        static inline __attribute__((always_inline)) VuVecU vu0LoadVec3RawW1U(
            const uint8_t *p, size_t avail) noexcept
        {
            if (__builtin_expect(((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) && avail >= 16u, 1))
            {
                const VuVecU raw = reinterpret_cast<VuVecU>(vec_ld(0, p));
                const VuVecU maskW = VuVecU{0u, 0u, 0u, 0xFFFFFFFFu};
                return vec_sel(raw, VuVecU{0u, 0u, 0u, 0x0000803Fu}, maskW);
            }
            alignas(16) uint32_t w[4];
            std::memcpy(w, p, 12u);
            w[3] = 0x0000803Fu;
            return reinterpret_cast<VuVecU>(vec_ld(0, reinterpret_cast<const uint8_t *>(w)));
        }

        // Bit-exact VU0 Adjust_theta_vec (0x1F7DA0): wraps .xyz to [-pi, pi], preserves .w
        static inline __attribute__((always_inline)) VuVecF vu0WrapThetaXYZ(VuVecF v) noexcept
        {
            const VuVecF kInvPi   = VuVecF{0.31830987334251404f, 0.31830987334251404f,
                                           0.31830987334251404f, 0.31830987334251404f};
            const VuVecF kPi      = VuVecF{3.1415927410125732f,  3.1415927410125732f,
                                           3.1415927410125732f,  3.1415927410125732f};
            const VuVecF kNegZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            const VuVecS kZeroS   = vec_splat_s32(0);
            const VuVecS kOneS    = vec_splat_s32(1);
            const VuVecS kNeg2S   = vec_splat_s32(-2);
            const VuVecU kMaskW   = VuVecU{0u, 0u, 0u, 0xFFFFFFFFu};

            const VuVecS ti = vec_cts(vec_madd(v, kInvPi, kNegZero), 0);
            const __vector __bool int pos = vec_cmpgt(reinterpret_cast<VuVecS>(v), kZeroS);
            const VuVecS add1 = vec_and(kOneS, reinterpret_cast<VuVecS>(pos));
            const VuVecS even = vec_and(vec_add(ti, add1), kNeg2S);
            const VuVecF sub = vec_madd(vec_ctf(even, 0), kPi, kNegZero);
            return vec_sel(vec_sub(v, sub), v, kMaskW);
        }

        // Pure-AltiVec quaternion (x,y,z,w) -> 3 rotation columns (0 LHS stalls).
        // Exact sign convention verified from MtxInitRotQuaternion_0x1478a8.cpp:
        //   c0 = (1 - 2yy - 2zz,  2xy + 2zw,       2xz - 2yw,       0)
        //   c1 = (2xy - 2zw,       1 - 2zz - 2xx,  2yz + 2xw,       0)
        //   c2 = (2xz + 2yw,       2yz - 2xw,       1 - 2xx - 2yy,  0)
        static inline __attribute__((always_inline)) void vu0BuildQuatCols(
            VuVecF q, VuVecF &c0, VuVecF &c1, VuVecF &c2) noexcept
        {
            static constexpr VuPerm kYzx  = {4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 12, 13, 14, 15};
            static constexpr VuPerm kZxy  = {8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15};
            static constexpr VuPerm kC0A  = {0, 1, 2, 3, 16, 17, 18, 19, 0, 1, 2, 3, 0, 1, 2, 3};
            static constexpr VuPerm kC0B  = {0, 1, 2, 3, 4, 5, 6, 7, 24, 25, 26, 27, 12, 13, 14, 15};
            static constexpr VuPerm kC1A  = {0, 1, 2, 3, 20, 21, 22, 23, 0, 1, 2, 3, 0, 1, 2, 3};
            static constexpr VuPerm kC1B  = {0, 1, 2, 3, 4, 5, 6, 7, 20, 21, 22, 23, 12, 13, 14, 15};
            static constexpr VuPerm kC2A  = {8, 9, 10, 11, 20, 21, 22, 23, 0, 1, 2, 3, 0, 1, 2, 3};
            static constexpr VuPerm kC2B  = {0, 1, 2, 3, 4, 5, 6, 7, 24, 25, 26, 27, 12, 13, 14, 15};
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            const VuVecF one = VuVecF{1.0f, 1.0f, 1.0f, 1.0f};
            const VuVecU maskXYZ = VuVecU{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u};

            const VuVecF q2 = vec_add(q, q);
            const VuVecF sq = vec_madd(q, q2, negZero); // (2xx, 2yy, 2zz, 2ww)
            const VuVecF d = vec_sub(vec_sub(one, vec_perm(sq, sq, kYzx)), vec_perm(sq, sq, kZxy));
            const VuVecF p1 = vec_madd(q, vec_perm(q2, q2, kYzx), negZero); // (2xy, 2yz, 2zx, 2ww)
            const VuVecF p2 = vec_madd(vu0SplatLaneF<3>(q), vec_perm(q2, q2, kZxy), negZero); // (2zw, 2xw, 2yw, 2ww)
            const VuVecF plus = vec_add(p1, p2);
            const VuVecF minus = vec_sub(p1, p2);

            const VuVecF raw0 = vec_perm(vec_perm(d, plus, kC0A), minus, kC0B);
            const VuVecF raw1 = vec_perm(vec_perm(minus, d, kC1A), plus, kC1B);
            const VuVecF raw2 = vec_perm(vec_perm(plus, minus, kC2A), d, kC2B);
            c0 = reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(raw0), maskXYZ));
            c1 = reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(raw1), maskXYZ));
            c2 = reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(raw2), maskXYZ));
        }

        static inline __attribute__((always_inline)) void vu0MulMat3Cols(
            VuVecF a0, VuVecF a1, VuVecF a2,
            VuVecF r0, VuVecF r1, VuVecF r2,
            VuVecF &o0, VuVecF &o1, VuVecF &o2) noexcept
        {
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            auto mulCol = [&](VuVecF v) noexcept -> VuVecF {
                VuVecF r = vec_madd(a0, vu0SplatLaneF<0>(v), negZero);
                r = vec_madd(a1, vu0SplatLaneF<1>(v), r);
                r = vec_madd(a2, vu0SplatLaneF<2>(v), r);
                return r;
            };
            o0 = mulCol(r0);
            o1 = mulCol(r1);
            o2 = mulCol(r2);
        }

        // 0x147568: MtxInverse(dst, src) — general 3x3 affine inverse (det == 0 -> identity)
        bool fast_MtxInverse(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestAligned(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *m1 = resolveFastGuestAligned(rdram, runtime, GPR_U32(ctx, 5), 64u);
            if (__builtin_expect(m0 == nullptr || m1 == nullptr, 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF c0 = vu0LoadAlignedF(m1 + 0u, sw);
            const VuVecF c1 = vu0LoadAlignedF(m1 + 16u, sw);
            const VuVecF c2 = vu0LoadAlignedF(m1 + 32u, sw);
            const VuVecF c3 = vu0LoadAlignedF(m1 + 48u, sw);

            const VuVecF x0 = vu0OuterProdVec(c1, c2);
            const VuVecF x1 = vu0OuterProdVec(c2, c0);
            const VuVecF x2 = vu0OuterProdVec(c0, c1);

            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            const VuVecF detP = vec_madd(c0, x0, negZero);
            const VuVecF detV = vec_add(vec_add(detP, vu0SplatLaneF<1>(detP)), vu0SplatLaneF<2>(detP));
            alignas(16) float detTmp[4];
            vec_st(detV, 0, detTmp);
            const float det = detTmp[0];
            if (__builtin_expect(det == 0.0f, 0))
            {
                vu0StoreIdentity(m0);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const float invDet = ps2VuDivide(ctx->vu0_status, 1.0f, det);
            const VuVecF qv = vu0SplatF(invDet);
            const VuVecF r0 = vec_madd(x0, qv, negZero);
            const VuVecF r1 = vec_madd(x1, qv, negZero);
            const VuVecF r2 = vec_madd(x2, qv, negZero);
            const VuVecF zero = VuVecF{0.0f, 0.0f, 0.0f, 0.0f};

            VuVecU u0, u1, u2, u3;
            vu0Transpose4x4U(
                reinterpret_cast<VuVecU>(r0),
                reinterpret_cast<VuVecU>(r1),
                reinterpret_cast<VuVecU>(r2),
                reinterpret_cast<VuVecU>(zero),
                u0, u1, u2, u3);
            (void)u3;
            const VuVecF o0 = reinterpret_cast<VuVecF>(u0);
            const VuVecF o1 = reinterpret_cast<VuVecF>(u1);
            const VuVecF o2 = reinterpret_cast<VuVecF>(u2);

            VuVecF t = vec_madd(o0, vu0SplatLaneF<0>(c3), negZero);
            t = vec_madd(o1, vu0SplatLaneF<1>(c3), t);
            t = vec_madd(o2, vu0SplatLaneF<2>(c3), t);
            const VuVecF negT = vec_sub(zero, t);
            const VuVecU maskW = VuVecU{0u, 0u, 0u, 0xFFFFFFFFu};
            const VuVecF o3 = vec_sel(negT, VuVecF{0.0f, 0.0f, 0.0f, 1.0f}, maskW);

            vu0StoreAlignedF(m0 + 0u, o0, sw);
            vu0StoreAlignedF(m0 + 16u, o1, sw);
            vu0StoreAlignedF(m0 + 32u, o2, sw);
            vu0StoreAlignedF(m0 + 48u, o3, sw);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x1476D0: MtxInitTransVec(dst, vec3)
        bool fast_MtxInitTransVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 64u);
            size_t vAvail = 0u;
            const uint8_t *vp = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 12u, &vAvail);
            if (__builtin_expect(m0 == nullptr || vp == nullptr, 0))
                return false;

            const VuVecU row3 = vu0LoadVec3RawW1U(vp, vAvail);
            vu0StoreRawU(m0 + 0u,  VuVecU{0x0000803Fu, 0u, 0u, 0u});
            vu0StoreRawU(m0 + 16u, VuVecU{0u, 0x0000803Fu, 0u, 0u});
            vu0StoreRawU(m0 + 32u, VuVecU{0u, 0u, 0x0000803Fu, 0u});
            vu0StoreRawU(m0 + 48u, row3);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x147728: MtxInitRotVec(dst, rotVec3, orderByte)
        bool fast_MtxInitRotVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            if (__builtin_expect(m0 == nullptr, 0))
                return false;
            const uint32_t order = GPR_U32(ctx, 6) & 0xFFu;
            if (__builtin_expect(order >= 6u, 0))
            {
                vu0StoreIdentity(m0);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            size_t rAvail = 0u;
            const uint8_t *rp = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 12u, &rAvail);
            if (__builtin_expect(rp == nullptr, 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            VuVecF c0, c1, c2;
            vu0BuildEulerColsVec(vu0LoadVec3F(rp, rAvail, sw), order, c0, c1, c2);

            vu0StoreAlignedF(m0 + 0u, c0, sw);
            vu0StoreAlignedF(m0 + 16u, c1, sw);
            vu0StoreAlignedF(m0 + 32u, c2, sw);
            vu0StoreRawAlignedU(m0 + 48u, VuVecU{0u, 0u, 0u, 0x0000803Fu});
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x1478A8: MtxInitRotQuaternion(dst, quatVec4)
        bool fast_MtxInitRotQuaternion(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *qp = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 16u);
            if (__builtin_expect(m0 == nullptr || qp == nullptr, 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF q = vu0LoadF(qp, sw);
            VuVecF c0, c1, c2;
            vu0BuildQuatCols(q, c0, c1, c2);
            vu0StoreF(m0 + 0u, c0, sw);
            vu0StoreF(m0 + 16u, c1, sw);
            vu0StoreF(m0 + 32u, c2, sw);
            vu0StoreRawU(m0 + 48u, VuVecU{0u, 0u, 0u, 0x0000803Fu});
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x147988: MtxInitRotY(dst, $f12)
        bool fast_MtxInitRotY(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const float r = ctx->f[12];
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            if (__builtin_expect(m0 == nullptr, 0))
                return false;
            if (__builtin_expect(r == 0.0f, 0))
            {
                vu0StoreIdentity(m0);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecU kSignMask = VuVecU{0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};
            const VuVecU kMaskZ    = VuVecU{0u, 0u, 0xFFFFFFFFu, 0u};
            const VuVecU kMaskXZ   = VuVecU{0xFFFFFFFFu, 0u, 0xFFFFFFFFu, 0u};
            VuVecF sv, cv;
            vu0SinCos4(vu0SplatF(r), sv, cv);
            const VuVecF nsv = reinterpret_cast<VuVecF>(vec_xor(reinterpret_cast<VuVecU>(sv), kSignMask));
            vu0StoreAlignedF(m0 + 0u, reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(vec_sel(cv, nsv, kMaskZ)), kMaskXZ)), sw);
            vu0StoreRawAlignedU(m0 + 16u, VuVecU{0u, 0x0000803Fu, 0u, 0u});
            vu0StoreAlignedF(m0 + 32u, reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(vec_sel(sv, cv, kMaskZ)), kMaskXZ)), sw);
            vu0StoreRawAlignedU(m0 + 48u, VuVecU{0u, 0u, 0u, 0x0000803Fu});
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x1479C8: MtxInitRotZ(dst, $f12)
        bool fast_MtxInitRotZ(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const float r = ctx->f[12];
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            if (__builtin_expect(m0 == nullptr, 0))
                return false;
            if (__builtin_expect(r == 0.0f, 0))
            {
                vu0StoreIdentity(m0);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecU kSignMask = VuVecU{0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};
            const VuVecU kMaskY    = VuVecU{0u, 0xFFFFFFFFu, 0u, 0u};
            const VuVecU kMaskXY   = VuVecU{0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u};
            VuVecF sv, cv;
            vu0SinCos4(vu0SplatF(r), sv, cv);
            const VuVecF nsv = reinterpret_cast<VuVecF>(vec_xor(reinterpret_cast<VuVecU>(sv), kSignMask));
            vu0StoreAlignedF(m0 + 0u, reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(vec_sel(cv, sv, kMaskY)), kMaskXY)), sw);
            vu0StoreAlignedF(m0 + 16u, reinterpret_cast<VuVecF>(vec_and(reinterpret_cast<VuVecU>(vec_sel(nsv, cv, kMaskY)), kMaskXY)), sw);
            vu0StoreRawAlignedU(m0 + 32u, VuVecU{0u, 0u, 0x0000803Fu, 0u});
            vu0StoreRawAlignedU(m0 + 48u, VuVecU{0u, 0u, 0u, 0x0000803Fu});
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x147A08: MtxInitScaleVec(dst, scaleVec3)
        bool fast_MtxInitScaleVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestAligned(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *sp = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 12u);
            if (__builtin_expect(m0 == nullptr || sp == nullptr, 0))
                return false;

            uint32_t sxRaw = 0u, syRaw = 0u, szRaw = 0u;
            std::memcpy(&sxRaw, sp + 0u, 4u);
            std::memcpy(&syRaw, sp + 4u, 4u);
            std::memcpy(&szRaw, sp + 8u, 4u);
            vu0StoreRawAlignedU(m0 + 0u,  VuVecU{sxRaw, 0u, 0u, 0u});
            vu0StoreRawAlignedU(m0 + 16u, VuVecU{0u, syRaw, 0u, 0u});
            vu0StoreRawAlignedU(m0 + 32u, VuVecU{0u, 0u, szRaw, 0u});
            vu0StoreRawAlignedU(m0 + 48u, VuVecU{0u, 0u, 0u, 0x0000803Fu});
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x147A48: MtxInitCoord(dst, trans, rot, scale, order=$t0&0xFF) = T * R(rot,order) * S
        bool fast_MtxInitCoord(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestAligned(rdram, runtime, GPR_U32(ctx, 4), 64u);
            size_t tAvail = 0u, rAvail = 0u, sAvail = 0u;
            const uint8_t *tp = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 12u, &tAvail);
            const uint8_t *sp = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 7), 12u, &sAvail);
            const uint32_t order = GPR_U32(ctx, 8) & 0xFFu;
            const uint8_t *rp = (order < 6u) ? resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 6), 12u, &rAvail) : nullptr;
            if (__builtin_expect(m0 == nullptr || tp == nullptr || sp == nullptr || (order < 6u && rp == nullptr), 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            VuVecF c0, c1, c2;
            if (order < 6u)
            {
                vu0BuildEulerColsVec(vu0LoadVec3F(rp, rAvail, sw), order, c0, c1, c2);
            }
            else
            {
                c0 = VuVecF{1.0f, 0.0f, 0.0f, 0.0f};
                c1 = VuVecF{0.0f, 1.0f, 0.0f, 0.0f};
                c2 = VuVecF{0.0f, 0.0f, 1.0f, 0.0f};
            }

            const VuVecF sv = vu0LoadVec3F(sp, sAvail, sw);
            const VuVecU row3Raw = vu0LoadVec3RawW1U(tp, tAvail);
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            vu0StoreAlignedF(m0 + 0u,  vec_madd(c0, vu0SplatLaneF<0>(sv), negZero), sw);
            vu0StoreAlignedF(m0 + 16u, vec_madd(c1, vu0SplatLaneF<1>(sv), negZero), sw);
            vu0StoreAlignedF(m0 + 32u, vec_madd(c2, vu0SplatLaneF<2>(sv), negZero), sw);
            vu0StoreRawAlignedU(m0 + 48u, row3Raw);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x147AB8: MtxBuildTransRotScale(dst, trans, quat, scale) = T * R(quat) * S
        bool fast_MtxBuildTransRotScale(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestAligned(rdram, runtime, GPR_U32(ctx, 4), 64u);
            size_t tAvail = 0u, sAvail = 0u;
            const uint8_t *tp = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 12u, &tAvail);
            const uint8_t *qp = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 6), 16u);
            const uint8_t *sp = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 7), 12u, &sAvail);
            if (__builtin_expect(m0 == nullptr || tp == nullptr || qp == nullptr || sp == nullptr, 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF q = vu0LoadF(qp, sw);
            const VuVecF sv = vu0LoadVec3F(sp, sAvail, sw);
            const VuVecU row3Raw = vu0LoadVec3RawW1U(tp, tAvail);
            VuVecF c0, c1, c2;
            vu0BuildQuatCols(q, c0, c1, c2);
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            vu0StoreAlignedF(m0 + 0u,  vec_madd(c0, vu0SplatLaneF<0>(sv), negZero), sw);
            vu0StoreAlignedF(m0 + 16u, vec_madd(c1, vu0SplatLaneF<1>(sv), negZero), sw);
            vu0StoreAlignedF(m0 + 32u, vec_madd(c2, vu0SplatLaneF<2>(sv), negZero), sw);
            vu0StoreRawAlignedU(m0 + 48u, row3Raw);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x147B18: MtxMulTransVec(dst, src, transVec3) = src * T(trans)
        bool fast_MtxMulTransVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *m1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            size_t tAvail = 0u;
            const uint8_t *tp = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 6), 12u, &tAvail);
            if (__builtin_expect(m0 == nullptr || m1 == nullptr || tp == nullptr, 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF a0 = vu0LoadAlignedF(m1 + 0u, sw);
            const VuVecF a1 = vu0LoadAlignedF(m1 + 16u, sw);
            const VuVecF a2 = vu0LoadAlignedF(m1 + 32u, sw);
            const VuVecF a3 = vu0LoadAlignedF(m1 + 48u, sw);
            const VuVecF tv = vu0LoadVec3F(tp, tAvail, sw);

            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            VuVecF o3 = vec_madd(a0, vu0SplatLaneF<0>(tv), negZero);
            o3 = vec_madd(a1, vu0SplatLaneF<1>(tv), o3);
            o3 = vec_madd(a2, vu0SplatLaneF<2>(tv), o3);
            o3 = vec_add(o3, a3);

            if (m0 != m1)
            {
                vu0StoreAlignedF(m0 + 0u, a0, sw);
                vu0StoreAlignedF(m0 + 16u, a1, sw);
                vu0StoreAlignedF(m0 + 32u, a2, sw);
            }
            vu0StoreAlignedF(m0 + 48u, o3, sw);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x147B60: MtxMulRotVec(dst, src, rotVec3, order=$a3&0xFF) = src * R(rot, order)
        bool fast_MtxMulRotVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *m1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            if (__builtin_expect(m0 == nullptr || m1 == nullptr, 0))
                return false;
            const uint32_t order = GPR_U32(ctx, 7) & 0xFFu;
            if (__builtin_expect(order >= 6u, 0))
            {
                if (m0 != m1)
                {
                    const VuVecU u0 = vu0LoadRawAlignedU(m1 + 0u);
                    const VuVecU u1 = vu0LoadRawAlignedU(m1 + 16u);
                    const VuVecU u2 = vu0LoadRawAlignedU(m1 + 32u);
                    const VuVecU u3 = vu0LoadRawAlignedU(m1 + 48u);
                    vu0StoreRawAlignedU(m0 + 0u, u0);
                    vu0StoreRawAlignedU(m0 + 16u, u1);
                    vu0StoreRawAlignedU(m0 + 32u, u2);
                    vu0StoreRawAlignedU(m0 + 48u, u3);
                }
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            size_t rAvail = 0u;
            const uint8_t *rp = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 6), 12u, &rAvail);
            if (__builtin_expect(rp == nullptr, 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            VuVecF r0, r1, r2;
            vu0BuildEulerColsVec(vu0LoadVec3F(rp, rAvail, sw), order, r0, r1, r2);

            const VuVecF a0 = vu0LoadAlignedF(m1 + 0u, sw);
            const VuVecF a1 = vu0LoadAlignedF(m1 + 16u, sw);
            const VuVecF a2 = vu0LoadAlignedF(m1 + 32u, sw);
            const VuVecU a3Raw = (m0 != m1) ? vu0LoadRawAlignedU(m1 + 48u) : VuVecU{0u, 0u, 0u, 0u};
            VuVecF o0, o1, o2;
            vu0MulMat3Cols(a0, a1, a2, r0, r1, r2, o0, o1, o2);

            vu0StoreAlignedF(m0 + 0u, o0, sw);
            vu0StoreAlignedF(m0 + 16u, o1, sw);
            vu0StoreAlignedF(m0 + 32u, o2, sw);
            if (m0 != m1)
                vu0StoreRawAlignedU(m0 + 48u, a3Raw);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x147BB0: BuildMatrixAndForward_147BB0(dst, src, quatVec4) = src * R(quat)
        bool fast_MtxMulRotQuaternion(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *m1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            const uint8_t *qp = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 6), 16u);
            if (__builtin_expect(m0 == nullptr || m1 == nullptr || qp == nullptr, 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF q = vu0LoadF(qp, sw);
            VuVecF r0, r1, r2;
            vu0BuildQuatCols(q, r0, r1, r2);

            const VuVecF a0 = vu0LoadAlignedF(m1 + 0u, sw);
            const VuVecF a1 = vu0LoadAlignedF(m1 + 16u, sw);
            const VuVecF a2 = vu0LoadAlignedF(m1 + 32u, sw);
            const VuVecU a3Raw = (m0 != m1) ? vu0LoadRawAlignedU(m1 + 48u) : VuVecU{0u, 0u, 0u, 0u};
            VuVecF o0, o1, o2;
            vu0MulMat3Cols(a0, a1, a2, r0, r1, r2, o0, o1, o2);

            vu0StoreAlignedF(m0 + 0u, o0, sw);
            vu0StoreAlignedF(m0 + 16u, o1, sw);
            vu0StoreAlignedF(m0 + 32u, o2, sw);
            if (m0 != m1)
                vu0StoreRawAlignedU(m0 + 48u, a3Raw);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x147BF8: MtxMulScaleVec(dst, src, scaleVec3) = src * S(scale)
        bool fast_MtxMulScaleVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *m0 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 64u);
            const uint8_t *m1 = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            size_t sAvail = 0u;
            const uint8_t *sp = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 6), 12u, &sAvail);
            if (__builtin_expect(m0 == nullptr || m1 == nullptr || sp == nullptr, 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF a0 = vu0LoadAlignedF(m1 + 0u, sw);
            const VuVecF a1 = vu0LoadAlignedF(m1 + 16u, sw);
            const VuVecF a2 = vu0LoadAlignedF(m1 + 32u, sw);
            const VuVecU a3Raw = (m0 != m1) ? vu0LoadRawAlignedU(m1 + 48u) : VuVecU{0u, 0u, 0u, 0u};
            const VuVecF sv = vu0LoadVec3F(sp, sAvail, sw);

            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            vu0StoreAlignedF(m0 + 0u,  vec_madd(a0, vu0SplatLaneF<0>(sv), negZero), sw);
            vu0StoreAlignedF(m0 + 16u, vec_madd(a1, vu0SplatLaneF<1>(sv), negZero), sw);
            vu0StoreAlignedF(m0 + 32u, vec_madd(a2, vu0SplatLaneF<2>(sv), negZero), sw);
            if (m0 != m1)
                vu0StoreRawAlignedU(m0 + 48u, a3Raw);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x148160: MtxGetScaleVec(dstVec4, srcMtx) -> dst = (|c0|, |c1|, |c2|, 1.0f)
        bool fast_MtxGetScaleVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *dst = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 16u);
            const uint8_t *m = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 48u);
            if (__builtin_expect(dst == nullptr || m == nullptr, 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF c0 = vu0LoadF(m + 0u, sw);
            const VuVecF c1 = vu0LoadF(m + 16u, sw);
            const VuVecF c2 = vu0LoadF(m + 32u, sw);
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};

            const VuVecF sq0 = vec_madd(c0, c0, negZero);
            const VuVecF sq1 = vec_madd(c1, c1, negZero);
            const VuVecF sq2 = vec_madd(c2, c2, negZero);

            const VuVecF sum0 = vec_add(vec_add(sq0, vu0SplatLaneF<1>(sq0)), vu0SplatLaneF<2>(sq0));
            const VuVecF sum1 = vec_add(vec_add(sq1, vu0SplatLaneF<1>(sq1)), vu0SplatLaneF<2>(sq1));
            const VuVecF sum2 = vec_add(vec_add(sq2, vu0SplatLaneF<1>(sq2)), vu0SplatLaneF<2>(sq2));

            static constexpr VuPerm kPack01 = {0, 1, 2, 3, 16, 17, 18, 19, 0, 1, 2, 3, 0, 1, 2, 3};
            static constexpr VuPerm kPack2  = {0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 12, 13, 14, 15};
            const VuVecF packed = vec_perm(vec_perm(sum0, sum1, kPack01), sum2, kPack2);
            alignas(16) float lenSq[4];
            vec_st(packed, 0, lenSq);

            const float sx = ps2FpuSqrt(ctx->fcr31, lenSq[0]);
            const float sy = ps2FpuSqrt(ctx->fcr31, lenSq[1]);
            const float sz = ps2FpuSqrt(ctx->fcr31, lenSq[2]);
            vu0StoreF(dst, VuVecF{sx, sy, sz, 1.0f}, sw);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x1F7DF8 & 0x101E28: capVu0Length(vec4Ptr) -> $f0 / $v0 = sqrt(x^2+y^2+z^2)
        bool fast_capVu0Length(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint8_t *vp = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            if (__builtin_expect(vp == nullptr, 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF v = vu0LoadAlignedF(vp, sw);
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            const VuVecF sq = vec_madd(v, v, negZero);
            const VuVecF sumXY = vec_add(sq, vu0SplatLaneF<1>(sq));
            const VuVecF lenSqV = vec_add(sumXY, vu0SplatLaneF<2>(sq));
            alignas(16) float tmp[4];
            vec_st(lenSqV, 0, tmp);
            const float len = ps2VuSqrt(ctx->vu0_status, tmp[0]);
            const VuVecU maskW = VuVecU{0u, 0u, 0u, 0xFFFFFFFFu};
            const VuVecU maskX = VuVecU{0xFFFFFFFFu, 0u, 0u, 0u};
            const VuVecF outV = vec_sel(vec_sel(sq, v, maskW), vu0SplatF(len), maskX);
            SET_GPR_VEC(ctx, 2, reinterpret_cast<__m128i>(outV));
            ctx->f[0] = len;
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x1F7E28: capVu0LengthSq(vec4Ptr) -> $vf4 / $v0 / $f0 = x^2+y^2+z^2
        bool fast_capVu0LengthSq(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint8_t *vp = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            if (__builtin_expect(vp == nullptr, 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF v = vu0LoadAlignedF(vp, sw);
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            const VuVecF sq = vec_madd(v, v, negZero);
            const VuVecF sumXY = vec_add(sq, vu0SplatLaneF<1>(sq));
            const VuVecF lenSqV = vec_add(sumXY, vu0SplatLaneF<2>(sq));
            const VuVecU maskW = VuVecU{0u, 0u, 0u, 0xFFFFFFFFu};
            const VuVecU maskX = VuVecU{0xFFFFFFFFu, 0u, 0u, 0u};
            const VuVecF outV = vec_sel(vec_sel(sq, v, maskW), lenSqV, maskX);
            alignas(16) float tmp[4];
            vec_st(lenSqV, 0, tmp);
            ctx->vu0_vf[4] = outV;
            SET_GPR_VEC(ctx, 2, reinterpret_cast<__m128i>(outV));
            ctx->f[0] = tmp[0];
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // =====================================================================
        // Pass 15 Native AltiVec Bone-Hierarchy & MPEG Motion-Comp HLEs
        // =====================================================================

        // 0x1F7DA0: Adjust_theta_vec(vec4Ptr) -> wraps .xyz to [-pi, pi] in-place, preserves .w
        bool fast_Adjust_theta_vec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *vp = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            if (__builtin_expect(vp == nullptr, 0))
                return false;
            const VuPerm sw = vu0Swap32Perm(rdram);
            vu0StoreAlignedF(vp, vu0WrapThetaXYZ(vu0LoadAlignedF(vp, sw)), sw);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x150138: cParts::calcLocal(part) -> part+0x00 = T(*(part+0xD0)) * R(wrap(rot0+rot1), 0) * S(part+0x110)
        bool fast_cParts_calcLocal(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *part = resolveFastGuestAligned(rdram, runtime, GPR_U32(ctx, 4), 0x140u);
            if (__builtin_expect(part == nullptr, 0))
                return false;
            const uint32_t transAddr = ::ps3::le_load_u32(part + 0xD0u);
            size_t tAvail = 0u;
            const uint8_t *tp = resolveFastGuestRange(rdram, runtime, transAddr, 12u, &tAvail);
            if (__builtin_expect(tp == nullptr, 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF rotSum = vec_add(vu0LoadAlignedF(part + 0x100u, sw), vu0LoadAlignedF(part + 0x130u, sw));
            const VuVecF rot = vu0WrapThetaXYZ(rotSum);
            VuVecF c0, c1, c2;
            vu0BuildEulerColsVec(rot, 0u, c0, c1, c2);
            const VuVecF sv = vu0LoadAlignedF(part + 0x110u, sw);
            const VuVecU row3Raw = vu0LoadVec3RawW1U(tp, tAvail);
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            vu0StoreAlignedF(part + 0x00u, vec_madd(c0, vu0SplatLaneF<0>(sv), negZero), sw);
            vu0StoreAlignedF(part + 0x10u, vec_madd(c1, vu0SplatLaneF<1>(sv), negZero), sw);
            vu0StoreAlignedF(part + 0x20u, vec_madd(c2, vu0SplatLaneF<2>(sv), negZero), sw);
            vu0StoreRawAlignedU(part + 0x30u, row3Raw);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x14A170: cModel::calcPartsInline(model) — fused root coord + full bone chain (0 LHS)
        bool fast_cModel_calcPartsInline(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *model = resolveFastGuestAligned(rdram, runtime, GPR_U32(ctx, 4), 0x2B5u);
            if (__builtin_expect(model == nullptr, 0))
                return false;

            const uint32_t modelFlags = ::ps3::le_load_u32(model + 0x250u);
            const bool calcRoot = (modelFlags & 0x800u) == 0u;
            size_t rootTAvail = 0u;
            const uint8_t *rootTp = nullptr;
            if (calcRoot)
            {
                const uint32_t rootTransAddr = ::ps3::le_load_u32(model + 0xF0u);
                rootTp = resolveFastGuestRange(rdram, runtime, rootTransAddr, 12u, &rootTAvail);
                if (__builtin_expect(rootTp == nullptr, 0))
                    return false;
            }

            const uint32_t count = model[0x2B4u];
            if (__builtin_expect(count > 128u, 0))
                return false;

            // Pre-validate every bone pointer, trans pointer, and parent world matrix before mutating RAM.
            struct PartInfo
            {
                uint8_t *part;
                const uint8_t *trans;
                size_t transAvail;
                const uint8_t *parentWorld;
                uint32_t flags;
            };
            PartInfo infos[128];
            uint32_t partAddr = ::ps3::le_load_u32(model + 0x144u);
            for (uint32_t i = 0u; i < count; ++i)
            {
                uint8_t *part = resolveFastGuestAligned(rdram, runtime, partAddr, 0x158u);
                if (__builtin_expect(part == nullptr, 0))
                    return false;
                const uint32_t flags = ::ps3::le_load_u32(part + 0x154u);
                const uint8_t *tp = nullptr;
                size_t tAvail = 0u;
                if ((flags & 0x8u) == 0u)
                {
                    const uint32_t tAddr = ::ps3::le_load_u32(part + 0xD0u);
                    tp = resolveFastGuestRange(rdram, runtime, tAddr, 12u, &tAvail);
                    if (__builtin_expect(tp == nullptr, 0))
                        return false;
                }
                const uint8_t *pw = nullptr;
                if ((flags & 0x10u) == 0u)
                {
                    const uint32_t parentAddr = ::ps3::le_load_u32(part + 0x148u);
                    pw = resolveFastGuestAligned(rdram, runtime, parentAddr + 0x80u, 64u);
                    if (__builtin_expect(pw == nullptr, 0))
                        return false;
                }
                infos[i] = PartInfo{part, tp, tAvail, pw, flags};
                partAddr = ::ps3::le_load_u32(part + 0x144u);
            }

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};

            if (calcRoot)
            {
                const uint32_t order = model[0x140u];
                VuVecF r0, r1, r2;
                if (order < 6u)
                {
                    vu0BuildEulerColsVec(vu0LoadAlignedF(model + 0x100u, sw), order, r0, r1, r2);
                }
                else
                {
                    r0 = VuVecF{1.0f, 0.0f, 0.0f, 0.0f};
                    r1 = VuVecF{0.0f, 1.0f, 0.0f, 0.0f};
                    r2 = VuVecF{0.0f, 0.0f, 1.0f, 0.0f};
                }
                const VuVecF sv = vu0LoadAlignedF(model + 0x110u, sw);
                const VuVecU row3Raw = vu0LoadVec3RawW1U(rootTp, rootTAvail);
                vu0StoreAlignedF(model + 0x80u, vec_madd(r0, vu0SplatLaneF<0>(sv), negZero), sw);
                vu0StoreAlignedF(model + 0x90u, vec_madd(r1, vu0SplatLaneF<1>(sv), negZero), sw);
                vu0StoreAlignedF(model + 0xA0u, vec_madd(r2, vu0SplatLaneF<2>(sv), negZero), sw);
                vu0StoreRawAlignedU(model + 0xB0u, row3Raw);
            }

            for (uint32_t i = 0u; i < count; ++i)
            {
                uint8_t *part = infos[i].part;
                const uint32_t flags = infos[i].flags;

                // Always wrap part+0x100 in-place (preserving .w).
                const VuVecF rot0 = vu0WrapThetaXYZ(vu0LoadAlignedF(part + 0x100u, sw));
                vu0StoreAlignedF(part + 0x100u, rot0, sw);

                VuVecF l0, l1, l2, l3;
                if ((flags & 0x8u) == 0u)
                {
                    const VuVecF rot = vu0WrapThetaXYZ(vec_add(rot0, vu0LoadAlignedF(part + 0x130u, sw)));
                    VuVecF c0, c1, c2;
                    vu0BuildEulerColsVec(rot, 0u, c0, c1, c2);
                    const VuVecF sv = vu0LoadAlignedF(part + 0x110u, sw);
                    const VuVecU row3Raw = vu0LoadVec3RawW1U(infos[i].trans, infos[i].transAvail);
                    l0 = vec_madd(c0, vu0SplatLaneF<0>(sv), negZero);
                    l1 = vec_madd(c1, vu0SplatLaneF<1>(sv), negZero);
                    l2 = vec_madd(c2, vu0SplatLaneF<2>(sv), negZero);
                    l3 = reinterpret_cast<VuVecF>(vec_perm(
                        reinterpret_cast<__vector unsigned char>(row3Raw),
                        reinterpret_cast<__vector unsigned char>(row3Raw), sw));
                    vu0StoreAlignedF(part + 0x00u, l0, sw);
                    vu0StoreAlignedF(part + 0x10u, l1, sw);
                    vu0StoreAlignedF(part + 0x20u, l2, sw);
                    vu0StoreRawAlignedU(part + 0x30u, row3Raw);
                }
                else if ((flags & 0x10u) == 0u)
                {
                    l0 = vu0LoadAlignedF(part + 0x00u, sw);
                    l1 = vu0LoadAlignedF(part + 0x10u, sw);
                    l2 = vu0LoadAlignedF(part + 0x20u, sw);
                    l3 = vu0LoadAlignedF(part + 0x30u, sw);
                }

                if ((flags & 0x10u) == 0u)
                {
                    const uint8_t *pw = infos[i].parentWorld;
                    const VuVecF p0 = vu0LoadAlignedF(pw + 0x00u, sw);
                    const VuVecF p1 = vu0LoadAlignedF(pw + 0x10u, sw);
                    const VuVecF p2 = vu0LoadAlignedF(pw + 0x20u, sw);
                    const VuVecF p3 = vu0LoadAlignedF(pw + 0x30u, sw);
                    vu0StoreAlignedF(part + 0x80u, vu0MulMatVec(p0, p1, p2, p3, l0), sw);
                    vu0StoreAlignedF(part + 0x90u, vu0MulMatVec(p0, p1, p2, p3, l1), sw);
                    vu0StoreAlignedF(part + 0xA0u, vu0MulMatVec(p0, p1, p2, p3, l2), sw);
                    vu0StoreAlignedF(part + 0xB0u, vu0MulMatVec(p0, p1, p2, p3, l3), sw);
                }
            }

            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x1503B8: dstMtx = *(part + 0x80) * TransMatrix(*(part + 0xC0).xyz) (0 LHS)
        bool fast_func_001503B8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint8_t *part = resolveFastGuestAligned(rdram, runtime, GPR_U32(ctx, 4), 0xD0u);
            uint8_t *dst = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            if (__builtin_expect(part == nullptr || dst == nullptr, 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF a0 = vu0LoadAlignedF(part + 0x80u, sw);
            const VuVecF a1 = vu0LoadAlignedF(part + 0x90u, sw);
            const VuVecF a2 = vu0LoadAlignedF(part + 0xA0u, sw);
            const VuVecF a3 = vu0LoadAlignedF(part + 0xB0u, sw);
            const VuVecF tv = vu0LoadAlignedF(part + 0xC0u, sw);
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            VuVecF c3 = vec_madd(a0, vu0SplatLaneF<0>(tv), negZero);
            c3 = vec_madd(a1, vu0SplatLaneF<1>(tv), c3);
            c3 = vec_madd(a2, vu0SplatLaneF<2>(tv), c3);
            c3 = vec_add(c3, a3);

            vu0StoreAlignedF(dst + 0x00u, a0, sw);
            vu0StoreAlignedF(dst + 0x10u, a1, sw);
            vu0StoreAlignedF(dst + 0x20u, a2, sw);
            vu0StoreAlignedF(dst + 0x30u, c3, sw);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x1501D0: cParts::calcWorld(part, modelFlags) — common path: part+0x80 = parent+0x80 * part+0x00
        bool fast_func_001501D0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t modelFlags = GPR_U32(ctx, 5);
            if (__builtin_expect((modelFlags & 0x00040004u) == 0x00040000u, 0))
                return false;
            uint8_t *part = resolveFastGuestAligned(rdram, runtime, GPR_U32(ctx, 4), 0x158u);
            if (__builtin_expect(part == nullptr, 0))
                return false;
            if (__builtin_expect((::ps3::le_load_u32(part + 0x154u) & 0x800u) != 0u, 0))
                return false;
            const uint32_t parentAddr = ::ps3::le_load_u32(part + 0x148u);
            const uint8_t *pw = resolveFastGuestAligned(rdram, runtime, parentAddr + 0x80u, 64u);
            if (__builtin_expect(pw == nullptr, 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF p0 = vu0LoadAlignedF(pw + 0x00u, sw);
            const VuVecF p1 = vu0LoadAlignedF(pw + 0x10u, sw);
            const VuVecF p2 = vu0LoadAlignedF(pw + 0x20u, sw);
            const VuVecF p3 = vu0LoadAlignedF(pw + 0x30u, sw);
            const VuVecF l0 = vu0LoadAlignedF(part + 0x00u, sw);
            const VuVecF l1 = vu0LoadAlignedF(part + 0x10u, sw);
            const VuVecF l2 = vu0LoadAlignedF(part + 0x20u, sw);
            const VuVecF l3 = vu0LoadAlignedF(part + 0x30u, sw);
            vu0StoreAlignedF(part + 0x80u, vu0MulMatVec(p0, p1, p2, p3, l0), sw);
            vu0StoreAlignedF(part + 0x90u, vu0MulMatVec(p0, p1, p2, p3, l1), sw);
            vu0StoreAlignedF(part + 0xA0u, vu0MulMatVec(p0, p1, p2, p3, l2), sw);
            vu0StoreAlignedF(part + 0xB0u, vu0MulMatVec(p0, p1, p2, p3, l3), sw);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x149EB8: cModel::calcParts(model) — fused root coord + scale copy + blend bit + full bone chain
        bool fast_cModel_calcParts(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *model = resolveFastGuestAligned(rdram, runtime, GPR_U32(ctx, 4), 0x2B5u);
            if (__builtin_expect(model == nullptr, 0))
                return false;

            const uint32_t modelFlags = ::ps3::le_load_u32(model + 0x250u);
            const bool calcRoot = (modelFlags & 0x800u) == 0u;
            size_t rootTAvail = 0u;
            const uint8_t *rootTp = nullptr;
            if (calcRoot)
            {
                const uint32_t rootTransAddr = ::ps3::le_load_u32(model + 0xF0u);
                rootTp = resolveFastGuestRange(rdram, runtime, rootTransAddr, 12u, &rootTAvail);
                if (__builtin_expect(rootTp == nullptr, 0))
                    return false;
            }

            const float blend = ::ps3::le_load_f32(model + 0x27Cu);
            const bool blendPos = FPU_C_OLT_S(0.0f, blend);
            const uint32_t newModelFlags = blendPos ? (modelFlags | 4u) : (modelFlags & ~4u);
            const bool maybeBlend = blendPos && ((newModelFlags & 0x20u) == 0u);
            const bool slowWorldMode = (newModelFlags & 0x00040004u) == 0x00040000u;

            const uint32_t count = model[0x2B4u];
            if (__builtin_expect(count > 128u, 0))
                return false;

            struct PartInfo
            {
                uint8_t *part;
                const uint8_t *trans;
                size_t transAvail;
                const uint8_t *parentWorld;
                uint32_t flags;
            };
            PartInfo infos[128];
            uint32_t partAddr = ::ps3::le_load_u32(model + 0x144u);
            for (uint32_t i = 0u; i < count; ++i)
            {
                uint8_t *part = resolveFastGuestAligned(rdram, runtime, partAddr, 0x158u);
                if (__builtin_expect(part == nullptr, 0))
                    return false;
                const uint32_t flags = ::ps3::le_load_u32(part + 0x154u);
                if (__builtin_expect(maybeBlend && ((flags & 0x100000u) == 0u), 0))
                    return false;
                const uint8_t *tp = nullptr;
                size_t tAvail = 0u;
                if ((flags & 0x8u) == 0u)
                {
                    const uint32_t tAddr = ::ps3::le_load_u32(part + 0xD0u);
                    tp = resolveFastGuestRange(rdram, runtime, tAddr, 12u, &tAvail);
                    if (__builtin_expect(tp == nullptr, 0))
                        return false;
                }
                const uint8_t *pw = nullptr;
                if ((flags & 0x10u) == 0u)
                {
                    if (__builtin_expect(slowWorldMode || ((flags & 0x800u) != 0u), 0))
                        return false;
                    const uint32_t parentAddr = ::ps3::le_load_u32(part + 0x148u);
                    pw = resolveFastGuestAligned(rdram, runtime, parentAddr + 0x80u, 64u);
                    if (__builtin_expect(pw == nullptr, 0))
                        return false;
                }
                infos[i] = PartInfo{part, tp, tAvail, pw, flags};
                partAddr = ::ps3::le_load_u32(part + 0x144u);
            }

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};

            if (calcRoot)
            {
                const uint32_t order = model[0x140u];
                VuVecF r0, r1, r2;
                if (order < 6u)
                {
                    vu0BuildEulerColsVec(vu0LoadAlignedF(model + 0x100u, sw), order, r0, r1, r2);
                }
                else
                {
                    r0 = VuVecF{1.0f, 0.0f, 0.0f, 0.0f};
                    r1 = VuVecF{0.0f, 1.0f, 0.0f, 0.0f};
                    r2 = VuVecF{0.0f, 0.0f, 1.0f, 0.0f};
                }
                const VuVecF sv = vu0LoadAlignedF(model + 0x110u, sw);
                const VuVecU row3Raw = vu0LoadVec3RawW1U(rootTp, rootTAvail);
                vu0StoreAlignedF(model + 0x80u, vec_madd(r0, vu0SplatLaneF<0>(sv), negZero), sw);
                vu0StoreAlignedF(model + 0x90u, vec_madd(r1, vu0SplatLaneF<1>(sv), negZero), sw);
                vu0StoreAlignedF(model + 0xA0u, vec_madd(r2, vu0SplatLaneF<2>(sv), negZero), sw);
                vu0StoreRawAlignedU(model + 0xB0u, row3Raw);
                ::ps3::le_store_u32(model + 0x120u, ::ps3::le_load_u32(model + 0x110u));
                ::ps3::le_store_u32(model + 0x124u, ::ps3::le_load_u32(model + 0x114u));
                ::ps3::le_store_u32(model + 0x128u, ::ps3::le_load_u32(model + 0x118u));
            }

            ::ps3::le_store_u32(model + 0x250u, newModelFlags);

            for (uint32_t i = 0u; i < count; ++i)
            {
                uint8_t *part = infos[i].part;
                const uint32_t flags = infos[i].flags;

                const VuVecF rot0 = vu0WrapThetaXYZ(vu0LoadAlignedF(part + 0x100u, sw));
                vu0StoreAlignedF(part + 0x100u, rot0, sw);

                VuVecF l0, l1, l2, l3;
                if ((flags & 0x8u) == 0u)
                {
                    const VuVecF rot = vu0WrapThetaXYZ(vec_add(rot0, vu0LoadAlignedF(part + 0x130u, sw)));
                    VuVecF c0, c1, c2;
                    vu0BuildEulerColsVec(rot, 0u, c0, c1, c2);
                    const VuVecF sv = vu0LoadAlignedF(part + 0x110u, sw);
                    const VuVecU row3Raw = vu0LoadVec3RawW1U(infos[i].trans, infos[i].transAvail);
                    l0 = vec_madd(c0, vu0SplatLaneF<0>(sv), negZero);
                    l1 = vec_madd(c1, vu0SplatLaneF<1>(sv), negZero);
                    l2 = vec_madd(c2, vu0SplatLaneF<2>(sv), negZero);
                    l3 = reinterpret_cast<VuVecF>(vec_perm(
                        reinterpret_cast<__vector unsigned char>(row3Raw),
                        reinterpret_cast<__vector unsigned char>(row3Raw), sw));
                    vu0StoreAlignedF(part + 0x00u, l0, sw);
                    vu0StoreAlignedF(part + 0x10u, l1, sw);
                    vu0StoreAlignedF(part + 0x20u, l2, sw);
                    vu0StoreRawAlignedU(part + 0x30u, row3Raw);
                }
                else if ((flags & 0x10u) == 0u)
                {
                    l0 = vu0LoadAlignedF(part + 0x00u, sw);
                    l1 = vu0LoadAlignedF(part + 0x10u, sw);
                    l2 = vu0LoadAlignedF(part + 0x20u, sw);
                    l3 = vu0LoadAlignedF(part + 0x30u, sw);
                }

                if ((flags & 0x10u) == 0u)
                {
                    const uint8_t *pw = infos[i].parentWorld;
                    const VuVecF p0 = vu0LoadAlignedF(pw + 0x00u, sw);
                    const VuVecF p1 = vu0LoadAlignedF(pw + 0x10u, sw);
                    const VuVecF p2 = vu0LoadAlignedF(pw + 0x20u, sw);
                    const VuVecF p3 = vu0LoadAlignedF(pw + 0x30u, sw);
                    vu0StoreAlignedF(part + 0x80u, vu0MulMatVec(p0, p1, p2, p3, l0), sw);
                    vu0StoreAlignedF(part + 0x90u, vu0MulMatVec(p0, p1, p2, p3, l1), sw);
                    vu0StoreAlignedF(part + 0xA0u, vu0MulMatVec(p0, p1, p2, p3, l2), sw);
                    vu0StoreAlignedF(part + 0xB0u, vu0MulMatVec(p0, p1, p2, p3, l3), sw);
                }
            }

            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x2A38E8: VU0 matrix load ($vf4..$vf7) + point transform + branchless vclipw.xyz
        bool fast_func_002A38E8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *dst = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            const uint8_t *mtx = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 64u);
            const uint8_t *pt = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 6), 16u);
            if (__builtin_expect(dst == nullptr || mtx == nullptr || pt == nullptr, 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF vf4 = vu0LoadAlignedF(mtx + 0u, sw);
            const VuVecF vf5 = vu0LoadAlignedF(mtx + 16u, sw);
            const VuVecF vf6 = vu0LoadAlignedF(mtx + 32u, sw);
            const VuVecF vf7 = vu0LoadAlignedF(mtx + 48u, sw);
            const VuVecF vf8 = vu0LoadAlignedF(pt, sw);
            ctx->vu0_vf[4] = vf4;
            ctx->vu0_vf[5] = vf5;
            ctx->vu0_vf[6] = vf6;
            ctx->vu0_vf[7] = vf7;
            ctx->vu0_vf[8] = vf8;

            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            VuVecF acc = vec_madd(vf4, vu0SplatLaneF<0>(vf8), negZero);
            acc = vec_madd(vf5, vu0SplatLaneF<1>(vf8), acc);
            acc = ps2VuClampVector(vec_madd(vf6, vu0SplatLaneF<2>(vf8), acc));
            ctx->vu0_acc = acc;

            const VuVecF vf12 = ps2VuClampVector(vec_madd(vf7, vu0SplatLaneF<3>(ctx->vu0_vf[0]), acc));
            ctx->vu0_vf[12] = vf12;
            const uint32_t flags = ps2VuClipW(vf12, vf12);
            const uint32_t clip = ((ctx->vu0_clip_flags << 6) | flags) & 0x00FFFFFFu;
            ctx->vu0_clip_flags = clip;
            vu0StoreAlignedF(dst, vf12, sw);
            SET_GPR_U32(ctx, 2, clip);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x2A3930: VU0 point transform (reusing $vf4..$vf7) + branchless vclipw.xyz
        bool fast_func_002A3930(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            uint8_t *dst = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 4), 16u);
            const uint8_t *pt = resolveFastGuestVec(rdram, runtime, GPR_U32(ctx, 5), 16u);
            if (__builtin_expect(dst == nullptr || pt == nullptr, 0))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF vf8 = vu0LoadAlignedF(pt, sw);
            ctx->vu0_vf[8] = vf8;

            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            VuVecF acc = vec_madd(ctx->vu0_vf[4], vu0SplatLaneF<0>(vf8), negZero);
            acc = vec_madd(ctx->vu0_vf[5], vu0SplatLaneF<1>(vf8), acc);
            acc = ps2VuClampVector(vec_madd(ctx->vu0_vf[6], vu0SplatLaneF<2>(vf8), acc));
            ctx->vu0_acc = acc;

            const VuVecF vf12 = ps2VuClampVector(vec_madd(ctx->vu0_vf[7], vu0SplatLaneF<3>(ctx->vu0_vf[0]), acc));
            ctx->vu0_vf[12] = vf12;
            const uint32_t flags = ps2VuClipW(vf12, vf12);
            const uint32_t clip = ((ctx->vu0_clip_flags << 6) | flags) & 0x00FFFFFFu;
            ctx->vu0_clip_flags = clip;
            vu0StoreAlignedF(dst, vf12, sw);
            SET_GPR_U32(ctx, 2, clip);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // Shared Pure-AltiVec 3D OBB 8-corner frustum test (0x1F8AD8).
        // Returns -1 if any guest pointer is invalid (caller falls back to MIPS), 0 if culled, 1 if visible.
        static inline int32_t evalObbFrustumTest(
            uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
            uint32_t boxAddr, uint32_t mtxAddr, uint32_t callerRa) noexcept
        {
            const uint8_t *box = resolveFastGuestRange(rdram, runtime, boxAddr, 24u);
            const uint8_t *mtx = resolveFastGuestVec(rdram, runtime, mtxAddr, 64u);
            if (__builtin_expect(box == nullptr || mtx == nullptr, 0))
                return -1;

            const uint32_t vpBase = ::ps3::le_load_u32(rdram + 0x5CAFF0u);
            const uint8_t *vp = resolveFastGuestVec(rdram, runtime, vpBase + 0x80u, 64u);
            if (__builtin_expect(vp == nullptr, 0))
                return -1;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};
            const VuVecF kSignF  = reinterpret_cast<VuVecF>(VuVecU{0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u});

            // Pass 67: Load box center (cx,cy,cz) & half-extents (hx,hy,hz) directly into VMX
            // via unaligned quadword permute — kills 6x scalar le_load_f32 + 6x vu0SplatF LHS stalls!
            const VuVecF cVec = vu0LoadUnaligned3F(box + 0u, sw);
            const VuVecF hVec = vu0LoadUnaligned3F(box + 12u, sw);

            const VuVecF m0 = vu0LoadAlignedF(mtx + 0u, sw);
            const VuVecF m1 = vu0LoadAlignedF(mtx + 16u, sw);
            const VuVecF m2 = vu0LoadAlignedF(mtx + 32u, sw);
            const VuVecF m3 = vu0LoadAlignedF(mtx + 48u, sw);

            VuVecF wc = vec_madd(m0, vu0SplatLaneF<0>(cVec), negZero);
            wc = vec_madd(m1, vu0SplatLaneF<1>(cVec), wc);
            wc = vec_madd(m2, vu0SplatLaneF<2>(cVec), wc);
            wc = ps2VuClampVector(vec_add(wc, m3));
            const VuVecF localCol3 = vec_sel(wc, VuVecF{1.0f, 1.0f, 1.0f, 1.0f}, VuVecU{0u, 0u, 0u, 0xFFFFFFFFu});

            const VuVecF vp0 = vu0LoadAlignedF(vp + 0u, sw);
            const VuVecF vp1 = vu0LoadAlignedF(vp + 16u, sw);
            const VuVecF vp2 = vu0LoadAlignedF(vp + 32u, sw);
            const VuVecF vp3 = vu0LoadAlignedF(vp + 48u, sw);

            auto mulCol = [&](VuVecF c) noexcept -> VuVecF
            {
                VuVecF acc = vec_madd(vp0, vu0SplatLaneF<0>(c), negZero);
                acc = vec_madd(vp1, vu0SplatLaneF<1>(c), acc);
                acc = vec_madd(vp2, vu0SplatLaneF<2>(c), acc);
                return ps2VuClampVector(vec_madd(vp3, vu0SplatLaneF<3>(c), acc));
            };

            const VuVecF mvp0 = mulCol(m0);
            const VuVecF mvp1 = mulCol(m1);
            const VuVecF mvp2 = mulCol(m2);
            const VuVecF mvp3 = mulCol(localCol3);

            const VuVecF dx  = vec_madd(mvp0, vu0SplatLaneF<0>(hVec), negZero);
            const VuVecF dy  = vec_madd(mvp1, vu0SplatLaneF<1>(hVec), negZero);
            const VuVecF dz  = vec_madd(mvp2, vu0SplatLaneF<2>(hVec), negZero);
            const VuVecF ndx = vec_xor(dx, kSignF);
            const VuVecF ndy = vec_xor(dy, kSignF);
            const VuVecF ndz = vec_xor(dz, kSignF);
            const VuVecF t   = vec_madd(mvp3, vu0SplatLaneF<3>(ctx->vu0_vf[0]), negZero);

            auto clipCorner = [&](VuVecF vx, VuVecF vy, VuVecF vz) noexcept -> uint32_t
            {
                const VuVecF acc = ps2VuClampVector(vec_add(vec_add(vx, vy), vz));
                const VuVecF p   = ps2VuClampVector(vec_add(acc, t));
                return ps2VuClipW(p, p);
            };

            const uint32_t f0 = clipCorner(ndx,  dy, ndz);
            const uint32_t f1 = clipCorner( dx,  dy, ndz);
            const uint32_t f2 = clipCorner( dx,  dy,  dz);
            const uint32_t f3 = clipCorner(ndx,  dy,  dz);
            const uint32_t f4 = clipCorner(ndx, ndy, ndz);
            const uint32_t f5 = clipCorner( dx, ndy, ndz);
            const uint32_t f6 = clipCorner( dx, ndy,  dz);
            const uint32_t f7 = clipCorner(ndx, ndy,  dz);

            ctx->vu0_clip_flags = ((f4 << 18u) | (f5 << 12u) | (f6 << 6u) | f7) & 0x00FFFFFFu;
            const uint32_t allOut = (f0 & f1 & f2 & f3 & f4 & f5 & f6 & f7) & 0x3Fu;
            // Pass 73: Skip OBB far-clip when farClip <= 0, and compute eye-space far-clip directly.
            const float farClip = g_ps3CoopSplitFarClip;
            if (__builtin_expect(farClip > 0.0f && allOut == 0u, 0))
            {
                ++g_ps3CoopFarClipTested;
                const VuVecF absH    = vec_andc(hVec, kSignF);
                const VuVecU maskXYZ = VuVecU{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u};
                const VuVecF absHxyz = reinterpret_cast<VuVecF>(
                    vec_and(reinterpret_cast<VuVecU>(absH), maskXYZ));
                const VuVecF limH    = VuVecF{120.0f, 120.0f, 120.0f, 120.0f};
                if (vec_all_le(absHxyz, limH))
                {
                    const VuVecF radV  = vec_add(vec_add(vec_andc(dx, kSignF), vec_andc(dy, kSignF)),
                                                 vec_andc(dz, kSignF));
                    const VuVecF minPV = vec_sub(t, radV);
                    if (vec_all_gt(vu0SplatLaneF<3>(minPV), vu0SplatF(farClip)))
                    {
                        bool exempt = false;
                        if (boxAddr >= 0x260u && (callerRa == 0x00319930u || callerRa == 0x0014B4BCu))
                        {
                            const uint32_t objAddr = boxAddr - 0x260u;
                            if (ps3_coop_is_player_obj(objAddr))
                            {
                                exempt = true;
                            }
                            else if (objAddr + 0x260u <= 0x02000000u)
                            {
                                if ((::ps3::le_load_u32(rdram + objAddr + 0x250u) & 0x00010000u) != 0u)
                                {
                                    exempt = true;
                                }
                                else
                                {
                                    uint32_t mesh = ::ps3::le_load_u32(rdram + objAddr + 0x25Cu);
                                    for (int mi = 0; mi < 4 && mesh >= 0x00014000u && mesh + 0x408u <= 0x02000000u; ++mi)
                                    {
                                        // Exempt no-fog skybox/horizon meshes (mesh+0x380 & 0x00200000)
                                        if ((::ps3::le_load_u32(rdram + mesh + 0x380u) & 0x00200000u) != 0u)
                                        {
                                            exempt = true;
                                            break;
                                        }
                                        mesh = ::ps3::le_load_u32(rdram + mesh + 0x404u);
                                    }
                                }
                            }
                        }
                        if (!exempt)
                        {
                            ++g_ps3CoopFarClipCulled;
                            return 0;
                        }
                    }
                }
            }
            return (allOut == 0u) ? 1 : 0;
        }

        // 0x1F8AD8: Pure-AltiVec 3D OBB 8-corner frustum test (replaces 13 MIPS calls & ~180 stack ops).
        bool fast_func_001F8AD8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t ra = GPR_U32(ctx, 31);
            const int32_t res = evalObbFrustumTest(rdram, ctx, runtime, GPR_U32(ctx, 4), GPR_U32(ctx, 5), ra);
            if (__builtin_expect(res < 0, 0))
                return false;
            SET_GPR_U64(ctx, 2, static_cast<uint64_t>(res));
            ctx->pc = ra;
            return true;
        }

        // 0x319848: Native per-model visibility & OBB frustum check (fuses flag gates + evalObbFrustumTest,
        // eliminating stack frame, register churn, and nested 0x1F8AD8 call on 500+ stage/enemy draws/frame).
        bool fast_func_00319848(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t objAddr = GPR_U32(ctx, 4);
            const uint32_t ra      = GPR_U32(ctx, 31);
            if ((::ps3::le_load_u32(rdram + 0x747A80u) & 0x08000000u) != 0u)
            {
                SET_GPR_U64(ctx, 2, 1ull);
                ctx->pc = ra;
                return true;
            }
            if ((rdram[0x747A2Du] >> 7u) != 0u)
            {
                SET_GPR_U64(ctx, 2, 0ull);
                ctx->pc = ra;
                return true;
            }

            const uint8_t *obj = resolveFastGuestRange(rdram, runtime, objAddr, 0x330u);
            if (__builtin_expect(obj == nullptr, 0))
                return false;

            const uint8_t b4      = rdram[0x754C3Cu];
            const int32_t v0_s32  = static_cast<int32_t>(::ps3::le_load_u32(rdram + 0x754C40u));
            if (v0_s32 <= 0)
            {
                const uint32_t p320Addr = ::ps3::le_load_u32(obj + 0x320u);
                const uint8_t *p320     = resolveFastGuestRange(rdram, runtime, p320Addr, 0x38u);
                if (__builtin_expect(p320 == nullptr, 0))
                    return false;
                if (b4 != 0u)
                {
                    if ((::ps3::le_load_u32(p320 + 0x34u) & 0x200u) != 0u)
                    {
                        SET_GPR_U64(ctx, 2, 1ull);
                        ctx->pc = ra;
                        return true;
                    }
                }
                else
                {
                    if ((p320[0x35u] & 1u) != 0u)
                    {
                        SET_GPR_U64(ctx, 2, 1ull);
                        ctx->pc = ra;
                        return true;
                    }
                }
            }

            const uint8_t flag32d = obj[0x32Du];
            const uint8_t b5      = rdram[0x754C3Du];
            if ((flag32d != 0u) ? (b5 == 0u) : (b5 == 1u))
            {
                SET_GPR_U64(ctx, 2, 1ull);
                ctx->pc = ra;
                return true;
            }

            const uint32_t flags250 = ::ps3::le_load_u32(obj + 0x250u);
            if ((flags250 & 0x2u) != 0u)
            {
                SET_GPR_U64(ctx, 2, 1ull);
                ctx->pc = ra;
                return true;
            }
            if ((flags250 & 0x00010000u) != 0u)
            {
                SET_GPR_U64(ctx, 2, 0ull);
                ctx->pc = ra;
                return true;
            }

            const int32_t inFrustum = evalObbFrustumTest(
                rdram, ctx, runtime, objAddr + 0x260u, objAddr + 0x80u, 0x00319930u);
            if (__builtin_expect(inFrustum < 0, 0))
                return false;
            if (inFrustum == 0)
            {
                SET_GPR_U64(ctx, 2, 1ull);
                ctx->pc = ra;
                return true;
            }
            const uint64_t hidden = ((::ps3::le_load_u32(rdram + 0x747A2Cu) & 0x04000000u) != 0u) ? 1ull : 0ull;
            SET_GPR_U64(ctx, 2, hidden);
            ctx->pc = ra;
            return true;
        }

        // ---- AltiVec Sony libmpeg Reference-Image & Motion-Comp HLEs ----
        static constexpr __vector unsigned char kMpegPerm16 = {
            1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14
        };
        static constexpr __vector unsigned char kMpegShiftPerm[17] = {
            { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15},
            { 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16},
            { 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17},
            { 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18},
            { 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19},
            { 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20},
            { 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21},
            { 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22},
            { 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23},
            { 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24},
            {10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25},
            {11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26},
            {12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27},
            {13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28},
            {14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29},
            {15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30},
            {16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31},
        };
        static constexpr __vector unsigned char kMpegJoin8Perm[4] = {
            { 0, 1, 2, 3, 4, 5, 6, 7, 16,17,18,19,20,21,22,23}, // L%16==0, R%16==0
            { 0, 1, 2, 3, 4, 5, 6, 7, 24,25,26,27,28,29,30,31}, // L%16==0, R%16==8
            { 8, 9,10,11,12,13,14,15, 16,17,18,19,20,21,22,23}, // L%16==8, R%16==0
            { 8, 9,10,11,12,13,14,15, 24,25,26,27,28,29,30,31}, // L%16==8, R%16==8
        };

        // 0x39EEA8: _copyRefImage(dst_u8[384], src_s16le[384]) -> clamp [0,255] + pack
        bool fast_copyRefImage_direct(uint8_t *rdram, PS2Runtime *runtime, uint32_t dstAddr, uint32_t srcAddr)
        {
            if (__builtin_expect(((dstAddr | srcAddr) & 0xFu) != 0u, 0))
                return false;
            uint8_t *dst = resolveFastGuestRange(rdram, runtime, dstAddr, 384u);
            const uint8_t *src = resolveFastGuestRange(rdram, runtime, srcAddr, 768u);
            if (__builtin_expect(dst == nullptr || src == nullptr, 0))
                return false;

            const __vector unsigned char perm16 = kMpegPerm16;
            for (uint32_t i = 0u; i < 24u; ++i)
            {
                const __vector unsigned char r0 = vec_ld(0, src);
                const __vector unsigned char r1 = vec_ld(16, src);
                const __vector signed short s0 = reinterpret_cast<__vector signed short>(vec_perm(r0, r0, perm16));
                const __vector signed short s1 = reinterpret_cast<__vector signed short>(vec_perm(r1, r1, perm16));
                vec_st(vec_packsu(s0, s1), 0, dst);
                src += 32u;
                dst += 16u;
            }
            return true;
        }

        bool fast_copyRefImage_altivec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            if (!fast_copyRefImage_direct(rdram, runtime, GPR_U32(ctx, 4), GPR_U32(ctx, 5)))
                return false;
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x39EDB8: _copyAddRefImage(dst_u8[384], src1_s16le[384], src2_s16le[384]) -> clamp(s1+s2, 0, 255)
        bool fast_copyAddRefImage_direct(uint8_t *rdram, PS2Runtime *runtime,
                                         uint32_t dstAddr, uint32_t src1Addr, uint32_t src2Addr)
        {
            if (__builtin_expect(((dstAddr | src1Addr | src2Addr) & 0xFu) != 0u, 0))
                return false;
            uint8_t *dst = resolveFastGuestRange(rdram, runtime, dstAddr, 384u);
            const uint8_t *s1 = resolveFastGuestRange(rdram, runtime, src1Addr, 768u);
            const uint8_t *s2 = resolveFastGuestRange(rdram, runtime, src2Addr, 768u);
            if (__builtin_expect(dst == nullptr || s1 == nullptr || s2 == nullptr, 0))
                return false;

            const __vector unsigned char perm16 = kMpegPerm16;
            for (uint32_t i = 0u; i < 24u; ++i)
            {
                const __vector unsigned char a0r = vec_ld(0, s1);
                const __vector unsigned char a1r = vec_ld(16, s1);
                const __vector unsigned char b0r = vec_ld(0, s2);
                const __vector unsigned char b1r = vec_ld(16, s2);
                const __vector signed short a0 = reinterpret_cast<__vector signed short>(vec_perm(a0r, a0r, perm16));
                const __vector signed short a1 = reinterpret_cast<__vector signed short>(vec_perm(a1r, a1r, perm16));
                const __vector signed short b0 = reinterpret_cast<__vector signed short>(vec_perm(b0r, b0r, perm16));
                const __vector signed short b1 = reinterpret_cast<__vector signed short>(vec_perm(b1r, b1r, perm16));
                vec_st(vec_packsu(vec_add(a0, b0), vec_add(a1, b1)), 0, dst);
                s1 += 32u;
                s2 += 32u;
                dst += 16u;
            }
            return true;
        }

        bool fast_copyAddRefImage_altivec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            if (!fast_copyAddRefImage_direct(rdram, runtime, GPR_U32(ctx, 4), GPR_U32(ctx, 5), GPR_U32(ctx, 6)))
                return false;
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // Luma 16-pixel motion compensation (_rix_<Avg><Hx><Hy>, 0x39F0E8..0x39FBA0).
        template <bool Avg, bool Hx, bool Hy>
        bool fast_rix_altivec_desc(uint8_t *rdram, PS2Runtime *runtime, uint32_t descAddr)
        {
            const uint8_t *param = resolveFastGuestRange(rdram, runtime, descAddr, 28u);
            if (__builtin_expect(param == nullptr, 0))
                return false;
            const uint32_t dstAddr  = ::ps3::le_load_u32(param + 0x00u);
            const uint32_t shift    = ::ps3::le_load_u32(param + 0x04u) & 0xFu;
            const int32_t  h0       = static_cast<int32_t>(::ps3::le_load_u32(param + 0x08u));
            const int32_t  h1       = static_cast<int32_t>(::ps3::le_load_u32(param + 0x0Cu));
            const uint32_t stride   = ::ps3::le_load_u32(param + 0x10u);
            const uint32_t srcLAddr = ::ps3::le_load_u32(param + 0x14u);
            const uint32_t srcRAddr = ::ps3::le_load_u32(param + 0x18u);

            if (__builtin_expect((!Hy && h0 <= 0) || h0 < 0 || h1 < 0 || (h0 + h1) > 16 ||
                                 stride == 0u || stride > 512u ||
                                 ((dstAddr | srcLAddr | srcRAddr | stride) & 0xFu) != 0u, 0))
            {
                return false;
            }

            const uint32_t totalRows = static_cast<uint32_t>(h0 + h1);
            const uint32_t dstStride = stride << 1u;
            const uint32_t dstSpan   = (totalRows > 0u) ? ((totalRows - 1u) * dstStride + 32u) : 0u;
            const uint32_t srcSpan   = static_cast<uint32_t>(h0) * stride +
                                       (h1 > 0 ? (0x80u + static_cast<uint32_t>(h1) * stride) : 0u) + 16u;
            uint8_t *dst = (dstSpan > 0u) ? resolveFastGuestRange(rdram, runtime, dstAddr, dstSpan) : nullptr;
            const uint8_t *srcL = resolveFastGuestRange(rdram, runtime, srcLAddr, srcSpan);
            const uint8_t *srcR = resolveFastGuestRange(rdram, runtime, srcRAddr, srcSpan);
            if (__builtin_expect((dstSpan > 0u && dst == nullptr) || srcL == nullptr || srcR == nullptr, 0))
                return false;

            const __vector unsigned char perm0  = kMpegShiftPerm[shift];
            const __vector unsigned char perm1  = kMpegShiftPerm[shift + 1u];
            const __vector unsigned char perm16 = kMpegPerm16;
            const __vector unsigned char vzero8 = vec_splat_u8(0);
            const __vector unsigned short v1u16 = vec_splat_u16(1);
            const __vector unsigned short v2u16 = vec_splat_u16(2);

            auto storeRow = [&](uint8_t *d, __vector unsigned short pLo, __vector unsigned short pHi) noexcept {
                if constexpr (Avg)
                {
                    const __vector unsigned char d0r = vec_ld(0, d);
                    const __vector unsigned char d1r = vec_ld(16, d);
                    const __vector unsigned short d0 = reinterpret_cast<__vector unsigned short>(vec_perm(d0r, d0r, perm16));
                    const __vector unsigned short d1 = reinterpret_cast<__vector unsigned short>(vec_perm(d1r, d1r, perm16));
                    pLo = vec_avg(d0, pLo);
                    pHi = vec_avg(d1, pHi);
                }
                const __vector unsigned char o0 = reinterpret_cast<__vector unsigned char>(pLo);
                const __vector unsigned char o1 = reinterpret_cast<__vector unsigned char>(pHi);
                vec_st(vec_perm(o0, o0, perm16), 0, d);
                vec_st(vec_perm(o1, o1, perm16), 16, d);
            };

            if constexpr (!Hy)
            {
                auto runPass = [&](int32_t rows) noexcept {
                    for (int32_t r = 0; r < rows; ++r)
                    {
                        const __vector unsigned char vl = vec_ld(0, srcL);
                        const __vector unsigned char vr = vec_ld(0, srcR);
                        __vector unsigned char b = vec_perm(vl, vr, perm0);
                        if constexpr (Hx)
                            b = vec_avg(b, vec_perm(vl, vr, perm1));
                        const __vector unsigned short pLo = reinterpret_cast<__vector unsigned short>(vec_mergeh(vzero8, b));
                        const __vector unsigned short pHi = reinterpret_cast<__vector unsigned short>(vec_mergel(vzero8, b));
                        storeRow(dst, pLo, pHi);
                        srcL += stride;
                        srcR += stride;
                        dst += dstStride;
                    }
                };
                runPass(h0);
                if (h1 > 0)
                {
                    srcL += 0x80u;
                    srcR += 0x80u;
                    runPass(h1);
                }
            }
            else if constexpr (!Hx)
            {
                __vector unsigned char prev = vec_perm(vec_ld(0, srcL), vec_ld(0, srcR), perm0);
                auto runPass = [&](int32_t rows) noexcept {
                    for (int32_t r = 0; r < rows; ++r)
                    {
                        srcL += stride;
                        srcR += stride;
                        const __vector unsigned char cur = vec_perm(vec_ld(0, srcL), vec_ld(0, srcR), perm0);
                        const __vector unsigned char avg8 = vec_avg(prev, cur);
                        prev = cur;
                        const __vector unsigned short pLo = reinterpret_cast<__vector unsigned short>(vec_mergeh(vzero8, avg8));
                        const __vector unsigned short pHi = reinterpret_cast<__vector unsigned short>(vec_mergel(vzero8, avg8));
                        storeRow(dst, pLo, pHi);
                        dst += dstStride;
                    }
                };
                runPass(h0);
                if (h1 > 0)
                {
                    srcL += 0x80u;
                    srcR += 0x80u;
                    runPass(h1);
                }
            }
            else // Hx && Hy
            {
                auto loadSum = [&](const uint8_t *l, const uint8_t *r,
                                   __vector unsigned short &sLo, __vector unsigned short &sHi) noexcept {
                    const __vector unsigned char vl = vec_ld(0, l);
                    const __vector unsigned char vr = vec_ld(0, r);
                    const __vector unsigned char b0 = vec_perm(vl, vr, perm0);
                    const __vector unsigned char b1 = vec_perm(vl, vr, perm1);
                    sLo = vec_add(reinterpret_cast<__vector unsigned short>(vec_mergeh(vzero8, b0)),
                                  reinterpret_cast<__vector unsigned short>(vec_mergeh(vzero8, b1)));
                    sHi = vec_add(reinterpret_cast<__vector unsigned short>(vec_mergel(vzero8, b0)),
                                  reinterpret_cast<__vector unsigned short>(vec_mergel(vzero8, b1)));
                };
                __vector unsigned short prevLo, prevHi;
                loadSum(srcL, srcR, prevLo, prevHi);
                // Sony libmpeg _rix_111 quirk: row 0 uses +2 rounding, rows >= 1 use +1 ($t9 overwritten).
                __vector unsigned short rnd = v2u16;
                auto runPass = [&](int32_t rows) noexcept {
                    for (int32_t r = 0; r < rows; ++r)
                    {
                        srcL += stride;
                        srcR += stride;
                        __vector unsigned short curLo, curHi;
                        loadSum(srcL, srcR, curLo, curHi);
                        const __vector unsigned short pLo = vec_sr(vec_add(vec_add(prevLo, curLo), rnd), v2u16);
                        const __vector unsigned short pHi = vec_sr(vec_add(vec_add(prevHi, curHi), rnd), v2u16);
                        prevLo = curLo;
                        prevHi = curHi;
                        if constexpr (Avg)
                            rnd = v1u16;
                        storeRow(dst, pLo, pHi);
                        dst += dstStride;
                    }
                };
                runPass(h0);
                if (h1 > 0)
                {
                    srcL += 0x80u;
                    srcR += 0x80u;
                    runPass(h1);
                }
            }

            return true;
        }

        template <bool Avg, bool Hx, bool Hy>
        bool fast_rix_altivec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            if (!fast_rix_altivec_desc<Avg, Hx, Hy>(rdram, runtime, GPR_U32(ctx, 4)))
                return false;
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // Chroma 8-pixel 2-plane motion compensation (_ri0_<Avg><Hx><Hy>, 0x39F160..0x39FCC0).
        template <bool Avg, bool Hx, bool Hy>
        bool fast_ri0_altivec_desc(uint8_t *rdram, PS2Runtime *runtime, uint32_t descAddr)
        {
            const uint8_t *param = resolveFastGuestRange(rdram, runtime, descAddr, 28u);
            if (__builtin_expect(param == nullptr, 0))
                return false;
            const uint32_t dstAddr  = ::ps3::le_load_u32(param + 0x00u);
            const uint32_t shift    = ::ps3::le_load_u32(param + 0x04u) & 0xFu;
            const int32_t  h0       = static_cast<int32_t>(::ps3::le_load_u32(param + 0x08u));
            const int32_t  h1       = static_cast<int32_t>(::ps3::le_load_u32(param + 0x0Cu));
            const uint32_t stride   = ::ps3::le_load_u32(param + 0x10u);
            const uint32_t srcLAddr = ::ps3::le_load_u32(param + 0x14u);
            const uint32_t srcRAddr = ::ps3::le_load_u32(param + 0x18u);

            if (__builtin_expect((!Hy && h0 <= 0) || h0 < 0 || h1 < 0 || (h0 + h1) > 8 ||
                                 stride == 0u || stride > 512u ||
                                 (dstAddr & 0xFu) != 0u || ((srcLAddr | srcRAddr | stride) & 7u) != 0u, 0))
            {
                return false;
            }

            const uint32_t totalRows = static_cast<uint32_t>(h0 + h1);
            const uint32_t dstStride = stride << 1u;
            const uint32_t dstSpan   = (totalRows > 0u) ? (0x80u + (totalRows - 1u) * dstStride + 16u) : 0u;
            const uint32_t srcSpan   = 0x40u + static_cast<uint32_t>(h0) * stride +
                                       (h1 > 0 ? (0x140u + static_cast<uint32_t>(h1) * stride) : 0u) + 8u;
            uint8_t *dst0 = (dstSpan > 0u) ? resolveFastGuestRange(rdram, runtime, dstAddr, dstSpan) : nullptr;
            const uint8_t *srcL0 = resolveFastGuestRange(rdram, runtime, srcLAddr, srcSpan);
            const uint8_t *srcR0 = resolveFastGuestRange(rdram, runtime, srcRAddr, srcSpan);
            if (__builtin_expect((dstSpan > 0u && dst0 == nullptr) || srcL0 == nullptr || srcR0 == nullptr, 0))
                return false;

            const __vector unsigned char perm0  = kMpegShiftPerm[shift];
            const __vector unsigned char perm1  = kMpegShiftPerm[shift + 1u];
            const __vector unsigned char perm16 = kMpegPerm16;
            const __vector unsigned char vzero8 = vec_splat_u8(0);
            const __vector unsigned short v2u16 = vec_splat_u16(2);

            auto loadRow16 = [&](const uint8_t *l, const uint8_t *r) noexcept -> __vector unsigned char {
                const uint32_t key = ((reinterpret_cast<uintptr_t>(l) & 8u) >> 2u) |
                                     ((reinterpret_cast<uintptr_t>(r) & 8u) >> 3u);
                return vec_perm(vec_ld(0, l), vec_ld(0, r), kMpegJoin8Perm[key]);
            };
            auto storeRow = [&](uint8_t *d, __vector unsigned short p) noexcept {
                if constexpr (Avg)
                {
                    const __vector unsigned char dr = vec_ld(0, d);
                    const __vector unsigned short dv = reinterpret_cast<__vector unsigned short>(vec_perm(dr, dr, perm16));
                    p = vec_avg(dv, p);
                }
                const __vector unsigned char o = reinterpret_cast<__vector unsigned char>(p);
                vec_st(vec_perm(o, o, perm16), 0, d);
            };

            for (uint32_t plane = 0u; plane < 2u; ++plane)
            {
                uint8_t *dst = dst0 + (plane ? 0x80u : 0u);
                const uint8_t *srcL = srcL0 + (plane ? 0x40u : 0u);
                const uint8_t *srcR = srcR0 + (plane ? 0x40u : 0u);

                if constexpr (!Hy)
                {
                    auto runPass = [&](int32_t rows) noexcept {
                        for (int32_t r = 0; r < rows; ++r)
                        {
                            const __vector unsigned char row = loadRow16(srcL, srcR);
                            __vector unsigned char b = vec_perm(row, row, perm0);
                            if constexpr (Hx)
                                b = vec_avg(b, vec_perm(row, row, perm1));
                            storeRow(dst, reinterpret_cast<__vector unsigned short>(vec_mergeh(vzero8, b)));
                            srcL += stride;
                            srcR += stride;
                            dst += dstStride;
                        }
                    };
                    runPass(h0);
                    if (h1 > 0)
                    {
                        srcL += 0x140u;
                        srcR += 0x140u;
                        runPass(h1);
                    }
                }
                else if constexpr (!Hx)
                {
                    __vector unsigned char r0 = loadRow16(srcL, srcR);
                    __vector unsigned char prev = vec_perm(r0, r0, perm0);
                    auto runPass = [&](int32_t rows) noexcept {
                        for (int32_t r = 0; r < rows; ++r)
                        {
                            srcL += stride;
                            srcR += stride;
                            const __vector unsigned char row = loadRow16(srcL, srcR);
                            const __vector unsigned char cur = vec_perm(row, row, perm0);
                            const __vector unsigned char avg8 = vec_avg(prev, cur);
                            prev = cur;
                            storeRow(dst, reinterpret_cast<__vector unsigned short>(vec_mergeh(vzero8, avg8)));
                            dst += dstStride;
                        }
                    };
                    runPass(h0);
                    if (h1 > 0)
                    {
                        srcL += 0x140u;
                        srcR += 0x140u;
                        runPass(h1);
                    }
                }
                else // Hx && Hy (_ri0_011 and _ri0_111 keep +2 rounding for all rows)
                {
                    auto loadSum = [&](const uint8_t *l, const uint8_t *r) noexcept -> __vector unsigned short {
                        const __vector unsigned char row = loadRow16(l, r);
                        const __vector unsigned char b0 = vec_perm(row, row, perm0);
                        const __vector unsigned char b1 = vec_perm(row, row, perm1);
                        return vec_add(reinterpret_cast<__vector unsigned short>(vec_mergeh(vzero8, b0)),
                                       reinterpret_cast<__vector unsigned short>(vec_mergeh(vzero8, b1)));
                    };
                    __vector unsigned short prev = loadSum(srcL, srcR);
                    auto runPass = [&](int32_t rows) noexcept {
                        for (int32_t r = 0; r < rows; ++r)
                        {
                            srcL += stride;
                            srcR += stride;
                            const __vector unsigned short cur = loadSum(srcL, srcR);
                            const __vector unsigned short p = vec_sr(vec_add(vec_add(prev, cur), v2u16), v2u16);
                            prev = cur;
                            storeRow(dst, p);
                            dst += dstStride;
                        }
                    };
                    runPass(h0);
                    if (h1 > 0)
                    {
                        srcL += 0x140u;
                        srcR += 0x140u;
                        runPass(h1);
                    }
                }
            }

            return true;
        }

        template <bool Avg, bool Hx, bool Hy>
        bool fast_ri0_altivec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            if (!fast_ri0_altivec_desc<Avg, Hx, Hy>(rdram, runtime, GPR_U32(ctx, 4)))
                return false;
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        bool fast_run_rix_by_addr(uint32_t fnAddr, uint8_t *rdram, PS2Runtime *runtime, uint32_t descAddr)
        {
            switch (fnAddr)
            {
            case 0x0039F0E8u: return fast_rix_altivec_desc<false, false, false>(rdram, runtime, descAddr);
            case 0x0039F1F8u: return fast_rix_altivec_desc<false, false, true >(rdram, runtime, descAddr);
            case 0x0039F380u: return fast_rix_altivec_desc<false, true,  false>(rdram, runtime, descAddr);
            case 0x0039F4E8u: return fast_rix_altivec_desc<false, true,  true >(rdram, runtime, descAddr);
            case 0x0039F6E0u: return fast_rix_altivec_desc<true,  false, false>(rdram, runtime, descAddr);
            case 0x0039F830u: return fast_rix_altivec_desc<true,  false, true >(rdram, runtime, descAddr);
            case 0x0039F9F8u: return fast_rix_altivec_desc<true,  true,  false>(rdram, runtime, descAddr);
            case 0x0039FBA0u: return fast_rix_altivec_desc<true,  true,  true >(rdram, runtime, descAddr);
            default:          return false;
            }
        }

        bool fast_run_ri0_by_addr(uint32_t fnAddr, uint8_t *rdram, PS2Runtime *runtime, uint32_t descAddr)
        {
            switch (fnAddr)
            {
            case 0x0039F160u: return fast_ri0_altivec_desc<false, false, false>(rdram, runtime, descAddr);
            case 0x0039F2B0u: return fast_ri0_altivec_desc<false, false, true >(rdram, runtime, descAddr);
            case 0x0039F430u: return fast_ri0_altivec_desc<false, true,  false>(rdram, runtime, descAddr);
            case 0x0039F5E0u: return fast_ri0_altivec_desc<false, true,  true >(rdram, runtime, descAddr);
            case 0x0039F780u: return fast_ri0_altivec_desc<true,  false, false>(rdram, runtime, descAddr);
            case 0x0039F910u: return fast_ri0_altivec_desc<true,  false, true >(rdram, runtime, descAddr);
            case 0x0039FAD0u: return fast_ri0_altivec_desc<true,  true,  false>(rdram, runtime, descAddr);
            case 0x0039FCC0u: return fast_ri0_altivec_desc<true,  true,  true >(rdram, runtime, descAddr);
            default:          return false;
            }
        }
#else
        bool fast_func_001F8AD8(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
        bool fast_func_00319848(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
#endif // defined(__ALTIVEC__) && PS2X_BIG_ENDIAN

        // ---- Pass 14 CRI ADX Audio Decoders & Clean Leaf / Fast-Path HLEs ---

        static inline __attribute__((always_inline)) int32_t adxClamp16(int32_t v) noexcept
        {
            if (__builtin_expect(static_cast<uint32_t>(v) + 32768u > 65535u, 0))
                return (v > 32767) ? 32767 : -32768;
            return v;
        }

        // 0x3424A8: ADX_DecodeSte4AsSte(src, nblk, outL, histL, outR, histR, coef1, coef2, [sp+0]=keyPtr, [sp+8]=keyMul, [sp+16]=keyAdd)
        bool fast_ADX_DecodeSte4AsSte(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t srcAddr   = GPR_U32(ctx, 4);
            const int32_t  nblk      = GPR_S32(ctx, 5);
            const uint32_t outLAddr  = GPR_U32(ctx, 6);
            const uint32_t histLAddr = GPR_U32(ctx, 7);
            const uint32_t outRAddr  = GPR_U32(ctx, 8);
            const uint32_t histRAddr = GPR_U32(ctx, 9);
            const int32_t  coef1     = static_cast<int16_t>(GPR_U32(ctx, 10));
            const int32_t  coef2     = static_cast<int16_t>(GPR_U32(ctx, 11));
            const uint32_t spAddr    = GPR_U32(ctx, 29);

            const uint8_t *spPtr = resolveFastGuestRange(rdram, runtime, spAddr, 20u);
            uint8_t *histL = resolveFastGuestRange(rdram, runtime, histLAddr, 4u);
            uint8_t *histR = resolveFastGuestRange(rdram, runtime, histRAddr, 4u);
            if (__builtin_expect(spPtr == nullptr || histL == nullptr || histR == nullptr, 0))
                return false;

            const int32_t pairs = nblk / 2;
            if (__builtin_expect(pairs <= 0, 0))
            {
                SET_GPR_S32(ctx, 2, nblk);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            if (__builtin_expect(pairs > 65536, 0))
                return false;

            const uint32_t keyAddr = ::ps3::le_load_u32(spPtr + 0u);
            const int32_t  keyMul  = static_cast<int16_t>(::ps3::le_load_u16(spPtr + 8u));
            const int32_t  keyAdd  = static_cast<int16_t>(::ps3::le_load_u16(spPtr + 16u));

            const uint32_t pairsU = static_cast<uint32_t>(pairs);
            const uint8_t *src = resolveFastGuestRange(rdram, runtime, srcAddr, pairsU * 36u);
            uint8_t *outL      = resolveFastGuestRange(rdram, runtime, outLAddr, pairsU * 64u);
            uint8_t *outR      = resolveFastGuestRange(rdram, runtime, outRAddr, pairsU * 64u);
            uint8_t *keyPtr    = resolveFastGuestRange(rdram, runtime, keyAddr, 2u);
            if (__builtin_expect(src == nullptr || outL == nullptr || outR == nullptr || keyPtr == nullptr, 0))
                return false;

            int32_t s1L = static_cast<int16_t>(::ps3::le_load_u16(histL + 0u));
            int32_t s2L = static_cast<int16_t>(::ps3::le_load_u16(histL + 2u));
            int32_t s1R = static_cast<int16_t>(::ps3::le_load_u16(histR + 0u));
            int32_t s2R = static_cast<int16_t>(::ps3::le_load_u16(histR + 2u));

            for (int32_t p = 0; p < pairs; ++p)
            {
                const uint16_t hdrL = static_cast<uint16_t>((static_cast<uint32_t>(src[0]) << 8u) | src[1]);
                if (__builtin_expect((hdrL & 0x8000u) != 0u, 0))
                {
                    SET_GPR_S32(ctx, 2, p << 1);
                    ctx->pc = GPR_U32(ctx, 31);
                    return true;
                }
                uint16_t key = ::ps3::le_load_u16(keyPtr);
                const int32_t scaleL = static_cast<int32_t>((hdrL ^ key) & 0x1FFFu) + 1;
                key = static_cast<uint16_t>((static_cast<int32_t>(key) * keyMul + keyAdd) & 0x7FFF);
                ::ps3::le_store_u16(keyPtr, key);

                const uint16_t hdrR = static_cast<uint16_t>((static_cast<uint32_t>(src[18]) << 8u) | src[19]);
                if (__builtin_expect((hdrR & 0x8000u) != 0u, 0))
                {
                    SET_GPR_S32(ctx, 2, p << 1);
                    ctx->pc = GPR_U32(ctx, 31);
                    return true;
                }
                const int32_t scaleR = static_cast<int32_t>((hdrR ^ key) & 0x1FFFu) + 1;
                key = static_cast<uint16_t>((static_cast<int32_t>(key) * keyMul + keyAdd) & 0x7FFF);
                ::ps3::le_store_u16(keyPtr, key);

                const uint8_t *blkL = src + 2u;
                const uint8_t *blkR = src + 20u;
                for (int i = 0; i < 16; ++i)
                {
                    const uint8_t bL = blkL[i];
                    const uint8_t bR = blkR[i];

                    const int32_t nL0 = static_cast<int32_t>(static_cast<int8_t>(bL)) >> 4;
                    const int32_t predL0 = (coef1 * s1L + coef2 * s2L) >> 12;
                    s2L = s1L;
                    s1L = adxClamp16(predL0 + nL0 * scaleL);
                    ::ps3::le_store_u16(outL + 0u, static_cast<uint16_t>(s1L));

                    const int32_t nR0 = static_cast<int32_t>(static_cast<int8_t>(bR)) >> 4;
                    const int32_t predR0 = (coef1 * s1R + coef2 * s2R) >> 12;
                    s2R = s1R;
                    s1R = adxClamp16(predR0 + nR0 * scaleR);
                    ::ps3::le_store_u16(outR + 0u, static_cast<uint16_t>(s1R));

                    const int32_t nL1 = static_cast<int32_t>(static_cast<int8_t>(bL << 4u)) >> 4;
                    const int32_t predL1 = (coef1 * s1L + coef2 * s2L) >> 12;
                    s2L = s1L;
                    s1L = adxClamp16(predL1 + nL1 * scaleL);
                    ::ps3::le_store_u16(outL + 2u, static_cast<uint16_t>(s1L));

                    const int32_t nR1 = static_cast<int32_t>(static_cast<int8_t>(bR << 4u)) >> 4;
                    const int32_t predR1 = (coef1 * s1R + coef2 * s2R) >> 12;
                    s2R = s1R;
                    s1R = adxClamp16(predR1 + nR1 * scaleR);
                    ::ps3::le_store_u16(outR + 2u, static_cast<uint16_t>(s1R));

                    outL += 4u;
                    outR += 4u;
                }
                src += 36u;
            }

            ::ps3::le_store_u16(histL + 0u, static_cast<uint16_t>(s1L));
            ::ps3::le_store_u16(histL + 2u, static_cast<uint16_t>(s2L));
            ::ps3::le_store_u16(histR + 0u, static_cast<uint16_t>(s1R));
            ::ps3::le_store_u16(histR + 2u, static_cast<uint16_t>(s2R));
            SET_GPR_S32(ctx, 2, nblk);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x341F00: ADX_DecodeMono4(src, nblk, out, hist, coef1, coef2, keyPtr, keyMul, [sp+0]=keyAdd)
        bool fast_ADX_DecodeMono4(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t srcAddr  = GPR_U32(ctx, 4);
            const int32_t  nblk     = GPR_S32(ctx, 5);
            const uint32_t outAddr  = GPR_U32(ctx, 6);
            const uint32_t histAddr = GPR_U32(ctx, 7);
            const int32_t  coef1    = static_cast<int16_t>(GPR_U32(ctx, 8));
            const int32_t  coef2    = static_cast<int16_t>(GPR_U32(ctx, 9));
            const uint32_t keyAddr  = GPR_U32(ctx, 10);
            const int32_t  keyMul   = static_cast<int16_t>(GPR_U32(ctx, 11));
            const uint32_t spAddr   = GPR_U32(ctx, 29);

            const uint8_t *spPtr = resolveFastGuestRange(rdram, runtime, spAddr, 4u);
            uint8_t *hist = resolveFastGuestRange(rdram, runtime, histAddr, 4u);
            if (__builtin_expect(spPtr == nullptr || hist == nullptr, 0))
                return false;

            if (__builtin_expect(nblk <= 0, 0))
            {
                SET_GPR_S32(ctx, 2, nblk);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            if (__builtin_expect(nblk > 131072, 0))
                return false;

            const int32_t  keyAdd = static_cast<int16_t>(::ps3::le_load_u16(spPtr + 0u));
            const uint32_t nblkU  = static_cast<uint32_t>(nblk);
            const uint8_t *src    = resolveFastGuestRange(rdram, runtime, srcAddr, nblkU * 18u);
            uint8_t *out          = resolveFastGuestRange(rdram, runtime, outAddr, nblkU * 64u);
            uint8_t *keyPtr       = resolveFastGuestRange(rdram, runtime, keyAddr, 2u);
            if (__builtin_expect(src == nullptr || out == nullptr || keyPtr == nullptr, 0))
                return false;

            int32_t s1 = static_cast<int16_t>(::ps3::le_load_u16(hist + 0u));
            int32_t s2 = static_cast<int16_t>(::ps3::le_load_u16(hist + 2u));

            for (int32_t blk = 0; blk < nblk; ++blk)
            {
                const uint16_t hdr = static_cast<uint16_t>((static_cast<uint32_t>(src[0]) << 8u) | src[1]);
                if (__builtin_expect((hdr & 0x8000u) != 0u, 0))
                {
                    SET_GPR_S32(ctx, 2, blk);
                    ctx->pc = GPR_U32(ctx, 31);
                    return true;
                }
                uint16_t key = ::ps3::le_load_u16(keyPtr);
                const int32_t scale = static_cast<int32_t>((hdr ^ key) & 0x1FFFu) + 1;
                key = static_cast<uint16_t>((static_cast<int32_t>(key) * keyMul + keyAdd) & 0x7FFF);
                ::ps3::le_store_u16(keyPtr, key);

                const uint8_t *nib = src + 2u;
                for (int i = 0; i < 16; ++i)
                {
                    const uint8_t b = nib[i];

                    const int32_t n0 = static_cast<int32_t>(static_cast<int8_t>(b)) >> 4;
                    const int32_t pred0 = (coef1 * s1 + coef2 * s2) >> 12;
                    s2 = s1;
                    s1 = adxClamp16(pred0 + n0 * scale);
                    ::ps3::le_store_u16(out + 0u, static_cast<uint16_t>(s1));

                    const int32_t n1 = static_cast<int32_t>(static_cast<int8_t>(b << 4u)) >> 4;
                    const int32_t pred1 = (coef1 * s1 + coef2 * s2) >> 12;
                    s2 = s1;
                    s1 = adxClamp16(pred1 + n1 * scale);
                    ::ps3::le_store_u16(out + 2u, static_cast<uint16_t>(s1));

                    out += 4u;
                }
                src += 18u;
            }

            ::ps3::le_store_u16(hist + 0u, static_cast<uint16_t>(s1));
            ::ps3::le_store_u16(hist + 2u, static_cast<uint16_t>(s2));
            SET_GPR_S32(ctx, 2, nblk);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x3420E0: ADX_DecodeSte4AsMono(src, nblk, outL, histL, outR, histR, coef1, coef2, [sp+0]=keyPtr, [sp+8]=keyMul, [sp+16]=keyAdd)
        // Decodes stereo L+R blocks and writes clamp16(((L + R) * 7) / 10) to both outR and outL.
        bool fast_ADX_DecodeSte4AsMono(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t srcAddr   = GPR_U32(ctx, 4);
            const int32_t  nblk      = GPR_S32(ctx, 5);
            const uint32_t outLAddr  = GPR_U32(ctx, 6);
            const uint32_t histLAddr = GPR_U32(ctx, 7);
            const uint32_t outRAddr  = GPR_U32(ctx, 8);
            const uint32_t histRAddr = GPR_U32(ctx, 9);
            const int32_t  coef1     = static_cast<int16_t>(GPR_U32(ctx, 10));
            const int32_t  coef2     = static_cast<int16_t>(GPR_U32(ctx, 11));
            const uint32_t spAddr    = GPR_U32(ctx, 29);

            const uint8_t *spPtr = resolveFastGuestRange(rdram, runtime, spAddr, 20u);
            uint8_t *histL = resolveFastGuestRange(rdram, runtime, histLAddr, 4u);
            uint8_t *histR = resolveFastGuestRange(rdram, runtime, histRAddr, 4u);
            if (__builtin_expect(spPtr == nullptr || histL == nullptr || histR == nullptr, 0))
                return false;

            const int32_t pairs = nblk / 2;
            if (__builtin_expect(pairs <= 0, 0))
            {
                SET_GPR_S32(ctx, 2, nblk);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            if (__builtin_expect(pairs > 65536, 0))
                return false;

            const uint32_t keyAddr = ::ps3::le_load_u32(spPtr + 0u);
            const int32_t  keyMul  = static_cast<int16_t>(::ps3::le_load_u16(spPtr + 8u));
            const int32_t  keyAdd  = static_cast<int16_t>(::ps3::le_load_u16(spPtr + 16u));

            const uint32_t pairsU = static_cast<uint32_t>(pairs);
            const uint8_t *src = resolveFastGuestRange(rdram, runtime, srcAddr, pairsU * 36u);
            uint8_t *outL      = resolveFastGuestRange(rdram, runtime, outLAddr, pairsU * 64u);
            uint8_t *outR      = resolveFastGuestRange(rdram, runtime, outRAddr, pairsU * 64u);
            uint8_t *keyPtr    = resolveFastGuestRange(rdram, runtime, keyAddr, 2u);
            if (__builtin_expect(src == nullptr || outL == nullptr || outR == nullptr || keyPtr == nullptr, 0))
                return false;

            int32_t s1L = static_cast<int16_t>(::ps3::le_load_u16(histL + 0u));
            int32_t s2L = static_cast<int16_t>(::ps3::le_load_u16(histL + 2u));
            int32_t s1R = static_cast<int16_t>(::ps3::le_load_u16(histR + 0u));
            int32_t s2R = static_cast<int16_t>(::ps3::le_load_u16(histR + 2u));

            for (int32_t p = 0; p < pairs; ++p)
            {
                const uint16_t hdrL = static_cast<uint16_t>((static_cast<uint32_t>(src[0]) << 8u) | src[1]);
                if (__builtin_expect((hdrL & 0x8000u) != 0u, 0))
                {
                    SET_GPR_S32(ctx, 2, p << 1);
                    ctx->pc = GPR_U32(ctx, 31);
                    return true;
                }
                uint16_t key = ::ps3::le_load_u16(keyPtr);
                const int32_t scaleL = static_cast<int32_t>((hdrL ^ key) & 0x1FFFu) + 1;
                key = static_cast<uint16_t>((static_cast<int32_t>(key) * keyMul + keyAdd) & 0x7FFF);
                ::ps3::le_store_u16(keyPtr, key);

                const uint16_t hdrR = static_cast<uint16_t>((static_cast<uint32_t>(src[18]) << 8u) | src[19]);
                if (__builtin_expect((hdrR & 0x8000u) != 0u, 0))
                {
                    SET_GPR_S32(ctx, 2, p << 1);
                    ctx->pc = GPR_U32(ctx, 31);
                    return true;
                }
                const int32_t scaleR = static_cast<int32_t>((hdrR ^ key) & 0x1FFFu) + 1;
                key = static_cast<uint16_t>((static_cast<int32_t>(key) * keyMul + keyAdd) & 0x7FFF);
                ::ps3::le_store_u16(keyPtr, key);

                const uint8_t *blkL = src + 2u;
                const uint8_t *blkR = src + 20u;
                for (int i = 0; i < 16; ++i)
                {
                    const uint8_t bL = blkL[i];
                    const uint8_t bR = blkR[i];

                    const int32_t nL0 = static_cast<int32_t>(static_cast<int8_t>(bL)) >> 4;
                    const int32_t predL0 = (coef1 * s1L + coef2 * s2L) >> 12;
                    s2L = s1L;
                    s1L = adxClamp16(predL0 + nL0 * scaleL);

                    const int32_t nR0 = static_cast<int32_t>(static_cast<int8_t>(bR)) >> 4;
                    const int32_t predR0 = (coef1 * s1R + coef2 * s2R) >> 12;
                    s2R = s1R;
                    s1R = adxClamp16(predR0 + nR0 * scaleR);

                    const uint16_t mix0 = static_cast<uint16_t>(adxClamp16(((s1L + s1R) * 7) / 10));
                    ::ps3::le_store_u16(outR + 0u, mix0);
                    ::ps3::le_store_u16(outL + 0u, mix0);

                    const int32_t nL1 = static_cast<int32_t>(static_cast<int8_t>(bL << 4u)) >> 4;
                    const int32_t predL1 = (coef1 * s1L + coef2 * s2L) >> 12;
                    s2L = s1L;
                    s1L = adxClamp16(predL1 + nL1 * scaleL);

                    const int32_t nR1 = static_cast<int32_t>(static_cast<int8_t>(bR << 4u)) >> 4;
                    const int32_t predR1 = (coef1 * s1R + coef2 * s2R) >> 12;
                    s2R = s1R;
                    s1R = adxClamp16(predR1 + nR1 * scaleR);

                    const uint16_t mix1 = static_cast<uint16_t>(adxClamp16(((s1L + s1R) * 7) / 10));
                    ::ps3::le_store_u16(outR + 2u, mix1);
                    ::ps3::le_store_u16(outL + 2u, mix1);

                    outL += 4u;
                    outR += 4u;
                }
                src += 36u;
            }

            ::ps3::le_store_u16(histL + 0u, static_cast<uint16_t>(s1L));
            ::ps3::le_store_u16(histL + 2u, static_cast<uint16_t>(s2L));
            ::ps3::le_store_u16(histR + 0u, static_cast<uint16_t>(s1R));
            ::ps3::le_store_u16(histR + 2u, static_cast<uint16_t>(s2R));
            SET_GPR_S32(ctx, 2, nblk);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x14FE78: Ordering Table DMA chain reset loop
        bool fast_func_0014FE78(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t a0 = GPR_U32(ctx, 4);
            uint8_t *ot = resolveFastGuestRange(rdram, runtime, a0, 0x24u);
            if (__builtin_expect(ot == nullptr, 0))
                return false;

            const uint32_t base = ::ps3::le_load_u32(ot + 0x00u);
            const uint32_t count = ::ps3::le_load_u32(ot + 0x20u);
            if (__builtin_expect(count == 0u || count > (PS2_RAM_SIZE >> 4u), 0))
                return false;

            const uint32_t curStart = base | 0x20000000u;
            const uint32_t totalBytes = count << 4u;
            uint8_t *entries = resolveFastGuestRange(rdram, runtime, curStart, totalBytes);
            if (__builtin_expect(entries == nullptr, 0))
                return false;

            // Guard against degenerate overlap with ot header (guest re-reads ot+0x20 each iter)
            const uintptr_t eBeg = reinterpret_cast<uintptr_t>(entries);
            const uintptr_t eEnd = eBeg + totalBytes;
            const uintptr_t oBeg = reinterpret_cast<uintptr_t>(ot);
            const uintptr_t oEnd = oBeg + 0x24u;
            if (__builtin_expect(eBeg < oEnd && oBeg < eEnd, 0))
                return false;

            uint32_t nextPhys = (curStart & 0x0FFFFFFFu) + 0x10u;
            uint8_t *p = entries;
#if defined(__ALTIVEC__) && PS2X_BIG_ENDIAN
            if (__builtin_expect((reinterpret_cast<uintptr_t>(p) & 15u) == 0u, 1))
            {
                const VuPerm sw = vu0Swap32Perm(rdram);
                VuVecU tag = VuVecU{0x20000000u, nextPhys, 0u, 0u};
                const VuVecU step = VuVecU{0u, 0x10u, 0u, 0u};
                for (uint32_t i = 0u; i + 1u < count; ++i, p += 16u)
                {
                    const __vector unsigned char raw = reinterpret_cast<__vector unsigned char>(tag);
                    vec_st(vec_perm(raw, raw, sw), 0, p);
                    tag = vec_add(tag, step);
                }
            }
            else
#endif
            {
                for (uint32_t i = 0u; i + 1u < count; ++i, p += 16u, nextPhys += 0x10u)
                {
                    ::ps3::le_store_u32(p + 0u, 0x20000000u);
                    ::ps3::le_store_u32(p + 4u, nextPhys);
                    ::ps3::le_store_u64(p + 8u, 0ull);
                }
            }

            // Final OT entry chains to end-tag at (a0 + 0x10)
            ::ps3::le_store_u32(p + 0u, 0x20000000u);
            ::ps3::le_store_u32(p + 4u, a0 + 0x10u);
            ::ps3::le_store_u64(p + 8u, 0ull);

            // DMA END tag at (a0 + 0x10)
            ::ps3::le_store_u32(ot + 0x10u, 0x70000000u);
            ::ps3::le_store_u32(ot + 0x14u, 0u);
            ::ps3::le_store_u64(ot + 0x18u, 0ull);

            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x151398: Texture cache backward linear scan (AltiVec 4-entry scan; returns 0 natively on full-table miss)
        bool fast_func_00151398(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t objAddr = GPR_U32(ctx, 4);
            const int64_t  keyS64  = GPR_S64(ctx, 5);
            const uint32_t keyU32  = static_cast<uint32_t>(keyS64);
            // Match MIPS 64-bit `beql $v0, $s3` where `$v0` is sign-extended 32-bit `lw`.
            if (__builtin_expect(keyS64 != static_cast<int64_t>(static_cast<int32_t>(keyU32)), 0))
                return false;

            const uint64_t mode = GPR_U64(ctx, 6);
            uint32_t minOff, startOff;
            if (mode == 2ull)
            {
                minOff = 0x3C9A0u;
                startOff = 0x3D2F0u;
            }
            else if (mode == 1ull)
            {
                minOff = 0x3D300u;
                startOff = 0x3DC50u;
            }
            else
            {
                minOff = 0x3C040u;
                startOff = 0x3C990u;
            }

            const uint32_t span = (startOff - minOff) + 16u;
            const uint8_t *minPtr = resolveFastGuestRange(rdram, runtime, objAddr + minOff, span);
            if (__builtin_expect(minPtr == nullptr, 0))
                return false;

            const uint8_t *startPtr = minPtr + (startOff - minOff);
            if (__builtin_expect((reinterpret_cast<uintptr_t>(startPtr) & 3u) == 0u, 1))
            {
                const uint32_t keyRaw = ::ps3::host_to_le32(keyU32);
                // Pass 27 + Pass 50: Per-viewport O(1) verified L1D slot-hint cache (eliminates
                // P1/P2 hint thrashing when viewports upload textures in different orders!) plus
                // mathematically exact 256-bit seen-key Bloom filter (eliminates double-scanning
                // the 150-entry table on every first-touch miss!).
                struct TexCacheSlotHint
                {
                    uint32_t objAddr;
                    uint32_t keyU32;
                    uint32_t mode;
                    uint32_t cachedOff;
                };
                static TexCacheSlotHint s_texSlotHints[2][512]{};
                struct TexMissBloom
                {
                    uint32_t objAddr;
                    uint32_t firstKeyRaw;
                    uint64_t bits[4];
                };
                static TexMissBloom s_texBloom[2][3]{};
                const uint32_t rslot   = ps3_coop_get_render_slot() & 1u;
                const uint32_t modeU32 = static_cast<uint32_t>(mode);
                const uint32_t modeIdx = (modeU32 == 2u) ? 2u : ((modeU32 == 1u) ? 1u : 0u);
                const uint32_t hMix    = ((keyU32 >> 4u) ^ (objAddr >> 4u) ^ (modeU32 << 6u)) * 2654435761u;
                const uint32_t hIdx    = hMix >> 23u;
                TexCacheSlotHint &hint = s_texSlotHints[rslot][hIdx];
                if (__builtin_expect(keyU32 != 0xFFFFFFFFu &&
                                         hint.objAddr == objAddr &&
                                         hint.keyU32 == keyU32 &&
                                         hint.mode == modeU32 &&
                                         hint.cachedOff >= minOff &&
                                         hint.cachedOff <= startOff,
                                     1))
                {
                    const uint8_t *hp = minPtr + (hint.cachedOff - minOff);
                    if (__builtin_expect(*reinterpret_cast<const uint32_t *>(hp) == keyRaw, 1))
                    {
                        SET_GPR_S32(ctx, 2, static_cast<int32_t>(::ps3::le_load_u32(hp + 12u)));
                        ctx->pc = GPR_U32(ctx, 31);
                        return true;
                    }
                }

                if (__builtin_expect(keyU32 != 0xFFFFFFFFu, 1))
                {
                    const uint32_t firstKeyRaw = *reinterpret_cast<const uint32_t *>(startPtr);
                    TexMissBloom &bl = s_texBloom[rslot][modeIdx];
                    const uint32_t b0 = (hMix >> 15u) & 255u;
                    const uint32_t b1 = ((hMix * 2246822519u) >> 24u) & 255u;
                    const uint64_t m0 = 1ull << (b0 & 63u);
                    const uint64_t m1 = 1ull << (b1 & 63u);
                    if (firstKeyRaw == 0xFFFFFFFFu)
                    {
                        // Table is provably empty after ResetFrame: reset bloom, mark incoming key,
                        // and hand straight to guest insert without scanning.
                        bl.objAddr     = objAddr;
                        bl.firstKeyRaw = keyRaw;
                        bl.bits[0] = bl.bits[1] = bl.bits[2] = bl.bits[3] = 0ull;
                        bl.bits[b0 >> 6u] |= m0;
                        bl.bits[b1 >> 6u] |= m1;
                        return false;
                    }
                    if (bl.objAddr != objAddr || bl.firstKeyRaw != firstKeyRaw)
                    {
                        // Table's first slot changed outside this bloom epoch: fall back conservatively
                        // to full scan (zero possibility of false negatives!).
                        bl.objAddr     = objAddr;
                        bl.firstKeyRaw = firstKeyRaw;
                        bl.bits[0] = bl.bits[1] = bl.bits[2] = bl.bits[3] = ~0ull;
                    }
                    else if (((bl.bits[b0 >> 6u] & m0) == 0ull) || ((bl.bits[b1 >> 6u] & m1) == 0ull))
                    {
                        // Definitely not inserted since table was empty: avoid scanning twice on miss!
                        bl.bits[b0 >> 6u] |= m0;
                        bl.bits[b1 >> 6u] |= m1;
                        return false;
                    }
                }

                const uint8_t *p = startPtr;
                // 4-entry unrolled scan with 1 combined branch per 4 entries (4x fewer branches on PPU).
                while (p >= minPtr + 48u)
                {
                    __builtin_prefetch(p - 256, 0, 0);
                    const uint32_t w0 = *reinterpret_cast<const uint32_t *>(p);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t *>(p - 16u);
                    const uint32_t w2 = *reinterpret_cast<const uint32_t *>(p - 32u);
                    const uint32_t w3 = *reinterpret_cast<const uint32_t *>(p - 48u);
                    const bool hitAny = (w0 == keyRaw) | (w0 == 0xFFFFFFFFu) |
                                        (w1 == keyRaw) | (w1 == 0xFFFFFFFFu) |
                                        (w2 == keyRaw) | (w2 == 0xFFFFFFFFu) |
                                        (w3 == keyRaw) | (w3 == 0xFFFFFFFFu);
                    if (__builtin_expect(hitAny, 0))
                        break;
                    p -= 64u;
                }
                for (; p >= minPtr; p -= 16u)
                {
                    const uint32_t w = *reinterpret_cast<const uint32_t *>(p);
                    if (w == 0xFFFFFFFFu)
                    {
                        if (p == minPtr)
                        {
                            // Table is completely full ($t0 == obj + minOff): return 0 natively without fallback.
                            SET_GPR_U64(ctx, 2, 0ull);
                            ctx->pc = GPR_U32(ctx, 31);
                            return true;
                        }
                        return false;
                    }
                    if (w == keyRaw)
                    {
                        hint.objAddr   = objAddr;
                        hint.keyU32    = keyU32;
                        hint.mode      = modeU32;
                        hint.cachedOff = minOff + static_cast<uint32_t>(p - minPtr);
                        SET_GPR_S32(ctx, 2, static_cast<int32_t>(::ps3::le_load_u32(p + 12u)));
                        ctx->pc = GPR_U32(ctx, 31);
                        return true;
                    }
                }
            }
            else
            {
                for (const uint8_t *p = startPtr; p >= minPtr; p -= 16u)
                {
                    const uint32_t w = ::ps3::le_load_u32(p);
                    if (w == 0xFFFFFFFFu)
                    {
                        if (p == minPtr)
                        {
                            SET_GPR_U64(ctx, 2, 0ull);
                            ctx->pc = GPR_U32(ctx, 31);
                            return true;
                        }
                        return false;
                    }
                    if (w == keyU32)
                    {
                        SET_GPR_S32(ctx, 2, static_cast<int32_t>(::ps3::le_load_u32(p + 12u)));
                        ctx->pc = GPR_U32(ctx, 31);
                        return true;
                    }
                }
            }
            return false;
        }

        // 0x2BEF60: cRoomSave::findEm(this, emId)
        bool fast_cRoomSave_findEm(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint64_t target64 = GPR_U64(ctx, 5);
            if (__builtin_expect(target64 == 0xFFull, 0))
            {
                SET_GPR_U64(ctx, 2, 0ull);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            const uint8_t *selfPtr = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 4u);
            if (__builtin_expect(selfPtr == nullptr, 0))
                return false;
            const uint32_t dataAddr = ::ps3::le_load_u32(selfPtr);
            const uint8_t *dataPtr = resolveFastGuestRange(rdram, runtime, dataAddr, 9u);
            if (__builtin_expect(dataPtr == nullptr, 0))
                return false;

            const uint32_t count = dataPtr[8u];
            if (count == 0u || target64 > 0xFFull)
            {
                SET_GPR_U64(ctx, 2, 0ull);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            const uint32_t baseAddr = dataAddr + 0x0Cu;
            const uint8_t *table = resolveFastGuestRange(rdram, runtime, baseAddr, count * 0x18u);
            if (__builtin_expect(table == nullptr, 0))
                return false;

            const uint8_t target = static_cast<uint8_t>(target64);
            for (uint32_t i = 0u; i < count; ++i)
            {
                if (table[i * 0x18u + 0x13u] == target)
                {
                    SET_GPR_S32(ctx, 2, static_cast<int32_t>(baseAddr + i * 0x18u));
                    ctx->pc = GPR_U32(ctx, 31);
                    return true;
                }
            }
            SET_GPR_U64(ctx, 2, 0ull);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // ---- Pass 15 CRI Sofdec & Sony libmpeg Portable Native HLEs ----

        static inline __attribute__((always_inline)) uint32_t mpvDelimCodeForByte(uint8_t code) noexcept
        {
            if (code == 0x00u) return 0x04u;
            if (code == 0x01u) return 0x03u;
            if (code <= 0xAFu) return 0x01u; // 0x02..0xAF
            switch (code)
            {
            case 0xB2u: return 0x20u;
            case 0xB3u: return 0x40u;
            case 0xB5u: return 0x10u;
            case 0xB7u: return 0x80u;
            case 0xB8u: return 0x08u;
            default:    return 0x00u;
            }
        }

        // 0x3691D8: MPV_CheckDelim(ptr) -> checks 4-byte BE start code 00 00 01 XX
        bool fast_MPV_CheckDelim(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint8_t *p = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 4u);
            if (__builtin_expect(p == nullptr, 0))
                return false;
            const uint32_t res = (p[0] == 0x00u && p[1] == 0x00u && p[2] == 0x01u)
                                     ? mpvDelimCodeForByte(p[3])
                                     : 0u;
            SET_GPR_S32(ctx, 2, static_cast<int32_t>(res));
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x369370: MPV_SearchDelim(buf, len, mask) -> fast memchr scan matching exact MIPS state machine
        bool fast_MPV_SearchDelim(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t bufAddr = GPR_U32(ctx, 4);
            const uint32_t len     = GPR_U32(ctx, 5);
            const uint32_t mask    = GPR_U32(ctx, 6);
            const uint32_t endAddr = bufAddr + len;
            // Match MIPS `addu $s2, $s1, $a1; sltu $v0, $s1, $s2` (unsigned 64-bit compare of sign-extended 32-bit addrs).
            const uint64_t s1u = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(bufAddr)));
            const uint64_t s2u = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(endAddr)));
            if (__builtin_expect(s1u >= s2u || len < 4u, 0))
            {
                SET_GPR_U64(ctx, 2, 0ull);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            const uint8_t *buf = resolveFastGuestRange(rdram, runtime, bufAddr, len);
            if (__builtin_expect(buf == nullptr, 0))
                return false;

            uint32_t pos = 0u;
            while (pos + 3u < len)
            {
                const uint8_t *hit = static_cast<const uint8_t *>(
                    std::memchr(buf + pos + 2u, 0x01, static_cast<size_t>(len - (pos + 2u))));
                if (!hit)
                    break;
                const uint32_t j = static_cast<uint32_t>(hit - buf);
                if (j + 1u >= len)
                    break;
                if (buf[j - 1u] == 0x00u && buf[j - 2u] == 0x00u)
                {
                    if ((mask & mpvDelimCodeForByte(buf[j + 1u])) != 0u)
                    {
                        SET_GPR_S32(ctx, 2, static_cast<int32_t>(bufAddr + (j - 2u)));
                        ctx->pc = GPR_U32(ctx, 31);
                        return true;
                    }
                    // MIPS state machine resets state=0 AFTER consuming buf[j+1].
                    pos = j + 2u;
                }
                else
                {
                    // Non-matching 0x01 resets state=0 at j.
                    pos = j + 1u;
                }
            }
            SET_GPR_U64(ctx, 2, 0ull);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x39EF68: dmaRefImage(mpeg) -> direct RDRAM -> Scratchpad copy bypassing Ch9 chain DMA overhead
        bool fast_dmaRefImage(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            if (__builtin_expect(runtime == nullptr, 0))
                return false;
            const uint32_t s0Addr = GPR_U32(ctx, 4);
            const uint8_t *s0 = resolveFastGuestRange(rdram, runtime, s0Addr, 0x880u);
            if (__builtin_expect(s0 == nullptr, 0))
                return false;
            if (::ps3::le_load_u32(s0 + 0x87Cu) != 0u)
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const int32_t idx = static_cast<int32_t>(::ps3::le_load_u32(s0 + 0x820u));
            const uint32_t entryAddr = s0Addr + static_cast<uint32_t>(idx * 0x140);
            const uint8_t *entry = resolveFastGuestRange(rdram, runtime, entryAddr, 0x6D0u);
            if (__builtin_expect(entry == nullptr, 0))
                return false;
            const int32_t n = static_cast<int32_t>(::ps3::le_load_u32(entry + 0x6CCu));
            if (__builtin_expect(n <= 0 || n > 4, 0))
                return false;

            // Fall back only if Ch9 IRQ mask is enabled (Ch9 completes synchronously so CHCR.STR/QWC are always 0).
            PS2Memory &mem = runtime->memory();
            if (__builtin_expect((mem.read32(0x1000E010u) & (1u << 25u)) != 0u, 0))
            {
                return false;
            }

            // Pass 17: If fast_getRef0 emitted direct-RDRAM pointers (non-Scratchpad) for an entry,
            // skip its 1536-byte Scratchpad copy; if all n entries are direct-RDRAM, return immediately!
            uint32_t needCopyMask = 0u;
            for (int32_t i = 0; i < n; ++i)
            {
                const uint32_t t4Src0 = ::ps3::le_load_u32(entry + 0x5A0u + 0x48u + static_cast<uint32_t>(i) * 28u + 20u);
                if ((t4Src0 & 0x70000000u) == 0x70000000u)
                    needCopyMask |= (1u << static_cast<uint32_t>(i));
            }
            if (__builtin_expect(needCopyMask == 0u, 1))
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            uint32_t addrs[8];
            for (int32_t i = 0; i < n; ++i)
            {
                const uint32_t a0 = ::ps3::le_load_u32(entry + 0x5A8u + static_cast<uint32_t>(i) * 4u) & 0x0FFFFFFFu;
                const uint32_t a1 = ::ps3::le_load_u32(entry + 0x5B8u + static_cast<uint32_t>(i) * 4u) & 0x0FFFFFFFu;
                const uint32_t off0 = a0 & 0x0FFFFFF0u;
                const uint32_t off1 = a1 & 0x0FFFFFF0u;
                if (__builtin_expect((needCopyMask & (1u << static_cast<uint32_t>(i))) != 0u &&
                                     (off0 > PS2_RAM_SIZE - 768u || off1 > PS2_RAM_SIZE - 768u), 0))
                    return false;
                addrs[i * 2]     = a0;
                addrs[i * 2 + 1] = a1;
            }

            // Write DMA tags to 0x77C680 (exact layout) and copy only Scratchpad-backed 2 * 768B blocks.
            uint8_t *tagDst = rdram + 0x77C680u;
            uint8_t *spr = mem.getScratchpad();
            uint32_t sadr = ::ps3::le_load_u32(entry + 0x5A0u) & 0x3FF0u;
#if defined(__ALTIVEC__) && PS2X_BIG_ENDIAN
            const bool sprAligned16 = ((reinterpret_cast<uintptr_t>(spr) & 15u) == 0u) &&
                                      ((reinterpret_cast<uintptr_t>(rdram) & 15u) == 0u);
#endif
            for (int32_t i = 0; i < n; ++i)
            {
                const uint32_t a0 = addrs[i * 2];
                const uint32_t a1 = addrs[i * 2 + 1];
                const uint64_t tag0 = (static_cast<uint64_t>(a0) << 32u) | 0x30000030ull;
                const uint64_t tag1 = (static_cast<uint64_t>(a1) << 32u) |
                                      ((i == n - 1) ? 0x00000030ull : 0x30000030ull);
                ::ps3::le_store_u64(tagDst + static_cast<uint32_t>(i) * 32u, tag0);
                ::ps3::le_store_u64(tagDst + static_cast<uint32_t>(i) * 32u + 16u, tag1);

                if ((needCopyMask & (1u << static_cast<uint32_t>(i))) == 0u)
                {
                    sadr = (sadr + 1536u) & (PS2_SCRATCHPAD_SIZE - 16u);
                    continue;
                }

                for (int k = 0; k < 2; ++k)
                {
                    uint32_t ramOff = addrs[i * 2 + k] & 0x0FFFFFF0u;
                    uint32_t left = 768u;
                    while (left != 0u)
                    {
                        const uint32_t chunk = (left < (PS2_SCRATCHPAD_SIZE - sadr)) ? left : (PS2_SCRATCHPAD_SIZE - sadr);
#if defined(__ALTIVEC__) && PS2X_BIG_ENDIAN
                        if (__builtin_expect(sprAligned16, 1))
                        {
                            uint8_t *d = spr + sadr;
                            const uint8_t *s = rdram + ramOff;
                            uint32_t rem = chunk;
                            while (rem >= 64u)
                            {
                                const __vector unsigned char v0 = vec_ld(0, s);
                                const __vector unsigned char v1 = vec_ld(16, s);
                                const __vector unsigned char v2 = vec_ld(32, s);
                                const __vector unsigned char v3 = vec_ld(48, s);
                                vec_st(v0, 0, d);
                                vec_st(v1, 16, d);
                                vec_st(v2, 32, d);
                                vec_st(v3, 48, d);
                                s += 64u;
                                d += 64u;
                                rem -= 64u;
                            }
                            while (rem >= 16u)
                            {
                                vec_st(vec_ld(0, s), 0, d);
                                s += 16u;
                                d += 16u;
                                rem -= 16u;
                            }
                        }
                        else
#endif
                        {
                            std::memcpy(spr + sadr, rdram + ramOff, chunk);
                        }
                        ramOff += chunk;
                        sadr = (sadr + chunk) & (PS2_SCRATCHPAD_SIZE - 1u);
                        left -= chunk;
                    }
                    sadr &= (PS2_SCRATCHPAD_SIZE - 16u);
                }
            }
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x39ECB8 & 0x3A0DE8: _waitIpuIdle -> fast-path when IPU is already idle (or ECD set)
        bool fast_waitIpuIdle(uint8_t *, R5900Context *ctx, PS2Runtime *)
        {
            if (__builtin_expect((ps2_ipu_read32(0x10002010u) & 0x80004000u) != 0x80000000u, 1))
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            return false;
        }

        // 0x39E7C0: _sceMpegWaitIpuIdle(mpeg) -> fast-path clears *(a0 + 0x82C) = 0
        bool fast_sceMpegWaitIpuIdle(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            if (__builtin_expect((ps2_ipu_read32(0x10002010u) & 0x80004000u) != 0x80000000u, 1))
            {
                uint8_t *flagPtr = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4) + 0x82Cu, 4u);
                if (__builtin_expect(flagPtr == nullptr, 0))
                    return false;
                ::ps3::le_store_u32(flagPtr, 0u);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            return false;
        }

        // 0x39E928: _sceMpegWaitIpuIdle64(mpeg) -> fast-path returns 64-bit IPU_CMD & clears *(a0 + 0x82C) = 0
        bool fast_sceMpegWaitIpuIdle64(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t lo = ps2_ipu_read32(0x10002000u);
            const uint32_t hi = ps2_ipu_read32(0x10002004u);
            const uint64_t cmd64 = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
            if (__builtin_expect(static_cast<int64_t>(cmd64) >= 0 ||
                                 (ps2_ipu_read32(0x10002010u) & 0x4000u) != 0u, 1))
            {
                uint8_t *flagPtr = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4) + 0x82Cu, 4u);
                if (__builtin_expect(flagPtr == nullptr, 0))
                    return false;
                ::ps3::le_store_u32(flagPtr, 0u);
                SET_GPR_U64(ctx, 2, cmd64);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            return false;
        }

        // =====================================================================
        // Pass 16 Hot Leaf & Clover FMV Native HLEs
        // =====================================================================

        static inline __attribute__((always_inline)) int32_t ps2FloatBitsKey(uint32_t bits) noexcept
        {
            // Bit-exact EE COP1 ordered comparison key (flushes denormals & -0.0f to 0, zero FPR/LHS).
            const uint32_t nz = ((bits & 0x7F800000u) != 0u) ? (bits & 0x7FFFFFFFu) : 0u;
            const int32_t mask = static_cast<int32_t>(bits) >> 31;
            return (static_cast<int32_t>(nz) ^ mask) - mask;
        }

        // 0x133408: Leaf 3D AABB overlap test (X, Z, Y order; pure GPR, zero FPR/LHS).
        bool fast_func_00133408(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint8_t *b1 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 12u); // $a1
            const uint8_t *b2 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 6), 12u); // $a2
            const uint8_t *b3 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 7), 12u); // $a3
            const uint8_t *b4 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 8), 12u); // $t0
            if (__builtin_expect(b1 == nullptr || b2 == nullptr || b3 == nullptr || b4 == nullptr, 0))
                return false;

            const bool separated =
                (ps2FloatBitsKey(::ps3::le_load_u32(b2 + 0u)) < ps2FloatBitsKey(::ps3::le_load_u32(b3 + 0u))) ||
                (ps2FloatBitsKey(::ps3::le_load_u32(b4 + 0u)) < ps2FloatBitsKey(::ps3::le_load_u32(b1 + 0u))) ||
                (ps2FloatBitsKey(::ps3::le_load_u32(b2 + 8u)) < ps2FloatBitsKey(::ps3::le_load_u32(b3 + 8u))) ||
                (ps2FloatBitsKey(::ps3::le_load_u32(b4 + 8u)) < ps2FloatBitsKey(::ps3::le_load_u32(b1 + 8u))) ||
                (ps2FloatBitsKey(::ps3::le_load_u32(b2 + 4u)) < ps2FloatBitsKey(::ps3::le_load_u32(b3 + 4u))) ||
                (ps2FloatBitsKey(::ps3::le_load_u32(b4 + 4u)) < ps2FloatBitsKey(::ps3::le_load_u32(b1 + 4u)));

            if (separated)
            {
                ctx->fcr31 |= 0x800000u;
                SET_GPR_U64(ctx, 2, 0ull);
            }
            else
            {
                ctx->fcr31 &= ~0x800000u;
                SET_GPR_S32(ctx, 2, 1);
            }
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x39CF10: Sony libmpeg _getRef0 — pure C++ port building luma & chroma MC descriptors.
        bool fast_getRef0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t mpegAddr = GPR_U32(ctx, 4);
            const uint32_t refPicAddr = GPR_U32(ctx, 5);
            const uint32_t spAddr = GPR_U32(ctx, 29);

            const uint8_t *mpeg = resolveFastGuestRange(rdram, runtime, mpegAddr, 0x880u);
            const uint8_t *refPic = resolveFastGuestRange(rdram, runtime, refPicAddr, 20u);
            const uint8_t *stackArgs = resolveFastGuestRange(rdram, runtime, spAddr, 28u);
            if (__builtin_expect(mpeg == nullptr || refPic == nullptr || stackArgs == nullptr, 0))
                return false;

            const int32_t slot = static_cast<int32_t>(::ps3::le_load_u32(mpeg + 0x820u));
            const int32_t slotOff = slot * 0x140;
            const uint32_t slotBaseAddr = mpegAddr + static_cast<uint32_t>(slotOff + 0x5A0);
            uint8_t *slotBase = resolveFastGuestRange(rdram, runtime, slotBaseAddr, 0x130u);
            if (__builtin_expect(slotBase == nullptr, 0))
                return false;

            const int32_t idx = static_cast<int32_t>(::ps3::le_load_u32(slotBase + 0x12Cu));
            if (__builtin_expect(static_cast<uint32_t>(idx) >= 4u, 0))
                return false;

            const int32_t dx = static_cast<int32_t>(::ps3::le_load_u32(stackArgs + 0u));
            const int32_t dy = static_cast<int32_t>(::ps3::le_load_u32(stackArgs + 8u));
            const int32_t fieldShift = static_cast<int32_t>(::ps3::le_load_u32(stackArgs + 16u));
            const uint32_t addFlag = ::ps3::le_load_u32(stackArgs + 24u);
            if (__builtin_expect(addFlag > 1u, 0))
                return false;

            const int32_t argS2 = GPR_S32(ctx, 6);
            const int32_t argA3 = GPR_S32(ctx, 7);
            const int32_t argS0 = GPR_S32(ctx, 8);
            const int32_t argH  = GPR_S32(ctx, 9);
            const int32_t argT2 = GPR_S32(ctx, 10);
            const int32_t argS1 = GPR_S32(ctx, 11);

            const uint32_t dstBase = ::ps3::le_load_u32(mpeg + 0x830u);
            const uint32_t directMode = ::ps3::le_load_u32(mpeg + 0x87Cu);
            const uint32_t picBase = ::ps3::le_load_u32(refPic + 0u);
            const int32_t mbPitch = static_cast<int32_t>(::ps3::le_load_u32(refPic + 16u));

            uint8_t *t4 = slotBase + 0x48u + static_cast<uint32_t>(idx) * 28u;
            uint8_t *t5 = slotBase + 0xB8u + static_cast<uint32_t>(idx) * 28u;

            // ---- Luma descriptor ----
            const int32_t lx = (dx >> 1) + argT2;
            const int32_t lyMv = (fieldShift != 0) ? ((dy >> 1) << 1) : (dy >> 1);
            const int32_t ly = lyMv + argS1 + (argS0 + argS2);

            const int32_t lbx = lx >> 4;
            const int32_t lby = ly >> 4;
            const int32_t mbIdx0 = lbx * mbPitch + lby;
            const uint32_t ref0 = picBase + static_cast<uint32_t>(mbIdx0 * 0x180);
            const uint32_t ref1 = picBase + static_cast<uint32_t>((mbIdx0 + mbPitch) * 0x180);
            const int32_t lox = lx - (lbx << 4);
            const int32_t loy = ly - (lby << 4);
            const uint32_t lumaDst = dstBase + static_cast<uint32_t>((argA3 + argS0) << 5);

            const uint32_t idxOff4 = static_cast<uint32_t>(idx) * 4u;
            ::ps3::le_store_u32(slotBase + 0x08u + idxOff4, ref0);
            ::ps3::le_store_u32(slotBase + 0x18u + idxOff4, ref1);
            ::ps3::le_store_u32(t4 + 0u, lumaDst);
            ::ps3::le_store_u32(t4 + 4u, static_cast<uint32_t>(lox));

            const uint32_t halfX = static_cast<uint32_t>(dx) & 1u;
            const uint32_t halfY = static_cast<uint32_t>(dy) & 1u;
            const uint32_t sh = static_cast<uint32_t>(fieldShift) & 31u;
            const int32_t lumaEnd = loy + static_cast<int32_t>(static_cast<uint32_t>(argH) << sh);
            if (halfY != 0u)
            {
                if (lumaEnd < 16)
                {
                    ::ps3::le_store_u32(t4 + 8u, static_cast<uint32_t>(argH));
                    ::ps3::le_store_u32(t4 + 12u, 0u);
                }
                else
                {
                    const int32_t r0 = (16 >> sh) - (loy >> sh) - 1;
                    ::ps3::le_store_u32(t4 + 8u, static_cast<uint32_t>(r0));
                    ::ps3::le_store_u32(t4 + 12u, static_cast<uint32_t>(argH - r0));
                }
            }
            else
            {
                if (lumaEnd < 17)
                {
                    ::ps3::le_store_u32(t4 + 8u, static_cast<uint32_t>(argH));
                    ::ps3::le_store_u32(t4 + 12u, 0u);
                }
                else
                {
                    const int32_t r0 = (16 >> sh) - (loy >> sh);
                    ::ps3::le_store_u32(t4 + 8u, static_cast<uint32_t>(r0));
                    ::ps3::le_store_u32(t4 + 12u, static_cast<uint32_t>(argH - r0));
                }
            }

            // ---- Chroma descriptor ----
            const int32_t dxAdj = dx + static_cast<int32_t>(static_cast<uint32_t>(dx) >> 31u);
            const int32_t cdx = dxAdj >> 1;
            const int32_t dyAdj = dy + static_cast<int32_t>(static_cast<uint32_t>(dy) >> 31u);
            const int32_t cdy = dyAdj >> 1;
            const int32_t ch = argH >> 1;
            const int32_t cs0 = argS0 >> 1;

            const int32_t cx = (dxAdj >> 2) + (argT2 >> 1);
            const int32_t cyMv = (fieldShift != 0) ? ((dyAdj >> 2) << 1) : (dyAdj >> 2);
            const int32_t cy = cyMv + (argS1 >> 1) + (cs0 + argS2);

            const int32_t cbx = cx >> 3;
            const int32_t cby = cy >> 3;
            const int32_t cox = cx - (cbx << 3);
            const int32_t coy = cy - (cby << 3);

            // Pass 17: Direct-RDRAM MC bypass — when directMode==0, cbx==lbx && cby==lby, ref0/ref1 are
            // 16B-aligned RDRAM pointers with >=768B headroom, and Ch9 IRQ mask is disabled, point luma &
            // chroma descriptors straight at ref0/ref1 in RDRAM so fast_dmaRefImage skips 1536B copies!
            const bool useDirectRdram =
                (directMode != 0u) ||
                (__builtin_expect(
                    cbx == lbx && cby == lby &&
                    ((ref0 | ref1) & 0x7000000Fu) == 0u &&
                    resolveFastGuestRange(rdram, runtime, ref0, 0x300u) != nullptr &&
                    resolveFastGuestRange(rdram, runtime, ref1, 0x300u) != nullptr &&
                    runtime != nullptr &&
                    (runtime->memory().read32(0x1000E010u) & (1u << 25u)) == 0u, 1));

            const uint32_t loy16 = static_cast<uint32_t>(loy << 4);
            uint32_t t0Val;
            if (!useDirectRdram)
            {
                t0Val = ::ps3::le_load_u32(slotBase + 0x00u) + static_cast<uint32_t>(idx * 0x600);
                ::ps3::le_store_u32(t4 + 20u, t0Val + loy16);
                ::ps3::le_store_u32(t4 + 24u, t0Val + loy16 + 0x300u);
            }
            else
            {
                t0Val = ref0;
                ::ps3::le_store_u32(t4 + 20u, ref0 + loy16);
                ::ps3::le_store_u32(t4 + 24u, ref1 + loy16);
            }
            ::ps3::le_store_u32(t4 + 16u, 16u << sh);

            const uint32_t chromaDst = dstBase + static_cast<uint32_t>(((argA3 + cs0) << 4) + 0x200);
            const uint32_t chalfX = static_cast<uint32_t>(cdx) & 1u;
            const uint32_t chalfY = static_cast<uint32_t>(cdy) & 1u;

            ::ps3::le_store_u32(t5 + 0u, chromaDst);
            ::ps3::le_store_u32(t5 + 4u, static_cast<uint32_t>(cox));

            const int32_t chromaEnd = coy + static_cast<int32_t>(static_cast<uint32_t>(ch) << sh);
            if (chalfY != 0u)
            {
                if (chromaEnd < 8)
                {
                    ::ps3::le_store_u32(t5 + 8u, static_cast<uint32_t>(ch));
                    ::ps3::le_store_u32(t5 + 12u, 0u);
                }
                else
                {
                    const int32_t r0 = (8 >> sh) - (coy >> sh) - 1;
                    ::ps3::le_store_u32(t5 + 8u, static_cast<uint32_t>(r0));
                    ::ps3::le_store_u32(t5 + 12u, static_cast<uint32_t>(ch - r0));
                }
            }
            else
            {
                if (chromaEnd < 9)
                {
                    ::ps3::le_store_u32(t5 + 8u, static_cast<uint32_t>(ch));
                    ::ps3::le_store_u32(t5 + 12u, 0u);
                }
                else
                {
                    const int32_t r0 = (8 >> sh) - (coy >> sh);
                    ::ps3::le_store_u32(t5 + 8u, static_cast<uint32_t>(r0));
                    ::ps3::le_store_u32(t5 + 12u, static_cast<uint32_t>(ch - r0));
                }
            }

            const int32_t cDeltaMb = ((cbx - lbx) << 1) + (cby - lby);
            const int32_t cByteOff = cDeltaMb * 0x180;
            const int32_t coy8 = coy << 3;
            if (!useDirectRdram)
            {
                const uint32_t cBase = t0Val + static_cast<uint32_t>(cByteOff);
                ::ps3::le_store_u32(t5 + 20u, cBase + static_cast<uint32_t>(coy8 + 0x100));
                ::ps3::le_store_u32(t5 + 24u, cBase + static_cast<uint32_t>(coy8 + 0x400));
            }
            else
            {
                const int32_t offPlus100 = coy8 + 0x100;
                const uint32_t check = static_cast<uint32_t>(cByteOff + offPlus100);
                const uint32_t v1Ptr = ref1 + static_cast<uint32_t>(cByteOff);
                const uint32_t src0 = (check < 0x301u)
                                          ? (ref0 + static_cast<uint32_t>(cByteOff) + static_cast<uint32_t>(offPlus100))
                                          : (v1Ptr + static_cast<uint32_t>(offPlus100) - 0x300u);
                const uint32_t src1 = v1Ptr + static_cast<uint32_t>(offPlus100);
                ::ps3::le_store_u32(t5 + 20u, src0);
                ::ps3::le_store_u32(t5 + 24u, src1);
            }
            ::ps3::le_store_u32(t5 + 16u, 8u << sh);

            // ---- Function table dispatch pointers & slot count increment ----
            const uint32_t addShifted = addFlag << 2u;
            const uint32_t lumaFnIdx = addShifted | (halfX << 1u) | halfY;
            const uint32_t chromaFnIdx = addShifted | (chalfX << 1u) | chalfY;
            const uint32_t lumaFn = ::ps3::le_load_u32(rdram + 0x003FA238u + lumaFnIdx * 4u);
            const uint32_t chromaFn = ::ps3::le_load_u32(rdram + 0x003FA258u + chromaFnIdx * 4u);

            ::ps3::le_store_u32(slotBase + 0x28u + idxOff4, lumaFn);
            ::ps3::le_store_u32(slotBase + 0x38u + idxOff4, chromaFn);
            ::ps3::le_store_u32(slotBase + 0x12Cu, static_cast<uint32_t>(idx + 1));

            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x39EAA8: Sony libmpeg _sceMpegNextBit(mpeg, nbits) — direct FDEC fast path.
        bool fast_sceMpegNextBit(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t nbits = GPR_U32(ctx, 5);
            if (__builtin_expect(nbits > 32u, 0))
                return false;
            if (__builtin_expect((ps2_ipu_read32(0x10002010u) & 0x80004000u) == 0x80000000u, 0))
                return false;
            uint8_t *mpeg = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 0x850u);
            if (__builtin_expect(mpeg == nullptr, 0))
                return false;

            const uint32_t dirty = ::ps3::le_load_u32(mpeg + 0x828u);
            const int32_t avail = static_cast<int32_t>(::ps3::le_load_u32(mpeg + 0x84Cu));
            uint32_t cur = 0u;
            if (dirty != 0u || avail < static_cast<int32_t>(nbits))
            {
                if (__builtin_expect(!ps2_ipu_try_fast_fdec(0u, &cur), 0))
                    return false;
            }
            else
            {
                cur = ::ps3::le_load_u32(mpeg + 0x848u);
            }

            uint32_t nextBits = 0u;
            if (__builtin_expect(!ps2_ipu_try_fast_fdec(nbits, &nextBits), 0))
                return false;

            const uint32_t res = cur >> ((32u - nbits) & 31u);
            ::ps3::le_store_u32(mpeg + 0x828u, 0u);
            ::ps3::le_store_u32(mpeg + 0x82Cu, 0u);
            ::ps3::le_store_u32(mpeg + 0x84Cu, 32u);
            ::ps3::le_store_u32(mpeg + 0x848u, nextBits);
            SET_GPR_S32(ctx, 2, static_cast<int32_t>(res));
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x39DB28: Sony libmpeg _motionVector(mpeg, pmv, dmvector, h_r_size, v_r_size, dmv, mvscale, full_pel)
        // Atomic fast-path for dmv == 0 with >=2 qwords in IPU FIFO (eliminates ~8 calls + 6 MMIO ops per MB).
        bool fast_motionVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t dmv = GPR_U32(ctx, 9);
            if (__builtin_expect(dmv != 0u, 0))
                return false;
            const uint32_t hRSize = GPR_U32(ctx, 7);
            const uint32_t vRSize = GPR_U32(ctx, 8);
            if (__builtin_expect(hRSize > 31u || vRSize > 31u, 0))
                return false;
            if (__builtin_expect((ps2_ipu_read32(0x10002010u) & 0x80004000u) == 0x80000000u, 0))
                return false;
            // Require >= 2 qwords (256 bits) in IPU FIFO before consuming any bits so H+V never stall.
            if (__builtin_expect(((ps2_ipu_read32(0x10002020u) >> 8u) & 0xFu) < 2u, 0))
                return false;

            uint8_t *mpeg = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 0x850u);
            uint8_t *pmv = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 8u);
            if (__builtin_expect(mpeg == nullptr || pmv == nullptr, 0))
                return false;

            // Attempt first VDEC before mutating anything; if it fails (e.g., invalid VLC / trace), fall back cleanly.
            uint32_t hVdec = 0u;
            if (__builtin_expect(!ps2_ipu_try_fast_vdec_motion(&hVdec), 0))
                return false;

            const uint32_t mvscale = GPR_U32(ctx, 10);
            const uint32_t fullPel = GPR_U32(ctx, 11);

            auto decodeAxis = [&](uint32_t vdecData, uint32_t rSize, uint32_t pmvOff, bool doScale) noexcept {
                const uint32_t topLo = ps2_ipu_read32(0x10002030u);
                const uint32_t topHi = ps2_ipu_read32(0x10002034u);
                uint32_t avail = (static_cast<int32_t>(topHi) >= 0)
                                     ? 32u
                                     : ((0u - (ps2_ipu_read32(0x10002020u) & 31u)) & 31u);
                ::ps3::le_store_u32(mpeg + 0x828u, 0u);
                ::ps3::le_store_u32(mpeg + 0x82Cu, 0u);
                ::ps3::le_store_u32(mpeg + 0x848u, topLo);
                ::ps3::le_store_u32(mpeg + 0x84Cu, avail);
                ::ps3::le_store_u32(mpeg + 0x12Cu, (vdecData == 0u) ? 1u : 0u);

                const int32_t motionCode = static_cast<int32_t>(static_cast<int16_t>(vdecData & 0xFFFFu));
                int32_t res = 0;
                if (rSize != 0u && motionCode != 0)
                {
                    uint32_t curBits = topLo;
                    if (avail < rSize)
                    {
                        if (!ps2_ipu_try_fast_fdec(0u, &curBits))
                        {
                            runtime->Store32(rdram, ctx, 0x10002000u, 0x40000000u);
                            curBits = ps2_ipu_read32(0x10002000u);
                        }
                    }
                    res = static_cast<int32_t>(curBits >> ((32u - rSize) & 31u));
                    uint32_t nextBits = 0u;
                    if (!ps2_ipu_try_fast_fdec(rSize, &nextBits))
                    {
                        runtime->Store32(rdram, ctx, 0x10002000u, 0x40000000u | rSize);
                        nextBits = ps2_ipu_read32(0x10002000u);
                    }
                    ::ps3::le_store_u32(mpeg + 0x828u, 0u);
                    ::ps3::le_store_u32(mpeg + 0x82Cu, 0u);
                    ::ps3::le_store_u32(mpeg + 0x84Cu, 32u);
                    ::ps3::le_store_u32(mpeg + 0x848u, nextBits);
                }

                int32_t pmvVal = static_cast<int32_t>(::ps3::le_load_u32(pmv + pmvOff));
                if (doScale)
                {
                    pmvVal >>= 1;
                }

                const int32_t limit = 16 << rSize;
                int32_t vec = (fullPel != 0u) ? (pmvVal >> 1) : pmvVal;
                if (motionCode > 0)
                {
                    vec += ((motionCode - 1) << rSize) + res + 1;
                    if (vec >= limit)
                        vec -= (limit << 1);
                }
                else if (motionCode < 0)
                {
                    vec -= (((~motionCode) << rSize) + res + 1);
                    if (vec < -limit)
                        vec += (limit << 1);
                }

                int32_t outVal = (fullPel != 0u) ? (vec << 1) : vec;
                if (doScale)
                {
                    outVal <<= 1;
                }
                ::ps3::le_store_u32(pmv + pmvOff, static_cast<uint32_t>(outVal));
            };

            decodeAxis(hVdec, hRSize, 0u, false);

            // Second axis (V): already consumed H, so handle rare invalid-VLC inline without returning false.
            uint32_t vVdec = 0u;
            if (__builtin_expect(!ps2_ipu_try_fast_vdec_motion(&vVdec), 0))
            {
                runtime->Store32(rdram, ctx, 0x10002000u, 0x38000000u);
                vVdec = ps2_ipu_read32(0x10002000u);
            }
            decodeAxis(vVdec, vRSize, 4u, mvscale != 0u);

            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // =====================================================================
        // Pass 17 Track A: Stage 1-1 Hot Native HLEs
        // =====================================================================

        // 0x12F600: Spatial-grid cell polygon flag clear (clears bit 2 on 3 cell lists).
        bool fast_func_0012F600(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint8_t *grid = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 0x20u);
            const uint8_t *cell = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 8u);
            if (__builtin_expect(grid == nullptr || cell == nullptr, 0))
                return false;

            const uint32_t mask = GPR_U32(ctx, 6) & 7u;
            if (mask == 0u)
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const uint32_t c0 = cell[4u];
            const uint32_t c1 = cell[5u];
            const uint32_t c2 = cell[6u];
            const uint32_t need = (mask & 4u) ? (c0 + c1 + c2)
                                              : ((mask & 2u) ? (c0 + c1) : c0);
            if (need == 0u)
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const uint32_t baseIdx = ::ps3::le_load_u32(cell + 0u);
            const uint32_t idxBaseAddr = ::ps3::le_load_u32(grid + 0x1Cu) + (baseIdx << 1u);
            const uint8_t *idxPtr = resolveFastGuestRange(rdram, runtime, idxBaseAddr, need * 2u);
            if (__builtin_expect(idxPtr == nullptr, 0))
                return false;

            const uint32_t polyBaseAddr = ::ps3::le_load_u32(grid + 0x14u);
            size_t polyAvail = 0u;
            uint8_t *polyBase = resolveFastGuestRange(rdram, runtime, polyBaseAddr, 1u, &polyAvail);
            if (__builtin_expect(polyBase == nullptr, 0))
                return false;

            // Validate every active polygon index before mutating RAM.
            uint32_t maxIdx = 0u;
            bool anyActive = false;
            auto scanMax = [&](uint32_t start, uint32_t count) noexcept {
                for (uint32_t i = 0u; i < count; ++i)
                {
                    const uint32_t idx = ::ps3::le_load_u16(idxPtr + (start + i) * 2u);
                    if (idx > maxIdx)
                        maxIdx = idx;
                    anyActive = true;
                }
            };
            if (mask & 1u) scanMax(0u, c0);
            if (mask & 2u) scanMax(c0, c1);
            if (mask & 4u) scanMax(c0 + c1, c2);

            if (!anyActive)
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            if (__builtin_expect(static_cast<size_t>(maxIdx) * 20u + 20u > polyAvail, 0))
                return false;

            // Bit 2 of LE uint32 at poly+0x10 is bit 2 of byte poly+0x10 (zero byte-swap!).
            auto clearRange = [&](uint32_t start, uint32_t count) noexcept {
                for (uint32_t i = 0u; i < count; ++i)
                {
                    const uint32_t idx = ::ps3::le_load_u16(idxPtr + (start + i) * 2u);
                    polyBase[static_cast<size_t>(idx) * 20u + 16u] &= static_cast<uint8_t>(~4u);
                }
            };
            if (mask & 1u) clearRange(0u, c0);
            if (mask & 2u) clearRange(c0, c1);
            if (mask & 4u) clearRange(c0 + c1, c2);

            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // Pass 18: Pure-FPR collision geometry primitives matching 0x135EC8, 0x136030,
        // 0x1361A0, 0x136458, 0x1365B8 bit-for-bit with zero MIPS dispatch / LHS stalls.
        static inline __attribute__((always_inline)) float colDot3(
            float ax, float ay, float az, float bx, float by, float bz) noexcept
        {
            return ((ax * bx) + (ay * by)) + (az * bz);
        }

        static inline __attribute__((always_inline)) void colCross3(
            float ax, float ay, float az, float bx, float by, float bz,
            float &ox, float &oy, float &oz) noexcept
        {
            ox = (ay * bz) - (az * by);
            oy = (az * bx) - (ax * bz);
            oz = (ax * by) - (ay * bx);
        }

        static inline __attribute__((always_inline)) void colVu0Normalize3(
            uint16_t &vu0Status, float vx, float vy, float vz,
            float &ox, float &oy, float &oz) noexcept
        {
            const float lenSq = ((vx * vx) + (vy * vy)) + (vz * vz);
            const float len   = ps2VuSqrt(vu0Status, lenSq);
            const float inv   = ps2VuDivide(vu0Status, 1.0f, len);
            ox = vx * inv;
            oy = vy * inv;
            oz = vz * inv;
        }

        // 0x135EC8: Segment [p0, p1] vs plane (planeN, planePt).
        static inline __attribute__((always_inline)) bool colRayPlaneIntersect(
            R5900Context *ctx,
            float p0x, float p0y, float p0z,
            float p1x, float p1y, float p1z,
            float pnx, float pny, float pnz,
            float ptx, float pty, float ptz,
            float &hx, float &hy, float &hz) noexcept
        {
            const float dx = p1x - p0x;
            const float dy = p1y - p0y;
            const float dz = p1z - p0z;
            float nx, ny, nz;
            colVu0Normalize3(ctx->vu0_status, pnx, pny, pnz, nx, ny, nz);
            const float num = FPU_SUB_S(colDot3(nx, ny, nz, ptx, pty, ptz),
                                        colDot3(nx, ny, nz, p0x, p0y, p0z));
            const float den = colDot3(nx, ny, nz, dx, dy, dz);
            if (FPU_C_EQ_S(den, 0.0f))
                return false;
            const float t = ps2FpuDivide(ctx->fcr31, num, den);
            if (!FPU_C_OLE_S(0.0f, t) || !FPU_C_OLE_S(t, 1.0f))
                return false;
            hx = p0x + (dx * t);
            hy = p0y + (dy * t);
            hz = p0z + (dz * t);
            return true;
        }

        // 0x136030: Point-in-triangle test (exact epsilon early-exit behavior).
        static inline __attribute__((always_inline)) bool colPointInTri(
            uint16_t &vu0Status,
            float v0x, float v0y, float v0z,
            float v1x, float v1y, float v1z,
            float v2x, float v2y, float v2z,
            float px, float py, float pz) noexcept
        {
            float d0x, d0y, d0z, d1x, d1y, d1z, d2x, d2y, d2z;
            colVu0Normalize3(vu0Status, v0x - px, v0y - py, v0z - pz, d0x, d0y, d0z);
            colVu0Normalize3(vu0Status, v1x - px, v1y - py, v1z - pz, d1x, d1y, d1z);
            colVu0Normalize3(vu0Status, v2x - px, v2y - py, v2z - pz, d2x, d2y, d2z);

            float c0x, c0y, c0z, c1x, c1y, c1z;
            colCross3(d1x, d1y, d1z, d2x, d2y, d2z, c0x, c0y, c0z);
            colCross3(d2x, d2y, d2z, d0x, d0y, d0z, c1x, c1y, c1z);
            float dot = colDot3(c0x, c0y, c0z, c1x, c1y, c1z);
            if (!FPU_C_OLT_S(dot, 0.0f))
            {
                float c2x, c2y, c2z;
                colCross3(d0x, d0y, d0z, d1x, d1y, d1z, c2x, c2y, c2z);
                dot = colDot3(c0x, c0y, c0z, c2x, c2y, c2z);
                if (!FPU_C_OLT_S(dot, 0.0f))
                    return true;
            }
            return FPU_C_OLT_S(FPU_ABS_S(dot), ::ps3::bits_to_f32(0x358637BDu));
        }

        // 0x1361A0: Point-in-quad test (exact epsilon early-exit behavior).
        static inline __attribute__((always_inline)) bool colPointInQuad(
            uint16_t &vu0Status,
            float v0x, float v0y, float v0z,
            float v1x, float v1y, float v1z,
            float v2x, float v2y, float v2z,
            float v3x, float v3y, float v3z,
            float px, float py, float pz) noexcept
        {
            float e0x, e0y, e0z, e1x, e1y, e1z, nx, ny, nz;
            colVu0Normalize3(vu0Status, v1x - v0x, v1y - v0y, v1z - v0z, e0x, e0y, e0z);
            colVu0Normalize3(vu0Status, v3x - v0x, v3y - v0y, v3z - v0z, e1x, e1y, e1z);
            colCross3(e0x, e0y, e0z, e1x, e1y, e1z, nx, ny, nz);

            float d0x, d0y, d0z, d1x, d1y, d1z, d2x, d2y, d2z, d3x, d3y, d3z;
            colVu0Normalize3(vu0Status, v0x - px, v0y - py, v0z - pz, d0x, d0y, d0z);
            colVu0Normalize3(vu0Status, v1x - px, v1y - py, v1z - pz, d1x, d1y, d1z);
            colVu0Normalize3(vu0Status, v2x - px, v2y - py, v2z - pz, d2x, d2y, d2z);
            colVu0Normalize3(vu0Status, v3x - px, v3y - py, v3z - pz, d3x, d3y, d3z);

            float cx, cy, cz;
            colCross3(d0x, d0y, d0z, d1x, d1y, d1z, cx, cy, cz);
            float dot = colDot3(nx, ny, nz, cx, cy, cz);
            if (!FPU_C_OLT_S(dot, 0.0f))
            {
                colCross3(d1x, d1y, d1z, d2x, d2y, d2z, cx, cy, cz);
                dot = colDot3(nx, ny, nz, cx, cy, cz);
                if (!FPU_C_OLT_S(dot, 0.0f))
                {
                    colCross3(d2x, d2y, d2z, d3x, d3y, d3z, cx, cy, cz);
                    dot = colDot3(nx, ny, nz, cx, cy, cz);
                    if (!FPU_C_OLT_S(dot, 0.0f))
                    {
                        colCross3(d3x, d3y, d3z, d0x, d0y, d0z, cx, cy, cz);
                        dot = colDot3(nx, ny, nz, cx, cy, cz);
                        if (!FPU_C_OLT_S(dot, 0.0f))
                            return true;
                    }
                }
            }
            return FPU_C_OLT_S(FPU_ABS_S(dot), ::ps3::bits_to_f32(0x358637BDu));
        }

        // 0x136458: Segment [p0, p1] vs triangle (v0, v1, v2).
        static inline __attribute__((always_inline)) bool colRayTriIntersect(
            R5900Context *ctx,
            float p0x, float p0y, float p0z,
            float p1x, float p1y, float p1z,
            float v0x, float v0y, float v0z,
            float v1x, float v1y, float v1z,
            float v2x, float v2y, float v2z,
            float &hx, float &hy, float &hz) noexcept
        {
            float tnx, tny, tnz;
            colCross3(v1x - v0x, v1y - v0y, v1z - v0z,
                      v2x - v0x, v2y - v0y, v2z - v0z, tnx, tny, tnz);
            const float d = colDot3(tnx, tny, tnz, p1x - p0x, p1y - p0y, p1z - p0z);
            if (FPU_C_OLE_S(0.0f, d))
                return false;
            float hitX, hitY, hitZ;
            if (!colRayPlaneIntersect(ctx, p0x, p0y, p0z, p1x, p1y, p1z,
                                      tnx, tny, tnz, v0x, v0y, v0z, hitX, hitY, hitZ))
            {
                return false;
            }
            if (!colPointInTri(ctx->vu0_status,
                               v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
                               hitX, hitY, hitZ))
            {
                return false;
            }
            hx = hitX; hy = hitY; hz = hitZ;
            return true;
        }

        // 0x1365B8: Segment [p0, p1] vs quad (v0, v1, v2, v3) with plane normal polyN.
        static inline __attribute__((always_inline)) bool colRayQuadIntersect(
            R5900Context *ctx,
            float p0x, float p0y, float p0z,
            float p1x, float p1y, float p1z,
            float v0x, float v0y, float v0z,
            float v1x, float v1y, float v1z,
            float v2x, float v2y, float v2z,
            float v3x, float v3y, float v3z,
            float pnx, float pny, float pnz,
            float &hx, float &hy, float &hz) noexcept
        {
            float hitX, hitY, hitZ;
            if (!colRayPlaneIntersect(ctx, p0x, p0y, p0z, p1x, p1y, p1z,
                                      pnx, pny, pnz, v0x, v0y, v0z, hitX, hitY, hitZ))
            {
                return false;
            }
            if (!colPointInQuad(ctx->vu0_status,
                                v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, v3x, v3y, v3z,
                                hitX, hitY, hitZ))
            {
                return false;
            }
            hx = hitX; hy = hitY; hz = hitZ;
            return true;
        }

        // 0x12F750: Spatial-grid polygon ray/segment collision — 100% native (both misses AND hits).
        bool fast_func_0012F750(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t selfAddr = GPR_U32(ctx, 4);
            if (__builtin_expect((selfAddr & 0xFu) != 0u, 0))
                return false;
            uint8_t *self = resolveFastGuestRange(rdram, runtime, selfAddr, 0x190u);
            if (__builtin_expect(self == nullptr, 0))
                return false;

            const int32_t polyIdx = GPR_S32(ctx, 5);
            const uint32_t polyAddr = ::ps3::le_load_u32(self + 0x14u) + static_cast<uint32_t>(polyIdx * 20);
            uint8_t *poly = resolveFastGuestRange(rdram, runtime, polyAddr, 20u);
            if (__builtin_expect(poly == nullptr, 0))
                return false;

            const uint32_t flags = ::ps3::le_load_u32(poly + 0x10u);
            if ((flags & 6u) != 0u)
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const uint32_t attrIdx  = ::ps3::le_load_u16(poly + 0x0Cu);
            const uint32_t attrAddr = ::ps3::le_load_u32(self + 0x08u) + (attrIdx << 4u);
            const uint8_t *attr = resolveFastGuestRange(rdram, runtime, attrAddr, 8u);
            if (__builtin_expect(attr == nullptr, 0))
                return false;

            if ((::ps3::le_load_u32(attr + 4u) & ::ps3::le_load_u32(self + 0x178u)) != 0u)
            {
                ::ps3::le_store_u32(poly + 0x10u, flags | 4u);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const uint32_t normIdx = ::ps3::le_load_u16(poly + 0x08u);
            const uint8_t *norm = resolveFastGuestRange(
                rdram, runtime, ::ps3::le_load_u32(self + 0x10u) + normIdx * 12u, 12u);
            if (__builtin_expect(norm == nullptr, 0))
                return false;

            const float nx = ::ps3::le_load_f32(norm + 0u);
            const float ny = ::ps3::le_load_f32(norm + 4u);
            const float nz = ::ps3::le_load_f32(norm + 8u);
            const float dot =
                ((::ps3::le_load_f32(self + 0xD0u) * nx) +
                 (::ps3::le_load_f32(self + 0xD4u) * ny)) +
                (::ps3::le_load_f32(self + 0xD8u) * nz);
            if (FPU_C_OLE_S(0.0f, dot))
            {
                ::ps3::le_store_u32(poly + 0x10u, flags | 4u);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const uint32_t vIdx[4] = {
                ::ps3::le_load_u16(poly + 0u),
                ::ps3::le_load_u16(poly + 2u),
                ::ps3::le_load_u16(poly + 4u),
                ::ps3::le_load_u16(poly + 6u),
            };
            const uint32_t maxV = std::max(std::max(vIdx[0], vIdx[1]), std::max(vIdx[2], vIdx[3]));
            size_t vertAvail = 0u;
            const uint8_t *verts = resolveFastGuestRange(
                rdram, runtime, ::ps3::le_load_u32(self + 0x0Cu), 1u, &vertAvail);
            if (__builtin_expect(verts == nullptr || static_cast<size_t>(maxV) * 12u + 12u > vertAvail, 0))
                return false;

            const uint32_t hitListAddr = ::ps3::le_load_u32(self + 0x18Cu);
            const uint8_t  closestOnly = self[0x181u];
            const uint32_t hitCount    = ::ps3::le_load_u32(self + 0x17Cu);
            const uint32_t hitRem      = ::ps3::le_load_u32(self + 0x140u);
            uint8_t *hitSlot = nullptr;
            if (hitListAddr != 0u && (closestOnly != 0u || hitRem != 0u))
            {
                const uint32_t slotAddr = closestOnly ? hitListAddr : (hitListAddr + (hitCount << 2u));
                hitSlot = resolveFastGuestRange(rdram, runtime, slotAddr, 4u);
                if (__builtin_expect(hitSlot == nullptr, 0))
                    return false;
            }

            const uint32_t aabbBits = ::ps3::le_load_u16(poly + 0x0Au);
            const uint32_t pMinX = ::ps3::le_load_u32(verts + static_cast<size_t>(vIdx[(aabbBits       ) & 3u]) * 12u + 0u);
            const uint32_t pMaxX = ::ps3::le_load_u32(verts + static_cast<size_t>(vIdx[(aabbBits >>  2u) & 3u]) * 12u + 0u);
            const uint32_t pMinY = ::ps3::le_load_u32(verts + static_cast<size_t>(vIdx[(aabbBits >>  4u) & 3u]) * 12u + 4u);
            const uint32_t pMaxY = ::ps3::le_load_u32(verts + static_cast<size_t>(vIdx[(aabbBits >>  6u) & 3u]) * 12u + 4u);
            const uint32_t pMinZ = ::ps3::le_load_u32(verts + static_cast<size_t>(vIdx[(aabbBits >>  8u) & 3u]) * 12u + 8u);
            const uint32_t pMaxZ = ::ps3::le_load_u32(verts + static_cast<size_t>(vIdx[(aabbBits >> 10u) & 3u]) * 12u + 8u);

            const uint32_t e0x = ::ps3::le_load_u32(self + 0xE0u);
            const uint32_t e0y = ::ps3::le_load_u32(self + 0xE4u);
            const uint32_t e0z = ::ps3::le_load_u32(self + 0xE8u);
            const uint32_t e0w = ::ps3::le_load_u32(self + 0x9Cu);
            const uint32_t f0x = ::ps3::le_load_u32(self + 0xF0u);
            const uint32_t f0y = ::ps3::le_load_u32(self + 0xF4u);
            const uint32_t f0z = ::ps3::le_load_u32(self + 0xF8u);
            const uint32_t f0w = ::ps3::le_load_u32(self + 0xACu);

            const int32_t ke0x = ps2FloatBitsKey(e0x), kf0x = ps2FloatBitsKey(f0x);
            const int32_t ke0y = ps2FloatBitsKey(e0y), kf0y = ps2FloatBitsKey(f0y);
            const int32_t ke0z = ps2FloatBitsKey(e0z), kf0z = ps2FloatBitsKey(f0z);
            const int32_t ke0w = ps2FloatBitsKey(e0w), kf0w = ps2FloatBitsKey(f0w);

            const int32_t krMinX = (ke0x <= kf0x) ? ke0x : kf0x;
            const int32_t krMaxX = (ke0x >= kf0x) ? ke0x : kf0x;
            const int32_t krMinY = (ke0y <= kf0y) ? ke0y : kf0y;
            const int32_t krMaxY = (ke0y >= kf0y) ? ke0y : kf0y;
            const int32_t krMinZ = (ke0z <= kf0z) ? ke0z : kf0z;
            const int32_t krMaxZ = (ke0z >= kf0z) ? ke0z : kf0z;

            ::ps3::le_store_u32(poly + 0x10u, flags | 4u);
            ::ps3::le_store_u32(self + 0x90u, (ke0x <= kf0x) ? e0x : f0x);
            ::ps3::le_store_u32(self + 0x94u, (ke0y <= kf0y) ? e0y : f0y);
            ::ps3::le_store_u32(self + 0x98u, (ke0z <= kf0z) ? e0z : f0z);
            ::ps3::le_store_u32(self + 0x9Cu, (ke0w <= kf0w) ? e0w : f0w);
            ::ps3::le_store_u32(self + 0xA0u, (ke0x >= kf0x) ? e0x : f0x);
            ::ps3::le_store_u32(self + 0xA4u, (ke0y >= kf0y) ? e0y : f0y);
            ::ps3::le_store_u32(self + 0xA8u, (ke0z >= kf0z) ? e0z : f0z);
            ::ps3::le_store_u32(self + 0xACu, (ke0w >= kf0w) ? e0w : f0w);

            // Exact func_133408 overlap test (X, Z, Y order; pure GPR).
            const bool separated =
                (ps2FloatBitsKey(pMaxX) < krMinX) ||
                (krMaxX < ps2FloatBitsKey(pMinX)) ||
                (ps2FloatBitsKey(pMaxZ) < krMinZ) ||
                (krMaxZ < ps2FloatBitsKey(pMinZ)) ||
                (ps2FloatBitsKey(pMaxY) < krMinY) ||
                (krMaxY < ps2FloatBitsKey(pMinY));

            if (__builtin_expect(separated, 1))
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const float fe0x = ::ps3::bits_to_f32(e0x);
            const float fe0y = ::ps3::bits_to_f32(e0y);
            const float fe0z = ::ps3::bits_to_f32(e0z);
            const float ff0x = ::ps3::bits_to_f32(f0x);
            const float ff0y = ::ps3::bits_to_f32(f0y);
            const float ff0z = ::ps3::bits_to_f32(f0z);

            const uint8_t *vp0 = verts + static_cast<size_t>(vIdx[0]) * 12u;
            const uint8_t *vp1 = verts + static_cast<size_t>(vIdx[1]) * 12u;
            const uint8_t *vp2 = verts + static_cast<size_t>(vIdx[2]) * 12u;
            const float v0x = ::ps3::le_load_f32(vp0 + 0u), v0y = ::ps3::le_load_f32(vp0 + 4u), v0z = ::ps3::le_load_f32(vp0 + 8u);
            const float v1x = ::ps3::le_load_f32(vp1 + 0u), v1y = ::ps3::le_load_f32(vp1 + 4u), v1z = ::ps3::le_load_f32(vp1 + 8u);
            const float v2x = ::ps3::le_load_f32(vp2 + 0u), v2y = ::ps3::le_load_f32(vp2 + 4u), v2z = ::ps3::le_load_f32(vp2 + 8u);

            float hx, hy, hz;
            bool hit;
            if ((flags & 1u) == 0u)
            {
                hit = colRayTriIntersect(ctx, fe0x, fe0y, fe0z, ff0x, ff0y, ff0z,
                                         v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, hx, hy, hz);
            }
            else
            {
                const uint8_t *vp3 = verts + static_cast<size_t>(vIdx[3]) * 12u;
                const float v3x = ::ps3::le_load_f32(vp3 + 0u), v3y = ::ps3::le_load_f32(vp3 + 4u), v3z = ::ps3::le_load_f32(vp3 + 8u);
                hit = colRayQuadIntersect(ctx, fe0x, fe0y, fe0z, ff0x, ff0y, ff0z,
                                          v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, v3x, v3y, v3z,
                                          nx, ny, nz, hx, hy, hz);
            }

            if (hit)
            {
                if (hitSlot != nullptr)
                {
                    ::ps3::le_store_u32(hitSlot, attrAddr);
                    if (closestOnly != 0u)
                    {
                        ::ps3::le_store_u32(self + 0x17Cu, 1u);
                    }
                    else
                    {
                        ::ps3::le_store_u32(self + 0x17Cu, hitCount + 1u);
                        ::ps3::le_store_u32(self + 0x140u, hitRem - 1u);
                    }
                }
                const float ddx = FPU_SUB_S(fe0x, hx);
                const float ddy = FPU_SUB_S(fe0y, hy);
                const float ddz = FPU_SUB_S(fe0z, hz);
                const float distSq = FPU_ADD_S(FPU_ADD_S(FPU_MUL_S(ddx, ddx), FPU_MUL_S(ddy, ddy)), FPU_MUL_S(ddz, ddz));
                ::ps3::le_store_f32(self + 0x184u, distSq);
                if (FPU_C_OLE_S(distSq, ::ps3::le_load_f32(self + 0x188u)))
                {
                    ::ps3::le_store_f32(self + 0x130u, nx);
                    ::ps3::le_store_f32(self + 0x134u, ny);
                    ::ps3::le_store_f32(self + 0x138u, nz);
                    ::ps3::le_store_f32(self + 0x188u, distSq);
                    ::ps3::le_store_f32(self + 0x120u, hx);
                    ::ps3::le_store_f32(self + 0x124u, hy);
                    ::ps3::le_store_f32(self + 0x128u, hz);
                    if (closestOnly != 0u)
                    {
                        ::ps3::le_store_f32(self + 0xF0u, hx);
                        ::ps3::le_store_f32(self + 0xF4u, hy);
                        ::ps3::le_store_f32(self + 0xF8u, hz);
                    }
                }
                self[0x180u] = 1u;
            }

            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x31BE88: Navmesh shortest-path iterative branch-and-bound DFS.
        bool fast_func_0031BE88(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint8_t *nav = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 0x14u);
            if (__builtin_expect(nav == nullptr, 0))
                return false;

            const uint32_t outPathAddr = GPR_U32(ctx, 5);
            const uint32_t outBufCap   = GPR_U32(ctx, 6);
            const uint32_t startNode   = GPR_U32(ctx, 7);
            const uint32_t goalNode    = GPR_U32(ctx, 8);
            const uint32_t maxDepth    = GPR_U32(ctx, 9);

            if (startNode == goalNode)
            {
                if (outBufCap != 0u)
                {
                    const uint32_t needBytes = (outBufCap >= 2u) ? 8u : 4u;
                    uint8_t *outPtr = resolveFastGuestRange(rdram, runtime, outPathAddr, needBytes);
                    if (__builtin_expect(outPtr == nullptr, 0))
                        return false;
                    ::ps3::le_store_u32(outPtr + 0u, goalNode);
                    if (outBufCap >= 2u)
                        ::ps3::le_store_u32(outPtr + 4u, 0xFFFFu);
                }
                ctx->f[0] = 0.0f;
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const int32_t numNodes = static_cast<int32_t>(::ps3::le_load_u32(nav + 0x10u));
            if (__builtin_expect(maxDepth < 2u || maxDepth > 256u ||
                                 numNodes <= 0 || numNodes > 1024 ||
                                 startNode >= static_cast<uint32_t>(numNodes), 0))
            {
                return false;
            }

            const uint32_t edgeBaseAddr = ::ps3::le_load_u32(nav + 0x04u);
            const uint32_t nodeBaseAddr = ::ps3::le_load_u32(nav + 0x0Cu);
            size_t edgeAvail = 0u;
            const uint8_t *nodes = resolveFastGuestRange(
                rdram, runtime, nodeBaseAddr, static_cast<uint32_t>(numNodes) * 32u);
            const uint8_t *edges = resolveFastGuestRange(rdram, runtime, edgeBaseAddr, 1u, &edgeAvail);
            if (__builtin_expect(nodes == nullptr || edges == nullptr, 0))
                return false;

            const float initInf = ::ps3::le_load_f32(rdram + 0x450E7Cu);
            uint32_t pathStack[258];
            int32_t  edgeCursor[258];
            uint32_t outLocal[258];
            uint8_t  visited[1024];
            float    bestDist[1024];

            std::memset(visited, 0, static_cast<size_t>(numNodes));
            for (int32_t i = 0; i < numNodes; ++i)
                bestDist[i] = initInf;

            pathStack[0] = startNode;
            pathStack[1] = 0xFFFFu;
            edgeCursor[0] = -1;
            int32_t depth = 1;
            float curDist = 0.0f;
            bool found = false;
            float bestGoalDist = 0.0f;
            uint32_t maxOutWritten = 0u;
            uint32_t iterGuard = 0u;

            while (depth > 0)
            {
                if (__builtin_expect(++iterGuard > 100000u, 0))
                    return false;

                const uint32_t s0 = pathStack[depth - 1];
                visited[s0] = 1u;
                bestDist[s0] = curDist;
                const int32_t eIdx = ++edgeCursor[depth - 1];

                if (s0 == goalNode)
                {
                    const uint32_t copyCnt = (outBufCap < static_cast<uint32_t>(depth + 1))
                                                 ? outBufCap
                                                 : static_cast<uint32_t>(depth + 1);
                    for (uint32_t k = 0u; k < copyCnt; ++k)
                        outLocal[k] = pathStack[k];
                    if (copyCnt > maxOutWritten)
                        maxOutWritten = copyCnt;
                    found = true;
                    bestGoalDist = curDist;

                    visited[s0] = 0u;
                    pathStack[depth] = 0xFFFFu;
                    --depth;
                    if (depth == 0)
                        break;
                    curDist = bestDist[pathStack[depth - 1]];
                    continue;
                }

                const uint8_t *nodePtr = nodes + static_cast<size_t>(s0) * 32u;
                const uint32_t edgeCount = ::ps3::le_load_u32(nodePtr + 0x14u);
                if (static_cast<uint32_t>(eIdx) < edgeCount)
                {
                    const uint32_t edgeListAddr = ::ps3::le_load_u32(nodePtr + 0x10u);
                    const uint8_t *edgeListEntry = resolveFastGuestRange(
                        rdram, runtime, edgeListAddr + static_cast<uint32_t>(eIdx) * 2u, 2u);
                    if (__builtin_expect(edgeListEntry == nullptr, 0))
                        return false;
                    const uint32_t edgeNum = ::ps3::le_load_u16(edgeListEntry);
                    if (__builtin_expect(static_cast<size_t>(edgeNum) * 12u + 12u > edgeAvail, 0))
                        return false;

                    const uint8_t *ep = edges + static_cast<size_t>(edgeNum) * 12u;
                    const uint32_t eFlags = ::ps3::le_load_u32(ep + 8u);
                    if ((eFlags & 0x40000000u) == 0u && static_cast<int32_t>(eFlags) < 0)
                        continue;

                    const uint32_t nodeB = ::ps3::le_load_u16(ep + 2u);
                    if ((eFlags & 0x20000000u) != 0u && nodeB == s0)
                        continue;

                    const uint32_t nodeA = ::ps3::le_load_u16(ep + 0u);
                    const uint32_t nextNode = (nodeA == s0) ? nodeB : ((nodeB == s0) ? nodeA : 0xFFFFFFFFu);
                    if (__builtin_expect(nextNode >= static_cast<uint32_t>(numNodes), 0))
                        return false;

                    if (visited[nextNode] == 1u)
                        continue;

                    const float newDist = FPU_ADD_S(curDist, ::ps3::le_load_f32(ep + 4u));
                    if (FPU_C_OLT_S(bestDist[nextNode], newDist))
                        continue;

                    if (static_cast<uint32_t>(depth) >= (maxDepth - 1u))
                        continue;

                    pathStack[depth] = nextNode;
                    pathStack[depth + 1] = 0xFFFFu;
                    edgeCursor[depth] = -1;
                    curDist = newDist;
                    ++depth;
                    continue;
                }

                visited[s0] = 0u;
                pathStack[depth] = 0xFFFFu;
                --depth;
                if (depth == 0)
                    break;
                curDist = bestDist[pathStack[depth - 1]];
            }

            if (found && maxOutWritten > 0u)
            {
                uint8_t *outPtr = resolveFastGuestRange(rdram, runtime, outPathAddr, maxOutWritten * 4u);
                if (__builtin_expect(outPtr == nullptr, 0))
                    return false;
                for (uint32_t k = 0u; k < maxOutWritten; ++k)
                    ::ps3::le_store_u32(outPtr + k * 4u, outLocal[k]);
            }

            ctx->f[0] = found ? bestGoalDist : initInf;
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // Bit-exact scalar Adjust_theta (0x1F7D48) helper.
        static inline __attribute__((always_inline)) float capAdjustThetaScalar(float x) noexcept
        {
            const float invPi = ::ps3::bits_to_f32(0x3EA2F983u);
            const float pi    = ::ps3::bits_to_f32(0x40490FDBu);
            const int32_t k0  = FPU_CVT_W_S(FPU_MUL_S(x, invPi));
            const int32_t xb  = static_cast<int32_t>(::ps3::f32_to_bits(x));
            const int32_t s   = (0 < xb) ? 1 : 0;
            const int32_t k   = (k0 + s) & ~1;
            return FPU_SUB_S(x, FPU_MUL_S(FPU_CVT_S_W(k), pi));
        }

        // Bit-exact shared polynomial for capVu0Sin (0x1F7EF0) + capVu0Cos (0x1F7FB8).
        static inline __attribute__((always_inline)) void capVu0SinCosScalar(
            const float coeff[4], uint16_t &vu0Status, float theta,
            float &sinOut, float &cosOut) noexcept
        {
            const float halfPi = ::ps3::bits_to_f32(0x3FC90FDBu);
            const bool neg = FPU_C_OLT_S(theta, 0.0f);
            const float y  = neg ? FPU_ADD_S(halfPi, theta) : FPU_SUB_S(halfPi, theta);
            const float y2 = y * y;
            float v8x = coeff[0] * y;
            float v8y = coeff[1] * y;
            float v8z = coeff[2] * y;
            float v8w = coeff[3] * y;
            v8x *= y2; v8y *= y2; v8z *= y2; v8w *= y2;
            v8x *= y2; v8y *= y2; v8z *= y2;
            float p = y + v8w;
            v8x *= y2; v8y *= y2;
            p += v8z;
            v8x *= y2;
            p += v8y;
            p += v8x;
            cosOut = p;
            const float q = ps2VuSqrt(vu0Status, 1.0f - p * p);
            sinOut = neg ? -q : q;
        }

        // 0x2AA6E0: cIDBase::calcEntries(this) — 2D HUD/UI hierarchy transform (core helper).
        static inline bool run_cIDBase_calcEntries(
            uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t selfAddr)
        {
            const uint8_t *self = resolveFastGuestRange(rdram, runtime, selfAddr, 0x10u);
            if (__builtin_expect(self == nullptr, 0))
                return false;

            const int32_t count = static_cast<int32_t>(::ps3::le_load_u32(self + 0x0Cu));
            if (count <= 0)
                return true;
            if (__builtin_expect(count > 2048, 0))
                return false;

            const uint32_t baseAddr = ::ps3::le_load_u32(self + 0x04u);
            const uint32_t totalBytes = static_cast<uint32_t>(count) * 0xACu;
            if (__builtin_expect(baseAddr == 0u ||
                                 (baseAddr < selfAddr + 0x10u && selfAddr < baseAddr + totalBytes), 0))
            {
                return false;
            }

            uint8_t *entries = resolveFastGuestRange(rdram, runtime, baseAddr, totalBytes);
            if (__builtin_expect(entries == nullptr, 0))
                return false;

            // Pre-validate every parent chain pointer before mutating any entry.
            for (int32_t i = 0; i < count; ++i)
            {
                const uint8_t *e = entries + static_cast<uint32_t>(i) * 0xACu;
                if (static_cast<int8_t>(e[0x29u]) < 0)
                    continue;
                uint32_t pAddr = ::ps3::le_load_u32(e + 0x20u);
                uint32_t depth = 0u;
                while (pAddr != 0u)
                {
                    if (__builtin_expect(++depth > 64u, 0))
                        return false;
                    const uint8_t *p = ((pAddr - baseAddr) <= totalBytes - 0xACu)
                                           ? (entries + (pAddr - baseAddr))
                                           : resolveFastGuestRange(rdram, runtime, pAddr, 0xACu);
                    if (__builtin_expect(p == nullptr, 0))
                        return false;
                    pAddr = ::ps3::le_load_u32(p + 0x20u);
                }
            }

            const float sinCosCoeff[4] = {
                ::ps3::le_load_f32(rdram + 0x3BF140u),
                ::ps3::le_load_f32(rdram + 0x3BF144u),
                ::ps3::le_load_f32(rdram + 0x3BF148u),
                ::ps3::le_load_f32(rdram + 0x3BF14Cu),
            };

            auto resolveParent = [&](uint32_t pAddr) noexcept -> const uint8_t * {
                return ((pAddr - baseAddr) <= totalBytes - 0xACu)
                           ? (entries + (pAddr - baseAddr))
                           : resolveFastGuestRange(rdram, runtime, pAddr, 0xACu);
            };

            for (int32_t i = 0; i < count; ++i)
            {
                uint8_t *e = entries + static_cast<uint32_t>(i) * 0xACu;
                const float f40 = ::ps3::le_load_f32(e + 0x40u);
                const float f44 = ::ps3::le_load_f32(e + 0x44u);
                float sx = f40;
                float sy = f44;
                float e58 = f40;
                float e5C = f44;
                float ang = 0.0f;

                const uint32_t eFlags = ::ps3::le_load_u32(e + 0x2Cu);
                const bool hasParentWalk = (static_cast<int8_t>(e[0x29u]) >= 0);

                if (hasParentWalk)
                {
                    uint32_t pAddr = ::ps3::le_load_u32(e + 0x20u);
                    while (pAddr != 0u)
                    {
                        const uint8_t *p = resolveParent(pAddr);
                        const float p40 = ::ps3::le_load_f32(p + 0x40u);
                        const float p44 = ::ps3::le_load_f32(p + 0x44u);
                        if ((eFlags & 0x40000000u) != 0u)
                        {
                            e58 = FPU_MUL_S(e58, p40);
                            e5C = FPU_MUL_S(e5C, p44);
                        }
                        sx = FPU_MUL_S(sx, p40);
                        sy = FPU_MUL_S(sy, p44);
                        if ((e[0x2Cu] & 0x80u) == 0u)
                        {
                            const float p48 = ::ps3::le_load_f32(p + 0x48u);
                            if (!FPU_C_EQ_S(p48, 0.0f))
                                ang = capAdjustThetaScalar(FPU_ADD_S(ang, p48));
                        }
                        pAddr = ::ps3::le_load_u32(p + 0x20u);
                    }
                }

                ::ps3::le_store_f32(e + 0x58u, e58);
                ::ps3::le_store_f32(e + 0x5Cu, e5C);

                const float f38 = ::ps3::le_load_f32(e + 0x38u);
                const float f3C = ::ps3::le_load_f32(e + 0x3Cu);
                float r94, r98;
                if (FPU_C_EQ_S(ang, 0.0f))
                {
                    r94 = f38;
                    r98 = f3C;
                }
                else
                {
                    float s, c;
                    capVu0SinCosScalar(sinCosCoeff, ctx->vu0_status, ang, s, c);
                    r98 = FPU_ADD_S(FPU_MUL_S(s, f38), FPU_MUL_S(c, f3C));
                    r94 = FPU_SUB_S(FPU_MUL_S(c, f38), FPU_MUL_S(s, f3C));
                }

                if ((eFlags & 0x04000000u) != 0u)
                {
                    r94 = FPU_MUL_S(r94, sx);
                    r98 = FPU_MUL_S(r98, sy);
                }
                ::ps3::le_store_f32(e + 0x94u, r94);
                ::ps3::le_store_f32(e + 0x98u, r98);

                ang = capAdjustThetaScalar(FPU_ADD_S(ang, ::ps3::le_load_f32(e + 0x48u)));
                ::ps3::le_store_f32(e + 0x60u, ang);

                float posX = r94;
                float posY = r98;
                uint8_t col[4] = { e[0x4Cu], e[0x4Du], e[0x4Eu], e[0x4Fu] };
                float offX = ::ps3::le_load_f32(e + 0x30u);
                float offY = ::ps3::le_load_f32(e + 0x34u);

                if (hasParentWalk)
                {
                    uint32_t pAddr = ::ps3::le_load_u32(e + 0x20u);
                    while (pAddr != 0u)
                    {
                        const uint8_t *p = resolveParent(pAddr);
                        const uint32_t pFlags = ::ps3::le_load_u32(p + 0x2Cu);
                        if (((pFlags >> 4u) & 1u) != 0u)
                            e[0x88u] = p[0x88u];
                        posX = FPU_ADD_S(posX, ::ps3::le_load_f32(p + 0x94u));
                        posY = FPU_ADD_S(posY, ::ps3::le_load_f32(p + 0x98u));
                        offX = FPU_ADD_S(offX, ::ps3::le_load_f32(p + 0x30u));
                        offY = FPU_ADD_S(offY, ::ps3::le_load_f32(p + 0x34u));
                        if (((pFlags | eFlags) & 0x10000000u) == 0u)
                        {
                            // Exact for all u8*u8 in [0..65025]: trunc((a*b)*(1/128.0f)) == (a*b)>>7.
                            col[0] = static_cast<uint8_t>((static_cast<uint32_t>(col[0]) * p[0x4Cu]) >> 7u);
                            col[1] = static_cast<uint8_t>((static_cast<uint32_t>(col[1]) * p[0x4Du]) >> 7u);
                            col[2] = static_cast<uint8_t>((static_cast<uint32_t>(col[2]) * p[0x4Eu]) >> 7u);
                            col[3] = static_cast<uint8_t>((static_cast<uint32_t>(col[3]) * p[0x4Fu]) >> 7u);
                        }
                        pAddr = ::ps3::le_load_u32(p + 0x20u);
                    }
                }

                e[0x64u] = col[0];
                e[0x65u] = col[1];
                e[0x66u] = col[2];
                e[0x67u] = col[3];
                ::ps3::le_store_f32(e + 0x50u, FPU_ADD_S(posX, offX));
                ::ps3::le_store_f32(e + 0x54u, FPU_ADD_S(posY, offY));
            }
            return true;
        }

        bool fast_cIDBase_calcEntries(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            if (!run_cIDBase_calcEntries(rdram, ctx, runtime, GPR_U32(ctx, 4)))
                return false;
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x107360: Capsule-vs-sphere/cylinder pushout (pure FPR + 3x4 local matrix ops, 0 LHS).
        bool fast_func_00107360(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t listAddr = GPR_U32(ctx, 6);
            if (listAddr == 0u)
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            uint8_t *p1 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 12u);
            uint8_t *p0 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 12u);
            const uint8_t *list = resolveFastGuestRange(rdram, runtime, listAddr, 8u);
            if (__builtin_expect(p1 == nullptr || p0 == nullptr || list == nullptr, 0))
                return false;

            const int32_t count = static_cast<int32_t>(::ps3::le_load_u32(list + 0u));
            if (__builtin_expect(count < 0 || count > 2048, 0))
                return false;

            const uint8_t *items = nullptr;
            if (count > 0)
            {
                items = resolveFastGuestRange(
                    rdram, runtime, ::ps3::le_load_u32(list + 4u), static_cast<uint32_t>(count) * 0xC0u);
                if (__builtin_expect(items == nullptr, 0))
                    return false;
            }

            float v0x = ::ps3::le_load_f32(p0 + 0u);
            float v0y = ::ps3::le_load_f32(p0 + 4u);
            float v0z = ::ps3::le_load_f32(p0 + 8u);
            float v1x = ::ps3::le_load_f32(p1 + 0u);
            float v1y = ::ps3::le_load_f32(p1 + 4u);
            float v1z = ::ps3::le_load_f32(p1 + 8u);

            float dx = FPU_SUB_S(v1x, v0x);
            float dy = FPU_SUB_S(v1y, v0y);
            float dz = FPU_SUB_S(v1z, v0z);
            if (FPU_C_EQ_S(dx, 0.0f) && FPU_C_EQ_S(dy, 0.0f) && FPU_C_EQ_S(dz, 0.0f))
                dy = 1.0f;

            const float dLenSq = FPU_ADD_S(FPU_ADD_S(FPU_MUL_S(dx, dx), FPU_MUL_S(dy, dy)), FPU_MUL_S(dz, dz));
            const float lenDVu = ps2VuSqrt(ctx->vu0_status, dLenSq);
            float dirX = 0.0f, dirY = 0.0f, dirZ = 0.0f;
            if (FPU_C_OLT_S(0.0f, lenDVu))
            {
                const float inv = ps2FpuDivide(ctx->fcr31, 1.0f, lenDVu);
                dirX = FPU_MUL_S(dx, inv);
                dirY = FPU_MUL_S(dy, inv);
                dirZ = FPU_MUL_S(dz, inv);
            }

            if (FPU_C_EQ_S(ps2FpuSqrt(ctx->fcr31, dLenSq), 0.0f))
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const float invDLenSq = ps2FpuDivide(ctx->fcr31, 1.0f, dLenSq);

            auto applyMat3x4 = [](const uint8_t *m, float ix, float iy, float iz,
                                  float &ox, float &oy, float &oz) noexcept {
                const float m00 = ::ps3::le_load_f32(m + 0x00u);
                const float m01 = ::ps3::le_load_f32(m + 0x04u);
                const float m02 = ::ps3::le_load_f32(m + 0x08u);
                const float m10 = ::ps3::le_load_f32(m + 0x10u);
                const float m11 = ::ps3::le_load_f32(m + 0x14u);
                const float m12 = ::ps3::le_load_f32(m + 0x18u);
                const float m20 = ::ps3::le_load_f32(m + 0x20u);
                const float m21 = ::ps3::le_load_f32(m + 0x24u);
                const float m22 = ::ps3::le_load_f32(m + 0x28u);
                const float m30 = ::ps3::le_load_f32(m + 0x30u);
                const float m31 = ::ps3::le_load_f32(m + 0x34u);
                const float m32 = ::ps3::le_load_f32(m + 0x38u);
                ox = ((m00 * ix + m10 * iy) + m20 * iz) + m30;
                oy = ((m01 * ix + m11 * iy) + m21 * iz) + m31;
                oz = ((m02 * ix + m12 * iy) + m22 * iz) + m32;
            };

            for (int32_t k = 0; k < count; ++k)
            {
                const uint8_t *it = items + static_cast<size_t>(k) * 0xC0u;
                const uint32_t type = ::ps3::le_load_u32(it + 0u);
                if (type == 0u)
                {
                    const float cx = ::ps3::le_load_f32(it + 0x90u);
                    const float cy = ::ps3::le_load_f32(it + 0x94u);
                    const float cz = ::ps3::le_load_f32(it + 0x98u);
                    const float r  = ::ps3::le_load_f32(it + 0xB0u);
                    const float r2 = FPU_MUL_S(r, r);

                    const float proj = FPU_ADD_S(
                        FPU_ADD_S(FPU_MUL_S(FPU_SUB_S(cx, v0x), dx), FPU_MUL_S(FPU_SUB_S(cy, v0y), dy)),
                        FPU_MUL_S(FPU_SUB_S(cz, v0z), dz));
                    const float t = FPU_MUL_S(proj, invDLenSq);

                    float dfx = FPU_SUB_S(FPU_ADD_S(FPU_MUL_S(dirX, t), v0x), cx);
                    float dfy = FPU_SUB_S(FPU_ADD_S(FPU_MUL_S(dirY, t), v0y), cy);
                    float dfz = FPU_SUB_S(FPU_ADD_S(FPU_MUL_S(dirZ, t), v0z), cz);
                    const float distSq = FPU_ADD_S(FPU_ADD_S(FPU_MUL_S(dfx, dfx), FPU_MUL_S(dfy, dfy)), FPU_MUL_S(dfz, dfz));
                    if (FPU_C_OLE_S(r2, distSq))
                        continue;

                    const float c0x = FPU_SUB_S(cx, v0x), c0y = FPU_SUB_S(cy, v0y), c0z = FPU_SUB_S(cz, v0z);
                    const float d0Sq = FPU_ADD_S(FPU_ADD_S(FPU_MUL_S(c0x, c0x), FPU_MUL_S(c0y, c0y)), FPU_MUL_S(c0z, c0z));
                    if (FPU_C_OLT_S(r2, d0Sq))
                    {
                        const float c1x = FPU_SUB_S(cx, v1x), c1y = FPU_SUB_S(cy, v1y), c1z = FPU_SUB_S(cz, v1z);
                        const float d1Sq = FPU_ADD_S(FPU_ADD_S(FPU_MUL_S(c1x, c1x), FPU_MUL_S(c1y, c1y)), FPU_MUL_S(c1z, c1z));
                        if (FPU_C_OLT_S(r2, d1Sq))
                        {
                            if (FPU_C_OLT_S(proj, 0.0f) || FPU_C_OLE_S(dLenSq, proj))
                                continue;
                        }
                    }

                    const float push = FPU_SUB_S(r, ps2FpuSqrt(ctx->fcr31, distSq));
                    if (FPU_C_EQ_S(dfx, 0.0f) && FPU_C_EQ_S(dfy, 0.0f) && FPU_C_EQ_S(dfz, 0.0f))
                        dfy = 1.0f;

                    const float diffLen = ps2VuSqrt(
                        ctx->vu0_status,
                        FPU_ADD_S(FPU_ADD_S(FPU_MUL_S(dfx, dfx), FPU_MUL_S(dfy, dfy)), FPU_MUL_S(dfz, dfz)));
                    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
                    if (FPU_C_OLT_S(0.0f, diffLen))
                    {
                        const float inv = ps2FpuDivide(ctx->fcr31, 1.0f, diffLen);
                        nx = FPU_MUL_S(dfx, inv);
                        ny = FPU_MUL_S(dfy, inv);
                        nz = FPU_MUL_S(dfz, inv);
                    }
                    const float px = FPU_MUL_S(nx, push);
                    const float py = FPU_MUL_S(ny, push);
                    const float pz = FPU_MUL_S(nz, push);
                    v0x = FPU_ADD_S(v0x, px); v0y = FPU_ADD_S(v0y, py); v0z = FPU_ADD_S(v0z, pz);
                    v1x = FPU_ADD_S(v1x, px); v1y = FPU_ADD_S(v1y, py); v1z = FPU_ADD_S(v1z, pz);
                }
                else
                {
                    float lv0x, lv0y, lv0z, lv1x, lv1y, lv1z;
                    applyMat3x4(it + 0x50u, v0x, v0y, v0z, lv0x, lv0y, lv0z);
                    applyMat3x4(it + 0x50u, v1x, v1y, v1z, lv1x, lv1y, lv1z);

                    const float ldx = FPU_SUB_S(lv1x, lv0x);
                    const float ldy = FPU_SUB_S(lv1y, lv0y);
                    const float ldz = FPU_SUB_S(lv1z, lv0z);
                    const float xz0 = FPU_ADD_S(FPU_MUL_S(lv0x, lv0x), FPU_MUL_S(lv0z, lv0z));
                    const float xz1 = FPU_ADD_S(FPU_MUL_S(lv1x, lv1x), FPU_MUL_S(lv1z, lv1z));
                    const float dot = FPU_ADD_S(FPU_MUL_S(FPU_NEG_S(lv0x), ldx), FPU_MUL_S(FPU_NEG_S(lv0z), ldz));
                    const float segXZ = FPU_ADD_S(FPU_MUL_S(ldx, ldx), FPU_MUL_S(ldz, ldz));
                    const float r  = ::ps3::le_load_f32(it + 0xB0u);
                    const float r2 = FPU_MUL_S(r, r);

                    if (FPU_C_OLT_S(r2, xz0) && FPU_C_OLT_S(r2, xz1))
                    {
                        if (FPU_C_OLT_S(dot, 0.0f) || FPU_C_OLE_S(segXZ, dot))
                            continue;
                    }

                    const float t = ps2FpuDivide(ctx->fcr31, dot, segXZ);
                    const float segLen = ps2VuSqrt(
                        ctx->vu0_status,
                        FPU_ADD_S(FPU_ADD_S(FPU_MUL_S(ldx, ldx), FPU_MUL_S(ldy, ldy)), FPU_MUL_S(ldz, ldz)));
                    float nsx = 0.0f, nsy = 0.0f, nsz = 0.0f;
                    if (FPU_C_OLT_S(0.0f, segLen))
                    {
                        const float inv = ps2FpuDivide(ctx->fcr31, 1.0f, segLen);
                        nsx = FPU_MUL_S(ldx, inv);
                        nsy = FPU_MUL_S(ldy, inv);
                        nsz = FPU_MUL_S(ldz, inv);
                    }

                    const float px = FPU_ADD_S(FPU_MUL_S(nsx, t), lv0x);
                    const float py = FPU_ADD_S(FPU_MUL_S(nsy, t), lv0y);
                    const float pz = FPU_ADD_S(FPU_MUL_S(nsz, t), lv0z);
                    if (FPU_C_OLT_S(py, 0.0f))
                        continue;
                    if (FPU_C_OLT_S(::ps3::le_load_f32(it + 0xB4u), py))
                        continue;

                    const float pXZ = FPU_ADD_S(FPU_MUL_S(px, px), FPU_MUL_S(pz, pz));
                    if (FPU_C_OLE_S(r2, pXZ))
                        continue;

                    const float push = FPU_SUB_S(r, ps2FpuSqrt(ctx->fcr31, pXZ));
                    if (FPU_C_EQ_S(px, 0.0f) && FPU_C_EQ_S(pz, 0.0f))
                        continue;

                    const float lenP = ps2VuSqrt(ctx->vu0_status, pXZ);
                    float nx = 0.0f, nz = 0.0f;
                    if (FPU_C_OLT_S(0.0f, lenP))
                    {
                        const float inv = ps2FpuDivide(ctx->fcr31, 1.0f, lenP);
                        nx = FPU_MUL_S(px, inv);
                        nz = FPU_MUL_S(pz, inv);
                    }
                    const float pushX = FPU_MUL_S(nx, push);
                    const float pushZ = FPU_MUL_S(nz, push);
                    lv0x = FPU_ADD_S(lv0x, pushX);
                    lv0z = FPU_ADD_S(lv0z, pushZ);
                    lv1x = FPU_ADD_S(lv1x, pushX);
                    lv1z = FPU_ADD_S(lv1z, pushZ);

                    applyMat3x4(it + 0x10u, lv0x, lv0y, lv0z, v0x, v0y, v0z);
                    applyMat3x4(it + 0x10u, lv1x, lv1y, lv1z, v1x, v1y, v1z);
                }
            }

            ::ps3::le_store_f32(p0 + 0u, v0x);
            ::ps3::le_store_f32(p0 + 4u, v0y);
            ::ps3::le_store_f32(p0 + 8u, v0z);
            ::ps3::le_store_f32(p1 + 0u, v1x);
            ::ps3::le_store_f32(p1 + 4u, v1y);
            ::ps3::le_store_f32(p1 + 8u, v1z);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x1067B8: Sphere-list angle/pushout fast-rejection (zero-mutation fallback on rare hit).
        bool fast_func_001067B8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t listAddr = GPR_U32(ctx, 6);
            if (listAddr == 0u)
            {
                SET_GPR_U64(ctx, 2, 0ull);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const uint8_t *p1   = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 12u);
            const uint8_t *p0   = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 12u);
            const uint8_t *list = resolveFastGuestRange(rdram, runtime, listAddr, 8u);
            if (__builtin_expect(p1 == nullptr || p0 == nullptr || list == nullptr, 0))
                return false;

            const float p1x = ::ps3::le_load_f32(p1 + 0u);
            const float p1y = ::ps3::le_load_f32(p1 + 4u);
            const float p1z = ::ps3::le_load_f32(p1 + 8u);
            const float dx0 = p1x - ::ps3::le_load_f32(p0 + 0u);
            const float dy0 = p1y - ::ps3::le_load_f32(p0 + 4u);
            const float dz0 = p1z - ::ps3::le_load_f32(p0 + 8u);
            const float len = ps2FpuSqrt(ctx->fcr31, (dx0 * dx0 + dy0 * dy0) + dz0 * dz0);
            if (__builtin_expect(!FPU_C_EQ_S(len, len), 0))
                return false;

            const uint32_t count = ::ps3::le_load_u32(list + 0u);
            if (count == 0u)
            {
                SET_GPR_U64(ctx, 2, 0ull);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            if (__builtin_expect(count > 2048u, 0))
                return false;

            const uint8_t *items = resolveFastGuestRange(
                rdram, runtime, ::ps3::le_load_u32(list + 4u), count * 0xC0u);
            if (__builtin_expect(items == nullptr, 0))
                return false;

            for (uint32_t i = 0u; i < count; ++i)
            {
                const uint8_t *it = items + static_cast<size_t>(i) * 0xC0u;
                const float dx = FPU_SUB_S(p1x, ::ps3::le_load_f32(it + 0x90u));
                const float dy = FPU_SUB_S(p1y, ::ps3::le_load_f32(it + 0x94u));
                const float dz = FPU_SUB_S(p1z, ::ps3::le_load_f32(it + 0x98u));
                const float r  = ::ps3::le_load_f32(it + 0xB0u);
                const float distSq = FPU_ADD_S(FPU_ADD_S(FPU_MUL_S(dx, dx), FPU_MUL_S(dy, dy)), FPU_MUL_S(dz, dz));
                if (FPU_C_OLT_S(distSq, FPU_MUL_S(r, r)))
                    return false; // Rare sphere hit: fall back cleanly with zero mutations.
            }

            SET_GPR_U64(ctx, 2, 0ull);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // =====================================================================
        // Pass 18 Track 2: Stage 1-1 Top Real-PS3 EE Native HLEs
        // =====================================================================

        // Bit-exact Clover 16-bit float unpacker (func_00156508 / func_00156550).
        static inline __attribute__((always_inline)) float unpackCloverF16(uint16_t h) noexcept
        {
            const uint32_t s    = static_cast<uint32_t>(h) << 14u;
            const uint32_t bits = ((s << 2u) & 0x80000000u) |
                                  (((s & 0x1F800000u) + 0x28000000u) | (s & 0x007FFF00u));
            return ::ps3::bits_to_f32(bits);
        }

        // Pass 67: Zero-LHS integer->float and 1/dt lookup tables for Cell PPU animation evaluation.
        // Replaces 40-cycle GPR->stack->FPR LHS stalls on 8-bit quantized keyframes & timestamps,
        // and replaces 33-cycle hardware fdivs with 1-cycle L1 load + fmul.
        static constexpr std::array<float, 512> makeSmallU16ToF32Lut() noexcept
        {
            std::array<float, 512> lut{};
            for (size_t i = 0; i < 512; ++i)
                lut[i] = static_cast<float>(i);
            return lut;
        }
        static constexpr std::array<float, 256> makeInvDtLut() noexcept
        {
            std::array<float, 256> lut{};
            lut[0] = 0.0f;
            for (size_t i = 1; i < 256; ++i)
                lut[i] = 1.0f / static_cast<float>(i);
            return lut;
        }
        alignas(128) static constexpr std::array<float, 512> kSmallU16ToF32 = makeSmallU16ToF32Lut();
        alignas(128) static constexpr std::array<float, 256> kInvDtLut      = makeInvDtLut();

        static inline __attribute__((always_inline)) float smallTimeToF32(uint32_t v) noexcept
        {
            if (__builtin_expect(v < 512u, 1))
                return kSmallU16ToF32[v];
            return static_cast<float>(v);
        }

        // Precomputed per-actor animation frame decomposition hoisted ONCE outside the bone/channel loop.
        struct AnimFrameInfo
        {
            float    frame;
            float    frac;        // frame - float(truncI32)
            int32_t  truncI32;    // floor/trunc when frame >= 0 else 0
            int32_t  ceilI32;     // s1_i32
            uint64_t ceilU64;     // sign-extended ceilI32 as u64
            bool     fastIntCmp;  // frame >= 0.0f && frame < 65536.0f (guaranteed finite!)
            bool     exactInt;    // fastIntCmp && float(truncI32) == frame
        };

        static inline __attribute__((always_inline)) AnimFrameInfo makeAnimFrameInfo(float frame) noexcept
        {
            AnimFrameInfo fi{};
            fi.frame = frame;
            if (__builtin_expect(frame >= 0.0f && frame < 65536.0f, 1))
            {
                const int32_t tr   = static_cast<int32_t>(frame);
                const float   fTr  = smallTimeToF32(static_cast<uint32_t>(tr));
                const bool    ex   = (fTr == frame);
                const int32_t cl   = ex ? tr : (tr + 1);
                fi.truncI32   = tr;
                fi.ceilI32    = cl;
                fi.ceilU64    = static_cast<uint64_t>(static_cast<int64_t>(cl));
                fi.frac       = frame - fTr;
                fi.fastIntCmp = true;
                fi.exactInt   = ex;
            }
            else if (!(frame < 0.0f))
            {
                const int32_t tr = static_cast<int32_t>(frame);
                const float   fTr = static_cast<float>(tr);
                const int32_t cl = (fTr == frame) ? tr : (tr + 1);
                fi.truncI32   = tr;
                fi.ceilI32    = cl;
                fi.ceilU64    = static_cast<uint64_t>(static_cast<int64_t>(cl));
                fi.frac       = frame - fTr;
                fi.fastIntCmp = false;
                fi.exactInt   = false;
            }
            else
            {
                fi.truncI32   = 0;
                fi.ceilI32    = 0;
                fi.ceilU64    = 0ull;
                fi.frac       = 0.0f;
                fi.fastIntCmp = false;
                fi.exactInt   = false;
            }
            return fi;
        }

        // Inlined func_00159DA0: unpack current keyframe interval endpoints & tangents.
        // Pass 67: Returns unpacked (p0, p1, m0, m1) in registers via outCoeffs AND uses zero-LHS kSmallU16ToF32!
        static inline bool run_RecDecode_loadCoeffs(
            uint8_t *rdram, PS2Runtime *runtime, uint8_t *self, float outCoeffs[4]) noexcept
        {
            const uint8_t mode = self[0x00u];
            if (mode == 1u)
            {
                const uint8_t *base = resolveFastGuestRange(rdram, runtime, ::ps3::le_load_u32(self + 0x04u), 12u);
                const uint32_t curAddr = ::ps3::le_load_u32(self + 0x08u);
                const uint8_t *prev = resolveFastGuestRange(rdram, runtime, curAddr - 4u, 8u);
                if (__builtin_expect(base == nullptr || prev == nullptr, 0))
                    return false;
                const uint8_t *cur = prev + 4u;
                const float f21 = unpackCloverF16(::ps3::le_load_u16(base + 0u));
                const float f20 = unpackCloverF16(::ps3::le_load_u16(base + 2u));
                const float f1  = unpackCloverF16(::ps3::le_load_u16(base + 4u));
                const float f2  = unpackCloverF16(::ps3::le_load_u16(base + 6u));
                const float f4  = unpackCloverF16(::ps3::le_load_u16(base + 8u));
                const float f3  = unpackCloverF16(::ps3::le_load_u16(base + 10u));
                const float p1  = kSmallU16ToF32[cur[1]]  * f20 + f21;
                const float m1  = kSmallU16ToF32[cur[2]]  * f2  + f1;
                const float p0  = kSmallU16ToF32[prev[1]] * f20 + f21;
                const float m0  = kSmallU16ToF32[prev[3]] * f3  + f4;
                ::ps3::le_store_f32(self + 0x10u, p0);
                ::ps3::le_store_f32(self + 0x14u, p1);
                ::ps3::le_store_f32(self + 0x18u, m0);
                ::ps3::le_store_f32(self + 0x1Cu, m1);
                outCoeffs[0] = p0;
                outCoeffs[1] = p1;
                outCoeffs[2] = m0;
                outCoeffs[3] = m1;
                return true;
            }
            if (mode == 3u)
            {
                const uint8_t *base = resolveFastGuestRange(rdram, runtime, ::ps3::le_load_u32(self + 0x04u), 24u);
                const uint32_t curAddr = ::ps3::le_load_u32(self + 0x08u);
                const uint8_t *prev = resolveFastGuestRange(rdram, runtime, curAddr - 8u, 16u);
                if (__builtin_expect(base == nullptr || prev == nullptr, 0))
                    return false;
                const uint8_t *cur = prev + 8u;
                const float b00 = ::ps3::le_load_f32(base + 0x00u);
                const float b04 = ::ps3::le_load_f32(base + 0x04u);
                const float b08 = ::ps3::le_load_f32(base + 0x08u);
                const float b0C = ::ps3::le_load_f32(base + 0x0Cu);
                const float b10 = ::ps3::le_load_f32(base + 0x10u);
                const float b14 = ::ps3::le_load_f32(base + 0x14u);
                const float p1  = static_cast<float>(::ps3::le_load_u16(cur  + 2u)) * b04 + b00;
                const float m1  = static_cast<float>(::ps3::le_load_u16(cur  + 4u)) * b0C + b08;
                const float p0  = static_cast<float>(::ps3::le_load_u16(prev + 2u)) * b04 + b00;
                const float m0  = static_cast<float>(::ps3::le_load_u16(prev + 6u)) * b14 + b10;
                ::ps3::le_store_f32(self + 0x10u, p0);
                ::ps3::le_store_f32(self + 0x14u, p1);
                ::ps3::le_store_f32(self + 0x18u, m0);
                ::ps3::le_store_f32(self + 0x1Cu, m1);
                outCoeffs[0] = p0;
                outCoeffs[1] = p1;
                outCoeffs[2] = m0;
                outCoeffs[3] = m1;
                return true;
            }
            if (mode == 5u)
            {
                const uint32_t curAddr = ::ps3::le_load_u32(self + 0x08u);
                const uint8_t *prev = resolveFastGuestRange(rdram, runtime, curAddr - 16u, 32u);
                if (__builtin_expect(prev == nullptr, 0))
                    return false;
                const uint8_t *cur = prev + 16u;
                const uint32_t u0 = ::ps3::le_load_u32(prev + 0x04u);
                const uint32_t u1 = ::ps3::le_load_u32(cur  + 0x04u);
                const uint32_t u2 = ::ps3::le_load_u32(prev + 0x0Cu);
                const uint32_t u3 = ::ps3::le_load_u32(cur  + 0x08u);
                ::ps3::le_store_u32(self + 0x10u, u0);
                ::ps3::le_store_u32(self + 0x14u, u1);
                ::ps3::le_store_u32(self + 0x18u, u2);
                ::ps3::le_store_u32(self + 0x1Cu, u3);
                outCoeffs[0] = ::ps3::bits_to_f32(u0);
                outCoeffs[1] = ::ps3::bits_to_f32(u1);
                outCoeffs[2] = ::ps3::bits_to_f32(u2);
                outCoeffs[3] = ::ps3::bits_to_f32(u3);
                return true;
            }
            return true;
        }

        // Shared RecDecode core (0x159AD0) used by both fast_func_00159AD0 and fast_func_00158328.
        static inline bool run_RecDecode_core(
            uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
            uint32_t selfAddr, uint32_t a1, uint32_t a2Addr, const AnimFrameInfo &fi, float &outVal) noexcept
        {
            uint8_t *self = resolveFastGuestRange(rdram, runtime, selfAddr, 0x20u);
            if (__builtin_expect(self == nullptr, 0))
                return false;

            uint8_t mode = self[0x00u];
            if (mode == 0u)
            {
                outVal = ::ps3::le_load_f32(self + 0x10u);
                return true;
            }

            const float    frame = fi.frame;
            const uint64_t s1U64 = fi.ceilU64;

            // If frame < current interval start, rewind via inlined RecDecode_readHeader (0x1599B0).
            uint16_t curT0 = ::ps3::le_load_u16(self + 0x0Cu);
            uint16_t curT1 = ::ps3::le_load_u16(self + 0x0Eu);
            float    coeffs[4];
            bool     haveCoeffs = false;

            const bool needRewind = fi.fastIntCmp
                ? (fi.truncI32 < static_cast<int32_t>(curT0))
                : (frame < static_cast<float>(curT0));
            if (__builtin_expect(needRewind, 0))
            {
                const uint8_t *a2 = resolveFastGuestRange(rdram, runtime, a2Addr, 12u);
                if (__builtin_expect(a2 == nullptr, 0))
                    return false;
                const uint32_t hdr = ::ps3::le_load_u32(a2 + 0u);
                const uint16_t hdrCnt = ::ps3::le_load_u16(a2 + 2u);
                const uint32_t hdrVal = ::ps3::le_load_u32(a2 + 8u);
                const uint8_t m = static_cast<uint8_t>((hdr >> 12u) & 0xFu);
                // Pre-validate data pointer before mutating `self`.
                if (m == 1u && hdrCnt >= 2u)
                {
                    if (__builtin_expect(resolveFastGuestRange(rdram, runtime, a1 + hdrVal, 0x14u) == nullptr, 0))
                        return false;
                }
                else if (m == 3u && hdrCnt >= 2u)
                {
                    if (__builtin_expect(resolveFastGuestRange(rdram, runtime, a1 + hdrVal, 0x28u) == nullptr, 0))
                        return false;
                }
                else if (m == 5u && hdrCnt >= 2u)
                {
                    if (__builtin_expect(resolveFastGuestRange(rdram, runtime, a1 + hdrVal, 0x20u) == nullptr, 0))
                        return false;
                }

                self[0x00u] = m;
                if (m == 1u)
                {
                    const uint32_t p = a1 + hdrVal;
                    ::ps3::le_store_u32(self + 0x04u, p);
                    ::ps3::le_store_u32(self + 0x08u, p + 0x0Cu);
                    if (hdrCnt < 2u)
                    {
                        ::ps3::le_store_u32(self + 0x10u, 0u);
                        self[0x00u] = 0u;
                    }
                    else
                    {
                        curT0 = 0u;
                        ::ps3::le_store_u16(self + 0x0Cu, 0u);
                        ::ps3::le_store_u32(self + 0x08u, p + 0x10u);
                        const uint8_t *kp = resolveFastGuestRange(rdram, runtime, p + 0x10u, 1u);
                        curT1 = static_cast<uint16_t>(*kp);
                        ::ps3::le_store_u16(self + 0x0Eu, curT1);
                        haveCoeffs = run_RecDecode_loadCoeffs(rdram, runtime, self, coeffs);
                    }
                }
                else if (m == 3u)
                {
                    const uint32_t p = a1 + hdrVal;
                    ::ps3::le_store_u32(self + 0x04u, p);
                    ::ps3::le_store_u32(self + 0x08u, p + 0x18u);
                    if (hdrCnt < 2u)
                    {
                        ::ps3::le_store_u32(self + 0x10u, 0u);
                        self[0x00u] = 0u;
                    }
                    else
                    {
                        curT0 = 0u;
                        ::ps3::le_store_u16(self + 0x0Cu, 0u);
                        ::ps3::le_store_u32(self + 0x08u, p + 0x20u);
                        const uint8_t *kp = resolveFastGuestRange(rdram, runtime, p + 0x20u, 2u);
                        curT1 = ::ps3::le_load_u16(kp);
                        ::ps3::le_store_u16(self + 0x0Eu, curT1);
                        haveCoeffs = run_RecDecode_loadCoeffs(rdram, runtime, self, coeffs);
                    }
                }
                else if (m == 5u)
                {
                    const uint32_t p = a1 + hdrVal;
                    ::ps3::le_store_u32(self + 0x08u, p);
                    if (hdrCnt < 2u)
                    {
                        ::ps3::le_store_u32(self + 0x10u, 0u);
                        self[0x00u] = 0u;
                    }
                    else
                    {
                        curT0 = 0u;
                        ::ps3::le_store_u16(self + 0x0Cu, 0u);
                        ::ps3::le_store_u32(self + 0x08u, p + 0x10u);
                        const uint8_t *kp = resolveFastGuestRange(rdram, runtime, p + 0x10u, 2u);
                        curT1 = ::ps3::le_load_u16(kp);
                        ::ps3::le_store_u16(self + 0x0Eu, curT1);
                        haveCoeffs = run_RecDecode_loadCoeffs(rdram, runtime, self, coeffs);
                    }
                }
                else
                {
                    ::ps3::le_store_u32(self + 0x10u, hdrVal);
                }
                mode = self[0x00u];
            }

            // Advance keyframe cursor while t1 < s1U64.
            bool stepped = false;
            if (mode == 1u)
            {
                if (static_cast<uint64_t>(curT1) < s1U64)
                {
                    uint32_t curPtr = ::ps3::le_load_u32(self + 0x08u);
                    uint16_t t1 = curT1;
                    uint16_t prevT1 = t1;
                    uint32_t guard  = 0u;
                    do
                    {
                        if (__builtin_expect(++guard > 4096u, 0))
                            return false;
                        const uint8_t *nextP = resolveFastGuestRange(rdram, runtime, curPtr + 4u, 4u);
                        if (__builtin_expect(nextP == nullptr, 0))
                            return false;
                        prevT1 = t1;
                        curPtr += 4u;
                        t1 = static_cast<uint16_t>((static_cast<uint32_t>(t1) + nextP[0]) & 0xFFFFu);
                    } while (static_cast<uint64_t>(t1) < s1U64);
                    curT0 = prevT1;
                    curT1 = t1;
                    ::ps3::le_store_u16(self + 0x0Cu, curT0);
                    ::ps3::le_store_u32(self + 0x08u, curPtr);
                    ::ps3::le_store_u16(self + 0x0Eu, curT1);
                    stepped = true;
                }
            }
            else if (mode == 3u)
            {
                if (static_cast<uint64_t>(curT1) < s1U64)
                {
                    uint32_t curPtr = ::ps3::le_load_u32(self + 0x08u);
                    uint16_t t1 = curT1;
                    uint16_t prevT1 = t1;
                    uint32_t guard  = 0u;
                    do
                    {
                        if (__builtin_expect(++guard > 4096u, 0))
                            return false;
                        const uint8_t *nextP = resolveFastGuestRange(rdram, runtime, curPtr + 8u, 8u);
                        if (__builtin_expect(nextP == nullptr, 0))
                            return false;
                        prevT1 = t1;
                        curPtr += 8u;
                        t1 = ::ps3::le_load_u16(nextP);
                    } while (static_cast<uint64_t>(t1) < s1U64);
                    curT0 = prevT1;
                    curT1 = t1;
                    ::ps3::le_store_u16(self + 0x0Cu, curT0);
                    ::ps3::le_store_u32(self + 0x08u, curPtr);
                    ::ps3::le_store_u16(self + 0x0Eu, curT1);
                    stepped = true;
                }
            }
            else if (mode == 5u)
            {
                if (static_cast<uint64_t>(curT1) < s1U64)
                {
                    uint32_t curPtr = ::ps3::le_load_u32(self + 0x08u);
                    uint16_t t1 = curT1;
                    uint16_t prevT1 = t1;
                    uint32_t guard  = 0u;
                    do
                    {
                        if (__builtin_expect(++guard > 4096u, 0))
                            return false;
                        const uint8_t *nextP = resolveFastGuestRange(rdram, runtime, curPtr + 16u, 16u);
                        if (__builtin_expect(nextP == nullptr, 0))
                            return false;
                        prevT1 = t1;
                        curPtr += 16u;
                        t1 = ::ps3::le_load_u16(nextP);
                    } while (static_cast<uint64_t>(t1) < s1U64);
                    curT0 = prevT1;
                    curT1 = t1;
                    ::ps3::le_store_u16(self + 0x0Cu, curT0);
                    ::ps3::le_store_u32(self + 0x08u, curPtr);
                    ::ps3::le_store_u16(self + 0x0Eu, curT1);
                    stepped = true;
                }
            }

            if (stepped)
            {
                if (__builtin_expect(!run_RecDecode_loadCoeffs(rdram, runtime, self, coeffs), 0))
                    return false;
                haveCoeffs = true;
            }

            if (fi.fastIntCmp)
            {
                if (fi.exactInt)
                {
                    if (static_cast<int32_t>(curT0) == fi.truncI32)
                    {
                        outVal = haveCoeffs ? coeffs[0] : ::ps3::le_load_f32(self + 0x10u);
                        return true;
                    }
                    if (static_cast<int32_t>(curT1) == fi.truncI32)
                    {
                        outVal = haveCoeffs ? coeffs[1] : ::ps3::le_load_f32(self + 0x14u);
                        return true;
                    }
                }
            }
            else
            {
                if (static_cast<float>(curT0) == frame)
                {
                    outVal = haveCoeffs ? coeffs[0] : ::ps3::le_load_f32(self + 0x10u);
                    return true;
                }
                if (static_cast<float>(curT1) == frame)
                {
                    outVal = haveCoeffs ? coeffs[1] : ::ps3::le_load_f32(self + 0x14u);
                    return true;
                }
            }
            if (mode != 1u && mode != 3u && mode != 5u)
            {
                outVal = haveCoeffs ? coeffs[0] : ::ps3::le_load_f32(self + 0x10u);
                return true;
            }

            const float ft0 = smallTimeToF32(curT0);
            const int32_t idt = static_cast<int32_t>(curT1) - static_cast<int32_t>(curT0);
            float u;
            if (__builtin_expect(static_cast<uint32_t>(idt) < 256u, 1))
                u = (frame - ft0) * kInvDtLut[static_cast<uint32_t>(idt)];
            else
                u = (idt != 0) ? ((frame - ft0) / static_cast<float>(idt)) : 0.0f;

            const float p0 = haveCoeffs ? coeffs[0] : ::ps3::le_load_f32(self + 0x10u);
            const float p1 = haveCoeffs ? coeffs[1] : ::ps3::le_load_f32(self + 0x14u);
            const float m0 = haveCoeffs ? coeffs[2] : ::ps3::le_load_f32(self + 0x18u);
            const float m1 = haveCoeffs ? coeffs[3] : ::ps3::le_load_f32(self + 0x1Cu);

            const float u2       = u * u;
            const float u3       = u2 * u;
            const float three_u2 = u2 * 3.0f;
            const float two_u3   = u3 + u3;
            const float h11      = u3 - u2;
            const float h01      = three_u2 - two_u3;
            const float h00      = (two_u3 - three_u2) + 1.0f;
            const float h10      = (h11 - u2) + u;

            (void)ctx;
            outVal = ((p0 * h00 + p1 * h01) + m0 * h10) + m1 * h11;
            return true;
        }

        // 0x159AD0: RecDecode cubic Hermite animation channel evaluator (inlines 0x1599B0 & 0x159DA0).
        bool fast_func_00159AD0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            float res = 0.0f;
            const AnimFrameInfo fi = makeAnimFrameInfo(ctx->f[12]);
            if (__builtin_expect(!run_RecDecode_core(rdram, ctx, runtime,
                                                     GPR_U32(ctx, 4), GPR_U32(ctx, 5), GPR_U32(ctx, 6),
                                                     fi, res),
                                 0))
                return false;
            ctx->f[0] = res;
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // Hardware single-precision Adjust_theta (0x1F7D48) / Adjust_theta_vec component wrap (0x1F7DA0).
        // Cell PPU runs with FPSCR NI=1 (FTZ), RN=NEAREST.
        static inline float adjustThetaScalar(float x, uint32_t invPiBits) noexcept
        {
            // Fast-path: |x| < pi guarantees n == 0 (bit-exact, skips 80-cycle double-LHS stall!).
            if (__builtin_expect(__builtin_fabsf(x) < 3.14159f, 1))
                return x;
            const float invPi = ::ps3::bits_to_f32(invPiBits);
            const float pi    = ::ps3::bits_to_f32(0x40490FDBu);
            const int32_t n = (static_cast<int32_t>(x * invPi) + ((x > 0.0f) ? 1 : 0)) & ~1;
            return x - static_cast<float>(n) * pi;
        }

        // Hardware single-precision cubic Hermite evaluator shared by decoders [1] (0x158CD0), [3] (0x158FC8), [5] (0x159300).
        static inline float evalHermiteIntTimes(
            float frame, uint32_t t0Int, uint32_t t1Int,
            float p0, float p1, float m0, float m1) noexcept
        {
            const float ft0 = smallTimeToF32(t0Int);
            const int32_t idt = static_cast<int32_t>(t1Int) - static_cast<int32_t>(t0Int);
            float u;
            if (__builtin_expect(static_cast<uint32_t>(idt) < 256u, 1))
                u = (frame - ft0) * kInvDtLut[static_cast<uint32_t>(idt)];
            else
                u = (idt != 0) ? ((frame - ft0) / static_cast<float>(idt)) : 0.0f;
            const float u2       = u * u;
            const float u3       = u2 * u;
            const float three_u2 = u2 * 3.0f;
            const float two_u3   = u3 + u3;
            const float h11      = u3 - u2;
            const float h01      = three_u2 - two_u3;
            const float h00m1    = two_u3 - three_u2;
            const float h10      = (h11 - u2) + u;
            const float termP0   = h00m1 * p0 + p0;
            const float termP1   = p1 * h01;
            const float termM0   = m0 * h10;
            const float termM1   = m1 * h11;
            return ((termP0 + termP1) + termM0) + termM1;
        }

        // Inlined animation channel decoder table at 0x3BD910 ([0..6]).
        // Pass 67: Uses integer keyframe scanning (0 LHS stalls!), binary search on Case 3/5,
        // branchless kSmallU16ToF32 on Case 1, and hoisted AnimFrameInfo on Case 4.
        static inline bool evalAnimTrackTable(
            uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,
            uint32_t hdr, uint32_t motAddr, const uint8_t *motPtr,
            const uint8_t *s0Ptr, const AnimFrameInfo &fi, float &outVal) noexcept
        {
            (void)ctx;
            const float frame = fi.frame;
            const uint32_t decIdx = (hdr >> 12u) & 0xFu;
            switch (decIdx)
            {
            case 0u: // GetField_2_158CC8
                outVal = ::ps3::le_load_f32(s0Ptr + 8u);
                return true;
            case 2u: // func_00158FB8
            case 6u: // func_00159490
                outVal = 0.0f;
                return true;
            case 1u: // func_00158CD0 (8-bit quantized delta-frame Hermite)
            {
                const uint32_t off   = ::ps3::le_load_u32(s0Ptr + 8u);
                const uint32_t count = ::ps3::le_load_u16(s0Ptr + 2u);
                const uint8_t *base  = resolveFastGuestRange(rdram, runtime, motAddr + off, 12u + count * 4u);
                if (__builtin_expect(base == nullptr, 0))
                    return false;
                const float f24 = unpackCloverF16(::ps3::le_load_u16(base + 0u));
                const float f23 = unpackCloverF16(::ps3::le_load_u16(base + 2u));
                const uint8_t *keys = base + 12u;
                if (__builtin_expect(fi.fastIntCmp, 1))
                {
                    const uint32_t targetCeil = static_cast<uint32_t>(fi.ceilI32);
                    uint32_t tInt = 0u;
                    for (uint32_t i = 0u; i < count; ++i)
                    {
                        const uint32_t dt = keys[i * 4u + 0u];
                        tInt += dt;
                        if (tInt >= targetCeil)
                        {
                            if (fi.exactInt && tInt == static_cast<uint32_t>(fi.truncI32))
                            {
                                outVal = kSmallU16ToF32[keys[i * 4u + 1u]] * f23 + f24;
                                return true;
                            }
                            if (__builtin_expect(i == 0u, 0))
                                return false;
                            const uint32_t t0Int = tInt - dt;
                            const uint8_t *prev = keys + (i - 1u) * 4u;
                            const uint8_t *cur  = keys + i * 4u;
                            const float inBase   = unpackCloverF16(::ps3::le_load_u16(base + 4u));
                            const float inScale  = unpackCloverF16(::ps3::le_load_u16(base + 6u));
                            const float outBase  = unpackCloverF16(::ps3::le_load_u16(base + 8u));
                            const float outScale = unpackCloverF16(::ps3::le_load_u16(base + 10u));
                            const float p0 = kSmallU16ToF32[prev[1]] * f23 + f24;
                            const float p1 = kSmallU16ToF32[cur[1]]  * f23 + f24;
                            const float m0 = kSmallU16ToF32[prev[3]] * outScale + outBase;
                            const float m1 = kSmallU16ToF32[cur[2]]  * inScale  + inBase;
                            outVal = evalHermiteIntTimes(frame, t0Int, tInt, p0, p1, m0, m1);
                            return true;
                        }
                    }
                }
                else
                {
                    uint32_t tInt = 0u;
                    for (uint32_t i = 0u; i < count; ++i)
                    {
                        const uint32_t dt = keys[i * 4u + 0u];
                        tInt += dt;
                        const float t = static_cast<float>(tInt);
                        if (t == frame)
                        {
                            outVal = kSmallU16ToF32[keys[i * 4u + 1u]] * f23 + f24;
                            return true;
                        }
                        if (!(t < frame))
                        {
                            if (__builtin_expect(i == 0u, 0))
                                return false;
                            const uint8_t *prev = keys + (i - 1u) * 4u;
                            const uint8_t *cur  = keys + i * 4u;
                            const float inBase   = unpackCloverF16(::ps3::le_load_u16(base + 4u));
                            const float inScale  = unpackCloverF16(::ps3::le_load_u16(base + 6u));
                            const float outBase  = unpackCloverF16(::ps3::le_load_u16(base + 8u));
                            const float outScale = unpackCloverF16(::ps3::le_load_u16(base + 10u));
                            const float p0 = kSmallU16ToF32[prev[1]] * f23 + f24;
                            const float p1 = kSmallU16ToF32[cur[1]]  * f23 + f24;
                            const float m0 = kSmallU16ToF32[prev[3]] * outScale + outBase;
                            const float m1 = kSmallU16ToF32[cur[2]]  * inScale  + inBase;
                            outVal = evalHermiteIntTimes(frame, tInt - dt, tInt, p0, p1, m0, m1);
                            return true;
                        }
                    }
                }
                if (__builtin_expect(count == 0u, 0))
                    return false;
                outVal = kSmallU16ToF32[keys[(count - 1u) * 4u + 1u]] * f23 + f24;
                return true;
            }
            case 3u: // func_00158FC8 (16-bit quantized Hermite)
            {
                const uint32_t off   = ::ps3::le_load_u32(s0Ptr + 8u);
                const uint32_t count = ::ps3::le_load_u16(s0Ptr + 2u);
                const uint8_t *base  = resolveFastGuestRange(rdram, runtime, motAddr + off, 24u + count * 8u);
                if (__builtin_expect(base == nullptr, 0))
                    return false;
                const float valBase  = ::ps3::le_load_f32(base + 0x00u);
                const float valScale = ::ps3::le_load_f32(base + 0x04u);
                const uint8_t *keys  = base + 24u;
                if (__builtin_expect(fi.fastIntCmp && count > 0u, 1))
                {
                    const uint32_t targetCeil = static_cast<uint32_t>(fi.ceilI32);
                    uint32_t i = 0u;
                    if (count > 8u)
                    {
                        uint32_t lo = 0u, hi = count;
                        while (lo < hi)
                        {
                            const uint32_t mid = (lo + hi) >> 1u;
                            if (static_cast<uint32_t>(::ps3::le_load_u16(keys + mid * 8u)) < targetCeil)
                                lo = mid + 1u;
                            else
                                hi = mid;
                        }
                        i = lo;
                    }
                    else
                    {
                        while (i < count && static_cast<uint32_t>(::ps3::le_load_u16(keys + i * 8u)) < targetCeil)
                            ++i;
                    }
                    if (i < count)
                    {
                        const uint32_t tInt = ::ps3::le_load_u16(keys + i * 8u);
                        if (fi.exactInt && tInt == static_cast<uint32_t>(fi.truncI32))
                        {
                            outVal = static_cast<float>(::ps3::le_load_u16(keys + i * 8u + 2u)) * valScale + valBase;
                            return true;
                        }
                        if (__builtin_expect(i == 0u, 0))
                            return false;
                        const uint8_t *prev  = keys + (i - 1u) * 8u;
                        const uint8_t *cur   = keys + i * 8u;
                        const uint32_t t0Int = ::ps3::le_load_u16(prev + 0u);
                        const float inBase   = ::ps3::le_load_f32(base + 0x08u);
                        const float inScale  = ::ps3::le_load_f32(base + 0x0Cu);
                        const float outBase  = ::ps3::le_load_f32(base + 0x10u);
                        const float outScale = ::ps3::le_load_f32(base + 0x14u);
                        const float p0 = static_cast<float>(::ps3::le_load_u16(prev + 2u)) * valScale + valBase;
                        const float p1 = static_cast<float>(::ps3::le_load_u16(cur  + 2u)) * valScale + valBase;
                        const float m0 = static_cast<float>(::ps3::le_load_u16(prev + 6u)) * outScale + outBase;
                        const float m1 = static_cast<float>(::ps3::le_load_u16(cur  + 4u)) * inScale  + inBase;
                        outVal = evalHermiteIntTimes(frame, t0Int, tInt, p0, p1, m0, m1);
                        return true;
                    }
                }
                else
                {
                    for (uint32_t i = 0u; i < count; ++i)
                    {
                        const uint32_t tInt = ::ps3::le_load_u16(keys + i * 8u);
                        const float t = static_cast<float>(tInt);
                        if (t == frame)
                        {
                            outVal = static_cast<float>(::ps3::le_load_u16(keys + i * 8u + 2u)) * valScale + valBase;
                            return true;
                        }
                        if (!(t < frame))
                        {
                            if (__builtin_expect(i == 0u, 0))
                                return false;
                            const uint8_t *prev  = keys + (i - 1u) * 8u;
                            const uint8_t *cur   = keys + i * 8u;
                            const uint32_t t0Int = ::ps3::le_load_u16(prev + 0u);
                            const float inBase   = ::ps3::le_load_f32(base + 0x08u);
                            const float inScale  = ::ps3::le_load_f32(base + 0x0Cu);
                            const float outBase  = ::ps3::le_load_f32(base + 0x10u);
                            const float outScale = ::ps3::le_load_f32(base + 0x14u);
                            const float p0 = static_cast<float>(::ps3::le_load_u16(prev + 2u)) * valScale + valBase;
                            const float p1 = static_cast<float>(::ps3::le_load_u16(cur  + 2u)) * valScale + valBase;
                            const float m0 = static_cast<float>(::ps3::le_load_u16(prev + 6u)) * outScale + outBase;
                            const float m1 = static_cast<float>(::ps3::le_load_u16(cur  + 4u)) * inScale  + inBase;
                            outVal = evalHermiteIntTimes(frame, t0Int, tInt, p0, p1, m0, m1);
                            return true;
                        }
                    }
                }
                if (__builtin_expect(count == 0u, 0))
                    return false;
                outVal = static_cast<float>(::ps3::le_load_u16(keys + (count - 1u) * 8u + 2u)) * valScale + valBase;
                return true;
            }
            case 4u: // KeyTrack_sample (0x159200)
            {
                const int32_t  iFrame      = fi.fastIntCmp ? fi.truncI32 : static_cast<int32_t>(frame);
                const uint32_t totalFrames = ::ps3::le_load_u16(motPtr + 4u);
                const uint32_t off         = ::ps3::le_load_u32(s0Ptr + 8u);
                if (__builtin_expect(totalFrames == 0u || frame < 0.0f || iFrame < 0, 0))
                    return false;
                const uint8_t *hdrPtr = resolveFastGuestRange(rdram, runtime, motAddr + off, 8u + totalFrames * 2u);
                if (__builtin_expect(hdrPtr == nullptr, 0))
                    return false;
                const float base  = ::ps3::le_load_f32(hdrPtr + 0u);
                const float scale = ::ps3::le_load_f32(hdrPtr + 4u);
                const uint8_t *samples = hdrPtr + 8u;
                if (iFrame >= static_cast<int32_t>(totalFrames) - 1)
                {
                    const uint16_t s = ::ps3::le_load_u16(samples + (totalFrames - 1u) * 2u);
                    outVal = static_cast<float>(s) * scale + base;
                    return true;
                }
                const uint32_t idxU = static_cast<uint32_t>(iFrame);
                const float v0 = static_cast<float>(::ps3::le_load_u16(samples + idxU * 2u)) * scale + base;
                const float v1 = static_cast<float>(::ps3::le_load_u16(samples + idxU * 2u + 2u)) * scale + base;
                const float t  = fi.fastIntCmp ? fi.frac : (frame - static_cast<float>(iFrame));
                const uint32_t ch = hdr & 0xF00u;
                if (ch == 0x300u || ch == 0x400u || ch == 0x500u)
                {
                    // Ang_blendLate(v1, v0, t)
                    const float a = adjustThetaScalar(v0, 0x3EA2F983u);
                    const float b = adjustThetaScalar(v1, 0x3EA2F983u);
                    const float d = adjustThetaScalar(b - a, 0x3EA2F983u);
                    outVal = adjustThetaScalar(a + d * t, 0x3EA2F983u);
                }
                else
                {
                    outVal = v0 * (1.0f - t) + v1 * t;
                }
                return true;
            }
            case 5u: // func_00159300 (float32 Hermite)
            {
                const uint32_t off   = ::ps3::le_load_u32(s0Ptr + 8u);
                const uint32_t count = ::ps3::le_load_u16(s0Ptr + 2u);
                const uint8_t *keys  = resolveFastGuestRange(rdram, runtime, motAddr + off, count * 16u);
                if (__builtin_expect(keys == nullptr, 0))
                    return false;
                if (__builtin_expect(fi.fastIntCmp && count > 0u, 1))
                {
                    const uint32_t targetCeil = static_cast<uint32_t>(fi.ceilI32);
                    uint32_t i = 0u;
                    if (count > 8u)
                    {
                        uint32_t lo = 0u, hi = count;
                        while (lo < hi)
                        {
                            const uint32_t mid = (lo + hi) >> 1u;
                            if (static_cast<uint32_t>(::ps3::le_load_u16(keys + mid * 16u)) < targetCeil)
                                lo = mid + 1u;
                            else
                                hi = mid;
                        }
                        i = lo;
                    }
                    else
                    {
                        while (i < count && static_cast<uint32_t>(::ps3::le_load_u16(keys + i * 16u)) < targetCeil)
                            ++i;
                    }
                    if (i < count)
                    {
                        const uint32_t tInt = ::ps3::le_load_u16(keys + i * 16u);
                        if (fi.exactInt && tInt == static_cast<uint32_t>(fi.truncI32))
                        {
                            outVal = ::ps3::le_load_f32(keys + i * 16u + 4u);
                            return true;
                        }
                        if (__builtin_expect(i == 0u, 0))
                            return false;
                        const uint8_t *prev  = keys + (i - 1u) * 16u;
                        const uint8_t *cur   = keys + i * 16u;
                        const uint32_t t0Int = ::ps3::le_load_u16(prev + 0u);
                        const float p0 = ::ps3::le_load_f32(prev + 4u);
                        const float p1 = ::ps3::le_load_f32(cur  + 4u);
                        const float m0 = ::ps3::le_load_f32(prev + 12u);
                        const float m1 = ::ps3::le_load_f32(cur  + 8u);
                        outVal = evalHermiteIntTimes(frame, t0Int, tInt, p0, p1, m0, m1);
                        return true;
                    }
                }
                else
                {
                    for (uint32_t i = 0u; i < count; ++i)
                    {
                        const uint32_t tInt = ::ps3::le_load_u16(keys + i * 16u);
                        const float t = static_cast<float>(tInt);
                        if (t == frame)
                        {
                            outVal = ::ps3::le_load_f32(keys + i * 16u + 4u);
                            return true;
                        }
                        if (!(t < frame))
                        {
                            if (__builtin_expect(i == 0u, 0))
                                return false;
                            const uint8_t *prev  = keys + (i - 1u) * 16u;
                            const uint8_t *cur   = keys + i * 16u;
                            const uint32_t t0Int = ::ps3::le_load_u16(prev + 0u);
                            const float p0 = ::ps3::le_load_f32(prev + 4u);
                            const float p1 = ::ps3::le_load_f32(cur  + 4u);
                            const float m0 = ::ps3::le_load_f32(prev + 12u);
                            const float m1 = ::ps3::le_load_f32(cur  + 8u);
                            outVal = evalHermiteIntTimes(frame, t0Int, tInt, p0, p1, m0, m1);
                            return true;
                        }
                    }
                }
                if (__builtin_expect(count == 0u, 0))
                    return false;
                outVal = ::ps3::le_load_f32(keys + (count - 1u) * 16u + 4u);
                return true;
            }
            default:
                return false;
            }
        }

        // Conservative clip-space guard check against camera VP matrix at *(u32*)0x5CAFF0 + 0x80 (VU0 column-major).
        // Returns false on invalid pointers or NaN so culling never drops visible objects.
        static inline bool isWorldPointOutsideCamFrustum(
            uint8_t *rdram, PS2Runtime *runtime, uint32_t camBase,
            float wx, float wy, float wz, float wScale, float pad) noexcept
        {
            if (camBase == 0u)
                return false;
            const uint8_t *vp = resolveFastGuestRange(rdram, runtime, camBase + 0x80u, 64u);
            if (__builtin_expect(vp == nullptr, 0))
                return false;
            const float cx = ::ps3::le_load_f32(vp +  0u) * wx + ::ps3::le_load_f32(vp + 16u) * wy +
                             ::ps3::le_load_f32(vp + 32u) * wz + ::ps3::le_load_f32(vp + 48u);
            const float cy = ::ps3::le_load_f32(vp +  4u) * wx + ::ps3::le_load_f32(vp + 20u) * wy +
                             ::ps3::le_load_f32(vp + 36u) * wz + ::ps3::le_load_f32(vp + 52u);
            const float cz = ::ps3::le_load_f32(vp +  8u) * wx + ::ps3::le_load_f32(vp + 24u) * wy +
                             ::ps3::le_load_f32(vp + 40u) * wz + ::ps3::le_load_f32(vp + 56u);
            const float cw = ::ps3::le_load_f32(vp + 12u) * wx + ::ps3::le_load_f32(vp + 28u) * wy +
                             ::ps3::le_load_f32(vp + 44u) * wz + ::ps3::le_load_f32(vp + 60u);
            const float aw  = (cw < 0.0f) ? -cw : cw;
            const float lim = aw * wScale + pad;
            const float acx = (cx < 0.0f) ? -cx : cx;
            const float acy = (cy < 0.0f) ? -cy : cy;
            const float acz = (cz < 0.0f) ? -cz : cz;
            return (acx > lim) || (acy > lim) || (acz > lim);
        }

        static inline bool isWorldPointOutsideFrustum(
            uint8_t *rdram, PS2Runtime *runtime,
            float wx, float wy, float wz, float wScale, float pad) noexcept
        {
            const uint32_t camBase = ::ps3::le_load_u32(rdram + 0x5CAFF0u);
            return isWorldPointOutsideCamFrustum(rdram, runtime, camBase, wx, wy, wz, wScale, pad);
        }

        // 0x158328: Native C++ character bone animation evaluator (inlines RecDecode + all 7 track decoders).
        bool fast_func_00158328(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t objAddr = GPR_U32(ctx, 4);
            uint8_t *objPtr = resolveFastGuestRange(rdram, runtime, objAddr, 0x438u);
            if (__builtin_expect(objPtr == nullptr, 0))
                return false;

            const uint32_t motAddr = ::ps3::le_load_u32(objPtr + 0x428u);
            const uint8_t *motPtr  = resolveFastGuestRange(rdram, runtime, motAddr, 0x14u);
            if (__builtin_expect(motPtr == nullptr, 0))
                return false;

            const uint32_t boneCount = objPtr[0x2B4u];
            if (__builtin_expect(boneCount > 128u, 0))
                return false;

            const uint16_t flags434 = ::ps3::le_load_u16(objPtr + 0x434u);
            const bool mirror = ((flags434 >> 1u) & 1u) != 0u;

            auto callGuestFallbackTrack = [&](uint32_t hdr, uint32_t s0Addr, float frame) -> float
            {
                const uint32_t decIdx = (hdr >> 12u) & 0xFu;
                const uint32_t tblAddr = 0x3BD910u + decIdx * 4u;
                const uint32_t fnAddr = ::ps3::le_load_u32(rdram + (tblAddr & PS2_RAM_MASK));
                GuestFunction fn = runtime->lookupFunction(fnAddr);
                if (!fn)
                    return 0.0f;
                const uint32_t savedRa = GPR_U32(ctx, 31);
                EeScheduler &sched = runtime->eeScheduler();
                {
                    EeScheduler::NestedGuestCallScope nestedScope(sched);
                    SET_GPR_U32(ctx, 4, motAddr);
                    SET_GPR_U32(ctx, 5, s0Addr);
                    ctx->f[12] = frame;
                    SET_GPR_U32(ctx, 31, 0u);
                    ctx->pc = fnAddr;
                    fn(rdram, ctx, runtime);
                    while (ctx->pc != 0u && !runtime->isStopRequested() && !sched.unwinding())
                    {
                        GuestFunction stepFn = runtime->lookupFunction(ctx->pc);
                        if (!stepFn)
                            break;
                        stepFn(rdram, ctx, runtime);
                    }
                }
                SET_GPR_U32(ctx, 31, savedRa);
                return ctx->f[0];
            };
            auto callGuestFallbackRec = [&](uint32_t selfAddr, uint32_t s0Addr, float frame) -> float
            {
                GuestFunction fn = runtime->lookupFunction(0x159AD0u);
                if (!fn)
                    return 0.0f;
                const uint32_t savedRa = GPR_U32(ctx, 31);
                EeScheduler &sched = runtime->eeScheduler();
                {
                    EeScheduler::NestedGuestCallScope nestedScope(sched);
                    SET_GPR_U32(ctx, 4, selfAddr);
                    SET_GPR_U32(ctx, 5, motAddr);
                    SET_GPR_U32(ctx, 6, s0Addr);
                    ctx->f[12] = frame;
                    SET_GPR_U32(ctx, 31, 0u);
                    ctx->pc = 0x159AD0u;
                    fn(rdram, ctx, runtime);
                    while (ctx->pc != 0u && !runtime->isStopRequested() && !sched.unwinding())
                    {
                        GuestFunction stepFn = runtime->lookupFunction(ctx->pc);
                        if (!stepFn)
                            break;
                        stepFn(rdram, ctx, runtime);
                    }
                }
                SET_GPR_U32(ctx, 31, savedRa);
                return ctx->f[0];
            };

            const float frame = ::ps3::le_load_f32(objPtr + 0x430u);
            const AnimFrameInfo frameInfo = makeAnimFrameInfo(frame);
            uint32_t s0Addr = motAddr + 8u;
            const uint8_t *s0Ptr = resolveFastGuestRange(rdram, runtime, s0Addr, 12u);
            if (__builtin_expect(s0Ptr == nullptr, 0))
                return false;

            auto advanceS0 = [&]() noexcept
            {
                s0Addr += 12u;
                s0Ptr = resolveFastGuestRange(rdram, runtime, s0Addr, 12u);
            };
            auto evalRec = [&](uint32_t selfAddr) -> float
            {
                float v = 0.0f;
                if (__builtin_expect(!run_RecDecode_core(rdram, ctx, runtime, selfAddr, motAddr, s0Addr, frameInfo, v), 0))
                    v = callGuestFallbackRec(selfAddr, s0Addr, frame);
                advanceS0();
                return v;
            };
            auto evalTbl = [&](uint32_t hdr) -> float
            {
                float v = 0.0f;
                if (__builtin_expect(!evalAnimTrackTable(rdram, ctx, runtime, hdr, motAddr, motPtr, s0Ptr, frameInfo, v), 0))
                    v = callGuestFallbackTrack(hdr, s0Addr, frame);
                advanceS0();
                return v;
            };

            // 1. Root translation (0x0FF, 0x1FF, 0x2FF) -> obj + 0x310..0x318
            {
                uint32_t hdr = ::ps3::le_load_u32(s0Ptr);
                float tx = ((hdr & 0xFFFu) == 0x0FFu) ? evalRec(objAddr + 0x1B4u) : 0.0f;
                if (mirror) tx = -tx;
                ::ps3::le_store_f32(objPtr + 0x310u, tx);

                hdr = ::ps3::le_load_u32(s0Ptr);
                float ty = ((hdr & 0xFFFu) == 0x1FFu) ? evalRec(objAddr + 0x1D4u) : 0.0f;
                ::ps3::le_store_f32(objPtr + 0x314u, ty);

                hdr = ::ps3::le_load_u32(s0Ptr);
                float tz = ((hdr & 0xFFFu) == 0x2FFu) ? evalRec(objAddr + 0x1F4u) : 0.0f;
                ::ps3::le_store_f32(objPtr + 0x318u, tz);
            }

            // 2. Root rotation (0x3FF, 0x4FF, 0x5FF) -> obj + 0x340..0x348 + Adjust_theta_vec + mirror
            {
                uint32_t hdr = ::ps3::le_load_u32(s0Ptr);
                float rx = ((hdr & 0xFFFu) == 0x3FFu) ? evalTbl(hdr) : 0.0f;
                hdr = ::ps3::le_load_u32(s0Ptr);
                float ry = ((hdr & 0xFFFu) == 0x4FFu) ? evalTbl(hdr) : 0.0f;
                hdr = ::ps3::le_load_u32(s0Ptr);
                float rz = ((hdr & 0xFFFu) == 0x5FFu) ? evalTbl(hdr) : 0.0f;

                rx = adjustThetaScalar(rx, 0x3EA2F982u);
                ry = adjustThetaScalar(ry, 0x3EA2F982u);
                rz = adjustThetaScalar(rz, 0x3EA2F982u);
                if (mirror)
                {
                    ry = -ry;
                    rz = -rz;
                }
                ::ps3::le_store_f32(objPtr + 0x340u, rx);
                ::ps3::le_store_f32(objPtr + 0x344u, ry);
                ::ps3::le_store_f32(objPtr + 0x348u, rz);
            }

            // 3. Root scale (0x6FF, 0x7FF, 0x8FF) -> obj + 0x370..0x378
            {
                uint32_t hdr = ::ps3::le_load_u32(s0Ptr);
                float sx = ((hdr & 0xFFFu) == 0x6FFu) ? evalTbl(hdr) : 1.0f;
                ::ps3::le_store_f32(objPtr + 0x370u, sx);

                hdr = ::ps3::le_load_u32(s0Ptr);
                float sy = ((hdr & 0xFFFu) == 0x7FFu) ? evalTbl(hdr) : 1.0f;
                ::ps3::le_store_f32(objPtr + 0x374u, sy);

                hdr = ::ps3::le_load_u32(s0Ptr);
                float sz = ((hdr & 0xFFFu) == 0x8FFu) ? evalTbl(hdr) : 1.0f;
                ::ps3::le_store_f32(objPtr + 0x378u, sz);
            }

            // 4. Per-bone animation channels (0..boneCount-1)
            const float blendWeight = ::ps3::le_load_f32(objPtr + 0x27Cu);
            const bool blendPos = (0.0f < blendWeight);
            if (boneCount == 0u)
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            // In 60 FPS (div==1) OR 30 FPS split-screen live non-cutscene gameplay, stagger per-bone
            // joint tracks at half rate (30 Hz in 60 FPS; 15 Hz in 30 FPS split-screen) ONLY for
            // off-screen (outside BOTH P1 & P2 frustums) or distant (>10m in 60fps, >22m in 30fps split)
            // non-player characters. Root motion, Gene/P2, close/mid-range visible enemies, blendPos,
            // and clip starts (frame <= 1.0f) ALWAYS run at full frame rate!
            const bool isDiv1Bone  = (rdram[0x747A09u] == 1u);
            const bool isSplitBone = (ps3_coop_is_split_rendering() != 0u);
            const bool isCoopBone  = isSplitBone || (ps3_coop_is_active() != 0u);
            const bool isPlCamNow  = (::ps3::le_load_u32(rdram + 0x464078u) == 0x01u);
            if (boneCount >= 8u && !blendPos && frame > 1.0f &&
                (isDiv1Bone || isSplitBone) && isPlCamNow &&
                (::ps3::le_load_u32(rdram + 0x747A84u) & 0x20000000u) == 0u)
            {
                const uint32_t playerAddr = ::ps3::le_load_u32(rdram + 0x747A94u);
                // In div==2 (30 FPS), vsyncTick steps by +2/frame; use monotonic AI parity counter
                // (0x7476B0, stepped +1/frame in MoveObj) so staggered NPCs alternate cleanly every frame!
                const uint32_t tick = isDiv1Bone
                    ? static_cast<uint32_t>(runtime->memory().gs().vsyncTick.load(std::memory_order_relaxed))
                    : ::ps3::le_load_u32(rdram + 0x7476B0u);
                if (objAddr != playerAddr && !ps3_coop_is_player_obj(objAddr) &&
                    (((objAddr >> 6u) ^ tick) & 1u) != 0u)
                {
                    const uint32_t posAddr = ::ps3::le_load_u32(objPtr + 0xF0u);
                    const uint8_t *posPtr = resolveFastGuestRange(rdram, runtime, posAddr, 12u);
                    if (posPtr != nullptr)
                    {
                        const float ox = ::ps3::le_load_f32(posPtr + 0u);
                        const float oy = ::ps3::le_load_f32(posPtr + 4u);
                        const float oz = ::ps3::le_load_f32(posPtr + 8u);
                        // In 1P / fullscreen, cull outside active camera; in 2P co-op, cull when
                        // outside BOTH P1's and P2's frustums (or >22 m from BOTH players).
                        const float fMargin = (isSplitBone && !isDiv1Bone) ? 1.25f : 1.35f;
                        bool skipBones = isWorldPointOutsideFrustum(rdram, runtime, ox, oy, oz, fMargin, 2.5f);
                        if (skipBones && isCoopBone)
                        {
                            const uint32_t cam2 = ps3_coop_get_p2_cam_ptr();
                            skipBones = (cam2 != 0u) &&
                                        isWorldPointOutsideCamFrustum(rdram, runtime, cam2, ox, oy, oz, fMargin, 2.5f);
                        }
                        if (!skipBones && playerAddr != 0u)
                        {
                            auto distSqToPl = [&](uint32_t pa) noexcept -> float {
                                if (pa == 0u)
                                    return 1e9f;
                                const uint8_t *plObj = resolveFastGuestRange(rdram, runtime, pa + 0xF0u, 4u);
                                if (!plObj)
                                    return 1e9f;
                                const uint8_t *plPos = resolveFastGuestRange(
                                    rdram, runtime, ::ps3::le_load_u32(plObj), 12u);
                                if (!plPos)
                                    return 1e9f;
                                const float dx = ox - ::ps3::le_load_f32(plPos + 0u);
                                const float dy = oy - ::ps3::le_load_f32(plPos + 4u);
                                const float dz = oz - ::ps3::le_load_f32(plPos + 8u);
                                return dx * dx + dy * dy + dz * dz;
                            };
                            float bestD2 = distSqToPl(playerAddr);
                            if (ps3_coop_is_active()) {
                                bestD2 = std::min(bestD2, distSqToPl(ps3_coop_get_p1_ptr()));
                                bestD2 = std::min(bestD2, distSqToPl(ps3_coop_get_p2_ptr()));
                            }
                            const float threshSq = isDiv1Bone ? 100.0f : 484.0f;
                            skipBones = (bestD2 > threshSq);
                        }
                        if (skipBones)
                        {
                            ctx->pc = GPR_U32(ctx, 31);
                            return true;
                        }
                    }
                }
            }

            const uint32_t boneTblAddr = ::ps3::le_load_u32(objPtr + 0x278u);
            const uint8_t *boneTblPtr  = resolveFastGuestRange(rdram, runtime, boneTblAddr, boneCount * 4u);
            if (__builtin_expect(boneTblPtr == nullptr, 0))
                return false;
            uint8_t *bonePtrs[128];
            uint32_t boneAddrs[128];
            for (uint32_t i = 0u; i < boneCount; ++i)
            {
                const uint32_t bAddr = ::ps3::le_load_u32(boneTblPtr + i * 4u);
                uint8_t *bPtr = resolveFastGuestRange(rdram, runtime, bAddr, 0x214u);
                if (__builtin_expect(bPtr == nullptr, 0))
                    return false;
                if (mirror)
                {
                    const uint32_t mAddr = ::ps3::le_load_u32(bPtr + 0x14Cu);
                    if (mAddr != 0u && resolveFastGuestRange(rdram, runtime, mAddr, 0x214u) == nullptr)
                        return false;
                }
                boneAddrs[i] = bAddr;
                bonePtrs[i]  = bPtr;
            }

            for (uint32_t bIdx = 0u; bIdx < boneCount; ++bIdx)
            {
                const int32_t bIdxS = static_cast<int32_t>(bIdx);
                uint32_t s1Addr = boneAddrs[bIdx];
                uint8_t *s1Ptr  = bonePtrs[bIdx];

                uint32_t fl = ::ps3::le_load_u32(s1Ptr + 0x154u);
                if ((fl & 0x2000u) != 0u)
                {
                    fl |= 0x00400000u;
                    ::ps3::le_store_u32(s1Ptr + 0x154u, fl);
                }
                if ((fl & 0x8000u) != 0u)
                {
                    fl |= 0x00200000u;
                    ::ps3::le_store_u32(s1Ptr + 0x154u, fl);
                }

                bool swapMirror = false;
                bool negRotYZ   = false;
                if (mirror)
                {
                    const uint32_t mAddr = ::ps3::le_load_u32(s1Ptr + 0x14Cu);
                    if (mAddr != 0u)
                    {
                        if ((fl & 0x00800000u) == 0u)
                        {
                            swapMirror = true;
                            if ((fl & 0x02000000u) == 0u)
                                negRotYZ = ((fl & 0x01000000u) == 0u);
                            s1Addr = mAddr;
                            s1Ptr  = resolveFastGuestRange(rdram, runtime, mAddr, 0x214u);
                        }
                    }
                }

                uint32_t s1Flags = ::ps3::le_load_u32(s1Ptr + 0x154u) & ~0x80u;

                // Bit 0x1: skip all tracks for this bone.
                if ((s1Flags & 0x1u) != 0u)
                {
                    ::ps3::le_store_u32(s1Ptr + 0x154u, s1Flags);
                    while (static_cast<int32_t>(static_cast<int8_t>(s0Ptr[0])) == bIdxS)
                        advanceS0();
                    continue;
                }

                // Translation channels (0x000, 0x100, 0x200)
                if ((s1Flags & 0x200u) != 0u)
                {
                    if (static_cast<int32_t>(static_cast<int8_t>(s0Ptr[0])) == bIdxS &&
                        (::ps3::le_load_u32(s0Ptr) & 0xF00u) == 0x000u)
                        advanceS0();
                    if (static_cast<int32_t>(static_cast<int8_t>(s0Ptr[0])) == bIdxS &&
                        (::ps3::le_load_u32(s0Ptr) & 0xF00u) == 0x100u)
                        advanceS0();
                    if (static_cast<int32_t>(static_cast<int8_t>(s0Ptr[0])) == bIdxS &&
                        (::ps3::le_load_u32(s0Ptr) & 0xF00u) == 0x200u)
                        advanceS0();
                }
                else
                {
                    const uint32_t dstPosAddr = ::ps3::le_load_u32(s1Ptr + 0xD0u);
                    uint8_t *dstPos = resolveFastGuestRange(rdram, runtime, dstPosAddr, 12u);
                    for (uint32_t ch = 0u; ch < 3u; ++ch)
                    {
                        const uint32_t hdr = ::ps3::le_load_u32(s0Ptr);
                        if (static_cast<int32_t>(static_cast<int8_t>(hdr & 0xFFu)) == bIdxS &&
                            (hdr & 0xF00u) == (ch << 8u))
                        {
                            float v = evalTbl(hdr);
                            if (ch == 0u && swapMirror)
                                v = -v;
                            if (dstPos)
                                ::ps3::le_store_f32(dstPos + ch * 4u, v);
                            else
                                runtime->Store32(rdram, ctx, dstPosAddr + ch * 4u, ::ps3::f32_to_bits(v));
                            s1Flags |= 0x80u;
                        }
                        else if (blendPos && (s1Flags & 0x00100000u) == 0u)
                        {
                            const uint32_t defBits = ::ps3::le_load_u32(s1Ptr + 0xE0u + ch * 4u);
                            if (dstPos)
                                ::ps3::le_store_u32(dstPos + ch * 4u, defBits);
                            else
                                runtime->Store32(rdram, ctx, dstPosAddr + ch * 4u, defBits);
                        }
                    }
                }

                // Rotation channels (0x300, 0x400, 0x500)
                if ((s1Flags & 0x100u) != 0u)
                {
                    if (static_cast<int32_t>(static_cast<int8_t>(s0Ptr[0])) == bIdxS &&
                        (::ps3::le_load_u32(s0Ptr) & 0xF00u) == 0x300u)
                        advanceS0();
                    if (static_cast<int32_t>(static_cast<int8_t>(s0Ptr[0])) == bIdxS &&
                        (::ps3::le_load_u32(s0Ptr) & 0xF00u) == 0x400u)
                        advanceS0();
                    if (static_cast<int32_t>(static_cast<int8_t>(s0Ptr[0])) == bIdxS &&
                        (::ps3::le_load_u32(s0Ptr) & 0xF00u) == 0x500u)
                        advanceS0();
                }
                else
                {
                    const bool clearMissingRot = ((s1Flags & 0x8000u) != 0u);
                    for (uint32_t ch = 0u; ch < 3u; ++ch)
                    {
                        const uint32_t hdr = ::ps3::le_load_u32(s0Ptr);
                        if (static_cast<int32_t>(static_cast<int8_t>(hdr & 0xFFu)) == bIdxS &&
                            (hdr & 0xF00u) == ((ch + 3u) << 8u))
                        {
                            float v = evalRec(s1Addr + 0x1B4u + ch * 0x20u);
                            if (ch != 0u && negRotYZ)
                                v = -v;
                            ::ps3::le_store_f32(s1Ptr + 0x100u + ch * 4u, v);
                            s1Flags |= 0x80u;
                        }
                        else if (clearMissingRot)
                        {
                            ::ps3::le_store_u32(s1Ptr + 0x100u + ch * 4u, 0u);
                        }
                    }
                }

                // Scale channels (0x600, 0x700, 0x800)
                if ((s1Flags & 0x400u) != 0u)
                {
                    if (static_cast<int32_t>(static_cast<int8_t>(s0Ptr[0])) == bIdxS &&
                        (::ps3::le_load_u32(s0Ptr) & 0xF00u) == 0x600u)
                        advanceS0();
                    if (static_cast<int32_t>(static_cast<int8_t>(s0Ptr[0])) == bIdxS &&
                        (::ps3::le_load_u32(s0Ptr) & 0xF00u) == 0x700u)
                        advanceS0();
                    if (static_cast<int32_t>(static_cast<int8_t>(s0Ptr[0])) == bIdxS &&
                        (::ps3::le_load_u32(s0Ptr) & 0xF00u) == 0x800u)
                        advanceS0();
                }
                else
                {
                    for (uint32_t ch = 0u; ch < 3u; ++ch)
                    {
                        if (static_cast<int32_t>(static_cast<int8_t>(s0Ptr[0])) != bIdxS)
                            break;
                        const uint32_t hdr = ::ps3::le_load_u32(s0Ptr);
                        if ((hdr & 0xF00u) == ((ch + 6u) << 8u))
                        {
                            const float v = evalTbl(hdr);
                            ::ps3::le_store_f32(s1Ptr + 0x110u + ch * 4u, v);
                            s1Flags |= 0x80u;
                        }
                    }
                }
                ::ps3::le_store_u32(s1Ptr + 0x154u, s1Flags);
            }

            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x31A650: Ordering-Table DMA queue wrapper with inlined 0x14FF00 (zero nested call or stack traffic).
        bool fast_func_0031A650(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const int64_t a1 = GPR_S64(ctx, 5);
            if (__builtin_expect(a1 >= 10, 0))
            {
                SET_GPR_U64(ctx, 2, 0ull);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            if (__builtin_expect(a1 < 0, 0))
                return false;

            const uint32_t a0 = GPR_U32(ctx, 4);
            const uint64_t zIn64 = GPR_U64(ctx, 6);
            const uint32_t headTagAddr = GPR_U32(ctx, 7);
            const uint64_t t0In64 = GPR_U64(ctx, 8);
            const uint32_t tailTagAddr = (t0In64 == 0ull) ? headTagAddr : static_cast<uint32_t>(t0In64);

            const uint32_t flip = ::ps3::le_load_u32(rdram + 0x7476B0u) & 1u;
            const uint32_t slotAddr = a0 + (static_cast<uint32_t>(a1) << 3u) + (flip << 2u) + 0xB00u;
            const uint8_t *slotPtr = resolveFastGuestRange(rdram, runtime, slotAddr, 4u);
            if (__builtin_expect(slotPtr == nullptr, 0))
                return false;

            const uint32_t otAddr = ::ps3::le_load_u32(slotPtr);
            const uint8_t *otPtr = resolveFastGuestRange(rdram, runtime, otAddr, 0x24u);
            if (__builtin_expect(otPtr == nullptr, 0))
                return false;

            const int32_t maxZS = static_cast<int32_t>(::ps3::le_load_u32(otPtr + 0x20u));
            const uint32_t maxZU = static_cast<uint32_t>(maxZS);
            const uint64_t maxZ64 = static_cast<uint64_t>(static_cast<int64_t>(maxZS));
            const uint32_t base = ::ps3::le_load_u32(otPtr + 0x00u);
            const uint32_t z = (maxZ64 < zIn64) ? maxZU : static_cast<uint32_t>(zIn64);
            const uint32_t entryAddr = base + ((maxZU - z) << 4u);

            uint8_t *entryPtr = resolveFastGuestRange(rdram, runtime, entryAddr, 8u);
            uint8_t *tailPtr  = resolveFastGuestRange(rdram, runtime, tailTagAddr, 8u);
            if (__builtin_expect(entryPtr == nullptr || tailPtr == nullptr, 0))
                return false;

            const uint32_t prevNext = ::ps3::le_load_u32(entryPtr + 4u);
            ::ps3::le_store_u64(entryPtr, (static_cast<uint64_t>(headTagAddr) << 32u) | 0x20000000ull);
            const uint64_t oldTail = ::ps3::le_load_u64(tailPtr);
            const uint64_t newTail = (oldTail & 0x0FFFFFFFull) | 0x20000000ull |
                                     (static_cast<uint64_t>(prevNext) << 32u);
            ::ps3::le_store_u64(tailPtr, newTail);
            SET_GPR_U64(ctx, 2, newTail);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x2BA250: Object pool GC scanner fast-path (falls back untouched if any slot needs a virtual dtor).
        bool fast_func_002BA250(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t poolAddr = GPR_U32(ctx, 4);
            const uint8_t *poolPtr = resolveFastGuestRange(rdram, runtime, poolAddr, 12u);
            if (__builtin_expect(poolPtr == nullptr, 0))
                return false;

            const uint32_t count = ::ps3::le_load_u32(poolPtr + 4u);
            if (count == 0u)
            {
                SET_GPR_S32(ctx, 2, 1);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            const uint32_t stride = ::ps3::le_load_u32(poolPtr + 8u);
            const uint32_t base   = ::ps3::le_load_u32(poolPtr + 0u);
            if (__builtin_expect(static_cast<int32_t>(count) < 0 || count > 65536u ||
                                     stride == 0u || static_cast<int32_t>(stride) < 0,
                                 0))
                return false;

            const uint64_t span = static_cast<uint64_t>(count - 1u) * static_cast<uint64_t>(stride) + 4u;
            if (__builtin_expect(span > PS2_RAM_SIZE, 0))
                return false;
            uint8_t *basePtr = resolveFastGuestRange(rdram, runtime, base, static_cast<uint32_t>(span));
            if (__builtin_expect(basePtr == nullptr, 0))
                return false;

            bool any200 = false;
            uint8_t *p = basePtr;
            for (uint32_t i = 0u; i < count; ++i, p += stride)
            {
                const uint32_t fl = ::ps3::le_load_u32(p);
                if (__builtin_expect((fl & 0x600u) != 0u, 0))
                {
                    if ((fl & 0x400u) != 0u)
                        return false; // Virtual destructor needed — fall back to MIPS with zero mutations.
                    any200 = true;
                }
            }
            if (__builtin_expect(any200, 0))
            {
                if (__builtin_expect(poolPtr + 12u > basePtr && poolPtr < basePtr + span, 0))
                    return false;
                p = basePtr;
                for (uint32_t i = 0u; i < count; ++i, p += stride)
                {
                    const uint32_t fl = ::ps3::le_load_u32(p);
                    if ((fl & 0x200u) != 0u)
                        ::ps3::le_store_u32(p, fl | 0x400u);
                }
            }

            SET_GPR_S32(ctx, 2, 1);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x14EFA8: cObjBase_KageDraw fast early-exits + conservative off-screen shadow cull (60 FPS gameplay).
        // Never culls Gene or any on-screen / near-frustum object (50% + 4.0 clip guard margin).
        bool fast_func_0014EFA8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            if ((::ps3::le_load_u32(rdram + 0x747A80u) & 0x00400000u) != 0u)
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            const uint32_t objAddr = GPR_U32(ctx, 4);
            const uint8_t *objPtr = resolveFastGuestRange(rdram, runtime, objAddr, 0x4ACu);
            if (__builtin_expect(objPtr == nullptr, 0))
                return false;

            if (static_cast<int32_t>(::ps3::le_load_u32(objPtr + 0x4A8u)) < 0 ||
                (::ps3::le_load_u32(objPtr + 0x250u) & 0x2u) != 0u ||
                ::ps3::le_load_f32(objPtr + 0x24Cu) <= ::ps3::bits_to_f32(0x3E99999Au) ||
                ::ps3::le_load_u32(objPtr + 0x44Cu) == 0u ||
                ::ps3::le_load_u32(objPtr + 0x450u) == 0u)
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            // Pass 50: Enable off-screen drop shadow culling in 30 FPS split-screen too (previously
            // gated strictly on div==1!), plus cull distant (>26 m) non-player blob shadows in split-screen.
            const bool isDiv1Kage  = (rdram[0x747A09u] == 1u);
            const bool isSplitKage = (ps3_coop_is_split_rendering() != 0u);
            if ((isDiv1Kage || isSplitKage) &&
                (::ps3::le_load_u32(rdram + 0x747A84u) & 0x20000000u) == 0u &&
                objAddr != ::ps3::le_load_u32(rdram + 0x747A94u) &&
                !ps3_coop_is_player_obj(objAddr))
            {
                const uint32_t posAddr = ::ps3::le_load_u32(objPtr + 0xF0u);
                const uint8_t *posPtr = resolveFastGuestRange(rdram, runtime, posAddr, 12u);
                if (posPtr != nullptr)
                {
                    const float ox = ::ps3::le_load_f32(posPtr + 0u);
                    const float oy = ::ps3::le_load_f32(posPtr + 4u);
                    const float oz = ::ps3::le_load_f32(posPtr + 8u);
                    const float wScale = (isSplitKage && !isDiv1Kage) ? 1.20f : 1.50f;
                    const float pad    = (isSplitKage && !isDiv1Kage) ? 2.5f  : 4.0f;
                    if (isWorldPointOutsideFrustum(rdram, runtime, ox, oy, oz, wScale, pad))
                    {
                        ctx->pc = GPR_U32(ctx, 31);
                        return true;
                    }
                    if (isSplitKage)
                    {
                        const uint32_t camBase = ::ps3::le_load_u32(rdram + 0x5CAFF0u);
                        if (camBase == 0x00463050u || camBase == ps3_coop_get_p2_cam_ptr())
                        {
                            const uint8_t *camEye = resolveFastGuestRange(rdram, runtime, camBase + 0x200u, 12u);
                            if (camEye != nullptr)
                            {
                                const float dx = ox - ::ps3::le_load_f32(camEye + 0u);
                                const float dy = oy - ::ps3::le_load_f32(camEye + 4u);
                                const float dz = oz - ::ps3::le_load_f32(camEye + 8u);
                                if (dx * dx + dy * dy + dz * dz > 676.0f) // > 26 m
                                {
                                    ctx->pc = GPR_U32(ctx, 31);
                                    return true;
                                }
                            }
                        }
                    }
                }
            }

            return false;
        }

        // Exact 2D XZ convex quad containment core shared by 0x1573C8 and 0x1F8488 (cArea_HitCheckQuad).
        static inline uint32_t pointInQuadXZ(
            float px, float pz,
            float x0, float z0, float x1, float z1,
            float x2, float z2, float x3, float z3) noexcept
        {
            const float f6 = pz - z0;
            const float f4 = px - x0;
            const float f7 = z1 - z0;
            const float f3 = x1 - x0;
            if ((f7 * f4) < (f3 * f6))
                return 0u;
            const float f8 = z3 - z0;
            const float f5 = x3 - x0;
            if ((f5 * f6) < (f8 * f4))
                return 0u;
            const float dx2 = x2 - x0;
            const float dz2 = z2 - z0;
            const float f6b = f6 - dz2;
            const float f4b = f4 - dx2;
            const float f3b = f3 - dx2;
            const float f7b = f7 - dz2;
            if ((f3b * f6b) < (f7b * f4b))
                return 0u;
            const float f5b = f5 - dx2;
            const float f8b = f8 - dz2;
            if ((f8b * f4b) < (f5b * f6b))
                return 0u;
            return 1u;
        }

        // 0x1573C8: Leaf 2D XZ point-in-quad test.
        bool fast_func_001573C8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint8_t *pt = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 12u);
            const uint8_t *q0 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 12u);
            const uint8_t *q1 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 6), 12u);
            const uint8_t *q2 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 7), 12u);
            const uint8_t *q3 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 8), 12u);
            if (__builtin_expect(!pt || !q0 || !q1 || !q2 || !q3, 0))
                return false;
            const uint32_t inside = pointInQuadXZ(
                ::ps3::le_load_f32(pt + 0u), ::ps3::le_load_f32(pt + 8u),
                ::ps3::le_load_f32(q0 + 0u), ::ps3::le_load_f32(q0 + 8u),
                ::ps3::le_load_f32(q1 + 0u), ::ps3::le_load_f32(q1 + 8u),
                ::ps3::le_load_f32(q2 + 0u), ::ps3::le_load_f32(q2 + 8u),
                ::ps3::le_load_f32(q3 + 0u), ::ps3::le_load_f32(q3 + 8u));
            SET_GPR_U64(ctx, 2, static_cast<uint64_t>(inside));
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }
        // 0x1F8488: cArea_HitCheckQuad (eliminates 64B stack init + nested call to 0x1573C8).
        bool fast_cArea_HitCheckQuad(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint8_t *area = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 0x30u);
            const uint8_t *pt   = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 12u);
            if (__builtin_expect(!area || !pt, 0))
                return false;
            const float y0 = ::ps3::le_load_f32(area + 0x04u);
            const float yh = ::ps3::le_load_f32(area + 0x08u);
            const float py = ::ps3::le_load_f32(pt   + 0x04u);
            if (py < y0 || (y0 + yh) < py)
            {
                SET_GPR_U64(ctx, 2, 0ull);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            const uint32_t inside = pointInQuadXZ(
                ::ps3::le_load_f32(pt   + 0x00u), ::ps3::le_load_f32(pt   + 0x08u),
                ::ps3::le_load_f32(area + 0x10u), ::ps3::le_load_f32(area + 0x14u),
                ::ps3::le_load_f32(area + 0x18u), ::ps3::le_load_f32(area + 0x1Cu),
                ::ps3::le_load_f32(area + 0x20u), ::ps3::le_load_f32(area + 0x24u),
                ::ps3::le_load_f32(area + 0x28u), ::ps3::le_load_f32(area + 0x2Cu));
            SET_GPR_U64(ctx, 2, static_cast<uint64_t>(inside));
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // Pass 55: 0x155D60 — mesh node value write (skips empty NOP countdown loop on mesh+0x385).
        bool fast_func_00155D60(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t meshAddr = GPR_U32(ctx, 4);
            const uint64_t val64    = GPR_U64(ctx, 5);
            const int32_t  idx      = GPR_S32(ctx, 6);
            const uint8_t *meshHdr  = resolveFastGuestRange(rdram, runtime, meshAddr, 0x386u);
            if (__builtin_expect(!meshHdr || meshHdr[0x385u] == 0u, 0))
                return false;
            const uint32_t dstBase = meshAddr + static_cast<uint32_t>(idx * 0xB0);
            uint8_t *dstPtr = resolveFastGuestRange(rdram, runtime, dstBase + 0x30u, 8u);
            if (__builtin_expect(!dstPtr, 0))
                return false;
            ::ps3::le_store_u64(dstPtr, val64);
            SET_GPR_S32(ctx, 2, static_cast<int32_t>(dstBase));
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // Pass 55: 0x14B6F8 — cModel_getMeshPtr(model, idx) direct linked-list traversal.
        bool fast_cModel_getMeshPtr(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t modelAddr = GPR_U32(ctx, 4);
            const uint32_t idx       = GPR_U32(ctx, 5);
            if (__builtin_expect(idx > 512u, 0))
                return false;
            const uint8_t *modelPtr = resolveFastGuestRange(rdram, runtime, modelAddr + 0x25Cu, 4u);
            if (__builtin_expect(!modelPtr, 0))
                return false;
            const uint32_t head = ::ps3::le_load_u32(modelPtr);
            if (idx == 0u)
            {
                SET_GPR_S32(ctx, 2, static_cast<int32_t>(head));
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            uint32_t cur = head;
            for (uint32_t step = 0u; step < idx; ++step)
            {
                const uint8_t *nodePtr = resolveFastGuestRange(rdram, runtime, cur + 0x404u, 4u);
                if (__builtin_expect(!nodePtr, 0))
                    return false;
                cur = ::ps3::le_load_u32(nodePtr);
                if (cur == 0u)
                {
                    cur = head;
                    break;
                }
            }
            SET_GPR_S32(ctx, 2, static_cast<int32_t>(cur));
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // Pass 55: 0x319D60 — cModel_setNodeValues(model, val64).
        // Replaces O(N^2) cModel_getMeshPtr + 2*N func_00155D60 guest calls & NOP loops with one O(N) pass.
        bool fast_cModel_setNodeValues(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t modelAddr = GPR_U32(ctx, 4);
            const uint64_t val64     = GPR_U64(ctx, 5);
            const uint8_t *modelPtr  = resolveFastGuestRange(rdram, runtime, modelAddr + 0x25Cu, 0x56u);
            if (__builtin_expect(!modelPtr, 0))
                return false;
            const uint32_t count = modelPtr[0x2B1u - 0x25Cu];
            if (count == 0u)
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            const uint32_t head = ::ps3::le_load_u32(modelPtr);
            uint8_t *headPtr = resolveFastGuestRange(rdram, runtime, head, 0x408u);
            if (__builtin_expect(!headPtr || headPtr[0x385u] == 0u, 0))
                return false;

            // Validate every node along the chain before mutating so fallback is side-effect free.
            uint32_t cur = head;
            for (uint32_t i = 0u; i < count; ++i)
            {
                if (cur != 0u)
                {
                    uint8_t *mPtr = resolveFastGuestRange(rdram, runtime, cur, 0x408u);
                    if (__builtin_expect(!mPtr || mPtr[0x385u] == 0u, 0))
                        return false;
                    cur = ::ps3::le_load_u32(mPtr + 0x404u);
                }
            }

            cur = head;
            for (uint32_t i = 0u; i < count; ++i)
            {
                uint8_t *mPtr = (cur != 0u) ? (rdram + (cur & PS2_RAM_MASK)) : headPtr;
                ::ps3::le_store_u64(mPtr + 0x30u, val64);
                ::ps3::le_store_u64(mPtr + 0xE0u, val64);
                if (cur != 0u)
                    cur = ::ps3::le_load_u32(mPtr + 0x404u);
            }
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // Pass 55: 0x2AD748 — Cloth/cape/curtain spring-mass force solver (~10-12.5% of EE in r101).
        // Eliminates 10x128b stack spills and 4-6 capVu0Length/LengthSq/sqrtf guest calls per particle/spring.
        bool fast_func_002AD748(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t selfAddr = GPR_U32(ctx, 4);
            const uint8_t *selfPtr  = resolveFastGuestRange(rdram, runtime, selfAddr, 0x18u);
            if (__builtin_expect(!selfPtr, 0))
                return false;

            const int32_t cols     = static_cast<int32_t>(::ps3::le_load_u32(selfPtr + 0x00u));
            const int32_t rows     = static_cast<int32_t>(::ps3::le_load_u32(selfPtr + 0x04u));
            const int32_t nSprings = static_cast<int32_t>(::ps3::le_load_u32(selfPtr + 0x08u));
            if (__builtin_expect(cols > 128 || rows > 128 || nSprings > 8192, 0))
                return false;

            const bool hasGrid = (rows >= 0 && cols >= 0);
            const uint32_t numParts = hasGrid
                ? (static_cast<uint32_t>(cols + 1) * static_cast<uint32_t>(rows + 1))
                : 0u;
            uint8_t *partsPtr = nullptr;
            if (hasGrid)
            {
                const uint32_t partsAddr = ::ps3::le_load_u32(selfPtr + 0x10u);
                partsPtr = resolveFastGuestRange(rdram, runtime, partsAddr, numParts * 0x50u);
                if (__builtin_expect(!partsPtr, 0))
                    return false;
            }

            const uint8_t *springsPtr = nullptr;
            if (nSprings > 0)
            {
                const uint32_t springsAddr = ::ps3::le_load_u32(selfPtr + 0x14u);
                springsPtr = resolveFastGuestRange(rdram, runtime, springsAddr, static_cast<uint32_t>(nSprings) * 0x18u);
                if (__builtin_expect(!springsPtr, 0))
                    return false;
                // Pre-validate every spring endpoint pointer before mutating any particle.
                for (int32_t s = 0; s < nSprings; ++s)
                {
                    const uint8_t *sp = springsPtr + static_cast<uint32_t>(s) * 0x18u;
                    const uint32_t pA = ::ps3::le_load_u32(sp + 0x00u);
                    const uint32_t pB = ::ps3::le_load_u32(sp + 0x04u);
                    if (__builtin_expect(!resolveFastGuestRange(rdram, runtime, pA, 0x50u) ||
                                         !resolveFastGuestRange(rdram, runtime, pB, 0x50u), 0))
                        return false;
                }
            }

            const float gravY = ::ps3::le_load_f32(rdram + 0x003C2398u);
            const float dragK = ::ps3::le_load_f32(rdram + 0x003C239Cu);
            const float maxF  = ::ps3::le_load_f32(rdram + 0x003C23A0u);
            const float maxFSq = FPU_MUL_S(maxF, maxF);

            // Pass 1 & Pass 2 fused: zero force, then apply gravity + quadratic air drag for non-pinned particles.
            if (hasGrid)
            {
                for (uint32_t i = 0u; i < numParts; ++i)
                {
                    uint8_t *p = partsPtr + i * 0x50u;
                    if (p[0x48u] == 1u)
                    {
                        ::ps3::le_store_u32(p + 0x30u, 0u);
                        ::ps3::le_store_u32(p + 0x34u, 0u);
                        ::ps3::le_store_u32(p + 0x38u, 0u);
                        continue;
                    }
                    float fx = 0.0f;
                    float fy = FPU_MUL_S(gravY, ::ps3::le_load_f32(p + 0x40u));
                    float fz = 0.0f;
                    const float vx = ::ps3::le_load_f32(p + 0x10u);
                    const float vy = ::ps3::le_load_f32(p + 0x14u);
                    const float vz = ::ps3::le_load_f32(p + 0x18u);
                    const float vSq = FPU_ADD_S(FPU_ADD_S(FPU_MUL_S(vx, vx), FPU_MUL_S(vy, vy)), FPU_MUL_S(vz, vz));
                    const float vLen = ps2FpuSqrt(ctx->fcr31, vSq);
                    if (FPU_C_OLT_S(0.0f, vLen))
                    {
                        const float invL = FPU_DIV_S(1.0f, vLen);
                        fx = FPU_SUB_S(fx, FPU_MUL_S(FPU_MUL_S(FPU_MUL_S(vx, invL), vSq), dragK));
                        fy = FPU_SUB_S(fy, FPU_MUL_S(FPU_MUL_S(FPU_MUL_S(vy, invL), vSq), dragK));
                        fz = FPU_SUB_S(fz, FPU_MUL_S(FPU_MUL_S(FPU_MUL_S(vz, invL), vSq), dragK));
                    }
                    ::ps3::le_store_f32(p + 0x30u, fx);
                    ::ps3::le_store_f32(p + 0x34u, fy);
                    ::ps3::le_store_f32(p + 0x38u, fz);
                }
            }

            // Pass 3: spring-damper forces between endpoint pairs.
            for (int32_t s = 0; s < nSprings; ++s)
            {
                const uint8_t *sp = springsPtr + static_cast<uint32_t>(s) * 0x18u;
                uint8_t *pA = rdram + (::ps3::le_load_u32(sp + 0x00u) & PS2_RAM_MASK);
                uint8_t *pB = rdram + (::ps3::le_load_u32(sp + 0x04u) & PS2_RAM_MASK);
                const float kSpr = ::ps3::le_load_f32(sp + 0x08u);
                const float kDmp = ::ps3::le_load_f32(sp + 0x0Cu);
                const float rest = ::ps3::le_load_f32(sp + 0x10u);

                const float dpx = FPU_SUB_S(::ps3::le_load_f32(pA + 0x00u), ::ps3::le_load_f32(pB + 0x00u));
                const float dpy = FPU_SUB_S(::ps3::le_load_f32(pA + 0x04u), ::ps3::le_load_f32(pB + 0x04u));
                const float dpz = FPU_SUB_S(::ps3::le_load_f32(pA + 0x08u), ::ps3::le_load_f32(pB + 0x08u));

                const float dvx = FPU_SUB_S(::ps3::le_load_f32(pA + 0x10u), ::ps3::le_load_f32(pB + 0x10u));
                const float dvy = FPU_SUB_S(::ps3::le_load_f32(pA + 0x14u), ::ps3::le_load_f32(pB + 0x14u));
                const float dvz = FPU_SUB_S(::ps3::le_load_f32(pA + 0x18u), ::ps3::le_load_f32(pB + 0x18u));

                const float lenSq = FPU_ADD_S(FPU_ADD_S(FPU_MUL_S(dpx, dpx), FPU_MUL_S(dpy, dpy)), FPU_MUL_S(dpz, dpz));
                const float len   = ps2FpuSqrt(ctx->fcr31, lenSq);
                const float invL  = FPU_DIV_S(1.0f, len);
                const float nx    = FPU_MUL_S(dpx, invL);
                const float ny    = FPU_MUL_S(dpy, invL);
                const float nz    = FPU_MUL_S(dpz, invL);

                const float dot = FPU_ADD_S(FPU_ADD_S(FPU_MUL_S(dvx, dpx), FPU_MUL_S(dvy, dpy)), FPU_MUL_S(dvz, dpz));
                const float fSpring = FPU_MUL_S(FPU_SUB_S(len, rest), kSpr);
                const float fDamp   = FPU_MUL_S(FPU_DIV_S(dot, len), kDmp);
                const float fMag    = -FPU_ADD_S(fSpring, fDamp);

                const float sx = FPU_MUL_S(nx, fMag);
                const float sy = FPU_MUL_S(ny, fMag);
                const float sz = FPU_MUL_S(nz, fMag);

                if (pA[0x48u] == 0u)
                {
                    ::ps3::le_store_f32(pA + 0x30u, FPU_ADD_S(::ps3::le_load_f32(pA + 0x30u), sx));
                    ::ps3::le_store_f32(pA + 0x34u, FPU_ADD_S(::ps3::le_load_f32(pA + 0x34u), sy));
                    ::ps3::le_store_f32(pA + 0x38u, FPU_ADD_S(::ps3::le_load_f32(pA + 0x38u), sz));
                }
                if (pB[0x48u] == 0u)
                {
                    ::ps3::le_store_f32(pB + 0x30u, FPU_ADD_S(::ps3::le_load_f32(pB + 0x30u), -sx));
                    ::ps3::le_store_f32(pB + 0x34u, FPU_ADD_S(::ps3::le_load_f32(pB + 0x34u), -sy));
                    ::ps3::le_store_f32(pB + 0x38u, FPU_ADD_S(::ps3::le_load_f32(pB + 0x38u), -sz));
                }
            }

            // Pass 4: clamp accumulated force magnitude to maxF for non-pinned particles.
            if (hasGrid)
            {
                for (uint32_t i = 0u; i < numParts; ++i)
                {
                    uint8_t *p = partsPtr + i * 0x50u;
                    if (p[0x48u] == 1u)
                        continue;
                    const float fx = ::ps3::le_load_f32(p + 0x30u);
                    const float fy = ::ps3::le_load_f32(p + 0x34u);
                    const float fz = ::ps3::le_load_f32(p + 0x38u);
                    const float fSq = FPU_ADD_S(FPU_ADD_S(FPU_MUL_S(fx, fx), FPU_MUL_S(fy, fy)), FPU_MUL_S(fz, fz));
                    if (FPU_C_OLT_S(maxFSq, fSq))
                    {
                        const float fLen = ps2FpuSqrt(ctx->fcr31, fSq);
                        const float sc   = FPU_DIV_S(maxF, fLen);
                        ::ps3::le_store_f32(p + 0x30u, FPU_MUL_S(fx, sc));
                        ::ps3::le_store_f32(p + 0x34u, FPU_MUL_S(fy, sc));
                        ::ps3::le_store_f32(p + 0x38u, FPU_MUL_S(fz, sc));
                    }
                }
            }

            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // Pass 55: 0x14D828 — cModel dynamic world-light selection (~4.3-9.4% of EE in 2P DUAL).
        // Eliminates up to 256 cWorldLight_Get_LightData (0x2D9000) guest calls per model per viewport!
        bool fast_func_0014D828(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t modelAddr = GPR_U32(ctx, 4);
            const uint32_t wlAddr    = GPR_U32(ctx, 5);
            uint8_t *modelPtr = resolveFastGuestRange(rdram, runtime, modelAddr, 0x2E0u);
            uint8_t *wlPtr    = resolveFastGuestRange(rdram, runtime, wlAddr, 0x16240u);
            if (__builtin_expect(!modelPtr || !wlPtr, 0))
                return false;

            if ((::ps3::le_load_u32(modelPtr + 0x250u) & 2u) != 0u)
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const int32_t numLights = static_cast<int32_t>(::ps3::le_load_u32(wlPtr + 0x78u));
            if (__builtin_expect(numLights < 0 || numLights > 256, 0))
                return false;

            const uint32_t modelArea      = modelPtr[0x2CCu];
            const uint32_t modelLightMask = ::ps3::le_load_u32(modelPtr + 0x2D0u);
            const uint32_t modelFlags254  = ::ps3::le_load_u32(modelPtr + 0x254u);
            const uint32_t modelPosAddr   = ::ps3::le_load_u32(modelPtr + 0xF0u);
            const uint8_t *modelPosPtr    = resolveFastGuestRange(rdram, runtime, modelPosAddr, 12u);

            // Pass 56: Only validate pointers for lights that actually pass area & mask filters,
            // and handle camera-relative lights (0x05000000) natively via vu0BuildEulerColsVec!
            const uint8_t *boneMatPtr = nullptr;
            const uint8_t *bonePivPtr = nullptr;
            bool boneChecked = false;
            auto ensureBone = [&]() noexcept {
                if (boneChecked)
                    return;
                boneChecked = true;
                if (modelPtr[0x2B4u] != 0u)
                {
                    const uint32_t nodesArr = ::ps3::le_load_u32(modelPtr + 0x278u);
                    const uint8_t *nodesPtr = resolveFastGuestRange(rdram, runtime, nodesArr, 4u);
                    const uint32_t bone0 = nodesPtr ? ::ps3::le_load_u32(nodesPtr) : 0u;
                    if (bone0 != 0u)
                    {
                        boneMatPtr = resolveFastGuestRange(rdram, runtime, bone0 + 0x80u, 64u);
                        bonePivPtr = resolveFastGuestRange(rdram, runtime, bone0 + 0xB0u, 12u);
                    }
                }
            };

            // Pass 73: Single-pass light filtering + scoring (eliminates redundant first pass over
            // all 256 light slots) and avoids writing back to wlPtr until light selection finishes.
            const float kPriorityScore = ::ps3::le_load_f32(rdram + 0x0041EA88u);
            const float mpx = modelPosPtr ? ::ps3::le_load_f32(modelPosPtr + 0x00u) : 0.0f;
            const float mpy = modelPosPtr ? ::ps3::le_load_f32(modelPosPtr + 0x04u) : 0.0f;
            const float mpz = modelPosPtr ? ::ps3::le_load_f32(modelPosPtr + 0x08u) : 0.0f;

            uint8_t topIdx[3] = {0xFFu, 0xFFu, 0xFFu};
            float   topScore[3] = {0.0f, 0.0f, 0.0f};
            float   topPos[3][4] = {{0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 1.0f}};
            float   minTopScore = -1.0f;
            int     minTopSlot  = 0;

            float    bestSpecScore = -1.0f;
            uint32_t bestSpecLight = 0u;
            uint32_t bestSpecExtra = 0u;
            float    bestSpecPos[3] = {0.0f, 0.0f, 0.0f};
            float    bestShadScore = -1.0f;
            uint32_t bestShadLight = 0u;
            uint32_t bestShadExtra = 0u;
            float    bestShadPos[3] = {0.0f, 0.0f, 0.0f};

            auto getExtraAddr = [&](int32_t idx) noexcept -> uint32_t {
                const uint32_t clamped = (idx < 0x30) ? static_cast<uint32_t>(idx) : 0x2Fu;
                return wlAddr + 0x7080u + clamped * 0x14u;
            };

            bool camMatReady = false;
            float camM[3][3]{};
            float camPiv[3]{};

            for (int32_t i = 0; i < numLights; ++i)
            {
                const uint32_t lOff  = 0x80u + static_cast<uint32_t>(i) * 0x70u;
                const uint8_t *lp    = wlPtr + lOff;
                const uint16_t lType = ::ps3::le_load_u16(lp + 0x00u);
                if (lType == 0xFFu)
                    break;

                if (::ps3::le_load_u32(lp + 0x50u) == 0u)
                {
                    if (::ps3::le_load_u32(lp + 0x4Cu) != modelArea)
                        continue;
                }
                const uint32_t lflags = ::ps3::le_load_u32(lp + 0x58u);
                if ((lflags & 0x00040000u) != 0u)
                {
                    if (::ps3::le_load_u32(lp + 0x54u) != modelAddr)
                        continue;
                }
                else if ((lflags & modelLightMask) == 0u)
                {
                    continue;
                }

                if (lType < 2u && !modelPosPtr)
                    return false;

                float lx = ::ps3::le_load_f32(lp + 0x10u);
                float ly = ::ps3::le_load_f32(lp + 0x14u);
                float lz = ::ps3::le_load_f32(lp + 0x18u);
                float lw = ::ps3::le_load_f32(lp + 0x1Cu);
                if (__builtin_expect((lflags & 0x04000000u) != 0u, 0))
                {
                    ensureBone();
                    if ((lflags & 0x01000000u) != 0u)
                    {
#if defined(__ALTIVEC__) && PS2X_BIG_ENDIAN
                        if (!camMatReady)
                        {
                            const uint32_t camAddr = ::ps3::le_load_u32(rdram + 0x005CAFF0u);
                            size_t rAvail = 0u;
                            const uint8_t *camRotPtr = resolveFastGuestRange(rdram, runtime, camAddr + 0x220u, 16u, &rAvail);
                            uint8_t *scratchMtx = resolveFastGuestVec(rdram, runtime, 0x0061A940u, 64u);
                            if (!camRotPtr || !scratchMtx)
                                return false;
                            const VuPerm sw = vu0Swap32Perm(rdram);
                            VuVecF c0, c1, c2;
                            vu0BuildEulerColsVec(vu0LoadVec3F(camRotPtr, rAvail, sw), 0u, c0, c1, c2);
                            vu0StoreAlignedF(scratchMtx + 0u, c0, sw);
                            vu0StoreAlignedF(scratchMtx + 16u, c1, sw);
                            vu0StoreAlignedF(scratchMtx + 32u, c2, sw);
                            vu0StoreRawAlignedU(scratchMtx + 48u, VuVecU{0u, 0u, 0u, 0x0000803Fu});
                            alignas(16) float col0[4], col1[4], col2[4];
                            vec_st(c0, 0, col0);
                            vec_st(c1, 0, col1);
                            vec_st(c2, 0, col2);
                            camM[0][0] = col0[0]; camM[0][1] = col0[1]; camM[0][2] = col0[2];
                            camM[1][0] = col1[0]; camM[1][1] = col1[1]; camM[1][2] = col1[2];
                            camM[2][0] = col2[0]; camM[2][1] = col2[1]; camM[2][2] = col2[2];
                            const uint8_t *pivSrc = bonePivPtr ? bonePivPtr : (rdram + 0x003BD880u);
                            camPiv[0] = ::ps3::le_load_f32(pivSrc + 0x00u);
                            camPiv[1] = ::ps3::le_load_f32(pivSrc + 0x04u);
                            camPiv[2] = ::ps3::le_load_f32(pivSrc + 0x08u);
                            camMatReady = true;
                        }
                        // Camera-relative light: rotate by cam Euler matrix (order 0) + translate by pivot.
                        const float ox = camM[0][0] * lx + camM[1][0] * ly + camM[2][0] * lz + camPiv[0];
                        const float oy = camM[0][1] * lx + camM[1][1] * ly + camM[2][1] * lz + camPiv[1];
                        const float oz = camM[0][2] * lx + camM[1][2] * ly + camM[2][2] * lz + camPiv[2];
                        lx = ox; ly = oy; lz = oz;
#else
                        return false;
#endif
                    }
                    else
                    {
                        if (!boneMatPtr)
                            return false;
                        // Apply bone0 world matrix (+0x80): sceVu0ApplyMatrix(v, m, v)
                        const float m00 = ::ps3::le_load_f32(boneMatPtr + 0x00u), m01 = ::ps3::le_load_f32(boneMatPtr + 0x04u),
                                    m02 = ::ps3::le_load_f32(boneMatPtr + 0x08u), m03 = ::ps3::le_load_f32(boneMatPtr + 0x0Cu);
                        const float m10 = ::ps3::le_load_f32(boneMatPtr + 0x10u), m11 = ::ps3::le_load_f32(boneMatPtr + 0x14u),
                                    m12 = ::ps3::le_load_f32(boneMatPtr + 0x18u), m13 = ::ps3::le_load_f32(boneMatPtr + 0x1Cu);
                        const float m20 = ::ps3::le_load_f32(boneMatPtr + 0x20u), m21 = ::ps3::le_load_f32(boneMatPtr + 0x24u),
                                    m22 = ::ps3::le_load_f32(boneMatPtr + 0x28u), m23 = ::ps3::le_load_f32(boneMatPtr + 0x2Cu);
                        const float m30 = ::ps3::le_load_f32(boneMatPtr + 0x30u), m31 = ::ps3::le_load_f32(boneMatPtr + 0x34u),
                                    m32 = ::ps3::le_load_f32(boneMatPtr + 0x38u), m33 = ::ps3::le_load_f32(boneMatPtr + 0x3Cu);
                        const float ox = m00 * lx + m10 * ly + m20 * lz + m30 * lw;
                        const float oy = m01 * lx + m11 * ly + m21 * lz + m31 * lw;
                        const float oz = m02 * lx + m12 * ly + m22 * lz + m32 * lw;
                        const float ow = m03 * lx + m13 * ly + m23 * lz + m33 * lw;
                        lx = ox; ly = oy; lz = oz; lw = ow;
                    }
                }

                float score = 0.0f;
                if (lType == 2u)
                {
                    score = kPriorityScore;
                }
                else if (lType < 2u)
                {
                    const float dx = FPU_SUB_S(mpx, lx);
                    const float dy = FPU_SUB_S(mpy, ly);
                    const float dz = FPU_SUB_S(mpz, lz);
                    const float dSq = FPU_ADD_S(FPU_ADD_S(FPU_MUL_S(dx, dx), FPU_MUL_S(dy, dy)), FPU_MUL_S(dz, dz));
                    const float d   = ps2FpuSqrt(ctx->fcr31, dSq);
                    const float denom = FPU_ADD_S(FPU_MUL_S(::ps3::le_load_f32(lp + 0x40u), dSq),
                                                  FPU_MUL_S(::ps3::le_load_f32(lp + 0x44u), d));
                    score = FPU_ADD_S(FPU_DIV_S(1.0f, denom), ::ps3::le_load_f32(lp + 0x48u));
                }
                if ((lflags & 0x08000000u) != 0u)
                    score = kPriorityScore;

                if ((lflags & 0x00400000u) != 0u)
                {
                    if ((modelFlags254 & 0x20000000u) == 0u)
                        continue;
                    if (FPU_C_OLT_S(bestSpecScore, score))
                    {
                        bestSpecScore  = score;
                        bestSpecPos[0] = lx;
                        bestSpecPos[1] = ly;
                        bestSpecPos[2] = lz;
                        bestSpecLight  = wlAddr + lOff;
                        bestSpecExtra  = ((lflags & 0x00100000u) != 0u) ? getExtraAddr(i) : 0u;
                    }
                }
                else if ((lflags & 0x00200000u) != 0u)
                {
                    if (FPU_C_OLT_S(bestShadScore, score))
                    {
                        bestShadScore  = score;
                        bestShadPos[0] = lx;
                        bestShadPos[1] = ly;
                        bestShadPos[2] = lz;
                        bestShadLight  = wlAddr + lOff;
                        bestShadExtra  = ((lflags & 0x00100000u) != 0u) ? getExtraAddr(i) : 0u;
                    }
                }
                else if (FPU_C_OLT_S(minTopScore, score))
                {
                    topScore[minTopSlot]  = score;
                    topIdx[minTopSlot]    = static_cast<uint8_t>(i);
                    topPos[minTopSlot][0] = lx;
                    topPos[minTopSlot][1] = ly;
                    topPos[minTopSlot][2] = lz;
                    minTopScore = score;
                    for (int k = 0; k < 3; ++k)
                    {
                        if (topIdx[k] == 0xFFu)
                        {
                            minTopScore = topScore[k];
                            minTopSlot  = k;
                        }
                        else if (FPU_C_OLT_S(topScore[k], minTopScore))
                        {
                            minTopScore = topScore[k];
                            minTopSlot  = k;
                        }
                    }
                }
            }

            // Store chosen diffuse light indices into model+0x2CD..0x2CF and scratch light positions onto guest stack.
            modelPtr[0x2CDu] = topIdx[0];
            modelPtr[0x2CEu] = topIdx[1];
            modelPtr[0x2CFu] = topIdx[2];
            // Pass 73: Native C++ inline of func_0014DFD8 (light-to-model dir/color applier),
            // eliminating 3-5x NestedGuestCallScope + 272B guest stack + MIPS dispatch per visible model!
            const uint32_t wlTblAddr = ::ps3::le_load_u32(wlPtr + 0x16130u);
            const uint8_t *wlTblPtr  = (wlTblAddr != 0u) ? resolveFastGuestRange(rdram, runtime, wlTblAddr, 4u) : nullptr;
            const uint32_t wlTblCnt  = wlTblPtr ? ::ps3::le_load_u32(wlTblPtr) : 0u;
            const uint8_t *wlTblFull = (wlTblPtr && wlTblCnt > 0u && wlTblCnt <= 256u)
                ? resolveFastGuestRange(rdram, runtime, wlTblAddr, 0x14u + wlTblCnt * 0x50u)
                : nullptr;

            auto lookupWorldLightTbl = [&](uint32_t area) noexcept -> float {
                if (!wlTblPtr || area == 0u || wlTblCnt == 0u || !wlTblFull)
                    return 1.0f;
                for (uint32_t ti = 0u; ti < wlTblCnt; ++ti)
                {
                    const uint8_t *ent = wlTblFull + 0x14u + ti * 0x50u;
                    if (ent[-2] == static_cast<uint8_t>(area))
                        return ::ps3::le_load_f32(ent);
                }
                return 1.0f;
            };

            auto applyLightNative = [&](uint32_t lightAddr, uint32_t extraAddr,
                                        float posX, float posY, float posZ,
                                        uint32_t outDirAddr, uint32_t outColAddr, float scoreVal) noexcept
            {
                const uint8_t *lp = wlPtr + (lightAddr - wlAddr);
                uint8_t *outDir   = wlPtr + (outDirAddr - wlAddr);
                uint8_t *outCol   = wlPtr + (outColAddr - wlAddr);
                const uint32_t lflags = ::ps3::le_load_u32(lp + 0x58u);

                // 1) Optional sinusoidal flicker subtractor (flag 0x00100000)
                float subCol = 0.0f;
                if ((lflags & 0x00100000u) != 0u && extraAddr != 0u)
                {
                    const uint8_t *ep = wlPtr + (extraAddr - wlAddr);
                    const float amp = ::ps3::le_load_f32(ep + 0x0Cu);
                    if (amp != 0.0f)
                    {
                        const float phase = static_cast<float>(ep[0x10u]) * (1.0f / 256.0f) * 6.28318548f - 3.14159274f;
                        const float s = std::sin(phase);
                        subCol = (s * 0.5f + 0.5f) * amp;
                    }
                }

                const uint16_t lType = ::ps3::le_load_u16(lp + 0x00u);
                float dx = 0.0f, dy = 0.0f, dz = 0.0f;
                float cr = 0.0f, cg = 0.0f, cb = 0.0f;

                if (lType == 0u)
                {
                    // Directional light with score-clamped attenuation
                    dx = ::ps3::le_load_f32(lp + 0x20u);
                    dy = ::ps3::le_load_f32(lp + 0x24u);
                    dz = ::ps3::le_load_f32(lp + 0x28u);
                    float scale = scoreVal;
                    if (scale < 0.0f) scale = 0.0f;
                    if (scale > 1.0f) scale = 1.0f;
                    cr = (::ps3::le_load_f32(lp + 0x30u) - subCol) * scale;
                    cg = (::ps3::le_load_f32(lp + 0x34u) - subCol) * scale;
                    cb = (::ps3::le_load_f32(lp + 0x38u) - subCol) * scale;
                }
                else if (lType == 1u)
                {
                    // Point light: direction = normalize(targetPos - lightPos)
                    float tx = mpx, ty = mpy, tz = mpz;
                    if ((lflags & 0x01000000u) != 0u)
                    {
                        ensureBone();
                        if (bonePivPtr)
                        {
                            tx = ::ps3::le_load_f32(bonePivPtr + 0x00u);
                            ty = ::ps3::le_load_f32(bonePivPtr + 0x04u);
                            tz = ::ps3::le_load_f32(bonePivPtr + 0x08u);
                        }
                        else
                        {
                            tx = 0.0f; ty = 0.0f; tz = 0.0f;
                        }
                    }
                    const float vx = tx - posX;
                    const float vy = ty - posY;
                    const float vz = tz - posZ;
                    const float lenSq = vx * vx + vy * vy + vz * vz;
                    if (lenSq > 0.0f)
                    {
                        const float invLen = 1.0f / std::sqrt(lenSq);
                        dx = vx * invLen;
                        dy = vy * invLen;
                        dz = vz * invLen;
                    }
                    float scale = scoreVal;
                    if (scale < 0.0f) scale = 0.0f;
                    if (scale > 1.0f) scale = 1.0f;
                    cr = (::ps3::le_load_f32(lp + 0x30u) - subCol) * scale;
                    cg = (::ps3::le_load_f32(lp + 0x34u) - subCol) * scale;
                    cb = (::ps3::le_load_f32(lp + 0x38u) - subCol) * scale;
                }
                else if (lType == 2u)
                {
                    // Full-intensity directional light
                    dx = ::ps3::le_load_f32(lp + 0x20u);
                    dy = ::ps3::le_load_f32(lp + 0x24u);
                    dz = ::ps3::le_load_f32(lp + 0x28u);
                    cr = ::ps3::le_load_f32(lp + 0x30u) - subCol;
                    cg = ::ps3::le_load_f32(lp + 0x34u) - subCol;
                    cb = ::ps3::le_load_f32(lp + 0x38u) - subCol;
                }
                else
                {
                    // Unknown type -> default zero vector from 0x3BD880
                    dx = ::ps3::le_load_f32(rdram + 0x3BD880u);
                    dy = ::ps3::le_load_f32(rdram + 0x3BD884u);
                    dz = ::ps3::le_load_f32(rdram + 0x3BD888u);
                    cr = dx; cg = dy; cb = dz;
                }

                if ((lflags & 0x02000000u) != 0u)
                {
                    const float tblMul = lookupWorldLightTbl(modelArea);
                    cr *= tblMul;
                    cg *= tblMul;
                    cb *= tblMul;
                }

                ::ps3::le_store_f32(outDir + 0x00u, dx);
                ::ps3::le_store_f32(outDir + 0x04u, dy);
                ::ps3::le_store_f32(outDir + 0x08u, dz);
                ::ps3::le_store_f32(outCol + 0x00u, cr);
                ::ps3::le_store_f32(outCol + 0x04u, cg);
                ::ps3::le_store_f32(outCol + 0x08u, cb);
            };

            uint32_t appliedDiffuse = 0u;
            for (int k = 0; k < 3; ++k)
            {
                const uint8_t idx = topIdx[k];
                if (idx == 0xFFu)
                    continue;
                const uint32_t lOff   = 0x80u + static_cast<uint32_t>(idx) * 0x70u;
                const uint32_t lflags = ::ps3::le_load_u32(wlPtr + lOff + 0x58u);
                const uint32_t extra  = ((lflags & 0x00100000u) != 0u) ? getExtraAddr(static_cast<int32_t>(idx)) : 0u;
                applyLightNative(wlAddr + lOff, extra,
                                 topPos[k][0], topPos[k][1], topPos[k][2],
                                 wlAddr + 0x161A0u + appliedDiffuse * 0x10u,
                                 wlAddr + 0x161D0u + appliedDiffuse * 0x10u,
                                 topScore[k]);
                ++appliedDiffuse;
            }
            for (uint32_t u = appliedDiffuse; u < 3u; ++u)
            {
                uint8_t *col = wlPtr + 0x161D0u + u * 0x10u;
                ::ps3::le_store_u32(col + 0x00u, 0u);
                ::ps3::le_store_u32(col + 0x04u, 0u);
                ::ps3::le_store_u32(col + 0x08u, 0u);
            }

            if ((modelFlags254 & 0x20000000u) != 0u)
            {
                if (bestSpecLight != 0u)
                {
                    applyLightNative(bestSpecLight, bestSpecExtra,
                                     bestSpecPos[0], bestSpecPos[1], bestSpecPos[2],
                                     wlAddr + 0x16200u, wlAddr + 0x16210u, bestSpecScore);
                }
                else
                {
                    float bestS = -1.0f;
                    int bestK = 0;
                    for (int k = 0; k < 3; ++k)
                    {
                        if (FPU_C_OLT_S(bestS, topScore[k]))
                        {
                            bestS = topScore[k];
                            bestK = k;
                        }
                    }
                    const uint8_t idx = topIdx[bestK];
                    if (idx != 0xFFu)
                    {
                        bestSpecExtra = getExtraAddr(static_cast<int32_t>(idx));
                        const uint32_t lAddr = wlAddr + 0x80u + static_cast<uint32_t>(idx) * 0x70u;
                        applyLightNative(lAddr, bestSpecExtra,
                                         topPos[bestK][0], topPos[bestK][1], topPos[bestK][2],
                                         wlAddr + 0x16200u, wlAddr + 0x16210u, topScore[bestK]);
                    }
                }
            }

            if (bestShadLight != 0u)
            {
                applyLightNative(bestShadLight, bestShadExtra,
                                 bestShadPos[0], bestShadPos[1], bestShadPos[2],
                                 wlAddr + 0x16220u, wlAddr + 0x16230u, bestShadScore);
            }
            else
            {
                ::ps3::le_store_u32(wlPtr + 0x16220u, 0xBE23D70Au); // -0.16f
                ::ps3::le_store_u32(wlPtr + 0x16224u, 0xBF733333u); // -0.95f
                ::ps3::le_store_u32(wlPtr + 0x16228u, 0xBE851EB8u); // -0.26f
                ::ps3::le_store_u32(wlPtr + 0x16230u, 0x3F000000u); //  0.5f
                ::ps3::le_store_u32(wlPtr + 0x16234u, 0x3F000000u); //  0.5f
                ::ps3::le_store_u32(wlPtr + 0x16238u, 0x3F000000u); //  0.5f
                ::ps3::le_store_u32(wlPtr + 0x1623Cu, 0x3F800000u); //  1.0f
            }

            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // Core helper for 0x12F288: compute ray AABB & clamped grid cell range.
        static inline uint32_t run_colSetupGridBounds(
            R5900Context *ctx, uint8_t *self,
            uint32_t p0xBits, uint32_t p0yBits, uint32_t p0zBits,
            uint32_t p1xBits, uint32_t p1yBits, uint32_t p1zBits) noexcept
        {
            const uint32_t w0 = ::ps3::le_load_u32(self + 0x9Cu);
            const uint32_t w1 = ::ps3::le_load_u32(self + 0xACu);

            const int32_t kp0x = ps2FloatBitsKey(p0xBits), kp1x = ps2FloatBitsKey(p1xBits);
            const int32_t kp0y = ps2FloatBitsKey(p0yBits), kp1y = ps2FloatBitsKey(p1yBits);
            const int32_t kp0z = ps2FloatBitsKey(p0zBits), kp1z = ps2FloatBitsKey(p1zBits);
            const int32_t kw0  = ps2FloatBitsKey(w0),      kw1  = ps2FloatBitsKey(w1);

            const uint32_t minXBits = (kp0x <= kp1x) ? p0xBits : p1xBits;
            const uint32_t maxXBits = (kp0x >= kp1x) ? p0xBits : p1xBits;
            const uint32_t minYBits = (kp0y <= kp1y) ? p0yBits : p1yBits;
            const uint32_t maxYBits = (kp0y >= kp1y) ? p0yBits : p1yBits;
            const uint32_t minZBits = (kp0z <= kp1z) ? p0zBits : p1zBits;
            const uint32_t maxZBits = (kp0z >= kp1z) ? p0zBits : p1zBits;

            ::ps3::le_store_u32(self + 0x90u, minXBits);
            ::ps3::le_store_u32(self + 0x94u, minYBits);
            ::ps3::le_store_u32(self + 0x98u, minZBits);
            ::ps3::le_store_u32(self + 0x9Cu, (kw0 <= kw1) ? w0 : w1);
            ::ps3::le_store_u32(self + 0xA0u, maxXBits);
            ::ps3::le_store_u32(self + 0xA4u, maxYBits);
            ::ps3::le_store_u32(self + 0xA8u, maxZBits);
            ::ps3::le_store_u32(self + 0xACu, (kw0 >= kw1) ? w0 : w1);

            const int32_t kMinX = (kp0x <= kp1x) ? kp0x : kp1x;
            const int32_t kMaxX = (kp0x >= kp1x) ? kp0x : kp1x;
            const int32_t kMinY = (kp0y <= kp1y) ? kp0y : kp1y;
            const int32_t kMaxY = (kp0y >= kp1y) ? kp0y : kp1y;
            const int32_t kMinZ = (kp0z <= kp1z) ? kp0z : kp1z;
            const int32_t kMaxZ = (kp0z >= kp1z) ? kp0z : kp1z;

            const uint32_t gMinXBits = ::ps3::le_load_u32(self + 0x30u);
            const uint32_t gMinYBits = ::ps3::le_load_u32(self + 0x34u);
            const uint32_t gMinZBits = ::ps3::le_load_u32(self + 0x38u);
            const uint32_t gMaxXBits = ::ps3::le_load_u32(self + 0x40u);
            const uint32_t gMaxYBits = ::ps3::le_load_u32(self + 0x44u);
            const uint32_t gMaxZBits = ::ps3::le_load_u32(self + 0x48u);

            if ((ps2FloatBitsKey(gMaxXBits) < kMinX) || (kMaxX < ps2FloatBitsKey(gMinXBits)) ||
                (ps2FloatBitsKey(gMaxZBits) < kMinZ) || (kMaxZ < ps2FloatBitsKey(gMinZBits)) ||
                (ps2FloatBitsKey(gMaxYBits) < kMinY) || (kMaxY < ps2FloatBitsKey(gMinYBits)))
            {
                return 0u;
            }

            const float gMinX = ::ps3::bits_to_f32(gMinXBits);
            const float gMinY = ::ps3::bits_to_f32(gMinYBits);
            const float gMinZ = ::ps3::bits_to_f32(gMinZBits);
            const float cellX = ::ps3::le_load_f32(self + 0x50u);
            const float cellY = ::ps3::le_load_f32(self + 0x54u);
            const float cellZ = ::ps3::le_load_f32(self + 0x58u);

            int32_t x0 = FPU_CVT_W_S(ps2FpuDivide(ctx->fcr31, FPU_SUB_S(::ps3::bits_to_f32(minXBits), gMinX), cellX));
            int32_t y0 = FPU_CVT_W_S(ps2FpuDivide(ctx->fcr31, FPU_SUB_S(::ps3::bits_to_f32(minYBits), gMinY), cellY));
            int32_t z0 = FPU_CVT_W_S(ps2FpuDivide(ctx->fcr31, FPU_SUB_S(::ps3::bits_to_f32(minZBits), gMinZ), cellZ));
            if (x0 < 0) x0 = 0;
            if (y0 < 0) y0 = 0;
            if (z0 < 0) z0 = 0;
            ::ps3::le_store_u32(self + 0x6Cu, static_cast<uint32_t>(x0));
            ::ps3::le_store_u32(self + 0x70u, static_cast<uint32_t>(y0));
            ::ps3::le_store_u32(self + 0x74u, static_cast<uint32_t>(z0));

            const int32_t dimX = static_cast<int32_t>(::ps3::le_load_u32(self + 0x60u));
            const int32_t dimY = static_cast<int32_t>(::ps3::le_load_u32(self + 0x64u));
            const int32_t dimZ = static_cast<int32_t>(::ps3::le_load_u32(self + 0x68u));
            if (!(static_cast<uint64_t>(static_cast<int64_t>(x0)) < static_cast<uint64_t>(static_cast<int64_t>(dimX))) ||
                !(static_cast<uint64_t>(static_cast<int64_t>(y0)) < static_cast<uint64_t>(static_cast<int64_t>(dimY))) ||
                !(static_cast<uint64_t>(static_cast<int64_t>(z0)) < static_cast<uint64_t>(static_cast<int64_t>(dimZ))))
            {
                return 0u;
            }

            int32_t x1 = FPU_CVT_W_S(ps2FpuDivide(ctx->fcr31, FPU_SUB_S(::ps3::bits_to_f32(maxXBits), gMinX), cellX));
            int32_t y1 = FPU_CVT_W_S(ps2FpuDivide(ctx->fcr31, FPU_SUB_S(::ps3::bits_to_f32(maxYBits), gMinY), cellY));
            int32_t z1 = FPU_CVT_W_S(ps2FpuDivide(ctx->fcr31, FPU_SUB_S(::ps3::bits_to_f32(maxZBits), gMinZ), cellZ));
            const int32_t limX = dimX - 1;
            const int32_t limY = dimY - 1;
            const int32_t limZ = dimZ - 1;
            if (static_cast<uint64_t>(static_cast<int64_t>(limX)) < static_cast<uint64_t>(static_cast<int64_t>(x1))) x1 = limX;
            if (static_cast<uint64_t>(static_cast<int64_t>(limY)) < static_cast<uint64_t>(static_cast<int64_t>(y1))) y1 = limY;
            if (static_cast<uint64_t>(static_cast<int64_t>(limZ)) < static_cast<uint64_t>(static_cast<int64_t>(z1))) z1 = limZ;
            ::ps3::le_store_u32(self + 0x78u, static_cast<uint32_t>(x1));
            ::ps3::le_store_u32(self + 0x7Cu, static_cast<uint32_t>(y1));
            ::ps3::le_store_u32(self + 0x80u, static_cast<uint32_t>(z1));

            if (x1 < 0 || y1 < 0 || z1 < 0)
                return 0u;
            return 1u;
        }

        // 0x12F288: Spatial-grid ray AABB & cell bounds setup.
        bool fast_func_0012F288(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t selfAddr = GPR_U32(ctx, 4);
            if (__builtin_expect((selfAddr & 0xFu) != 0u, 0))
                return false;
            uint8_t *self = resolveFastGuestRange(rdram, runtime, selfAddr, 0xB0u);
            const uint8_t *p0 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 12u);
            const uint8_t *p1 = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 6), 12u);
            if (__builtin_expect(self == nullptr || p0 == nullptr || p1 == nullptr, 0))
                return false;

            const uint32_t ret = run_colSetupGridBounds(
                ctx, self,
                ::ps3::le_load_u32(p0 + 0u), ::ps3::le_load_u32(p0 + 4u), ::ps3::le_load_u32(p0 + 8u),
                ::ps3::le_load_u32(p1 + 0u), ::ps3::le_load_u32(p1 + 4u), ::ps3::le_load_u32(p1 + 8u));
            SET_GPR_U64(ctx, 2, static_cast<uint64_t>(ret));
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x12F4C8: Spatial-grid 3D cell flag clear (inlines 0x12F600 directly).
        bool fast_func_0012F4C8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint8_t *self = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 0x70u);
            if (__builtin_expect(self == nullptr, 0))
                return false;

            const int32_t x0 = GPR_S32(ctx, 5), x1 = GPR_S32(ctx, 6);
            const int32_t y0 = GPR_S32(ctx, 7), y1 = GPR_S32(ctx, 8);
            const int32_t z0 = GPR_S32(ctx, 9), z1 = GPR_S32(ctx, 10);
            const uint32_t mask = GPR_U32(ctx, 11) & 7u;

            if (static_cast<uint64_t>(static_cast<int64_t>(x1)) < static_cast<uint64_t>(static_cast<int64_t>(x0)))
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            if (mask == 0u)
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const uint32_t dimX = ::ps3::le_load_u32(self + 0x60u);
            const uint32_t dimY = ::ps3::le_load_u32(self + 0x64u);
            const uint32_t dimZ = ::ps3::le_load_u32(self + 0x68u);
            if (__builtin_expect(
                    x0 < 0 || y0 < 0 || z0 < 0 ||
                    static_cast<uint32_t>(x1) >= dimX ||
                    static_cast<uint32_t>(y1) >= dimY ||
                    static_cast<uint32_t>(z1) >= dimZ ||
                    dimX > 1024u || dimY > 1024u || dimZ > 1024u, 0))
            {
                return false;
            }

            const uint64_t totalCells = static_cast<uint64_t>(dimX) * dimY * dimZ;
            if (__builtin_expect(totalCells > (1ull << 20u), 0))
                return false;

            const uint8_t *grid = resolveFastGuestRange(
                rdram, runtime, ::ps3::le_load_u32(self + 0x18u), static_cast<uint32_t>(totalCells * 8u));
            size_t idxAvail = 0u, polyAvail = 0u;
            const uint8_t *idxBase = resolveFastGuestRange(rdram, runtime, ::ps3::le_load_u32(self + 0x1Cu), 1u, &idxAvail);
            uint8_t *polyBase = resolveFastGuestRange(rdram, runtime, ::ps3::le_load_u32(self + 0x14u), 1u, &polyAvail);
            if (__builtin_expect(grid == nullptr || idxBase == nullptr || polyBase == nullptr, 0))
                return false;

            const uint32_t strideX = dimY * dimZ;
            for (int32_t x = x0; x <= x1; ++x)
            {
                const uint32_t baseX = static_cast<uint32_t>(x) * strideX;
                for (int32_t y = y0; y <= y1; ++y)
                {
                    const uint32_t baseXY = baseX + static_cast<uint32_t>(y) * dimZ;
                    for (int32_t z = z0; z <= z1; ++z)
                    {
                        const uint8_t *cell = grid + static_cast<size_t>(baseXY + static_cast<uint32_t>(z)) * 8u;
                        const uint32_t cellOff = ::ps3::le_load_u32(cell + 0u);
                        if (cellOff == 0xFFFFFFFFu)
                            continue;
                        const uint32_t c0 = cell[4u];
                        const uint32_t c1 = cell[5u];
                        const uint32_t c2 = cell[6u];
                        const uint32_t total = c0 + c1 + c2;
                        if (total == 0u)
                            continue;
                        const size_t byteOff = static_cast<size_t>(cellOff) * 2u;
                        if (__builtin_expect(byteOff + static_cast<size_t>(total) * 2u > idxAvail, 0))
                            return false;
                        const uint8_t *ip = idxBase + byteOff;
                        auto clearLayer = [&](uint32_t start, uint32_t cnt) noexcept -> bool {
                            for (uint32_t i = 0u; i < cnt; ++i)
                            {
                                const uint32_t pidx = ::ps3::le_load_u16(ip + (start + i) * 2u);
                                if (__builtin_expect(static_cast<size_t>(pidx) * 20u + 20u > polyAvail, 0))
                                    return false;
                                polyBase[static_cast<size_t>(pidx) * 20u + 16u] &= static_cast<uint8_t>(~4u);
                            }
                            return true;
                        };
                        if ((mask & 1u) && !clearLayer(0u, c0)) return false;
                        if ((mask & 2u) && !clearLayer(c0, c1)) return false;
                        if ((mask & 4u) && !clearLayer(c0 + c1, c2)) return false;
                    }
                }
            }

            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // Shared pre-validated spatial-grid raycast environment for 0x12ED60 & 0x131E10 (ChkLine).
        struct ColRaycastEnv
        {
            uint8_t       *self;
            const uint8_t *grid;
            const uint8_t *idxBase;
            uint8_t       *polyBase;
            const uint8_t *attrBase;
            const uint8_t *normBase;
            const uint8_t *vertBase;
            uint8_t       *outPosPtr;
            uint8_t       *outNormPtr;
            uint8_t       *outHitCntPtr;
            uint8_t       *dynOutCntPtr;
            uint8_t       *hitListPtr;
            size_t         idxAvail;
            size_t         polyAvail;
            size_t         attrAvail;
            size_t         normAvail;
            size_t         vertAvail;
            uint32_t       dimY;
            uint32_t       dimZ;
            uint32_t       strideX;
            uint32_t       attrBaseAddr;
            uint32_t       layerMask;
            uint32_t       attrMask;
            uint32_t       hitListAddr;
            uint32_t       maxHits;
            uint8_t        closestOnly;
        };

        // Pre-validates output buffers, dynamic collider list (against [chkMin..chkMax]),
        // and static grid/geometry buffers with ZERO mutations on failure.
        static bool initColRaycastEnv(
            uint8_t *rdram,
            PS2Runtime *runtime,
            uint8_t *self,
            uint32_t outPosAddr,
            uint32_t outNormAddr,
            uint32_t layerMask,
            uint32_t attrMask,
            uint32_t hitListAddr,
            uint32_t maxHits,
            uint32_t outHitCntAddr,
            uint32_t dynOutCntAddr,
            uint8_t  closestOnly,
            int32_t  chkMinX, int32_t chkMaxX,
            int32_t  chkMinY, int32_t chkMaxY,
            int32_t  chkMinZ, int32_t chkMaxZ,
            ColRaycastEnv &env) noexcept
        {
            uint8_t *outPosPtr    = (outPosAddr != 0u)    ? resolveFastGuestRange(rdram, runtime, outPosAddr, 12u)   : nullptr;
            uint8_t *outNormPtr   = (outNormAddr != 0u)   ? resolveFastGuestRange(rdram, runtime, outNormAddr, 12u)  : nullptr;
            uint8_t *outHitCntPtr = (outHitCntAddr != 0u) ? resolveFastGuestRange(rdram, runtime, outHitCntAddr, 4u) : nullptr;
            uint8_t *dynOutCntPtr = (dynOutCntAddr != 0u) ? resolveFastGuestRange(rdram, runtime, dynOutCntAddr, 4u) : nullptr;
            if (__builtin_expect(
                    (outPosAddr != 0u && outPosPtr == nullptr) ||
                    (outNormAddr != 0u && outNormPtr == nullptr) ||
                    (outHitCntAddr != 0u && outHitCntPtr == nullptr) ||
                    (dynOutCntAddr != 0u && dynOutCntPtr == nullptr), 0))
            {
                return false;
            }

            uint8_t *hitListPtr = nullptr;
            if (hitListAddr != 0u)
            {
                if (closestOnly != 0u)
                {
                    hitListPtr = resolveFastGuestRange(rdram, runtime, hitListAddr, 4u);
                    if (__builtin_expect(hitListPtr == nullptr, 0))
                        return false;
                }
                else if (maxHits > 0u)
                {
                    if (__builtin_expect(maxHits > 16384u, 0))
                        return false;
                    hitListPtr = resolveFastGuestRange(rdram, runtime, hitListAddr, maxHits * 4u);
                    if (__builtin_expect(hitListPtr == nullptr, 0))
                        return false;
                }
            }

            uint32_t dynNodeAddr = ::ps3::le_load_u32(self + 0x190u);
            uint32_t dynGuard = 0u;
            while (dynNodeAddr != 0u)
            {
                if (__builtin_expect(++dynGuard > 256u, 0))
                    return false;
                const uint8_t *node = resolveFastGuestRange(rdram, runtime, dynNodeAddr, 0x30u);
                if (__builtin_expect(node == nullptr, 0))
                    return false;
                if ((::ps3::le_load_u32(node + 0x08u) & 1u) != 0u)
                {
                    const bool sep =
                        (chkMaxX < ps2FloatBitsKey(::ps3::le_load_u32(node + 0x10u))) ||
                        (ps2FloatBitsKey(::ps3::le_load_u32(node + 0x20u)) < chkMinX) ||
                        (chkMaxZ < ps2FloatBitsKey(::ps3::le_load_u32(node + 0x18u))) ||
                        (ps2FloatBitsKey(::ps3::le_load_u32(node + 0x28u)) < chkMinZ) ||
                        (chkMaxY < ps2FloatBitsKey(::ps3::le_load_u32(node + 0x14u))) ||
                        (ps2FloatBitsKey(::ps3::le_load_u32(node + 0x24u)) < chkMinY);
                    if (!sep)
                        return false; // Active dynamic collider overlaps ray: fall back cleanly!
                }
                dynNodeAddr = ::ps3::le_load_u32(node + 0x00u);
            }

            const uint32_t dimX = ::ps3::le_load_u32(self + 0x60u);
            const uint32_t dimY = ::ps3::le_load_u32(self + 0x64u);
            const uint32_t dimZ = ::ps3::le_load_u32(self + 0x68u);
            const uint64_t totalCells = static_cast<uint64_t>(dimX) * dimY * dimZ;
            if (__builtin_expect(dimX > 1024u || dimY > 1024u || dimZ > 1024u || totalCells > (1ull << 20u), 0))
                return false;

            const uint8_t *grid = (totalCells > 0u)
                                      ? resolveFastGuestRange(rdram, runtime, ::ps3::le_load_u32(self + 0x18u), static_cast<uint32_t>(totalCells * 8u))
                                      : nullptr;
            size_t idxAvail = 0u, polyAvail = 0u, attrAvail = 0u, normAvail = 0u, vertAvail = 0u;
            const uint32_t attrBaseAddr = ::ps3::le_load_u32(self + 0x08u);
            const uint8_t *idxBase  = resolveFastGuestRange(rdram, runtime, ::ps3::le_load_u32(self + 0x1Cu), 1u, &idxAvail);
            uint8_t       *polyBase = resolveFastGuestRange(rdram, runtime, ::ps3::le_load_u32(self + 0x14u), 1u, &polyAvail);
            const uint8_t *attrBase = resolveFastGuestRange(rdram, runtime, attrBaseAddr,                     1u, &attrAvail);
            const uint8_t *normBase = resolveFastGuestRange(rdram, runtime, ::ps3::le_load_u32(self + 0x10u), 1u, &normAvail);
            const uint8_t *vertBase = resolveFastGuestRange(rdram, runtime, ::ps3::le_load_u32(self + 0x0Cu), 1u, &vertAvail);
            if (__builtin_expect(
                    (totalCells > 0u && grid == nullptr) ||
                    idxBase == nullptr || polyBase == nullptr ||
                    attrBase == nullptr || normBase == nullptr || vertBase == nullptr, 0))
            {
                return false;
            }

            env.self         = self;
            env.grid         = grid;
            env.idxBase      = idxBase;
            env.polyBase     = polyBase;
            env.attrBase     = attrBase;
            env.normBase     = normBase;
            env.vertBase     = vertBase;
            env.outPosPtr    = outPosPtr;
            env.outNormPtr   = outNormPtr;
            env.outHitCntPtr = outHitCntPtr;
            env.dynOutCntPtr = dynOutCntPtr;
            env.hitListPtr   = hitListPtr;
            env.idxAvail     = idxAvail;
            env.polyAvail    = polyAvail;
            env.attrAvail    = attrAvail;
            env.normAvail    = normAvail;
            env.vertAvail    = vertAvail;
            env.dimY         = dimY;
            env.dimZ         = dimZ;
            env.strideX      = dimY * dimZ;
            env.attrBaseAddr = attrBaseAddr;
            env.layerMask    = layerMask;
            env.attrMask     = attrMask;
            env.hitListAddr  = hitListAddr;
            env.maxHits      = maxHits;
            env.closestOnly  = closestOnly;
            return true;
        }

        // Executes one exact static spatial-grid ray segment [p0, p1] matching 0x12ED60.
        static bool runColRaycastSegment(
            R5900Context *ctx,
            const ColRaycastEnv &env,
            uint32_t p0xBits, uint32_t p0yBits, uint32_t p0zBits,
            uint32_t p1xBits, uint32_t p1yBits, uint32_t p1zBits) noexcept
        {
            uint8_t *const self = env.self;
            const uint8_t *const grid = env.grid;
            const uint8_t *const idxBase = env.idxBase;
            uint8_t *const polyBase = env.polyBase;
            const uint8_t *const attrBase = env.attrBase;
            const uint8_t *const normBase = env.normBase;
            const uint8_t *const vertBase = env.vertBase;
            const size_t idxAvail = env.idxAvail;
            const size_t polyAvail = env.polyAvail;
            const size_t attrAvail = env.attrAvail;
            const size_t normAvail = env.normAvail;
            const size_t vertAvail = env.vertAvail;
            const uint32_t dimZ = env.dimZ;
            const uint32_t strideX = env.strideX;
            const uint32_t attrBaseAddr = env.attrBaseAddr;
            const uint32_t layerMask = env.layerMask;
            const uint32_t attrMask = env.attrMask;
            const uint32_t hitListAddr = env.hitListAddr;
            const uint32_t maxHits = env.maxHits;
            const uint8_t  closestOnly = env.closestOnly;
            uint8_t *const hitListPtr = env.hitListPtr;

            // Initialize ray state in `self` (matches 0x12EDB8..0x12EF5C).
            ::ps3::le_store_u32(self + 0xE0u, p0xBits);
            ::ps3::le_store_u32(self + 0xE4u, p0yBits);
            ::ps3::le_store_u32(self + 0xE8u, p0zBits);
            ::ps3::le_store_u32(self + 0xB0u, p0xBits);
            ::ps3::le_store_u32(self + 0xB4u, p0yBits);
            ::ps3::le_store_u32(self + 0xB8u, p0zBits);

            ::ps3::le_store_u32(self + 0xF0u, p1xBits);
            ::ps3::le_store_u32(self + 0xF4u, p1yBits);
            ::ps3::le_store_u32(self + 0xF8u, p1zBits);
            ::ps3::le_store_u32(self + 0xC0u, p1xBits);
            ::ps3::le_store_u32(self + 0xC4u, p1yBits);
            ::ps3::le_store_u32(self + 0xC8u, p1zBits);

            const float p0x = ::ps3::bits_to_f32(p0xBits);
            const float p0y = ::ps3::bits_to_f32(p0yBits);
            const float p0z = ::ps3::bits_to_f32(p0zBits);
            const float p1x = ::ps3::bits_to_f32(p1xBits);
            const float p1y = ::ps3::bits_to_f32(p1yBits);
            const float p1z = ::ps3::bits_to_f32(p1zBits);

            const float rdx = p1x - p0x;
            const float rdy = p1y - p0y;
            const float rdz = p1z - p0z;
            const float rLen = ps2VuSqrt(ctx->vu0_status, ((rdx * rdx) + (rdy * rdy)) + (rdz * rdz));
            float dirX = 0.0f, dirY = 0.0f, dirZ = 0.0f;
            if (FPU_C_OLT_S(0.0f, rLen))
            {
                const float invLen = ps2FpuDivide(ctx->fcr31, 1.0f, rLen);
                dirX = FPU_MUL_S(rdx, invLen);
                dirY = FPU_MUL_S(rdy, invLen);
                dirZ = FPU_MUL_S(rdz, invLen);
            }
            ::ps3::le_store_f32(self + 0xD0u, dirX);
            ::ps3::le_store_f32(self + 0xD4u, dirY);
            ::ps3::le_store_f32(self + 0xD8u, dirZ);

            ::ps3::le_store_u32(self + 0x174u, layerMask);
            ::ps3::le_store_u32(self + 0x18Cu, hitListAddr);
            self[0x181u] = closestOnly;
            ::ps3::le_store_u32(self + 0x178u, attrMask);
            ::ps3::le_store_u32(self + 0x17Cu, 0u);
            self[0x180u] = 0u;
            ::ps3::le_store_u32(self + 0x140u, maxHits);

            const float sdx = FPU_SUB_S(p0x, p1x);
            const float sdy = FPU_SUB_S(p0y, p1y);
            const float sdz = FPU_SUB_S(p0z, p1z);
            const float initLenSq = FPU_ADD_S(FPU_ADD_S(FPU_MUL_S(sdx, sdx), FPU_MUL_S(sdy, sdy)), FPU_MUL_S(sdz, sdz));
            ::ps3::le_store_f32(self + 0x188u, initLenSq);
            ::ps3::le_store_f32(self + 0x184u, initLenSq);

            // Inlined func_0012F288: AABB & clamped grid cell range.
            if (run_colSetupGridBounds(ctx, self, p0xBits, p0yBits, p0zBits, p1xBits, p1yBits, p1zBits) == 0u)
                return false;

            const int32_t x0 = static_cast<int32_t>(::ps3::le_load_u32(self + 0x6Cu));
            const int32_t y0 = static_cast<int32_t>(::ps3::le_load_u32(self + 0x70u));
            const int32_t z0 = static_cast<int32_t>(::ps3::le_load_u32(self + 0x74u));
            const int32_t x1 = static_cast<int32_t>(::ps3::le_load_u32(self + 0x78u));
            const int32_t y1 = static_cast<int32_t>(::ps3::le_load_u32(self + 0x7Cu));
            const int32_t z1 = static_cast<int32_t>(::ps3::le_load_u32(self + 0x80u));
            const uint32_t mask3 = layerMask & 7u;

            // Step 1: Inlined func_0012F4C8 + func_0012F600 (clear bit 2 of active polys in cells).
            if (mask3 != 0u && x0 <= x1 && y0 <= y1 && z0 <= z1)
            {
                for (int32_t x = x0; x <= x1; ++x)
                {
                    const uint32_t baseX = static_cast<uint32_t>(x) * strideX;
                    for (int32_t y = y0; y <= y1; ++y)
                    {
                        const uint32_t baseXY = baseX + static_cast<uint32_t>(y) * dimZ;
                        for (int32_t z = z0; z <= z1; ++z)
                        {
                            const uint8_t *cell = grid + static_cast<size_t>(baseXY + static_cast<uint32_t>(z)) * 8u;
                            const uint32_t cellOff = ::ps3::le_load_u32(cell + 0u);
                            if (cellOff == 0xFFFFFFFFu)
                                continue;
                            const uint32_t c0 = cell[4u];
                            const uint32_t c1 = cell[5u];
                            const uint32_t c2 = cell[6u];
                            const uint32_t total = c0 + c1 + c2;
                            const size_t byteOff = static_cast<size_t>(cellOff) * 2u;
                            if (__builtin_expect(total == 0u || byteOff + static_cast<size_t>(total) * 2u > idxAvail, 0))
                                continue;
                            const uint8_t *ip = idxBase + byteOff;
                            auto clearRange = [&](uint32_t start, uint32_t cnt) noexcept {
                                for (uint32_t i = 0u; i < cnt; ++i)
                                {
                                    const uint32_t pidx = ::ps3::le_load_u16(ip + (start + i) * 2u);
                                    if (__builtin_expect(static_cast<size_t>(pidx) * 20u + 20u <= polyAvail, 1))
                                        polyBase[static_cast<size_t>(pidx) * 20u + 16u] &= static_cast<uint8_t>(~4u);
                                }
                            };
                            if (mask3 & 1u) clearRange(0u, c0);
                            if (mask3 & 2u) clearRange(c0, c1);
                            if (mask3 & 4u) clearRange(c0 + c1, c2);
                        }
                    }
                }
            }

            // Step 2: Hoisted 3D grid raycast loop with inlined func_0012F750.
            const int32_t kp0x = ps2FloatBitsKey(p0xBits), kp1x = ps2FloatBitsKey(p1xBits);
            const int32_t kp0y = ps2FloatBitsKey(p0yBits), kp1y = ps2FloatBitsKey(p1yBits);
            const int32_t kp0z = ps2FloatBitsKey(p0zBits), kp1z = ps2FloatBitsKey(p1zBits);
            uint32_t f0xBits = p1xBits, f0yBits = p1yBits, f0zBits = p1zBits;
            float    ff0x    = p1x,     ff0y    = p1y,     ff0z    = p1z;
            int32_t  krMinX  = (kp0x <= kp1x) ? kp0x : kp1x, krMaxX = (kp0x >= kp1x) ? kp0x : kp1x;
            int32_t  krMinY  = (kp0y <= kp1y) ? kp0y : kp1y, krMaxY = (kp0y >= kp1y) ? kp0y : kp1y;
            int32_t  krMinZ  = (kp0z <= kp1z) ? kp0z : kp1z, krMaxZ = (kp0z >= kp1z) ? kp0z : kp1z;
            bool     aabbDirty = false;

            float    bestDistSq = initLenSq;
            float    lastDistSq = initLenSq;
            float    winNx = 0.0f, winNy = 0.0f, winNz = 0.0f;
            float    winPx = 0.0f, winPy = 0.0f, winPz = 0.0f;
            uint32_t hitCount = 0u;
            uint32_t hitRem   = maxHits;
            bool     anyHit   = false;
            bool     hasWin   = false;

            auto testPoly = [&](uint32_t pidx) noexcept {
                if (__builtin_expect(static_cast<size_t>(pidx) * 20u + 20u > polyAvail, 0))
                    return;
                uint8_t *poly = polyBase + static_cast<size_t>(pidx) * 20u;
                const uint8_t flags = poly[16u];
                if ((flags & 6u) != 0u)
                    return;
                poly[16u] = static_cast<uint8_t>(flags | 4u);

                const uint32_t attrIdx = ::ps3::le_load_u16(poly + 0x0Cu);
                const size_t   attrOff = static_cast<size_t>(attrIdx) << 4u;
                if (__builtin_expect(attrOff + 8u > attrAvail, 0))
                    return;
                if ((::ps3::le_load_u32(attrBase + attrOff + 4u) & attrMask) != 0u)
                    return;

                // Pure-integer short-circuiting AABB cull BEFORE loading normal as float.
                const uint32_t vIdx[4] = {
                    ::ps3::le_load_u16(poly + 0u),
                    ::ps3::le_load_u16(poly + 2u),
                    ::ps3::le_load_u16(poly + 4u),
                    ::ps3::le_load_u16(poly + 6u),
                };
                const uint32_t maxV = std::max(std::max(vIdx[0], vIdx[1]), std::max(vIdx[2], vIdx[3]));
                if (__builtin_expect(static_cast<size_t>(maxV) * 12u + 12u > vertAvail, 0))
                    return;

                const uint32_t aabbBits = ::ps3::le_load_u16(poly + 0x0Au);
                if (__builtin_expect(
                        ps2FloatBitsKey(::ps3::le_load_u32(vertBase + static_cast<size_t>(vIdx[(aabbBits >>  2u) & 3u]) * 12u + 0u)) < krMinX ||
                        krMaxX < ps2FloatBitsKey(::ps3::le_load_u32(vertBase + static_cast<size_t>(vIdx[(aabbBits       ) & 3u]) * 12u + 0u)), 1))
                {
                    return;
                }
                if (__builtin_expect(
                        ps2FloatBitsKey(::ps3::le_load_u32(vertBase + static_cast<size_t>(vIdx[(aabbBits >> 10u) & 3u]) * 12u + 8u)) < krMinZ ||
                        krMaxZ < ps2FloatBitsKey(::ps3::le_load_u32(vertBase + static_cast<size_t>(vIdx[(aabbBits >>  8u) & 3u]) * 12u + 8u)), 1))
                {
                    return;
                }
                if (__builtin_expect(
                        ps2FloatBitsKey(::ps3::le_load_u32(vertBase + static_cast<size_t>(vIdx[(aabbBits >>  6u) & 3u]) * 12u + 4u)) < krMinY ||
                        krMaxY < ps2FloatBitsKey(::ps3::le_load_u32(vertBase + static_cast<size_t>(vIdx[(aabbBits >>  4u) & 3u]) * 12u + 4u)), 1))
                {
                    return;
                }

                const uint32_t normIdx = ::ps3::le_load_u16(poly + 0x08u);
                const size_t   normOff = static_cast<size_t>(normIdx) * 12u;
                if (__builtin_expect(normOff + 12u > normAvail, 0))
                    return;
                const uint8_t *norm = normBase + normOff;
                const float nx = ::ps3::le_load_f32(norm + 0u);
                const float ny = ::ps3::le_load_f32(norm + 4u);
                const float nz = ::ps3::le_load_f32(norm + 8u);
                const float dot = ((dirX * nx) + (dirY * ny)) + (dirZ * nz);
                if (FPU_C_OLE_S(0.0f, dot))
                    return;
                aabbDirty = true;

                const uint8_t *vp0 = vertBase + static_cast<size_t>(vIdx[0]) * 12u;
                const uint8_t *vp1 = vertBase + static_cast<size_t>(vIdx[1]) * 12u;
                const uint8_t *vp2 = vertBase + static_cast<size_t>(vIdx[2]) * 12u;
                const float v0x = ::ps3::le_load_f32(vp0 + 0u), v0y = ::ps3::le_load_f32(vp0 + 4u), v0z = ::ps3::le_load_f32(vp0 + 8u);
                const float v1x = ::ps3::le_load_f32(vp1 + 0u), v1y = ::ps3::le_load_f32(vp1 + 4u), v1z = ::ps3::le_load_f32(vp1 + 8u);
                const float v2x = ::ps3::le_load_f32(vp2 + 0u), v2y = ::ps3::le_load_f32(vp2 + 4u), v2z = ::ps3::le_load_f32(vp2 + 8u);

                float hx, hy, hz;
                bool hit;
                if ((flags & 1u) == 0u)
                {
                    hit = colRayTriIntersect(ctx, p0x, p0y, p0z, ff0x, ff0y, ff0z,
                                             v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, hx, hy, hz);
                }
                else
                {
                    const uint8_t *vp3 = vertBase + static_cast<size_t>(vIdx[3]) * 12u;
                    const float v3x = ::ps3::le_load_f32(vp3 + 0u), v3y = ::ps3::le_load_f32(vp3 + 4u), v3z = ::ps3::le_load_f32(vp3 + 8u);
                    hit = colRayQuadIntersect(ctx, p0x, p0y, p0z, ff0x, ff0y, ff0z,
                                              v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, v3x, v3y, v3z,
                                              nx, ny, nz, hx, hy, hz);
                }

                if (!hit)
                    return;

                if (hitListPtr != nullptr)
                {
                    const uint32_t attrGuestAddr = attrBaseAddr + static_cast<uint32_t>(attrOff);
                    if (closestOnly != 0u)
                    {
                        ::ps3::le_store_u32(hitListPtr, attrGuestAddr);
                        hitCount = 1u;
                    }
                    else if (hitRem != 0u)
                    {
                        ::ps3::le_store_u32(hitListPtr + (hitCount << 2u), attrGuestAddr);
                        ++hitCount;
                        --hitRem;
                    }
                }

                const float ddx = FPU_SUB_S(p0x, hx);
                const float ddy = FPU_SUB_S(p0y, hy);
                const float ddz = FPU_SUB_S(p0z, hz);
                const float distSq = FPU_ADD_S(FPU_ADD_S(FPU_MUL_S(ddx, ddx), FPU_MUL_S(ddy, ddy)), FPU_MUL_S(ddz, ddz));
                lastDistSq = distSq;
                if (FPU_C_OLE_S(distSq, bestDistSq))
                {
                    bestDistSq = distSq;
                    winNx = nx; winNy = ny; winNz = nz;
                    winPx = hx; winPy = hy; winPz = hz;
                    hasWin = true;
                    if (closestOnly != 0u)
                    {
                        ff0x = hx; ff0y = hy; ff0z = hz;
                        f0xBits = ::ps3::f32_to_bits(hx);
                        f0yBits = ::ps3::f32_to_bits(hy);
                        f0zBits = ::ps3::f32_to_bits(hz);
                        const int32_t kfx = ps2FloatBitsKey(f0xBits);
                        const int32_t kfy = ps2FloatBitsKey(f0yBits);
                        const int32_t kfz = ps2FloatBitsKey(f0zBits);
                        krMinX = (kp0x <= kfx) ? kp0x : kfx; krMaxX = (kp0x >= kfx) ? kp0x : kfx;
                        krMinY = (kp0y <= kfy) ? kp0y : kfy; krMaxY = (kp0y >= kfy) ? kp0y : kfy;
                        krMinZ = (kp0z <= kfz) ? kp0z : kfz; krMaxZ = (kp0z >= kfz) ? kp0z : kfz;
                    }
                }
                anyHit = true;
            };

            if (mask3 != 0u && x0 <= x1 && y0 <= y1 && z0 <= z1)
            {
                for (int32_t x = x0; x <= x1; ++x)
                {
                    const uint32_t baseX = static_cast<uint32_t>(x) * strideX;
                    for (int32_t y = y0; y <= y1; ++y)
                    {
                        const uint32_t baseXY = baseX + static_cast<uint32_t>(y) * dimZ;
                        for (int32_t z = z0; z <= z1; ++z)
                        {
                            const uint8_t *cell = grid + static_cast<size_t>(baseXY + static_cast<uint32_t>(z)) * 8u;
                            const uint32_t cellOff = ::ps3::le_load_u32(cell + 0u);
                            if (cellOff == 0xFFFFFFFFu)
                                continue;
                            const uint32_t c0 = cell[4u];
                            const uint32_t c1 = cell[5u];
                            const uint32_t c2 = cell[6u];
                            const uint32_t total = c0 + c1 + c2;
                            const size_t byteOff = static_cast<size_t>(cellOff) * 2u;
                            if (__builtin_expect(total == 0u || byteOff + static_cast<size_t>(total) * 2u > idxAvail, 0))
                                continue;
                            const uint8_t *ip = idxBase + byteOff;
                            if (mask3 & 1u)
                            {
                                for (uint32_t i = 0u; i < c0; ++i)
                                    testPoly(::ps3::le_load_u16(ip + i * 2u));
                            }
                            if (mask3 & 2u)
                            {
                                for (uint32_t i = 0u; i < c1; ++i)
                                    testPoly(::ps3::le_load_u16(ip + (c0 + i) * 2u));
                            }
                            if (mask3 & 4u)
                            {
                                for (uint32_t i = 0u; i < c2; ++i)
                                    testPoly(::ps3::le_load_u16(ip + (c0 + c1 + i) * 2u));
                            }
                        }
                    }
                }
            }

            // Write back final state to `self`.
            if (aabbDirty)
            {
                const int32_t kfx = ps2FloatBitsKey(f0xBits);
                const int32_t kfy = ps2FloatBitsKey(f0yBits);
                const int32_t kfz = ps2FloatBitsKey(f0zBits);
                ::ps3::le_store_u32(self + 0x90u, (kp0x <= kfx) ? p0xBits : f0xBits);
                ::ps3::le_store_u32(self + 0x94u, (kp0y <= kfy) ? p0yBits : f0yBits);
                ::ps3::le_store_u32(self + 0x98u, (kp0z <= kfz) ? p0zBits : f0zBits);
                ::ps3::le_store_u32(self + 0xA0u, (kp0x >= kfx) ? p0xBits : f0xBits);
                ::ps3::le_store_u32(self + 0xA4u, (kp0y >= kfy) ? p0yBits : f0yBits);
                ::ps3::le_store_u32(self + 0xA8u, (kp0z >= kfz) ? p0zBits : f0zBits);
            }
            if (anyHit)
            {
                ::ps3::le_store_u32(self + 0x17Cu, hitCount);
                ::ps3::le_store_u32(self + 0x140u, hitRem);
                ::ps3::le_store_f32(self + 0x184u, lastDistSq);
                self[0x180u] = 1u;
                if (hasWin)
                {
                    ::ps3::le_store_f32(self + 0x188u, bestDistSq);
                    ::ps3::le_store_f32(self + 0x120u, winPx);
                    ::ps3::le_store_f32(self + 0x124u, winPy);
                    ::ps3::le_store_f32(self + 0x128u, winPz);
                    ::ps3::le_store_f32(self + 0x130u, winNx);
                    ::ps3::le_store_f32(self + 0x134u, winNy);
                    ::ps3::le_store_f32(self + 0x138u, winNz);
                    if (closestOnly != 0u)
                    {
                        ::ps3::le_store_u32(self + 0xF0u, f0xBits);
                        ::ps3::le_store_u32(self + 0xF4u, f0yBits);
                        ::ps3::le_store_u32(self + 0xF8u, f0zBits);
                    }
                }
            }

            // Exact func_00130700 side effect when zero dynamic nodes overlapped: *dynOutCntPtr = 0.
            if (env.dynOutCntPtr != nullptr)
                ::ps3::le_store_u32(env.dynOutCntPtr, 0u);

            if (anyHit)
            {
                if (env.outPosPtr != nullptr)
                {
                    ::ps3::le_store_u32(env.outPosPtr + 0u, ::ps3::le_load_u32(self + 0x120u));
                    ::ps3::le_store_u32(env.outPosPtr + 4u, ::ps3::le_load_u32(self + 0x124u));
                    ::ps3::le_store_u32(env.outPosPtr + 8u, ::ps3::le_load_u32(self + 0x128u));
                }
                if (env.outNormPtr != nullptr)
                {
                    const float nx = ::ps3::le_load_f32(self + 0x130u);
                    const float ny = ::ps3::le_load_f32(self + 0x134u);
                    const float nz = ::ps3::le_load_f32(self + 0x138u);
                    const float nLen = ps2VuSqrt(ctx->vu0_status, ((nx * nx) + (ny * ny)) + (nz * nz));
                    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
                    if (FPU_C_OLT_S(0.0f, nLen))
                    {
                        const float invN = ps2FpuDivide(ctx->fcr31, 1.0f, nLen);
                        ox = FPU_MUL_S(nx, invN);
                        oy = FPU_MUL_S(ny, invN);
                        oz = FPU_MUL_S(nz, invN);
                    }
                    ::ps3::le_store_f32(env.outNormPtr + 0u, ox);
                    ::ps3::le_store_f32(env.outNormPtr + 4u, oy);
                    ::ps3::le_store_f32(env.outNormPtr + 8u, oz);
                }
                if (env.outHitCntPtr != nullptr)
                    ::ps3::le_store_u32(env.outHitCntPtr, hitCount);
                return true;
            }
            return false;
        }

        // 0x12ED60: Spatial-grid collision raycast driver (handles 100% of static-only rays
        // natively with hoisted state; clean zero-mutation fallback when any active dynamic node
        // in self->0x190 overlaps the initial ray AABB).
        bool fast_func_0012ED60(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t selfAddr = GPR_U32(ctx, 4);
            if (__builtin_expect((selfAddr & 0xFu) != 0u, 0))
                return false;
            uint8_t *self = resolveFastGuestRange(rdram, runtime, selfAddr, 0x194u);
            if (__builtin_expect(self == nullptr, 0))
                return false;

            if (::ps3::le_load_u32(self + 0x00u) == 0u)
            {
                SET_GPR_U64(ctx, 2, 0ull);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const uint8_t *p0Ptr = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 12u);
            const uint8_t *p1Ptr = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 6), 12u);
            const uint8_t *spPtr = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 29), 0x2Cu);
            if (__builtin_expect(p0Ptr == nullptr || p1Ptr == nullptr || spPtr == nullptr, 0))
                return false;

            const uint32_t p0xBits = ::ps3::le_load_u32(p0Ptr + 0u);
            const uint32_t p0yBits = ::ps3::le_load_u32(p0Ptr + 4u);
            const uint32_t p0zBits = ::ps3::le_load_u32(p0Ptr + 8u);
            const uint32_t p1xBits = ::ps3::le_load_u32(p1Ptr + 0u);
            const uint32_t p1yBits = ::ps3::le_load_u32(p1Ptr + 4u);
            const uint32_t p1zBits = ::ps3::le_load_u32(p1Ptr + 8u);

            const int32_t kp0x = ps2FloatBitsKey(p0xBits), kp1x = ps2FloatBitsKey(p1xBits);
            const int32_t kp0y = ps2FloatBitsKey(p0yBits), kp1y = ps2FloatBitsKey(p1yBits);
            const int32_t kp0z = ps2FloatBitsKey(p0zBits), kp1z = ps2FloatBitsKey(p1zBits);

            ColRaycastEnv env;
            if (!initColRaycastEnv(
                    rdram, runtime, self,
                    GPR_U32(ctx, 7), GPR_U32(ctx, 8), GPR_U32(ctx, 9), GPR_U32(ctx, 10), GPR_U32(ctx, 11),
                    ::ps3::le_load_u32(spPtr + 0x00u),
                    ::ps3::le_load_u32(spPtr + 0x08u),
                    ::ps3::le_load_u32(spPtr + 0x20u),
                    spPtr[0x28u],
                    (kp0x <= kp1x) ? kp0x : kp1x, (kp0x >= kp1x) ? kp0x : kp1x,
                    (kp0y <= kp1y) ? kp0y : kp1y, (kp0y >= kp1y) ? kp0y : kp1y,
                    (kp0z <= kp1z) ? kp0z : kp1z, (kp0z >= kp1z) ? kp0z : kp1z,
                    env))
            {
                return false;
            }

            const bool hit = runColRaycastSegment(ctx, env, p0xBits, p0yBits, p0zBits, p1xBits, p1yBits, p1zBits);
            SET_GPR_U64(ctx, 2, hit ? 1ull : 0ull);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x131E10: ChkLine — stepped (8-unit chunk) & direct collision raycast wrapper around 0x12ED60.
        // Pre-validates static grid buffers and scans the dynamic collider list ONCE across the full
        // ray AABB instead of per 8-unit step, eliminating 25x VU0 stack ping-pongs per iteration.
        bool fast_ChkLine(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            static constexpr uint32_t kColMgrAddr = 0x005CAE50u;
            uint8_t *self = resolveFastGuestRange(rdram, runtime, kColMgrAddr, 0x194u);
            if (__builtin_expect(self == nullptr, 0))
                return false;

            if (::ps3::le_load_u32(self + 0x00u) == 0u)
            {
                SET_GPR_U64(ctx, 2, 0ull);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const uint8_t *p0Ptr = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 12u);
            const uint8_t *p1Ptr = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 12u);
            const uint8_t *spPtr = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 29), 0x24u);
            if (__builtin_expect(p0Ptr == nullptr || p1Ptr == nullptr || spPtr == nullptr, 0))
                return false;

            const uint32_t outPosAddr    = GPR_U32(ctx, 6);
            const uint32_t outNormAddr   = GPR_U32(ctx, 7);
            const uint32_t layerMask     = GPR_U32(ctx, 8);
            const uint32_t attrMask      = GPR_U32(ctx, 9);
            const uint32_t hitListAddr   = GPR_U32(ctx, 10);
            const uint32_t maxHits       = GPR_U32(ctx, 11);
            const uint32_t outHitCntAddr = ::ps3::le_load_u32(spPtr + 0x00u);
            const uint32_t dynOutCntAddr = ::ps3::le_load_u32(spPtr + 0x18u);
            const uint8_t  stepMode      = spPtr[0x20u];

            const uint32_t p0xBits = ::ps3::le_load_u32(p0Ptr + 0u);
            const uint32_t p0yBits = ::ps3::le_load_u32(p0Ptr + 4u);
            const uint32_t p0zBits = ::ps3::le_load_u32(p0Ptr + 8u);
            const uint32_t p1xBits = ::ps3::le_load_u32(p1Ptr + 0u);
            const uint32_t p1yBits = ::ps3::le_load_u32(p1Ptr + 4u);
            const uint32_t p1zBits = ::ps3::le_load_u32(p1Ptr + 8u);

            if (stepMode == 0u)
            {
                const int32_t kp0x = ps2FloatBitsKey(p0xBits), kp1x = ps2FloatBitsKey(p1xBits);
                const int32_t kp0y = ps2FloatBitsKey(p0yBits), kp1y = ps2FloatBitsKey(p1yBits);
                const int32_t kp0z = ps2FloatBitsKey(p0zBits), kp1z = ps2FloatBitsKey(p1zBits);

                ColRaycastEnv env;
                if (!initColRaycastEnv(
                        rdram, runtime, self,
                        outPosAddr, outNormAddr, layerMask, attrMask, hitListAddr, maxHits,
                        outHitCntAddr, dynOutCntAddr, 0u,
                        (kp0x <= kp1x) ? kp0x : kp1x, (kp0x >= kp1x) ? kp0x : kp1x,
                        (kp0y <= kp1y) ? kp0y : kp1y, (kp0y >= kp1y) ? kp0y : kp1y,
                        (kp0z <= kp1z) ? kp0z : kp1z, (kp0z >= kp1z) ? kp0z : kp1z,
                        env))
                {
                    return false;
                }

                const bool hit = runColRaycastSegment(ctx, env, p0xBits, p0yBits, p0zBits, p1xBits, p1yBits, p1zBits);
                SET_GPR_U64(ctx, 2, hit ? 1ull : 0ull);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            // Stepped mode (stepMode != 0): reject non-finite endpoints cleanly before any mutation.
            if (__builtin_expect(
                    ((p0xBits & 0x7F800000u) == 0x7F800000u) ||
                    ((p0yBits & 0x7F800000u) == 0x7F800000u) ||
                    ((p0zBits & 0x7F800000u) == 0x7F800000u) ||
                    ((p1xBits & 0x7F800000u) == 0x7F800000u) ||
                    ((p1yBits & 0x7F800000u) == 0x7F800000u) ||
                    ((p1zBits & 0x7F800000u) == 0x7F800000u), 0))
            {
                return false;
            }

            const float p0x = ::ps3::bits_to_f32(p0xBits);
            const float p0y = ::ps3::bits_to_f32(p0yBits);
            const float p0z = ::ps3::bits_to_f32(p0zBits);
            const float p1x = ::ps3::bits_to_f32(p1xBits);
            const float p1y = ::ps3::bits_to_f32(p1yBits);
            const float p1z = ::ps3::bits_to_f32(p1zBits);

            const float dx = p1x - p0x;
            const float dy = p1y - p0y;
            const float dz = p1z - p0z;
            uint16_t tmpVuStatus = ctx->vu0_status;
            uint32_t tmpFcr31 = ctx->fcr31;
            const float len = ps2VuSqrt(tmpVuStatus, ((dx * dx) + (dy * dy)) + (dz * dz));
            if (FPU_C_EQ_S(len, 0.0f))
            {
                ctx->vu0_status = tmpVuStatus;
                SET_GPR_U64(ctx, 2, 0ull);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            float step = ps2FpuDivide(tmpFcr31, 8.0f, len);
            if (FPU_C_OLT_S(1.0f, step))
            {
                step = 1.0f;
            }
            else if (FPU_C_OLE_S(step, 0.0f))
            {
                ctx->vu0_status = tmpVuStatus;
                ctx->fcr31 = tmpFcr31;
                SET_GPR_U64(ctx, 2, 0ull);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            if (__builtin_expect(step < 1e-4f, 0))
                return false;

            // Conservatively pad full-ray AABB for dynamic collider pre-scan so ULP rounding
            // in stepped sub-segments can never touch an unchecked dynamic collider.
            const float pad = (len * 1e-4f > 0.01f) ? (len * 1e-4f) : 0.01f;
            const float minX = ((p0x < p1x) ? p0x : p1x) - pad;
            const float maxX = ((p0x > p1x) ? p0x : p1x) + pad;
            const float minY = ((p0y < p1y) ? p0y : p1y) - pad;
            const float maxY = ((p0y > p1y) ? p0y : p1y) + pad;
            const float minZ = ((p0z < p1z) ? p0z : p1z) - pad;
            const float maxZ = ((p0z > p1z) ? p0z : p1z) + pad;

            ColRaycastEnv env;
            if (!initColRaycastEnv(
                    rdram, runtime, self,
                    outPosAddr, outNormAddr, layerMask, attrMask, hitListAddr, maxHits,
                    outHitCntAddr, dynOutCntAddr, stepMode,
                    ps2FloatBitsKey(::ps3::f32_to_bits(minX)), ps2FloatBitsKey(::ps3::f32_to_bits(maxX)),
                    ps2FloatBitsKey(::ps3::f32_to_bits(minY)), ps2FloatBitsKey(::ps3::f32_to_bits(maxY)),
                    ps2FloatBitsKey(::ps3::f32_to_bits(minZ)), ps2FloatBitsKey(::ps3::f32_to_bits(maxZ)),
                    env))
            {
                return false;
            }

            ctx->vu0_status = tmpVuStatus;
            ctx->fcr31 = tmpFcr31;

            float dirX = 0.0f, dirY = 0.0f, dirZ = 0.0f;
            if (FPU_C_OLT_S(0.0f, len))
            {
                const float invLen = ps2FpuDivide(ctx->fcr31, 1.0f, len);
                dirX = FPU_MUL_S(dx, invLen);
                dirY = FPU_MUL_S(dy, invLen);
                dirZ = FPU_MUL_S(dz, invLen);
            }

            const float overlap = ps2FpuDivide(ctx->fcr31, step, 100.0f);
            float t0 = 0.0f;
            float t1 = step;
            for (;;)
            {
                const float d0 = FPU_MUL_S(len, t0);
                const float s0x = p0x + (dirX * d0);
                const float s0y = p0y + (dirY * d0);
                const float s0z = p0z + (dirZ * d0);
                const float d1 = FPU_MUL_S(len, t1);
                const float s1x = p0x + (dirX * d1);
                const float s1y = p0y + (dirY * d1);
                const float s1z = p0z + (dirZ * d1);
                if (runColRaycastSegment(
                        ctx, env,
                        ::ps3::f32_to_bits(s0x), ::ps3::f32_to_bits(s0y), ::ps3::f32_to_bits(s0z),
                        ::ps3::f32_to_bits(s1x), ::ps3::f32_to_bits(s1y), ::ps3::f32_to_bits(s1z)))
                {
                    SET_GPR_U64(ctx, 2, 1ull);
                    ctx->pc = GPR_U32(ctx, 31);
                    return true;
                }
                if (FPU_C_OLE_S(1.0f, t1))
                {
                    SET_GPR_U64(ctx, 2, 0ull);
                    ctx->pc = GPR_U32(ctx, 31);
                    return true;
                }
                t0 = FPU_SUB_S(FPU_ADD_S(t0, step), overlap);
                t1 = FPU_ADD_S(t0, step);
                if (FPU_C_OLT_S(1.0f, t1))
                    t1 = 1.0f;
            }
        }

        // 0x2ABDC0 / 0x2AC048 / 0x2AC1C0 / 0x2AC298 / 0x2AC378:
        // Shared fast early-exit for inactive HUD/UI animation channels.
        template <uint32_t kDescBit, uint32_t kEntryBit, uint32_t kPauseOff>
        static inline bool fast_cIDBase_animEarlyExit(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint8_t *entry = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 5), 0x30u);
            if (__builtin_expect(entry == nullptr, 0))
                return false;
            const uint8_t *desc = resolveFastGuestRange(rdram, runtime, ::ps3::le_load_u32(entry + 0x1Cu), kPauseOff + 1u);
            if (__builtin_expect(desc == nullptr, 0))
                return false;
            if ((::ps3::le_load_u32(desc + 0x04u) & kDescBit) == 0u ||
                (::ps3::le_load_u32(entry + 0x2Cu) & kEntryBit) != 0u ||
                desc[kPauseOff] != 0u)
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            return false;
        }

        // 0x2AAA40: cIDBase::move(this) — handles early exits & non-animating UIs in 1 native pass.
        bool fast_cIDBase_move(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t selfAddr = GPR_U32(ctx, 4);
            uint8_t *self = resolveFastGuestRange(rdram, runtime, selfAddr, 0x20u);
            if (__builtin_expect(self == nullptr, 0))
                return false;

            if (self[0x18u] != 0u)
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const uint32_t baseAddr = ::ps3::le_load_u32(self + 0x04u);
            if (baseAddr == 0u)
            {
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            if (self[0x1Cu] == 0u)
            {
                if (!run_cIDBase_calcEntries(rdram, ctx, runtime, selfAddr))
                    return false;
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const int32_t count = static_cast<int32_t>(::ps3::le_load_u32(self + 0x0Cu));
            if (count > 0)
            {
                if (__builtin_expect(count > 2048, 0))
                    return false;
                const uint32_t totalBytes = static_cast<uint32_t>(count) * 0xACu;
                const uint8_t *entries = resolveFastGuestRange(rdram, runtime, baseAddr, totalBytes);
                if (__builtin_expect(entries == nullptr, 0))
                    return false;

                // Pre-scan all entries BEFORE any mutation: fall back cleanly if ANY entry
                // has an active anim channel or pending message trigger.
                for (int32_t i = 0; i < count; ++i)
                {
                    const uint8_t *e = entries + static_cast<uint32_t>(i) * 0xACu;
                    const uint8_t *desc = resolveFastGuestRange(rdram, runtime, ::ps3::le_load_u32(e + 0x1Cu), 0x65u);
                    if (__builtin_expect(desc == nullptr, 0))
                        return false;
                    const uint32_t df = ::ps3::le_load_u32(desc + 0x04u);
                    const uint32_t ef = ::ps3::le_load_u32(e + 0x2Cu);
                    if (((df & 0x02000000u) != 0u && (ef & 0x4000u) == 0u && desc[0x5Cu] == 0u) ||
                        ((df & 0x01000000u) != 0u && (ef & 0x2000u) == 0u && desc[0x5Du] == 0u) ||
                        ((df & 0x00800000u) != 0u && (ef & 0x1000u) == 0u && desc[0x5Eu] == 0u) ||
                        ((df & 0x00400000u) != 0u && (ef & 0x0800u) == 0u && desc[0x5Fu] == 0u) ||
                        ((df & 0x00200000u) != 0u && (ef & 0x0400u) == 0u && desc[0x64u] == 0u))
                    {
                        return false;
                    }
                    // Check if cMessage_create (0x2AEB68) could fire after calcEntries updates e[0x88].
                    if ((ef & 2u) == 0u && ::ps3::le_load_u16(e + 0x90u) != 0xFFFFu)
                    {
                        uint8_t eff88 = e[0x88u];
                        if (static_cast<int8_t>(e[0x29u]) >= 0)
                        {
                            uint32_t pAddr = ::ps3::le_load_u32(e + 0x20u);
                            uint32_t depth = 0u;
                            while (pAddr != 0u)
                            {
                                if (__builtin_expect(++depth > 64u, 0))
                                    return false;
                                const uint8_t *p = ((pAddr - baseAddr) <= totalBytes - 0xACu)
                                                       ? (entries + (pAddr - baseAddr))
                                                       : resolveFastGuestRange(rdram, runtime, pAddr, 0xACu);
                                if (__builtin_expect(p == nullptr, 0))
                                    return false;
                                if ((::ps3::le_load_u32(p + 0x2Cu) & 0x10u) != 0u)
                                    eff88 = p[0x88u];
                                pAddr = ::ps3::le_load_u32(p + 0x20u);
                            }
                        }
                        if (eff88 == 4u)
                            return false;
                    }
                }
            }

            if (!run_cIDBase_calcEntries(rdram, ctx, runtime, selfAddr))
                return false;

            const uint16_t nextTick = static_cast<uint16_t>(::ps3::le_load_u16(self + 0x1Au) + 1u);
            ::ps3::le_store_u16(self + 0x1Au, (static_cast<int16_t>(nextTick) < 10000) ? nextTick : 0u);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }

        // 0x1F9070: HitBox::containsPoint(box, mat, pt, padX, padY, padZ)
        // Pass 67: Pure AltiVec VMX evaluation eliminates 18x scalar le_load_f32 LHS stalls (~720 cycles/call)!
        bool fast_HitBox_containsPoint(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t matAddr = GPR_U32(ctx, 5);
            if (__builtin_expect((matAddr & 0xFu) != 0u, 0))
                return false;
            const uint8_t *box = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 24u);
            const uint8_t *mat = resolveFastGuestRange(rdram, runtime, matAddr, 64u);
            const uint8_t *pt  = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 6), 12u);
            if (__builtin_expect(box == nullptr || mat == nullptr || pt == nullptr, 0))
                return false;

#if defined(__ALTIVEC__) && PS2X_BIG_ENDIAN
            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF cVec = vu0LoadUnaligned3F(box + 0x00u, sw);
            const VuVecF hVec = vu0LoadUnaligned3F(box + 0x0Cu, sw);
            const VuVecF pVec = vu0LoadUnaligned3F(pt  + 0x00u, sw);
            const VuVecF m0   = vu0LoadAlignedF(mat + 0x00u, sw);
            const VuVecF m1   = vu0LoadAlignedF(mat + 0x10u, sw);
            const VuVecF m2   = vu0LoadAlignedF(mat + 0x20u, sw);
            const VuVecF m3   = vu0LoadAlignedF(mat + 0x30u, sw);
            const VuVecF pad  = VuVecF{ctx->f[12], ctx->f[13], ctx->f[14], 0.0f};
            const VuVecF negZero = VuVecF{-0.0f, -0.0f, -0.0f, -0.0f};

            VuVecF t = vec_madd(m0, vu0SplatLaneF<0>(cVec), negZero);
            t = vec_madd(m1, vu0SplatLaneF<1>(cVec), t);
            t = vec_madd(m2, vu0SplatLaneF<2>(cVec), t);
            t = vec_add(t, m3);

            const VuVecF half = vec_add(hVec, pad);
            const VuVecF loB  = vec_sub(t, half);
            const VuVecF hiB  = vec_add(t, half);
            const VuVecU geLo = reinterpret_cast<VuVecU>(vec_cmpge(pVec, loB));
            const VuVecU leHi = reinterpret_cast<VuVecU>(vec_cmpge(hiB, pVec));
            const VuVecU maskW   = VuVecU{0u, 0u, 0u, 0xFFFFFFFFu};
            const VuVecU allOnes = VuVecU{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
            const VuVecU ok      = vec_or(vec_and(geLo, leHi), maskW);
            const bool inside    = (vec_all_eq(ok, allOnes) != 0);
            SET_GPR_U64(ctx, 2, inside ? 1ull : 0ull);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
#else
            const float cx = ::ps3::le_load_f32(box + 0x00u);
            const float cy = ::ps3::le_load_f32(box + 0x04u);
            const float cz = ::ps3::le_load_f32(box + 0x08u);

            // Exact sceVu0ApplyMatrix(mat, (cx, cy, cz, 1.0f)) for x, y, z.
            const float ty = ((::ps3::le_load_f32(mat + 0x04u) * cx + ::ps3::le_load_f32(mat + 0x14u) * cy) +
                               ::ps3::le_load_f32(mat + 0x24u) * cz) + ::ps3::le_load_f32(mat + 0x34u);
            const float hy = FPU_ADD_S(::ps3::le_load_f32(box + 0x10u), ctx->f[13]);
            const float py = ::ps3::le_load_f32(pt + 0x04u);
            if (!FPU_C_OLE_S(py, FPU_ADD_S(ty, hy)) || !FPU_C_OLE_S(FPU_SUB_S(ty, hy), py))
            {
                SET_GPR_U64(ctx, 2, 0ull);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const float tx = ((::ps3::le_load_f32(mat + 0x00u) * cx + ::ps3::le_load_f32(mat + 0x10u) * cy) +
                               ::ps3::le_load_f32(mat + 0x20u) * cz) + ::ps3::le_load_f32(mat + 0x30u);
            const float hx = FPU_ADD_S(::ps3::le_load_f32(box + 0x0Cu), ctx->f[12]);
            const float px = ::ps3::le_load_f32(pt + 0x00u);
            if (!FPU_C_OLE_S(px, FPU_ADD_S(tx, hx)) || !FPU_C_OLE_S(FPU_SUB_S(tx, hx), px))
            {
                SET_GPR_U64(ctx, 2, 0ull);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }

            const float tz = ((::ps3::le_load_f32(mat + 0x08u) * cx + ::ps3::le_load_f32(mat + 0x18u) * cy) +
                               ::ps3::le_load_f32(mat + 0x28u) * cz) + ::ps3::le_load_f32(mat + 0x38u);
            const float hz = FPU_ADD_S(::ps3::le_load_f32(box + 0x14u), ctx->f[14]);
            const float pz = ::ps3::le_load_f32(pt + 0x08u);
            const bool inside = FPU_C_OLE_S(pz, FPU_ADD_S(tz, hz)) && FPU_C_OLE_S(FPU_SUB_S(tz, hz), pz);
            SET_GPR_U64(ctx, 2, inside ? 1ull : 0ull);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
#endif
        }

        // 0x319970: Stage/model UV scroll early-exit (skips 160B 13-register stack frame on ~95%+ static chunks).
        bool fast_func_00319970(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint8_t *obj = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 0x32Cu);
            if (__builtin_expect(obj == nullptr, 0))
                return false;
            if ((::ps3::le_load_u32(obj + 0x324u) & 0x7FFFFFFFu) == 0u &&
                (::ps3::le_load_u32(obj + 0x328u) & 0x7FFFFFFFu) == 0u)
            {
                SET_GPR_U64(ctx, 2, 0ull);
                ctx->pc = GPR_U32(ctx, 31);
                return true;
            }
            return false;
        }

        // 0x135250: overlap test used by cCollisionSolidManage_ChkHit. Keep the
        // X, Z, Y short-circuit order and both COP1 operands from the last test.
        bool fast_func_00135250(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
#if defined(PS2_FUNCTION_LOG_TRACKER) || (defined(PS2X_STRICT_RETURN_DIAGNOSTICS) && PS2X_STRICT_RETURN_DIAGNOSTICS)
            return false;
#else
            const uint32_t a1 = GPR_U32(ctx, 5);
            const uint32_t a2 = GPR_U32(ctx, 6);
            const uint32_t a3 = GPR_U32(ctx, 7);
            const uint32_t t0 = GPR_U32(ctx, 8);
            if (__builtin_expect(((a1 | a2 | a3 | t0) & 3u) != 0u ||
                                 a1 > PS2_RAM_SIZE - 12u || a2 > PS2_RAM_SIZE - 12u ||
                                 a3 > PS2_RAM_SIZE - 12u || t0 > PS2_RAM_SIZE - 12u, 0))
                return false;

            const uint8_t *minA = rdram + a1;
            const uint8_t *maxA = rdram + a2;
            const uint8_t *minB = rdram + a3;
            const uint8_t *maxB = rdram + t0;
            uint32_t f0, f1;
            bool lastYTest = false;
            auto separatedOnAxis = [&](uint32_t offset) noexcept
            {
                f1 = ::ps3::le_load_u32_aligned(maxA + offset);
                f0 = ::ps3::le_load_u32_aligned(minB + offset);
                if (FPU_C_OLT_S(ps3BitsToF32(f1), ps3BitsToF32(f0)))
                    return true;
                f1 = ::ps3::le_load_u32_aligned(minA + offset);
                f0 = ::ps3::le_load_u32_aligned(maxB + offset);
                lastYTest = (offset == 4u);
                return FPU_C_OLT_S(ps3BitsToF32(f0), ps3BitsToF32(f1));
            };

            const bool separatedX = separatedOnAxis(0u);
            const bool separated = separatedX || separatedOnAxis(8u) || separatedOnAxis(4u);
            std::memcpy(&ctx->f[0], &f0, sizeof(f0));
            std::memcpy(&ctx->f[1], &f1, sizeof(f1));
            ctx->fcr31 = (ctx->fcr31 & ~0x800000u) | (separated ? 0x800000u : 0u);
            ctx->in_delay_slot = false;
            if (lastYTest)
                SET_GPR_S32(ctx, 2, 1); // 0x1352E0 runs even on a taken BC1T
            if (separated)
            {
                // Only the Z/Y rejections take backward branches. A checkpoint
                // resumes at JR $ra, *before* its delay slot clears $v0.
                if (!separatedX)
                {
                    ctx->branch_pc = lastYTest ? 0x1352DCu : 0x135278u;
                    ctx->pc = 0x135280u;
                    if (runtime->eeCheckpointDue())
                        return true;
                }
                SET_GPR_U64(ctx, 2, 0u);
            }
            ctx->branch_pc = separated ? 0x135280u : 0x1352DCu;
            ctx->pc = GPR_U32(ctx, 31);
            return true;
#endif
        }

#if defined(__ALTIVEC__) && PS2X_BIG_ENDIAN
        static PS2_FORCEINLINE bool alignedVuRange(uint32_t addr, uint32_t bytes) noexcept
        {
            return (addr & 15u) == 0u && addr <= PS2_RAM_SIZE - bytes;
        }

        static PS2_FORCEINLINE bool disjointGuestRanges(uint32_t a, uint32_t aBytes,
                                                        uint32_t b, uint32_t bBytes) noexcept
        {
            return a + aBytes <= b || b + bBytes <= a;
        }

        // Charge one statically called libvu0 operation, as directCallNativeFast does.
        // If the next call needs a scheduler checkpoint, leave it to the generated
        // code at the previous JAL's fallthrough PC. The HLE never drives guest execution.
        static PS2_FORCEINLINE bool tryChargeVuCall(PS2Runtime *runtime) noexcept
        {
            auto &ee = runtime->m_eeFast;
            const uint64_t next = ee.deferred + PS2Runtime::kGuestDispatchCycles;
            if (__builtin_expect(next >= ee.deferBudget.load(std::memory_order_relaxed), 0))
                return false;
            ee.deferred = next;
            return true;
        }

        static PS2_FORCEINLINE void setVuReturnPc(R5900Context *ctx, uint32_t pc) noexcept
        {
            SET_GPR_U32(ctx, 31, pc);
            ctx->branch_pc = pc - 8u;
            ctx->in_delay_slot = false;
            ctx->pc = pc;
        }

        static PS2_FORCEINLINE bool vuCallUnwinding(PS2Runtime *runtime) noexcept
        {
            return runtime->m_eeFast.fastUnwind.load(std::memory_order_relaxed) != 0u;
        }

        // Match sceVu0ApplyMatrix_0x30a2b0.cpp, including its separately
        // clamped multiplies and adds. ACC stops before the W contribution.
        static PS2_FORCEINLINE VuVecF multiplyGuestMatrix(VuVecF m0, VuVecF m1, VuVecF m2,
                                                         VuVecF m3, VuVecF v, VuVecF &acc) noexcept
        {
            acc = PS2_VMUL(m0, vu0SplatLaneF<0>(v));
            acc = PS2_VADD(acc, PS2_VMUL(m1, vu0SplatLaneF<1>(v)));
            acc = PS2_VADD(acc, PS2_VMUL(m2, vu0SplatLaneF<2>(v)));
            return PS2_VADD(acc, PS2_VMUL(m3, vu0SplatLaneF<3>(v)));
        }

        static PS2_FORCEINLINE VuVecF applyGuestMatrix(R5900Context *ctx, VuVecF m0, VuVecF m1,
                                                       VuVecF m2, VuVecF m3, VuVecF v) noexcept
        {
            ctx->vu0_vf[4] = m0;
            ctx->vu0_vf[5] = m1;
            ctx->vu0_vf[6] = m2;
            ctx->vu0_vf[7] = m3;
            ctx->vu0_vf[8] = v;
            ctx->vu0_vf[9] = multiplyGuestMatrix(m0, m1, m2, m3, v, ctx->vu0_acc);
            return ctx->vu0_vf[9];
        }

        static PS2_FORCEINLINE VuVecF scaleGuestXYZ(VuVecF v, VuVecF scale) noexcept
        {
            const VuVecU maskW = {0u, 0u, 0u, 0xFFFFFFFFu};
            return vec_sel(PS2_VMUL(v, scale), v, maskW);
        }

        // MFC1 sign-extends into the low 64 bits of t0. QMTC2 copies all
        // 128 bits, including the incoming upper half, into vf5.
        template<bool xyzOnly>
        static PS2_FORCEINLINE VuVecF scaleGuestVector(R5900Context *ctx, VuVecF v) noexcept
        {
            uint32_t bits;
            std::memcpy(&bits, &ctx->f[12], sizeof(bits));
            SET_GPR_U32(ctx, 8, bits);
            ctx->vu0_vf[5] = _mm_castsi128_ps(GPR_VEC(ctx, 8));
            const VuVecF scale = vu0SplatLaneF<0>(ctx->vu0_vf[5]);
            if constexpr (xyzOnly)
            {
                ctx->vu0_vf[4] = scaleGuestXYZ(v, scale);
                return ctx->vu0_vf[4];
            }
            ctx->vu0_vf[4] = v;
            ctx->vu0_vf[6] = PS2_VMUL(v, scale);
            return ctx->vu0_vf[6];
        }

        // 0x2D4EF8: three alternating libvu0 ScaleVectorXYZ and AddVector calls.
        // Follow the generated libvu0 sequence, including the separately rounded
        // scale/add steps and the unscaled W in each temporary. A Horner FMA gives
        // different bits. Keep the guest frame and register state at each resume PC.
        bool fast_cSpline_getPoint(uint8_t *__restrict__ rdram, R5900Context *__restrict__ ctx,
                                  PS2Runtime *__restrict__ runtime)
        {
#if defined(PS2_FUNCTION_LOG_TRACKER) || (defined(PS2X_STRICT_RETURN_DIAGNOSTICS) && PS2X_STRICT_RETURN_DIAGNOSTICS)
            return false;
#else
            constexpr uint32_t frameSize = 0x50u;
            const uint64_t splineArg = GPR_U64(ctx, 4);
            const uint64_t outArg = GPR_U64(ctx, 5);
            const uint32_t spline = static_cast<uint32_t>(splineArg);
            const uint32_t out = static_cast<uint32_t>(outArg);
            const uint32_t frame = GPR_U32(ctx, 29) - frameSize;
            if (__builtin_expect(!alignedVuRange(spline, 0x40u) || !alignedVuRange(out, 0x10u) ||
                                 !alignedVuRange(frame, frameSize) ||
                                 !disjointGuestRanges(frame, frameSize, spline, 0x40u) ||
                                 !disjointGuestRanges(frame, frameSize, out, 0x10u), 0) ||
                !tryChargeVuCall(runtime))
                return false;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const uint8_t *coeff = rdram + spline;
            uint8_t *dst = rdram + out;
            uint8_t *tmp = rdram + frame;
            const uint64_t ret = GPR_U64(ctx, 31);
            const __m128i s0 = GPR_VEC(ctx, 16);
            const __m128i s1 = GPR_VEC(ctx, 17);
            uint32_t f20;
            std::memcpy(&f20, &ctx->f[20], sizeof(f20));
            const float t = FPU_MOV_S(ctx->f[12]);

            SET_GPR_S32(ctx, 29, frame);
            FAST_WRITE128(frame + 0x30u, s0);
            FAST_WRITE128(frame + 0x20u, s1);
            SET_GPR_U64(ctx, 16, outArg);
            ::ps3::le_store_u32_aligned(tmp + 0x40u, f20);
            SET_GPR_U64(ctx, 17, splineArg);
            FAST_WRITE64(frame + 0x10u, ret);
            ctx->f[20] = t;
            FAST_WRITE128(frame, _mm_castps_si128(ctx->vu0_vf[0]));
            SET_GPR_S32(ctx, 2, spline + 0x30u);
            if (outArg != GPR_U64(ctx, 2))
            {
                const uint32_t x = ::ps3::le_load_u32_aligned(coeff + 0x30u);
                ::ps3::le_store_u32_aligned(dst, x);
                const uint32_t y = ::ps3::le_load_u32_aligned(coeff + 0x34u);
                ::ps3::le_store_u32_aligned(dst + 4u, y);
                const uint32_t z = ::ps3::le_load_u32_aligned(coeff + 0x38u);
                ::ps3::le_store_u32_aligned(dst + 8u, z);
                std::memcpy(&ctx->f[0], &z, sizeof(z));
                std::memcpy(&ctx->f[1], &y, sizeof(y));
            }

            VuVecF point = vu0LoadAlignedF(dst, sw);
            for (uint32_t step = 0u; step != 3u; ++step)
            {
                ctx->f[12] = FPU_MOV_S(ctx->f[20]);
                const VuVecF scaled = scaleGuestVector<true>(ctx, point);
                vu0StoreAlignedF(tmp, scaled, sw);
                SET_GPR_S32(ctx, 4, frame);
                SET_GPR_U64(ctx, 5, outArg);
                const uint32_t scaleReturn = 0x2D4F4Cu + step * 0x20u;
                setVuReturnPc(ctx, scaleReturn);
                if (__builtin_expect(vuCallUnwinding(runtime), 0))
                    return true;
                if (!tryChargeVuCall(runtime))
                    return false;

                const uint32_t offset = 0x20u - step * 0x10u;
                ctx->vu0_vf[5] = vu0LoadAlignedF(coeff + offset, sw);
                point = PS2_VADD(scaled, ctx->vu0_vf[5]);
                ctx->vu0_vf[6] = point;
                vu0StoreAlignedF(dst, point, sw);
                SET_GPR_U64(ctx, 4, outArg);
                SET_GPR_S32(ctx, 5, frame);
                if (offset == 0u)
                    SET_GPR_U64(ctx, 6, splineArg);
                else
                    SET_GPR_S32(ctx, 6, spline + offset);
                const uint32_t addReturn = scaleReturn + 0x10u;
                setVuReturnPc(ctx, addReturn);
                if (__builtin_expect(vuCallUnwinding(runtime), 0))
                    return true;
                if (step != 2u && !tryChargeVuCall(runtime))
                    return false;
            }

            SET_GPR_S32(ctx, 1, 0x3F800000u);
            ctx->f[0] = 1.0f;
            SET_GPR_VEC(ctx, 17, s1);
            ::ps3::le_store_u32_aligned(dst + 12u, 0x3F800000u);
            SET_GPR_VEC(ctx, 16, s0);
            SET_GPR_U64(ctx, 31, ret);
            std::memcpy(&ctx->f[20], &f20, sizeof(f20));
            SET_GPR_S32(ctx, 29, frame + frameSize);
            ctx->branch_pc = 0x2D4FB8u;
            ctx->pc = static_cast<uint32_t>(ret);
            return true;
#endif
        }

        static PS2_FORCEINLINE void storeSplineCoefficients(uint8_t *dst, uint32_t byteOffset,
                                                          VuVecF result, VuPerm sw) noexcept
        {
            const VuPerm raw = reinterpret_cast<VuPerm>(result);
            const VuVecF words = reinterpret_cast<VuVecF>(vec_perm(raw, raw, sw));
            // vec_ste picks its lane using the destination address. Splat the desired
            // lane first and write only that word, preserving the other components.
            auto *p = reinterpret_cast<unsigned int *>(dst + byteOffset);
            vec_ste(reinterpret_cast<VuVecU>(vu0SplatLaneF<0>(words)), 0, p);
            if (byteOffset == 8u) // z stores lane 3 between lanes 0 and 1 in the guest
                vec_ste(reinterpret_cast<VuVecU>(vu0SplatLaneF<3>(words)), 48, p);
            vec_ste(reinterpret_cast<VuVecU>(vu0SplatLaneF<1>(words)), 16, p);
            vec_ste(reinterpret_cast<VuVecU>(vu0SplatLaneF<2>(words)), 32, p);
            if (byteOffset != 8u)
                vec_ste(reinterpret_cast<VuVecU>(vu0SplatLaneF<3>(words)), 48, p);
        }

        // 0x2D4DC8: pack X/Y/Z from four control points and apply the same
        // libvu0 matrix at 0x003C3560 separately to each axis.
        bool fast_cSpline_setBasePoint(uint8_t *__restrict__ rdram, R5900Context *__restrict__ ctx,
                                      PS2Runtime *__restrict__ runtime)
        {
#if defined(PS2_FUNCTION_LOG_TRACKER) || (defined(PS2X_STRICT_RETURN_DIAGNOSTICS) && PS2X_STRICT_RETURN_DIAGNOSTICS)
            return false;
#else
            constexpr uint32_t basis = 0x003C3560u;
            constexpr uint32_t frameSize = 0x50u;
            const uint64_t dstArg = GPR_U64(ctx, 4);
            const uint64_t srcArg = GPR_U64(ctx, 5);
            const uint32_t dst = static_cast<uint32_t>(dstArg);
            const uint32_t src = static_cast<uint32_t>(srcArg);
            const uint32_t frame = GPR_U32(ctx, 29) - frameSize;
            if (__builtin_expect(!alignedVuRange(dst, 0x40u) || !alignedVuRange(src, 0x40u) ||
                                 !alignedVuRange(frame, frameSize) ||
                                 !disjointGuestRanges(dst, 0x40u, src, 0x40u) ||
                                 !disjointGuestRanges(dst, 0x40u, basis, 0x40u) ||
                                 !disjointGuestRanges(frame, frameSize, dst, 0x40u) ||
                                 !disjointGuestRanges(frame, frameSize, src, 0x40u) ||
                                 !disjointGuestRanges(frame, frameSize, basis, 0x40u), 0) ||
                !tryChargeVuCall(runtime))
                return false;

            FAST_WRITE128(frame + 0x40u, GPR_VEC(ctx, 16));
            FAST_WRITE128(frame + 0x30u, GPR_VEC(ctx, 17));
            FAST_WRITE128(frame + 0x20u, GPR_VEC(ctx, 18));
            FAST_WRITE64(frame + 0x10u, GPR_U64(ctx, 31));
            const VuPerm sw = vu0Swap32Perm(rdram);
            uint8_t *tmp = rdram + frame;
            const uint8_t *mat = rdram + basis;
            const uint8_t *points = rdram + src;
            VuVecU axes[4];
            vu0Transpose4x4U(vu0LoadRawAlignedU(points), vu0LoadRawAlignedU(points + 16u),
                             vu0LoadRawAlignedU(points + 32u), vu0LoadRawAlignedU(points + 48u),
                             axes[0], axes[1], axes[2], axes[3]);
            const VuVecF m0 = vu0LoadAlignedF(mat, sw);
            const VuVecF m1 = vu0LoadAlignedF(mat + 16u, sw);
            const VuVecF m2 = vu0LoadAlignedF(mat + 32u, sw);
            const VuVecF m3 = vu0LoadAlignedF(mat + 48u, sw);

            for (uint32_t axis = 0u; axis != 3u; ++axis)
            {
                const VuPerm raw = reinterpret_cast<VuPerm>(axes[axis]);
                const VuVecF input = reinterpret_cast<VuVecF>(vec_perm(raw, raw, sw));
                const VuVecF result = applyGuestMatrix(ctx, m0, m1, m2, m3, input);
                // The guest packs all four words at $sp before calling the matrix
                // HLE, then the HLE overwrites them with the result before its return.
                vu0StoreAlignedF(tmp, result, sw);
                const bool unwinding = vuCallUnwinding(runtime);
                if (__builtin_expect(unwinding || (axis != 2u && !tryChargeVuCall(runtime)), 0))
                {
                    // Recreate the state after this exact ApplyMatrix JAL. The
                    // generated continuation will scatter the coefficients if needed.
                    constexpr uint8_t inputRegs[3][4] = {{2, 3, 1, 0}, {1, 0, 2, 3}, {0, 1, 2, 3}};
                    for (uint32_t pointIndex = 0u; pointIndex != 4u; ++pointIndex)
                    {
                        const uint32_t bits = ::ps3::le_load_u32_aligned(points + pointIndex * 16u + axis * 4u);
                        std::memcpy(&ctx->f[inputRegs[axis][pointIndex]], &bits, sizeof(bits));
                    }
                    SET_GPR_S32(ctx, 29, frame);
                    SET_GPR_U64(ctx, 16, srcArg);
                    SET_GPR_U64(ctx, 17, dstArg);
                    SET_GPR_S32(ctx, 18, basis);
                    SET_GPR_S32(ctx, 4, frame);
                    SET_GPR_S32(ctx, 5, basis);
                    SET_GPR_S32(ctx, 6, frame);
                    const uint32_t resume = 0x2D4E20u + axis * 0x50u;
                    setVuReturnPc(ctx, resume);
                    return unwinding;
                }
                storeSplineCoefficients(rdram + dst, axis * 4u, result, sw);
            }

            // The final lwc1 sequence maps z-coefficient lanes 0..3 to f1,f2,f3,f0.
            for (uint32_t i = 0u; i != 4u; ++i)
            {
                const uint32_t bits = ::ps3::le_load_u32_aligned(tmp + i * 4u);
                std::memcpy(&ctx->f[(i + 1u) & 3u], &bits, sizeof(bits));
            }
            SET_GPR_S32(ctx, 4, frame);
            SET_GPR_S32(ctx, 5, basis);
            SET_GPR_S32(ctx, 6, frame);
            SET_GPR_S32(ctx, 29, frame + frameSize);
            ctx->branch_pc = 0x2D4EF0u;
            ctx->in_delay_slot = false;
            ctx->pc = GPR_U32(ctx, 31);
            return true;
#endif
        }

        // These straight-line sequences have no I/O. Compute in locals and
        // recheck the asynchronous event budget before publishing any result.
        // On a miss the original JALs still own every checkpoint and resume PC.
        static PS2_FORCEINLINE bool canDeferVuCalls(PS2Runtime *runtime, uint64_t end) noexcept
        {
            return end < runtime->m_eeFast.deferBudget.load(std::memory_order_relaxed) &&
                   !vuCallUnwinding(runtime);
        }

        // 0x2EDEA0: select a ribbon segment, build its cubic and sample it.
        // One setBasePoint + three ApplyMatrix, one getPoint + three scale/add pairs.
        bool fast_func_002EDEA0(uint8_t *__restrict__ rdram, R5900Context *__restrict__ ctx,
                                PS2Runtime *__restrict__ runtime)
        {
#if defined(PS2_FUNCTION_LOG_TRACKER) || (defined(PS2X_STRICT_RETURN_DIAGNOSTICS) && PS2X_STRICT_RETURN_DIAGNOSTICS)
            return false;
#else
            constexpr uint32_t basis = 0x003C3560u;
            constexpr uint32_t spline = 0x006046C0u;
            constexpr uint32_t frameSize = 0x40u + 0x50u;
            const uint64_t end = runtime->m_eeFast.deferred + 11u * PS2Runtime::kGuestDispatchCycles;
            const uint32_t frame = GPR_U32(ctx, 29) - frameSize;
            const uint32_t divisorAddr = GPR_U32(ctx, 4) + 0x2E4u;
            const uint64_t outArg = GPR_U64(ctx, 6);
            const uint32_t out = static_cast<uint32_t>(outArg);
            if (__builtin_expect(!canDeferVuCalls(runtime, end) ||
                                 !alignedVuRange(frame, frameSize) || !alignedVuRange(out, 16u) ||
                                 (divisorAddr & 3u) != 0u || divisorAddr > PS2_RAM_SIZE - 4u ||
                                 !disjointGuestRanges(frame, frameSize, divisorAddr, 4u) ||
                                 !disjointGuestRanges(frame, frameSize, basis, 64u) ||
                                 !disjointGuestRanges(frame, frameSize, spline, 64u) ||
                                 !disjointGuestRanges(frame, frameSize, out, 16u) ||
                                 !disjointGuestRanges(out, 16u, spline, 64u), 0))
                return false;

            const int32_t divisor = static_cast<int32_t>(::ps3::le_load_u32_aligned(rdram + divisorAddr));
            const int32_t index = GPR_S32(ctx, 7);
            // Leave BREAK and the signed DIV overflow case to the original.
            if (__builtin_expect(divisor == 0 || (divisor == -1 && index == INT32_MIN), 0))
                return false;
            const int32_t segment = index / divisor;
            const int32_t remainder = index % divisor;
            const uint32_t src = GPR_U32(ctx, 5) +
                (segment == 0 ? 0u : (static_cast<uint32_t>(segment) - 1u) * 16u);
            if (__builtin_expect(!alignedVuRange(src, 64u) ||
                                 !disjointGuestRanges(src, 64u, frame, frameSize) ||
                                 !disjointGuestRanges(src, 64u, spline, 64u), 0))
                return false;

            // The integer divisor is nonzero and |remainder| < |divisor|.
            // ps2FpuDivide's zero handler and saturation cannot apply.
            const float fraction = ps2FpuDivideNearest(FPU_CVT_S_W(remainder), FPU_CVT_S_W(divisor));
            const float t = segment == 0 ? FPU_MOV_S(fraction) : FPU_ADD_S(fraction, 1.0f);
            const VuVecF scale = vu0SplatF(t);
            const VuPerm sw = vu0Swap32Perm(rdram);
            const uint8_t *points = rdram + src;
            const uint8_t *mat = rdram + basis;
            const VuVecF m0 = vu0LoadAlignedF(mat, sw);
            const VuVecF m1 = vu0LoadAlignedF(mat + 16u, sw);
            const VuVecF m2 = vu0LoadAlignedF(mat + 32u, sw);
            const VuVecF m3 = vu0LoadAlignedF(mat + 48u, sw);
            VuVecU px, py, pz, unused;
            vu0Transpose4x4U(vu0LoadRawAlignedU(points), vu0LoadRawAlignedU(points + 16u),
                             vu0LoadRawAlignedU(points + 32u), vu0LoadRawAlignedU(points + 48u),
                             px, py, pz, unused);
            const VuVecF vx = reinterpret_cast<VuVecF>(vec_perm(px, px, sw));
            const VuVecF vy = reinterpret_cast<VuVecF>(vec_perm(py, py, sw));
            const VuVecF vz = reinterpret_cast<VuVecF>(vec_perm(pz, pz, sw));
            VuVecF acc;
            const VuVecF x = multiplyGuestMatrix(m0, m1, m2, m3, vx, acc);
            const VuVecF y = multiplyGuestMatrix(m0, m1, m2, m3, vy, acc);
            const VuVecF z = multiplyGuestMatrix(m0, m1, m2, m3, vz, acc);

            // setBasePoint only scatters XYZ. Keep each old coefficient W,
            // and start getPoint with the output's W (not the cubic's W).
            uint8_t *coeff = rdram + spline;
            const VuVecU maskW = {0u, 0u, 0u, 0xFFFFFFFFu};
            VuVecU r0, r1, r2, r3;
            vu0Transpose4x4U(reinterpret_cast<VuVecU>(x), reinterpret_cast<VuVecU>(y),
                             reinterpret_cast<VuVecU>(z), unused, r0, r1, r2, r3);
            const VuVecF c0 = vec_sel(reinterpret_cast<VuVecF>(r0), vu0LoadAlignedF(coeff, sw), maskW);
            const VuVecF c1 = vec_sel(reinterpret_cast<VuVecF>(r1), vu0LoadAlignedF(coeff + 16u, sw), maskW);
            const VuVecF c2 = vec_sel(reinterpret_cast<VuVecF>(r2), vu0LoadAlignedF(coeff + 32u, sw), maskW);
            const VuVecF c3 = vec_sel(reinterpret_cast<VuVecF>(r3), vu0LoadAlignedF(coeff + 48u, sw), maskW);
            VuVecF point = vec_sel(c3, vu0LoadAlignedF(rdram + out, sw), maskW);
            point = PS2_VADD(scaleGuestXYZ(point, scale), c2);
            point = PS2_VADD(scaleGuestXYZ(point, scale), c1);
            const VuVecF scaled = scaleGuestXYZ(point, scale);
            point = PS2_VADD(scaled, c0);
            if (__builtin_expect(!canDeferVuCalls(runtime, end), 0))
                return false;
            runtime->m_eeFast.deferred = end;

            vu0StoreAlignedF(coeff, c0, sw);
            vu0StoreAlignedF(coeff + 16u, c1, sw);
            vu0StoreAlignedF(coeff + 32u, c2, sw);
            vu0StoreAlignedF(coeff + 48u, c3, sw);
            vu0StoreAlignedF(rdram + out, vec_sel(point, vu0SplatF(1.0f), maskW), sw);

            // Both callees reuse the same 0x50-byte frame. The saved f20
            // overwrites just word 0 of setBasePoint's saved s0 at +0x40.
            const uint64_t ret = GPR_U64(ctx, 31);
            const VuVecU s0 = reinterpret_cast<VuVecU>(GPR_VEC(ctx, 16));
            const VuVecU s1 = reinterpret_cast<VuVecU>(GPR_VEC(ctx, 17));
            const VuVecU low64 = {0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u};
            const VuVecU innerS0 = vec_sel(s0, VuVecU{spline, 0u, 0u, 0u}, low64);
            const VuVecU innerS1 = vec_sel(s1, reinterpret_cast<VuVecU>(GPR_VEC(ctx, 6)), low64);
            const VuVecU maskX = {0xFFFFFFFFu, 0u, 0u, 0u};
            uint8_t *stack = rdram + frame;
            vu0StoreAlignedF(stack, scaled, sw);
            ::ps3::le_store_u64_aligned(stack + 0x10u, segment == 0 ? 0x2EDF1Cu : 0x2EDF54u);
            vu0StoreAlignedF(stack + 0x20u, reinterpret_cast<VuVecF>(innerS1), sw);
            vu0StoreAlignedF(stack + 0x30u, reinterpret_cast<VuVecF>(innerS0), sw);
            vu0StoreAlignedF(stack + 0x40u, vec_sel(reinterpret_cast<VuVecF>(innerS0),
                                                    vu0SplatF(fraction), maskX), sw);
            ::ps3::le_store_u64_aligned(stack + 0x50u, ret);
            vu0StoreAlignedF(stack + 0x60u, reinterpret_cast<VuVecF>(s1), sw);
            vu0StoreAlignedF(stack + 0x70u, reinterpret_cast<VuVecF>(s0), sw);
            uint32_t savedF20;
            std::memcpy(&savedF20, &ctx->f[20], sizeof(savedF20));
            ::ps3::le_store_u32_aligned(stack + 0x80u, savedF20);

            ctx->hi = static_cast<int64_t>(remainder);
            ctx->lo = static_cast<int64_t>(segment);
            SET_GPR_S32(ctx, 1, 0x3F800000u);
            SET_GPR_S32(ctx, 2, spline + 0x30u);
            SET_GPR_S32(ctx, 3, remainder);
            SET_GPR_U64(ctx, 4, outArg);
            SET_GPR_S32(ctx, 5, frame);
            SET_GPR_S32(ctx, 6, spline);
            // MFC1 t0,f12 sign-extends into words 0..1 only.
            const VuVecS tBits = reinterpret_cast<VuVecS>(scale);
            const VuVecS sign = reinterpret_cast<VuVecS>(vec_cmplt(tBits, VuVecS{}));
            const VuVecU t0 = vec_sel(reinterpret_cast<VuVecU>(GPR_VEC(ctx, 8)),
                                      reinterpret_cast<VuVecU>(vec_mergeh(tBits, sign)), low64);
            SET_GPR_VEC(ctx, 8, reinterpret_cast<__m128i>(t0));
            SET_GPR_S32(ctx, 29, frame + frameSize);
            ctx->f[0] = 1.0f;
            vec_ste(vu0SplatLaneF<3>(y), 4, ctx->f);
            vec_ste(vu0SplatLaneF<1>(z), 8, ctx->f);
            vec_ste(vu0SplatLaneF<2>(z), 12, ctx->f);
            ctx->f[12] = t;
            ctx->vu0_acc = acc;
            ctx->vu0_vf[4] = scaled;
            ctx->vu0_vf[5] = c0;
            ctx->vu0_vf[6] = point;
            ctx->vu0_vf[7] = m3;
            ctx->vu0_vf[8] = vz;
            ctx->vu0_vf[9] = z;
            ctx->in_delay_slot = false;
            ctx->branch_pc = 0x2EDF64u;
            ctx->pc = static_cast<uint32_t>(ret);
            return true;
#endif
        }

        // Both loops in func_002EDF70 use the same native OuterProduct,
        // Normalize, ScaleVector chain on sp+0x70. These libvu0 hooks only
        // publish the output and VU status, leaving VF/ACC and t0 alone.
        bool fast_ribbonNormal(uint8_t *__restrict__ rdram, R5900Context *__restrict__ ctx,
                               PS2Runtime *__restrict__ runtime, uint32_t returnPc)
        {
#if defined(PS2_FUNCTION_LOG_TRACKER) || (defined(PS2X_STRICT_RETURN_DIAGNOSTICS) && PS2X_STRICT_RETURN_DIAGNOSTICS)
            return false;
#else
            const uint32_t sp = GPR_U32(ctx, 29);
            const uint64_t end = runtime->m_eeFast.deferred + 3u * PS2Runtime::kGuestDispatchCycles;
            if (__builtin_expect(!canDeferVuCalls(runtime, end) || !alignedVuRange(sp, 0xA0u) ||
                                 GPR_U32(ctx, 4) != sp + 0x70u, 0))
                return false;
            const VuPerm sw = vu0Swap32Perm(rdram);
            const VuVecF a = vu0LoadAlignedF(rdram + sp + 0x80u, sw);
            const VuVecF b = vu0LoadAlignedF(rdram + sp + 0x90u, sw);
            uint16_t status = ctx->vu0_status;
            const VuVecF normal = vu0NormalizeVec(status, vu0OuterProdVec(a, b));
            const float scale = FPU_MOV_S(ctx->f[20]);
            const VuVecF result = vec_madd(normal, vu0SplatF(scale), vu0SplatF(-0.0f));
            if (__builtin_expect(!canDeferVuCalls(runtime, end), 0))
                return false;
            runtime->m_eeFast.deferred = end;
            vu0StoreAlignedF(rdram + sp + 0x70u, result, sw);
            ctx->vu0_status = status;
            ctx->f[12] = scale;
            SET_GPR_S32(ctx, 4, sp + 0x70u);
            SET_GPR_S32(ctx, 5, sp + 0x70u);
            SET_GPR_S32(ctx, 6, sp + 0x90u);
            SET_GPR_U32(ctx, 31, returnPc);
            ctx->pc = returnPc;
            return true;
#endif
        }

        // 0x2FEF64 is a resume PC in func_002FEC38. Fuse only the color
        // copy/scale/clamp at 0x2FF024..0x2FF144, after the UV divisions.
        bool fast_particleColor(uint8_t *__restrict__ rdram, R5900Context *__restrict__ ctx)
        {
            const uint32_t src = GPR_U32(ctx, 18) + 0x188u;
            const uint32_t sp = GPR_U32(ctx, 29);
            if (__builtin_expect(((src | sp) & 7u) != 0u || src > PS2_RAM_SIZE - 16u ||
                                 sp > PS2_RAM_SIZE - 32u, 0))
                return false;

            // Aligned LDL/LDR pairs read both source halves before either
            // stack write. v0/v1 keep the originals, a2/t4 the scaled halves.
            const uint64_t rg = ::ps3::le_load_u64_aligned(rdram + src);
            const uint64_t ba = ::ps3::le_load_u64_aligned(rdram + src + 8u);
            const float r = FPU_MUL_S(ps3BitsToF32(static_cast<uint32_t>(rg)), 128.0f);
            const float g = FPU_MUL_S(ps3BitsToF32(static_cast<uint32_t>(rg >> 32u)), 128.0f);
            const float b = FPU_MUL_S(ps3BitsToF32(static_cast<uint32_t>(ba)), 128.0f);
            const float a = FPU_MUL_S(ps3BitsToF32(static_cast<uint32_t>(ba >> 32u)), 128.0f);
            auto pair = [](float lo, float hi) noexcept {
                return ps2FloatBits(lo) | (static_cast<uint64_t>(ps2FloatBits(hi)) << 32u);
            };
            auto clamp = [](float c) noexcept {
                return FPU_C_OLT_S(c, 0.0f) ? 0.0f : (FPU_C_OLT_S(255.0f, c) ? 255.0f : c);
            };
            const uint64_t scaledRG = pair(r, g);
            const uint64_t scaledBA = pair(b, a);
            uint8_t *stack = rdram + sp;
            ::ps3::le_store_u64_aligned(stack + 16u, scaledRG);
            ::ps3::le_store_u64_aligned(stack + 24u, scaledBA);
            ::ps3::le_store_u64_aligned(stack, pair(clamp(r), clamp(g)));
            ::ps3::le_store_u64_aligned(stack + 8u, pair(clamp(b), clamp(a)));
            SET_GPR_S32(ctx, 1, 0x437F0000u);
            SET_GPR_U64(ctx, 2, rg);
            SET_GPR_U64(ctx, 3, ba);
            SET_GPR_U64(ctx, 6, scaledRG);
            SET_GPR_U64(ctx, 12, scaledBA);
            // The last BC1TL stores 255 only to memory. f0 retains the
            // lower-clamped alpha and FCC0 holds the last upper-bound test.
            ctx->f[0] = FPU_C_OLT_S(a, 0.0f) ? 0.0f : a;
            ctx->f[1] = 0.0f;
            ctx->f[2] = r;
            ctx->f[3] = g;
            ctx->f[4] = b;
            ctx->f[5] = 255.0f;
            ctx->fcr31 = (ctx->fcr31 & ~0x800000u) | (FPU_C_OLT_S(255.0f, ctx->f[0]) ? 0x800000u : 0u);
            return true;
        }

        // func_002FE0D8, 0x2FE718..0x2FE754. Return the next generated label
        // (entry on a miss), or zero to unwind with ctx->pc at the completed JAL.
        uint32_t fast_projectBillboardVertex(uint8_t *__restrict__ rdram, R5900Context *__restrict__ ctx,
                                             PS2Runtime *__restrict__ runtime)
        {
#if defined(PS2_FUNCTION_LOG_TRACKER) || (defined(PS2X_STRICT_RETURN_DIAGNOSTICS) && PS2X_STRICT_RETURN_DIAGNOSTICS)
            return 0x2FE718u;
#else
            const uint32_t sp = GPR_U32(ctx, 29);
            const uint32_t src = GPR_U32(ctx, 18);
            const uint32_t tmp = GPR_U32(ctx, 17);
            const uint32_t dst = GPR_U32(ctx, 16);
            const uint32_t qAddr = GPR_U32(ctx, 20);
            // The guest reads W from sp+0x9C after ApplyMatrix. Its SWC1 in
            // the next JAL's delay slot must not alias the in-place vector.
            if (__builtin_expect(!alignedVuRange(sp, 0xA0u) || tmp != sp + 0x90u ||
                                 !alignedVuRange(src, 16u) || !alignedVuRange(dst, 16u) ||
                                 (qAddr & 3u) != 0u || qAddr > PS2_RAM_SIZE - 4u ||
                                 !disjointGuestRanges(tmp, 16u, qAddr, 4u), 0) ||
                !tryChargeVuCall(runtime))
                return 0x2FE718u;

            const VuPerm sw = vu0Swap32Perm(rdram);
            const uint8_t *mat = rdram + sp;
            const VuVecF projected = applyGuestMatrix(ctx,
                vu0LoadAlignedF(mat, sw), vu0LoadAlignedF(mat + 16u, sw),
                vu0LoadAlignedF(mat + 32u, sw), vu0LoadAlignedF(mat + 48u, sw),
                vu0LoadAlignedF(rdram + src, sw));
            vu0StoreAlignedF(rdram + tmp, projected, sw);
            SET_GPR_U64(ctx, 4, GPR_U64(ctx, 17));
            SET_GPR_U64(ctx, 5, GPR_U64(ctx, 29));
            SET_GPR_U64(ctx, 6, GPR_U64(ctx, 18));
            setVuReturnPc(ctx, 0x2FE728u);
            if (__builtin_expect(vuCallUnwinding(runtime), 0))
                return 0u;
            if (!tryChargeVuCall(runtime))
                return 0x2FE728u;

            // Keep the scalar COP1 divide (including zero/overflow handling),
            // then scale all four lanes exactly as sceVu0ScaleVector does.
            const float q = ps2FpuDivide(ctx->fcr31, ctx->f[21], projected[3]);
            ctx->f[0] = q;
            ctx->f[12] = FPU_MOV_S(q);
            ::ps3::le_store_u32_aligned(rdram + qAddr, ps3F32ToBits(q));
            const VuVecF scaled = scaleGuestVector<false>(ctx, projected);
            vu0StoreAlignedF(rdram + tmp, scaled, sw);
            SET_GPR_U64(ctx, 5, GPR_U64(ctx, 17));
            setVuReturnPc(ctx, 0x2FE74Cu);
            if (__builtin_expect(vuCallUnwinding(runtime), 0))
                return 0u;
            if (!tryChargeVuCall(runtime))
                return 0x2FE74Cu;

            // VFTOI4 first multiplies by 16, then fixes positive overflow
            // after truncation. Preserve both the source and integer VF bits.
            const __m128 fixed = _mm_mul_ps(scaled, _mm_set1_ps(16.0f));
            const __m128i positiveOverflow = _mm_andnot_si128(
                _mm_srai_epi32(_mm_castps_si128(fixed), 31),
                _mm_castps_si128(_mm_cmpnlt_ps(fixed, _mm_set1_ps(2147483648.0f))));
            ctx->vu0_vf[4] = scaled;
            ctx->vu0_vf[5] = _mm_castsi128_ps(_mm_xor_si128(_mm_cvttps_epi32(fixed), positiveOverflow));
            vu0StoreAlignedF(rdram + dst, ctx->vu0_vf[5], sw);
            SET_GPR_U64(ctx, 4, GPR_U64(ctx, 16));
            setVuReturnPc(ctx, 0x2FE758u);
            return vuCallUnwinding(runtime) ? 0u : 0x2FE758u;
#endif
        }

        // directCallSlow can yield *at* the libvu0 entry. The runtime then
        // looks up the registered override with the guest JAL return PC in ra.
        // Use the original leaf at these PCs so clamping and VF/ACC writes
        // match the fused and generated paths. Other static calls pay no check.
        template<FastHookId Id, GuestFunction Native, uint32_t... ReturnPcs>
        static void dispatchVuCall(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t ra = GPR_U32(ctx, 31);
            if (((ra == ReturnPcs) || ...))
                return callFastFallback(Id, rdram, ctx, runtime);
            Native(rdram, ctx, runtime);
        }
#endif

        // func_00150AA8, 0x150BD0..0x150BE4: clear three strided 150-entry tables.
        // Prove the whole span once. Keep the order of all three stores, the
        // decrement in the branch delay slot, and one EE checkpoint per taken branch.
        bool fast_clearParticleBufferSlots(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            constexpr uint32_t tableStride = 0x960u;
            constexpr uint32_t entryStride = 16u;
            const uint64_t count = GPR_U64(ctx, 6);
            uint32_t addr = GPR_U32(ctx, 2);
            if (__builtin_expect(count == 0u || count > 150u || (addr & 3u) != 0u ||
                                 addr > PS2_RAM_SIZE - 4u ||
                                 addr < 2u * tableStride + (count - 1u) * entryStride, 0))
                return false;

            const uint32_t value = GPR_U32(ctx, 5);
            uint32_t remaining = static_cast<uint32_t>(count);
            for (;;)
            {
                uint8_t *const p = rdram + addr - 2u * tableStride;
                ::ps3::le_store_u32_aligned(p, value);
                --remaining;
                ::ps3::le_store_u32_aligned(p + tableStride, value);
                ::ps3::le_store_u32_aligned(p + 2u * tableStride, value);
                addr -= entryStride;
                if (remaining == 0u || runtime->eeCheckpointDue())
                    break;
            }

            SET_GPR_S32(ctx, 2, addr);
            SET_GPR_S32(ctx, 6, remaining);
            ctx->branch_pc = 0x150BE0u;
            ctx->in_delay_slot = false;
            ctx->pc = remaining ? 0x150BD0u : 0x150BE8u;
            return true;
        }

        // Pass 73: 0x002FEC38 (cEspWork::trans virtual dispatch, 0 directCallFast sites -> 100% indirect!).
        // Fast native early-exit before the 256B 14-register prologue when the particle is hidden
        // (esp+0x11C & 0x00800000) or alpha < 0.001f (esp+0x194 < 0x3A83126F).
        void fast_func_002FEC38(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint8_t *esp = resolveFastGuestRange(rdram, runtime, GPR_U32(ctx, 4), 0x198u);
            if (__builtin_expect(esp != nullptr, 1))
            {
                if ((::ps3::le_load_u32(esp + 0x11Cu) & 0x00800000u) != 0u ||
                    ::ps3::le_load_f32(esp + 0x194u) < 0.001f)
                {
                    ctx->pc = GPR_U32(ctx, 31);
                    return;
                }
            }
            callFastFallback(kHkEspTransEarlyExit, rdram, ctx, runtime);
        }
    } // namespace fast_impl

    namespace
    {
        void installPs3FastLibraryOverrides(PS2Runtime &runtime)
        {
            using namespace fast_impl;
            const char *disableEnv = std::getenv("PS2X_DISABLE_FAST_LIB_HLE");
            if (disableEnv && *disableEnv == '1')
                return;

            struct FastOverrideEntry
            {
                FastHookId id;
                uint32_t address;
                const char *name;
                GuestFunction fn;
                const char *reason;
                GuestFunction dispatchFn = nullptr;
            };

            static constexpr FastOverrideEntry kEntries[] = {
                {kHkMemcmp,  0x003A50B4u, "memcmp",  &::ps3_fast_memcmp,  "native C++ libc memcmp"},
                {kHkMemcpy,  0x003A5148u, "memcpy",  &::ps3_fast_memcpy,  "native C++ libc memcpy"},
                {kHkMemmove, 0x003A51F4u, "memmove", &::ps3_fast_memmove, "native C++ libc memmove"},
                {kHkMemset,  0x003A52F0u, "memset",  &::ps3_fast_memset,  "native C++ libc memset"},
                {kHkStrcmp,  0x003A5678u, "strcmp",  &::ps3_fast_strcmp,  "native C++ libc strcmp"},
                {kHkStrcpy,  0x003A57C4u, "strcpy",  &::ps3_fast_strcpy,  "native C++ libc strcpy"},
                {kHkStrlen,  0x003A58DCu, "strlen",  &::ps3_fast_strlen,  "native C++ libc strlen"},
                {kHkStrncmp, 0x003A5BD8u, "strncmp", &::ps3_fast_strncmp, "native C++ libc strncmp"},
                {kHkStrncpy, 0x003A5DA0u, "strncpy", &::ps3_fast_strncpy, "native C++ libc strncpy"},
#if defined(__ALTIVEC__) && PS2X_BIG_ENDIAN
                {kHkVu0ApplyMatrix,       0x0030A2B0u, "sceVu0ApplyMatrix",       &::ps3_fast_sceVu0ApplyMatrix,       "native AltiVec libvu0",
                    &dispatchVuCall<kHkVu0ApplyMatrix, fast_sceVu0ApplyMatrix, 0x2D4E20u, 0x2D4E70u, 0x2D4EC0u, 0x2FE728u>},
                {kHkVu0MulMatrix,         0x0030A2E0u, "sceVu0MulMatrix",         &::ps3_fast_sceVu0MulMatrix,         "native AltiVec libvu0"},
                {kHkVu0OuterProduct,      0x0030A328u, "sceVu0OuterProduct",      &::ps3_fast_sceVu0OuterProduct,      "native AltiVec libvu0"},
                {kHkVu0InnerProduct,      0x0030A348u, "sceVu0InnerProduct",      &::ps3_fast_sceVu0InnerProduct,      "native AltiVec libvu0"},
                {kHkVu0Normalize,         0x0030A370u, "sceVu0Normalize",         &::ps3_fast_sceVu0Normalize,         "native FPU libvu0"},
                {kHkVu0TransposeMatrix,   0x0030A3B0u, "sceVu0TransposeMatrix",   &::ps3_fast_sceVu0TransposeMatrix,   "native AltiVec libvu0"},
                {kHkVu0InversMatrix,      0x0030A3F8u, "sceVu0InversMatrix",      &::ps3_fast_sceVu0InversMatrix,      "native AltiVec libvu0"},
                {kHkVu0DivVector,         0x0030A468u, "sceVu0DivVector",         &::ps3_fast_sceVu0DivVector,         "native AltiVec libvu0"},
                {kHkVu0AddVector,         0x0030A4A0u, "sceVu0AddVector",         &::ps3_fast_sceVu0AddVector,         "native AltiVec libvu0",
                    &dispatchVuCall<kHkVu0AddVector, fast_sceVu0AddVector, 0x2D4F5Cu, 0x2D4F7Cu, 0x2D4F9Cu>},
                {kHkVu0SubVector,         0x0030A4B8u, "sceVu0SubVector",         &::ps3_fast_sceVu0SubVector,         "native AltiVec libvu0"},
                {kHkVu0MulVector,         0x0030A4D0u, "sceVu0MulVector",         &::ps3_fast_sceVu0MulVector,         "native AltiVec libvu0"},
                {kHkVu0ScaleVector,       0x0030A4E8u, "sceVu0ScaleVector",       &::ps3_fast_sceVu0ScaleVector,       "native AltiVec libvu0",
                    &dispatchVuCall<kHkVu0ScaleVector, fast_sceVu0ScaleVector, 0x2FE74Cu>},
                {kHkVu0TransMatrix,       0x0030A508u, "sceVu0TransMatrix",       &::ps3_fast_sceVu0TransMatrix,       "native AltiVec libvu0"},
                {kHkVu0CopyVector,        0x0030A538u, "sceVu0CopyVector",        &::ps3_fast_sceVu0CopyVector,        "native AltiVec libvu0"},
                {kHkVu0CopyMatrix,        0x0030A548u, "sceVu0CopyMatrix",        &::ps3_fast_sceVu0CopyMatrix,        "native AltiVec libvu0"},
                {kHkVu0FTOI4Vector,       0x0030A570u, "sceVu0FTOI4Vector",       &::ps3_fast_sceVu0FTOI4Vector,       "native AltiVec libvu0",
                    &dispatchVuCall<kHkVu0FTOI4Vector, fast_sceVu0FTOI4Vector, 0x2FE758u>},
                {kHkVu0UnitMatrix,        0x0030A5A0u, "sceVu0UnitMatrix",        &::ps3_fast_sceVu0UnitMatrix,        "native AltiVec libvu0"},
                {kHkVu0RotMatrixZ,        0x0030A650u, "sceVu0RotMatrixZ",        &::ps3_fast_sceVu0RotMatrixZ,        "native AltiVec libvu0"},
                {kHkVu0RotMatrixX,        0x0030A700u, "sceVu0RotMatrixX",        &::ps3_fast_sceVu0RotMatrixX,        "native AltiVec libvu0"},
                {kHkVu0RotMatrixY,        0x0030A7B8u, "sceVu0RotMatrixY",        &::ps3_fast_sceVu0RotMatrixY,        "native AltiVec libvu0"},
                {kHkVu0RotMatrix,         0x0030A870u, "sceVu0RotMatrix",         &::ps3_fast_sceVu0RotMatrix,         "native AltiVec libvu0"},
                {kHkVu0CameraMatrix,      0x0030A8C8u, "sceVu0CameraMatrix",      &::ps3_fast_sceVu0CameraMatrix,      "native AltiVec libvu0"},
                {kHkVu0NormalLightMatrix, 0x0030A978u, "sceVu0NormalLightMatrix", &::ps3_fast_sceVu0NormalLightMatrix, "native AltiVec libvu0"},
                {kHkVu0RotTransPers,      0x0030AB48u, "sceVu0RotTransPers",      &::ps3_fast_sceVu0RotTransPers,      "native AltiVec libvu0"},
                {kHkVu0ScaleVectorXYZ,    0x0030ABA0u, "sceVu0ScaleVectorXYZ",    &::ps3_fast_sceVu0ScaleVectorXYZ,    "native AltiVec libvu0",
                    &dispatchVuCall<kHkVu0ScaleVectorXYZ, fast_sceVu0ScaleVectorXYZ, 0x2D4F4Cu, 0x2D4F6Cu, 0x2D4F8Cu>},
#endif
                {kHkEspTransEarlyExit,    0x002FEC38u, "cEspWork_trans",          &fast_func_002FEC38,                 "native ESP trans early-exit"},
            };

            size_t installed = 0u;
            auto &hooks = FunctionHooks::instance();
            for (const FastOverrideEntry &e : kEntries)
            {
                if (!runtime.hasFunction(e.address))
                    continue;
                GuestFunction orig = runtime.lookupFunction(e.address);
                if (!orig)
                    continue;
                g_fastOrig[e.id] = orig;
                g_fastEntryPc[e.id] = e.address;
                if (hooks.replace(e.address, e.name, e.dispatchFn ? e.dispatchFn : e.fn, ReplacementStatus::Native, e.reason))
                    ++installed;
            }
            constexpr size_t kExpected = sizeof(kEntries) / sizeof(kEntries[0]);
            if (installed != kExpected)
                GH_WARN(Hook, "PS3 fast native overrides: bound " << installed << "/" << kExpected << " libc/sceVu0 functions");
            else
                GH_INFO(Hook, "PS3 fast native overrides: bound " << installed << "/" << kExpected << " libc/sceVu0 functions");
        }
    } // namespace

    const SdkFunction *findSdkFunction(std::string_view name)
    {
        for (const SdkFunction &fn : kSdkFunctions)
        {
            if (fn.name == name)
                return &fn;
        }
        return nullptr;
    }

    const SdkFunction *sdkFunctionAt(uint32_t address)
    {
        for (const SdkFunction &fn : kSdkFunctions)
        {
            if (fn.address == address)
                return &fn;
        }
        return nullptr;
    }

    void installHleBindings(PS2Runtime &runtime)
    {
        (void)runtime;
        size_t bound = 0u;
        for (const std::string_view name : kHleNames)
        {
            const SdkFunction *fn = findSdkFunction(name);
            if (!fn)
                continue;
            if ((name.rfind("sceMpeg", 0) == 0 || name.rfind("sceIpu", 0) == 0) && !mpegHleWanted())
                continue;
            std::string resolvedName;
            const PS2Runtime::RecompiledFunction handler = resolveHandler(name, resolvedName);
            if (!handler)
                continue;
            if (FunctionHooks::instance().replace(fn->address, std::string(name), handler,
                                                  ReplacementStatus::Hle, resolvedName))
            {
                ++bound;
            }
        }
        for (const HleAlias &alias : kHleAliases)
        {
            const SdkFunction *fn = findSdkFunction(alias.name);
            if (!fn)
                continue;
            std::string resolvedName;
            const PS2Runtime::RecompiledFunction handler = resolveHandler(alias.handler, resolvedName);
            if (handler && FunctionHooks::instance().replace(fn->address, std::string(alias.name), handler,
                                                             ReplacementStatus::Hle,
                                                             resolvedName + ": " + std::string(alias.why)))
            {
                ++bound;
            }
        }
        GH_INFO(Hook, "HLE: bound " << bound << " PS2 SDK functions");
        installPs3FastLibraryOverrides(runtime);
    }
} // namespace godhand

extern "C" {
void ps3_fast_memcmp(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_memcmp(rdram, ctx, runtime); }
void ps3_fast_memcpy(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_memcpy(rdram, ctx, runtime); }
void ps3_fast_memmove(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_memmove(rdram, ctx, runtime); }
void ps3_fast_memset(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_memset(rdram, ctx, runtime); }
void ps3_fast_strcmp(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_strcmp(rdram, ctx, runtime); }
void ps3_fast_strcpy(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_strcpy(rdram, ctx, runtime); }
void ps3_fast_strlen(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_strlen(rdram, ctx, runtime); }
void ps3_fast_strncmp(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_strncmp(rdram, ctx, runtime); }
void ps3_fast_strncpy(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_strncpy(rdram, ctx, runtime); }
#if defined(__ALTIVEC__) && PS2X_BIG_ENDIAN
void ps3_fast_sceVu0ApplyMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0ApplyMatrix(rdram, ctx, runtime); }
void ps3_fast_sceVu0MulMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0MulMatrix(rdram, ctx, runtime); }
void ps3_fast_sceVu0OuterProduct(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0OuterProduct(rdram, ctx, runtime); }
void ps3_fast_sceVu0InnerProduct(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0InnerProduct(rdram, ctx, runtime); }
void ps3_fast_sceVu0Normalize(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0Normalize(rdram, ctx, runtime); }
void ps3_fast_sceVu0TransposeMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0TransposeMatrix(rdram, ctx, runtime); }
void ps3_fast_sceVu0InversMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0InversMatrix(rdram, ctx, runtime); }
void ps3_fast_sceVu0DivVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0DivVector(rdram, ctx, runtime); }
void ps3_fast_sceVu0AddVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0AddVector(rdram, ctx, runtime); }
void ps3_fast_sceVu0SubVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0SubVector(rdram, ctx, runtime); }
void ps3_fast_sceVu0MulVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0MulVector(rdram, ctx, runtime); }
void ps3_fast_sceVu0ScaleVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0ScaleVector(rdram, ctx, runtime); }
void ps3_fast_sceVu0ScaleVectorXYZ(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0ScaleVectorXYZ(rdram, ctx, runtime); }
void ps3_fast_sceVu0TransMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0TransMatrix(rdram, ctx, runtime); }
void ps3_fast_sceVu0CopyVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0CopyVector(rdram, ctx, runtime); }
void ps3_fast_sceVu0CopyMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0CopyMatrix(rdram, ctx, runtime); }
void ps3_fast_sceVu0FTOI4Vector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0FTOI4Vector(rdram, ctx, runtime); }
void ps3_fast_sceVu0UnitMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0UnitMatrix(rdram, ctx, runtime); }
void ps3_fast_sceVu0RotMatrixZ(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0RotMatrixZ(rdram, ctx, runtime); }
void ps3_fast_sceVu0RotMatrixX(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0RotMatrixX(rdram, ctx, runtime); }
void ps3_fast_sceVu0RotMatrixY(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0RotMatrixY(rdram, ctx, runtime); }
void ps3_fast_sceVu0RotMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0RotMatrix(rdram, ctx, runtime); }
void ps3_fast_sceVu0CameraMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0CameraMatrix(rdram, ctx, runtime); }
void ps3_fast_sceVu0NormalLightMatrix(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0NormalLightMatrix(rdram, ctx, runtime); }
void ps3_fast_sceVu0RotTransPers(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { godhand::fast_impl::fast_sceVu0RotTransPers(rdram, ctx, runtime); }
bool ps3_fast_MtxInverse(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_MtxInverse(rdram, ctx, runtime); }
bool ps3_fast_MtxInitTransVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_MtxInitTransVec(rdram, ctx, runtime); }
bool ps3_fast_MtxInitRotVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_MtxInitRotVec(rdram, ctx, runtime); }
bool ps3_fast_MtxInitRotQuaternion(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_MtxInitRotQuaternion(rdram, ctx, runtime); }
bool ps3_fast_MtxInitRotY(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_MtxInitRotY(rdram, ctx, runtime); }
bool ps3_fast_MtxInitRotZ(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_MtxInitRotZ(rdram, ctx, runtime); }
bool ps3_fast_MtxInitScaleVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_MtxInitScaleVec(rdram, ctx, runtime); }
bool ps3_fast_MtxInitCoord(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_MtxInitCoord(rdram, ctx, runtime); }
bool ps3_fast_MtxBuildTransRotScale(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_MtxBuildTransRotScale(rdram, ctx, runtime); }
bool ps3_fast_MtxMulTransVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_MtxMulTransVec(rdram, ctx, runtime); }
bool ps3_fast_MtxMulRotVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_MtxMulRotVec(rdram, ctx, runtime); }
bool ps3_fast_MtxMulRotQuaternion(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_MtxMulRotQuaternion(rdram, ctx, runtime); }
bool ps3_fast_MtxMulScaleVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_MtxMulScaleVec(rdram, ctx, runtime); }
bool ps3_fast_MtxGetScaleVec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_MtxGetScaleVec(rdram, ctx, runtime); }
bool ps3_fast_capVu0Length(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_capVu0Length(rdram, ctx, runtime); }
bool ps3_fast_capVu0LengthSq(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_capVu0LengthSq(rdram, ctx, runtime); }
bool ps3_fast_Adjust_theta_vec(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_Adjust_theta_vec(rdram, ctx, runtime); }
bool ps3_fast_cParts_calcLocal(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_cParts_calcLocal(rdram, ctx, runtime); }
bool ps3_fast_cModel_calcPartsInline(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_cModel_calcPartsInline(rdram, ctx, runtime); }
bool ps3_fast_cModel_calcParts(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_cModel_calcParts(rdram, ctx, runtime); }
bool ps3_fast_func_001501D0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_001501D0(rdram, ctx, runtime); }
bool ps3_fast_func_001503B8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_001503B8(rdram, ctx, runtime); }
bool ps3_fast_copyRefImage(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_copyRefImage_altivec(rdram, ctx, runtime); }
bool ps3_fast_copyAddRefImage(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_copyAddRefImage_altivec(rdram, ctx, runtime); }
bool ps3_internal_run_rix_by_addr(uint32_t fnAddr, uint8_t *rdram, PS2Runtime *runtime, uint32_t descAddr) { return godhand::fast_impl::fast_run_rix_by_addr(fnAddr, rdram, runtime, descAddr); }
bool ps3_internal_run_ri0_by_addr(uint32_t fnAddr, uint8_t *rdram, PS2Runtime *runtime, uint32_t descAddr) { return godhand::fast_impl::fast_run_ri0_by_addr(fnAddr, rdram, runtime, descAddr); }
bool ps3_internal_copy_ref_image(uint8_t *rdram, PS2Runtime *runtime, uint32_t dstAddr, uint32_t srcAddr) { return godhand::fast_impl::fast_copyRefImage_direct(rdram, runtime, dstAddr, srcAddr); }
bool ps3_internal_copy_add_ref_image(uint8_t *rdram, PS2Runtime *runtime, uint32_t dstAddr, uint32_t src1Addr, uint32_t src2Addr) { return godhand::fast_impl::fast_copyAddRefImage_direct(rdram, runtime, dstAddr, src1Addr, src2Addr); }
bool ps3_fast_rix_000(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_rix_altivec<false, false, false>(rdram, ctx, runtime); }
bool ps3_fast_rix_001(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_rix_altivec<false, false, true >(rdram, ctx, runtime); }
bool ps3_fast_rix_010(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_rix_altivec<false, true,  false>(rdram, ctx, runtime); }
bool ps3_fast_rix_011(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_rix_altivec<false, true,  true >(rdram, ctx, runtime); }
bool ps3_fast_rix_100(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_rix_altivec<true,  false, false>(rdram, ctx, runtime); }
bool ps3_fast_rix_101(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_rix_altivec<true,  false, true >(rdram, ctx, runtime); }
bool ps3_fast_rix_110(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_rix_altivec<true,  true,  false>(rdram, ctx, runtime); }
bool ps3_fast_rix_111(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_rix_altivec<true,  true,  true >(rdram, ctx, runtime); }
bool ps3_fast_ri0_000(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_ri0_altivec<false, false, false>(rdram, ctx, runtime); }
bool ps3_fast_ri0_001(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_ri0_altivec<false, false, true >(rdram, ctx, runtime); }
bool ps3_fast_ri0_010(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_ri0_altivec<false, true,  false>(rdram, ctx, runtime); }
bool ps3_fast_ri0_011(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_ri0_altivec<false, true,  true >(rdram, ctx, runtime); }
bool ps3_fast_ri0_100(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_ri0_altivec<true,  false, false>(rdram, ctx, runtime); }
bool ps3_fast_ri0_101(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_ri0_altivec<true,  false, true >(rdram, ctx, runtime); }
bool ps3_fast_ri0_110(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_ri0_altivec<true,  true,  false>(rdram, ctx, runtime); }
bool ps3_fast_ri0_111(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_ri0_altivec<true,  true,  true >(rdram, ctx, runtime); }
bool ps3_fast_func_002A38E8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_002A38E8(rdram, ctx, runtime); }
bool ps3_fast_func_002A3930(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_002A3930(rdram, ctx, runtime); }
#else
bool ps3_fast_MtxInverse(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_MtxInitTransVec(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_MtxInitRotVec(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_MtxInitRotQuaternion(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_MtxInitRotY(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_MtxInitRotZ(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_MtxInitScaleVec(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_MtxInitCoord(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_MtxBuildTransRotScale(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_MtxMulTransVec(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_MtxMulRotVec(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_MtxMulRotQuaternion(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_MtxMulScaleVec(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_MtxGetScaleVec(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_capVu0Length(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_capVu0LengthSq(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_Adjust_theta_vec(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_cParts_calcLocal(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_cModel_calcPartsInline(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_cModel_calcParts(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_func_001501D0(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_func_001503B8(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_copyRefImage(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_copyAddRefImage(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_internal_run_rix_by_addr(uint32_t, uint8_t *, PS2Runtime *, uint32_t) { return false; }
bool ps3_internal_run_ri0_by_addr(uint32_t, uint8_t *, PS2Runtime *, uint32_t) { return false; }
bool ps3_internal_copy_ref_image(uint8_t *, PS2Runtime *, uint32_t, uint32_t) { return false; }
bool ps3_internal_copy_add_ref_image(uint8_t *, PS2Runtime *, uint32_t, uint32_t, uint32_t) { return false; }
bool ps3_fast_rix_000(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_rix_001(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_rix_010(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_rix_011(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_rix_100(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_rix_101(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_rix_110(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_rix_111(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_ri0_000(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_ri0_001(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_ri0_010(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_ri0_011(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_ri0_100(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_ri0_101(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_ri0_110(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_ri0_111(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_func_002A38E8(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_func_002A3930(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
#endif
bool ps3_fast_ADX_DecodeSte4AsSte(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_ADX_DecodeSte4AsSte(rdram, ctx, runtime); }
bool ps3_fast_ADX_DecodeMono4(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_ADX_DecodeMono4(rdram, ctx, runtime); }
bool ps3_fast_ADX_DecodeSte4AsMono(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_ADX_DecodeSte4AsMono(rdram, ctx, runtime); }
bool ps3_fast_func_0014FE78(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_0014FE78(rdram, ctx, runtime); }
bool ps3_fast_func_00151398(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_00151398(rdram, ctx, runtime); }
bool ps3_fast_cRoomSave_findEm(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_cRoomSave_findEm(rdram, ctx, runtime); }
bool ps3_fast_MPV_CheckDelim(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_MPV_CheckDelim(rdram, ctx, runtime); }
bool ps3_fast_MPV_SearchDelim(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_MPV_SearchDelim(rdram, ctx, runtime); }
bool ps3_fast_dmaRefImage(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_dmaRefImage(rdram, ctx, runtime); }
bool ps3_fast_waitIpuIdle(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_waitIpuIdle(rdram, ctx, runtime); }
bool ps3_fast_sceMpegWaitIpuIdle(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_sceMpegWaitIpuIdle(rdram, ctx, runtime); }
bool ps3_fast_sceMpegWaitIpuIdle64(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_sceMpegWaitIpuIdle64(rdram, ctx, runtime); }
bool ps3_fast_func_00133408(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_00133408(rdram, ctx, runtime); }
bool ps3_fast_getRef0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_getRef0(rdram, ctx, runtime); }
bool ps3_fast_sceMpegNextBit(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_sceMpegNextBit(rdram, ctx, runtime); }
bool ps3_fast_motionVector(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_motionVector(rdram, ctx, runtime); }
bool ps3_fast_func_0012F600(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_0012F600(rdram, ctx, runtime); }
bool ps3_fast_func_0012F750(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_0012F750(rdram, ctx, runtime); }
bool ps3_fast_func_0031BE88(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_0031BE88(rdram, ctx, runtime); }
bool ps3_fast_cIDBase_calcEntries(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_cIDBase_calcEntries(rdram, ctx, runtime); }
bool ps3_fast_func_00107360(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_00107360(rdram, ctx, runtime); }
bool ps3_fast_func_001067B8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_001067B8(rdram, ctx, runtime); }
bool ps3_fast_func_00159AD0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_00159AD0(rdram, ctx, runtime); }
bool ps3_fast_func_0012ED60(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_0012ED60(rdram, ctx, runtime); }
bool ps3_fast_func_0012F288(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_0012F288(rdram, ctx, runtime); }
bool ps3_fast_func_0012F4C8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_0012F4C8(rdram, ctx, runtime); }
bool ps3_fast_cIDBase_move(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_cIDBase_move(rdram, ctx, runtime); }
bool ps3_fast_func_002ABDC0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_cIDBase_animEarlyExit<0x02000000u, 0x4000u, 0x5Cu>(rdram, ctx, runtime); }
bool ps3_fast_cIDBase_stepMoveAnim(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_cIDBase_animEarlyExit<0x01000000u, 0x2000u, 0x5Du>(rdram, ctx, runtime); }
bool ps3_fast_func_002AC1C0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_cIDBase_animEarlyExit<0x00800000u, 0x1000u, 0x5Eu>(rdram, ctx, runtime); }
bool ps3_fast_func_002AC298(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_cIDBase_animEarlyExit<0x00400000u, 0x0800u, 0x5Fu>(rdram, ctx, runtime); }
bool ps3_fast_func_002AC378(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_cIDBase_animEarlyExit<0x00200000u, 0x0400u, 0x64u>(rdram, ctx, runtime); }
bool ps3_fast_HitBox_containsPoint(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_HitBox_containsPoint(rdram, ctx, runtime); }
bool ps3_fast_ChkLine(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_ChkLine(rdram, ctx, runtime); }
bool ps3_fast_func_001F8AD8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_001F8AD8(rdram, ctx, runtime); }
bool ps3_fast_func_00158328(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_00158328(rdram, ctx, runtime); }
bool ps3_fast_func_0031A650(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_0031A650(rdram, ctx, runtime); }
bool ps3_fast_func_002BA250(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_002BA250(rdram, ctx, runtime); }
bool ps3_fast_func_0014EFA8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_0014EFA8(rdram, ctx, runtime); }
bool ps3_fast_func_001573C8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_001573C8(rdram, ctx, runtime); }
bool ps3_fast_cArea_HitCheckQuad(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_cArea_HitCheckQuad(rdram, ctx, runtime); }
bool ps3_fast_func_00155D60(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_00155D60(rdram, ctx, runtime); }
bool ps3_fast_cModel_getMeshPtr(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_cModel_getMeshPtr(rdram, ctx, runtime); }
bool ps3_fast_cModel_setNodeValues(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_cModel_setNodeValues(rdram, ctx, runtime); }
bool ps3_fast_func_002AD748(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_002AD748(rdram, ctx, runtime); }
bool ps3_fast_func_0014D828(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_0014D828(rdram, ctx, runtime); }
bool ps3_fast_func_00319848(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_00319848(rdram, ctx, runtime); }
bool ps3_fast_func_00319970(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_00319970(rdram, ctx, runtime); }
bool ps3_fast_func_00135250(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_00135250(rdram, ctx, runtime); }
bool ps3_fast_clearParticleBufferSlots(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_clearParticleBufferSlots(rdram, ctx, runtime); }
#if defined(__ALTIVEC__) && PS2X_BIG_ENDIAN
bool ps3_fast_cSpline_getPoint(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_cSpline_getPoint(rdram, ctx, runtime); }
bool ps3_fast_cSpline_setBasePoint(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_cSpline_setBasePoint(rdram, ctx, runtime); }
bool ps3_fast_func_002EDEA0(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_func_002EDEA0(rdram, ctx, runtime); }
bool ps3_fast_ribbonNormal(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t returnPc) { return godhand::fast_impl::fast_ribbonNormal(rdram, ctx, runtime, returnPc); }
bool ps3_fast_particleColor(uint8_t *rdram, R5900Context *ctx) { return godhand::fast_impl::fast_particleColor(rdram, ctx); }
uint32_t ps3_fast_projectBillboardVertex(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime) { return godhand::fast_impl::fast_projectBillboardVertex(rdram, ctx, runtime); }
#else
bool ps3_fast_cSpline_getPoint(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_cSpline_setBasePoint(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_func_002EDEA0(uint8_t *, R5900Context *, PS2Runtime *) { return false; }
bool ps3_fast_ribbonNormal(uint8_t *, R5900Context *, PS2Runtime *, uint32_t) { return false; }
bool ps3_fast_particleColor(uint8_t *, R5900Context *) { return false; }
uint32_t ps3_fast_projectBillboardVertex(uint8_t *, R5900Context *, PS2Runtime *) { return 0x2FE718u; }
#endif
}

// =============================================================================
// 5. Movie Watchdog (movie_watchdog.cpp port)
// =============================================================================

namespace godhand
{
    namespace
    {
        constexpr uint32_t kGetStatus = 0x2B4EC8u;
        constexpr uint32_t kEndingReturn = 0x7993DCu;
        constexpr uint32_t kMovieListReturn = 0x16116Cu;
        constexpr uint64_t kStallFields = 1200u;

        GuestFunction g_getStatus = nullptr;
        uint32_t g_movieHandle = 0u;
        uint64_t g_lastMacroblocks = 0u;
        uint64_t g_lastProgressField = 0u;

        void getStatusWithWatchdog(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
        {
            const uint32_t ra = GPR_U32(ctx, 31);
            const uint32_t handle = GPR_U32(ctx, 5);
            g_getStatus(rdram, ctx, runtime);
            if ((ra != kEndingReturn && ra != kMovieListReturn) || GPR_U32(ctx, 2) == 0u)
            {
                g_movieHandle = 0u;
                return;
            }
            const uint64_t field = runtime->memory().gs().vsyncTick.load(std::memory_order_relaxed);
            const uint64_t mb = ps2_ipu_macroblocks();
            if (handle != g_movieHandle || mb != g_lastMacroblocks)
            {
                g_movieHandle = handle;
                g_lastMacroblocks = mb;
                g_lastProgressField = field;
                return;
            }
            if (field - g_lastProgressField < kStallFields)
                return;
            GH_ERROR(Game, "movie watchdog: handle " << handle << " stalled for 20s at " << mb << " MB; forcing finish");
            SET_GPR_U32(ctx, 2, 0u);
            g_movieHandle = 0u;
        }
    } // namespace

    void installMovieWatchdog(PS2Runtime &runtime)
    {
        if (!runtime.hasFunction(kGetStatus) || !(g_getStatus = runtime.lookupFunction(kGetStatus)) ||
            !FunctionHooks::instance().replace(kGetStatus, "cMovie_GetStatus_watchdog", &getStatusWithWatchdog,
                                               ReplacementStatus::Native, "20s movie stall guard"))
        {
            GH_WARN(Game, "movie watchdog inactive (0x2b4ec8 not hookable)");
        }
    }
} // namespace godhand
