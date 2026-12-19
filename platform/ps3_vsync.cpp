#include "ps3_vsync.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>

#if defined(__PS3__) || defined(__PPU__)
#include <rsx/gcm_sys.h>
#include <sys/systime.h>
#include <sys/time.h>
#endif

namespace ps3::vsync
{
    namespace
    {
        constexpr int64_t kDefaultNtscPeriodNs = 16683350; // 59.94 Hz (~16.683 ms)
        constexpr uint64_t kFallbackTimebaseHz = 79800000ULL;

        std::atomic<bool> g_initialized{false};
        std::atomic<bool> g_vblankHandlerInstalled{false};
        std::atomic<uint32_t> g_tbState{0u}; // 0=uninit, 1=initing, 2=ready
        uint64_t g_tbFreq = kFallbackTimebaseHz;
        uint64_t g_tbToNsMul = 0u; // Q56 fixed-point: round(1e9 * 2^56 / freq)
        uint64_t g_tbToUsMul = 0u; // Q64 fixed-point: round(1e6 * 2^64 / freq)
        std::atomic<uint64_t> g_vblankCount{0u};
        std::atomic<uint64_t> g_flipCount{0u};
        std::atomic<int64_t> g_lastVblankSteadyNs{0};
        std::atomic<int64_t> g_lastVblankMonoNs{0};
        std::atomic<int64_t> g_periodNs{kDefaultNtscPeriodNs};

        // Computes round((num * 2^shift) / den) using 64-bit arithmetic only (avoids __udivti3).
        uint64_t computeFixedPointReciprocal(uint64_t num, uint64_t den, unsigned shift) noexcept
        {
            uint64_t rem = num % den;
            uint64_t q = num / den;
            for (unsigned i = 0u; i < shift; ++i)
            {
                const uint64_t diff = den - rem;
                const bool carry = (rem >= diff);
                rem = carry ? (rem - diff) : (rem << 1);
                q = (q << 1) | (carry ? 1ULL : 0ULL);
            }
            if (rem >= den - rem)
                ++q;
            return q;
        }

        uint64_t ensureTimebaseFreq() noexcept
        {
            if (g_tbState.load(std::memory_order_acquire) == 2u) [[likely]]
                return g_tbFreq;
            for (;;)
            {
                uint32_t expected = 0u;
                if (g_tbState.compare_exchange_strong(expected, 1u,
                                                      std::memory_order_acq_rel,
                                                      std::memory_order_acquire))
                {
#if defined(__PS3__) || defined(__PPU__)
                    const u64 queried = sysGetTimebaseFrequency();
                    const uint64_t freq = (queried > 0u) ? static_cast<uint64_t>(queried) : kFallbackTimebaseHz;
#else
                    const uint64_t freq = kFallbackTimebaseHz;
#endif
                    g_tbFreq = freq;
                    // Q56 fits in uint64_t whenever freq > 1e9 / 2^8 (~3.91 MHz); PS3 is 79.8 MHz.
                    g_tbToNsMul = (freq > 4000000ULL)
                                      ? computeFixedPointReciprocal(1000000000ULL, freq, 56u)
                                      : 0u;
                    // Q64 fits in uint64_t whenever freq > 1e6 Hz (1 MHz); PS3 is 79.8 MHz.
                    g_tbToUsMul = (freq > 1000000ULL)
                                      ? computeFixedPointReciprocal(1000000ULL, freq, 64u)
                                      : 0u;
                    g_tbState.store(2u, std::memory_order_release);
                    return freq;
                }
                if (expected == 2u)
                    return g_tbFreq;
#if defined(__PS3__) || defined(__PPU__)
                asm volatile("or 27,27,27" ::: "memory");
#endif
            }
        }

        int64_t steadyNowNs() noexcept
        {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        }

        uint64_t readTimebaseTicks() noexcept
        {
#if defined(__PS3__) || defined(__PPU__)
            uint64_t tb = 0u;
            asm volatile("mftb %0" : "=r"(tb));
            return tb;
#else
            return static_cast<uint64_t>(steadyNowNs());
#endif
        }

#if defined(__PS3__) || defined(__PPU__)
        void gcmVBlankCallback(const u32 /*head*/)
        {
            recordVBlank();
        }
#endif
    } // namespace

    uint64_t timebaseFreq() noexcept
    {
        return ensureTimebaseFreq();
    }

    uint64_t ticksToNs(uint64_t ticks) noexcept
    {
#if defined(__PS3__) || defined(__PPU__)
        const uint64_t freq = ensureTimebaseFreq();
        const uint64_t mul = g_tbToNsMul;
        if (mul != 0u) [[likely]]
        {
            return static_cast<uint64_t>((static_cast<__uint128_t>(ticks) * mul) >> 56);
        }
        const uint64_t secs = ticks / freq;
        const uint64_t rem = ticks % freq;
        return secs * 1000000000ULL + (rem * 1000000000ULL) / freq;
#else
        return ticks;
#endif
    }

    uint64_t monotonicNs() noexcept
    {
#if defined(__PS3__) || defined(__PPU__)
        const uint64_t freq = ensureTimebaseFreq();
        const uint64_t ticks = readTimebaseTicks();
        const uint64_t mul = g_tbToNsMul;
        if (mul != 0u) [[likely]]
        {
            return static_cast<uint64_t>((static_cast<__uint128_t>(ticks) * mul) >> 56);
        }
        const uint64_t secs = ticks / freq;
        const uint64_t rem = ticks % freq;
        return secs * 1000000000ULL + (rem * 1000000000ULL) / freq;
#else
        return static_cast<uint64_t>(steadyNowNs());
#endif
    }

    void recordVBlank() noexcept
    {
        const int64_t monoNow = static_cast<int64_t>(monotonicNs());
        const int64_t prevMono = g_lastVblankMonoNs.exchange(monoNow, std::memory_order_acq_rel);
        g_lastVblankSteadyNs.store(steadyNowNs(), std::memory_order_release);
        g_vblankCount.fetch_add(1u, std::memory_order_release);

        if (prevMono != 0 && monoNow > prevMono)
        {
            const int64_t interval = monoNow - prevMono;
            const int64_t cur = g_periodNs.load(std::memory_order_relaxed);
            if (interval > cur * 3 / 4 && interval < cur * 5 / 4)
            {
                g_periodNs.store(cur + (interval - cur) / 16, std::memory_order_release);
            }
        }
    }

    void recordFlip() noexcept
    {
        g_flipCount.fetch_add(1u, std::memory_order_release);
        // If no VBlank interrupt handler was installed, use flips as the VSync clock.
        if (!g_vblankHandlerInstalled.load(std::memory_order_relaxed))
        {
            recordVBlank();
        }
    }

    void init(bool installGcmVBlankHandler) noexcept
    {
        if (g_initialized.exchange(true, std::memory_order_acq_rel))
            return;

        (void)ensureTimebaseFreq();
        // Prime steady_clock / __wrap_gettimeofday and timebase before installing
        // the GCM VBlank callback so the callback never enters the one-time init path.
        g_lastVblankSteadyNs.store(steadyNowNs(), std::memory_order_release);
        g_lastVblankMonoNs.store(static_cast<int64_t>(monotonicNs()), std::memory_order_release);

#if defined(__PS3__) || defined(__PPU__)
        if (installGcmVBlankHandler)
        {
            gcmSetVBlankHandler(&gcmVBlankCallback);
            g_vblankHandlerInstalled.store(true, std::memory_order_release);
        }
#else
        (void)installGcmVBlankHandler;
#endif
    }

    void shutdown() noexcept
    {
        if (!g_initialized.exchange(false, std::memory_order_acq_rel))
            return;
#if defined(__PS3__) || defined(__PPU__)
        if (g_vblankHandlerInstalled.exchange(false, std::memory_order_acq_rel))
            gcmSetVBlankHandler(nullptr);
#endif
    }

    uint64_t vblankCount() noexcept
    {
        return g_vblankCount.load(std::memory_order_acquire);
    }

    uint64_t flipCount() noexcept
    {
        return g_flipCount.load(std::memory_order_acquire);
    }

    uint64_t measuredPeriodNs() noexcept
    {
        return static_cast<uint64_t>(g_periodNs.load(std::memory_order_acquire));
    }

    void sleepUs(uint32_t usec) noexcept
    {
        if (usec == 0u)
            return;
#if defined(__PS3__) || defined(__PPU__)
        sysUsleep(usec);
#endif
    }

    void waitNextVBlank(uint32_t timeoutUs) noexcept
    {
        const uint64_t startCount = g_vblankCount.load(std::memory_order_acquire);
        const uint64_t startNs = monotonicNs();
        const uint64_t deadlineNs = startNs + static_cast<uint64_t>(timeoutUs) * 1000ULL;

        if (!g_vblankHandlerInstalled.load(std::memory_order_acquire))
        {
            // Software 60 Hz fallback pacing when RSX VBlank callback isn't active yet.
            const uint64_t targetUs = std::min<uint64_t>(timeoutUs, 16667u);
            sleepUs(static_cast<uint32_t>(targetUs));
            recordVBlank();
            return;
        }

        while (g_vblankCount.load(std::memory_order_acquire) == startCount)
        {
            if (monotonicNs() >= deadlineNs)
                break;
            sleepUs(250u);
        }
    }
} // namespace ps3::vsync

// =============================================================================
// ps2xRuntime Kernel/host_vsync.cpp replacement for PS3 (zero Win32 D3DKMT)
// =============================================================================

void ps2xHostVsyncSetWindow(void *) noexcept {}

bool ps2xHostVsync(std::chrono::steady_clock::time_point &lastVblank,
                   std::chrono::nanoseconds &period) noexcept
{
    const int64_t last = ps3::vsync::g_lastVblankSteadyNs.load(std::memory_order_acquire);
    const int64_t periodNs = ps3::vsync::g_periodNs.load(std::memory_order_acquire);
    if (last == 0 || periodNs <= 0)
        return false;

    const int64_t now = ps3::vsync::steadyNowNs();
    if (now - last > 100000000LL) // > 100 ms stale (e.g. XMB paused or VBlank handler not active)
        return false;

    lastVblank = std::chrono::steady_clock::time_point(std::chrono::nanoseconds(last));
    period = std::chrono::nanoseconds(periodNs);
    return true;
}

int ps2xCurrentCoreClass() noexcept
{
    return 0; // Homogeneous Cell PPU hardware threads
}

double ps2xCurrentThreadCpuMs() noexcept
{
    return static_cast<double>(ps3::vsync::monotonicNs()) * 1e-6;
}

#if defined(__PS3__) || defined(__PPU__)
// =============================================================================
// Zero-syscall user-space gettimeofday() wrapper via Cell PPU mftb
// =============================================================================
// GCC 13 libstdc++ implements std::chrono::steady_clock::now() via gettimeofday(),
// which otherwise issues LV2 sys_time_get_current_time ~180k times/second.
// Linked with -Wl,--wrap=gettimeofday on godhand_ps3.
namespace
{
    std::atomic<uint32_t> g_todState{0u}; // 0=uninit, 1=initing, 2=ready
    uint64_t g_todBaseUs = 0u;
    uint64_t g_todBaseTb = 0u;
    uint64_t g_todFreq = 0u;
    uint64_t g_todTbToUsMul = 0u; // Q64 fixed-point: round(1e6 * 2^64 / freq)
} // namespace

extern "C" int __real_gettimeofday(struct timeval *tv, void *tz);

extern "C" int __wrap_gettimeofday(struct timeval *tv, void *tz)
{
    if (g_todState.load(std::memory_order_acquire) != 2u) [[unlikely]]
    {
        for (;;)
        {
            uint32_t expected = 0u;
            if (g_todState.compare_exchange_strong(expected, 1u,
                                                   std::memory_order_acq_rel,
                                                   std::memory_order_acquire))
            {
                const uint64_t freq = ps3::vsync::ensureTimebaseFreq();
                struct timeval baseTv{};
                uint64_t baseUs = 0u;
                if (__real_gettimeofday(&baseTv, nullptr) == 0 &&
                    baseTv.tv_sec >= 0 && baseTv.tv_usec >= 0)
                {
                    baseUs = static_cast<uint64_t>(baseTv.tv_sec) * 1000000ULL +
                             static_cast<uint64_t>(baseTv.tv_usec);
                }
                else
                {
                    u64 sec = 0u;
                    u64 nsec = 0u;
                    if (sysGetCurrentTime(&sec, &nsec) == 0)
                    {
                        baseUs = static_cast<uint64_t>(sec) * 1000000ULL +
                                 static_cast<uint64_t>(nsec / 1000ULL);
                    }
                }
                const uint64_t baseTb = ps3::vsync::readTimebaseTicks();
                g_todBaseUs = baseUs;
                g_todBaseTb = baseTb;
                g_todFreq = freq;
                g_todTbToUsMul = ps3::vsync::g_tbToUsMul;
                g_todState.store(2u, std::memory_order_release);
                break;
            }
            if (expected == 2u)
                break;
            asm volatile("or 27,27,27" ::: "memory");
        }
    }

    if (tv != nullptr)
    {
        const uint64_t nowTb = ps3::vsync::readTimebaseTicks();
        const uint64_t deltaTb = (nowTb >= g_todBaseTb) ? (nowTb - g_todBaseTb) : 0ULL;
        uint64_t deltaUs = 0ULL;
        if (g_todTbToUsMul != 0u) [[likely]]
        {
            deltaUs = static_cast<uint64_t>((static_cast<__uint128_t>(deltaTb) * g_todTbToUsMul) >> 64);
        }
        else
        {
            const uint64_t freq = g_todFreq;
            const uint64_t secs = deltaTb / freq;
            const uint64_t rem = deltaTb % freq;
            deltaUs = secs * 1000000ULL + (rem * 1000000ULL) / freq;
        }
        const uint64_t totalUs = g_todBaseUs + deltaUs;
        const uint64_t sec = totalUs / 1000000ULL;
        tv->tv_sec = static_cast<time_t>(sec);
        tv->tv_usec = static_cast<suseconds_t>(totalUs - sec * 1000000ULL);
    }

    if (tz != nullptr)
    {
        std::memset(tz, 0, sizeof(struct timezone));
    }

    return 0;
}
#endif
