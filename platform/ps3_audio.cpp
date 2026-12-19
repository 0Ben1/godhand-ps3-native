#include "ps3_audio.h"
#include "runtime/ps2_audio.h"
#include "runtime/ps2_memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <span>

#if defined(__PS3__) || defined(__PPU__)
#include <audio/audio.h>
#include <sys/event_queue.h>
#include <sys/thread.h>
#endif

namespace ps2_vag
{
    bool decode(const uint8_t *data, uint32_t sizeBytes,
                std::vector<int16_t> &outPcm, uint32_t &outSampleRate);
}

#if defined(__PS3__) || defined(__PPU__)
namespace godhand::ps3
{
    __attribute__((weak)) void ttyLog(const char *fmt, ...) noexcept;
}
#endif

namespace ps3::audio
{
    namespace
    {
        constexpr size_t kRingSamples = 65536u;        // 32768 stereo frames (~682.7 ms at 48 kHz, power of 2)
        constexpr size_t kRingMask = kRingSamples - 1u;
        constexpr size_t kPrimeSamples = 8192u;        // 4096 stereo frames (~85.3 ms initial prime)
        constexpr size_t kReprimeSamples = 6144u;      // 3072 stereo frames (~64.0 ms; > 52 ms IOP rescue release)
        constexpr float kTargetSamples = 8192.0f;      // 85.3 ms steady-state DRC buffer target
        constexpr float kLowGuardSamples = 4992.0f;    // 52.0 ms progressive low-buffer cushion
        constexpr float kHighGuardSamples = 12960.0f;  // 135.0 ms fast-recovery ceiling
        constexpr size_t kLatencyTrimTrigger = 24576u; // 12288 stereo frames (256.0 ms hard latency ceiling)
        constexpr size_t kLatencyTrimTarget = 10240u;  // 5120 stereo frames (106.7 ms crossfade-skip target)
        constexpr float kMinStepRatio = 0.65f;         // continuous audio down to ~19.5 FPS (30) / ~39 FPS (60)
        constexpr float kMaxStepRatio = 1.04f;         // max +4% catch-up speed
        constexpr int32_t kFadeFrames = 192;           // ~4.0 ms anti-click ramp
        constexpr float kInvFadeFrames = 1.0f / static_cast<float>(kFadeFrames);
        constexpr uint32_t kAudioBlocks = 16u;         // AUDIO_BLOCK_16 (16 * 256 = 4096 frames)
        constexpr uint32_t kLeadBlocks = 4u;           // stay 4 blocks (~21.3 ms) ahead of HW read ptr
        constexpr float kInvInt16 = 1.0f / 32768.0f;
        constexpr float kInv65536 = 1.0f / 65536.0f;

        struct Engine
        {
            // Lock-free SPSC ring: eliminates priority inversion between high-priority
            // audioMixerThread (prio 150) and IOP worker thread (prio 995..1030).
            alignas(128) std::atomic<uint64_t> writeIdx{0u}; // producer-owned monotonic int16 sample index (even)
            alignas(128) std::atomic<uint64_t> readIdx{0u};  // consumer-owned monotonic int16 sample index (even)
            std::atomic<uint32_t> resetGen{0u};              // bumped by resetRing(), observed by consumer
            uint32_t seenResetGen = 0u;                      // consumer-owned
            std::array<int16_t, kRingSamples> ring{};
            bool primed = false;
            bool everPrimed = false;
            int32_t fadePos = 0;
            int32_t gapRemaining = 0;
            std::array<float, 2> lastOutput{0.0f, 0.0f};
            std::array<float, 2> fadeSource{0.0f, 0.0f};
            std::array<float, 2> gapSource{0.0f, 0.0f};
            std::array<float, 2> f0{0.0f, 0.0f};
            std::array<float, 2> f1{0.0f, 0.0f};
            std::array<float, 2> f2{0.0f, 0.0f};
            std::array<float, 2> f3{0.0f, 0.0f};
            uint32_t frac16 = 0u;

            // Pass 60: Strictly monotonic forward-only Dynamic Rate Control (DRC) state.
            uint64_t lastObservedWriteIdx = 0u;
            uint32_t blocksSincePush = 0u;
            float inRate1 = 1.0f;
            float inRate = 1.0f;
            float smoothQ = kTargetSamples;
            float smoothRate = 1.0f;

            std::atomic<float> masterVolume{1.0f};
            std::atomic<bool> initialized{false};
            std::atomic<bool> quit{false};

            std::atomic<uint64_t> submittedFrames{0u};
            std::atomic<uint64_t> playedBlocks{0u};
            std::atomic<uint64_t> underruns{0u};
            std::atomic<uint64_t> droppedFrames{0u};
            std::atomic<uint64_t> latencyTrims{0u};
            std::atomic<uint32_t> ratePermille{1000u};
            std::atomic<uint32_t> inPeak{0u};
            std::atomic<uint32_t> outPeakPermille{0u};
            std::atomic<uint32_t> outZeroCrossings{0u};
            float prevOutL = 0.0f;

            // Lock-free monophonic 24 kHz mono overlay channel (used for P2 Cat Fighter voice clips).
            // Producer publishes lifetime-stable native-endian PCM pointers via even/odd seqlock.
            alignas(64) std::atomic<uint32_t> ovSeq{0u};
            const int16_t *ovPendPtr = nullptr;
            uint32_t ovPendLen = 0u;
            float ovPendGain = 0.0f;
            uint32_t ovSeenSeq = 0u;
            const int16_t *ovPtr = nullptr;
            uint32_t ovLen = 0u;
            uint32_t ovPos48 = 0u;
            float ovGain = 0.0f;
            float ovLast = 0.0f;
            float ovFadeSrc = 0.0f;
            int32_t ovFadeRem = 0;

#if defined(__PS3__) || defined(__PPU__)
            u32 portNum = 0u;
            audioPortConfig config{};
            sys_event_queue_t eventQueue = 0;
            sys_ipc_key_t queueKey = 0;
            sys_ppu_thread_t thread = 0;
            bool threadRunning = false;
#endif
        };

        Engine g_engine;
        std::mutex g_lifecycleMutex;

        void pushPcmSamples(std::span<const int16_t> samples) noexcept
        {
            const size_t alignedCount = samples.size() & ~size_t{1u};
            if (alignedCount == 0u)
                return;

            g_engine.submittedFrames.fetch_add(alignedCount / 2u, std::memory_order_relaxed);

            uint32_t blkPeak = 0u;
            for (size_t i = 0u; i < alignedCount; i += 4u)
            {
                const int32_t v = static_cast<int32_t>(samples[i]);
                const uint32_t a = static_cast<uint32_t>(v < 0 ? -v : v);
                if (a > blkPeak)
                    blkPeak = a;
            }
            if (blkPeak > g_engine.inPeak.load(std::memory_order_relaxed))
                g_engine.inPeak.store(blkPeak, std::memory_order_relaxed);

            const uint64_t w = g_engine.writeIdx.load(std::memory_order_relaxed);
            const uint64_t r = g_engine.readIdx.load(std::memory_order_acquire);
            const uint64_t queued = (w >= r) ? (w - r) : 0u;
            const size_t freeSpace = (queued < kRingSamples)
                                         ? static_cast<size_t>((kRingSamples - queued) & ~uint64_t{1u})
                                         : 0u;

            const size_t toWrite = std::min(alignedCount, freeSpace);
            if (toWrite < alignedCount)
            {
                g_engine.droppedFrames.fetch_add((alignedCount - toWrite) / 2u, std::memory_order_relaxed);
            }
            if (toWrite == 0u)
                return;

            const size_t writeStart = static_cast<size_t>(w & kRingMask);
            const size_t firstChunk = std::min(toWrite, kRingSamples - writeStart);
            std::memcpy(g_engine.ring.data() + writeStart, samples.data(), firstChunk * sizeof(int16_t));
            if (toWrite > firstChunk)
            {
                std::memcpy(g_engine.ring.data(), samples.data() + firstChunk,
                            (toWrite - firstChunk) * sizeof(int16_t));
            }
            g_engine.writeIdx.store(w + toWrite, std::memory_order_release);
        }

        void resetRing() noexcept
        {
            g_engine.resetGen.fetch_add(1u, std::memory_order_acq_rel);
        }

        void pullFloatBlock(float *dstInterleaved, size_t frames) noexcept
        {
            if (frames == 0u)
                return;

            const float vol = g_engine.masterVolume.load(std::memory_order_relaxed);
            const float scale = kInvInt16 * vol;

            uint64_t r = g_engine.readIdx.load(std::memory_order_relaxed);
            const uint64_t w = g_engine.writeIdx.load(std::memory_order_acquire);
            const uint32_t curReset = g_engine.resetGen.load(std::memory_order_acquire);
            if (curReset != g_engine.seenResetGen)
            {
                g_engine.seenResetGen = curReset;
                r = w;
                g_engine.readIdx.store(r, std::memory_order_release);
                g_engine.primed = false;
                g_engine.fadePos = 0;
                g_engine.gapRemaining = 0;
                g_engine.lastOutput = {0.0f, 0.0f};
                g_engine.fadeSource = {0.0f, 0.0f};
                g_engine.gapSource = {0.0f, 0.0f};
                g_engine.f0 = {0.0f, 0.0f};
                g_engine.f1 = {0.0f, 0.0f};
                g_engine.f2 = {0.0f, 0.0f};
                g_engine.f3 = {0.0f, 0.0f};
                g_engine.frac16 = 0u;
                g_engine.lastObservedWriteIdx = w;
                g_engine.blocksSincePush = 0u;
                g_engine.inRate1 = 1.0f;
                g_engine.inRate = 1.0f;
                g_engine.smoothQ = kTargetSamples;
                g_engine.smoothRate = 1.0f;
                g_engine.ratePermille.store(1000u, std::memory_order_relaxed);
                g_engine.ovPtr = nullptr;
                g_engine.ovLen = 0u;
                g_engine.ovPos48 = 0u;
                g_engine.ovLast = 0.0f;
                g_engine.ovFadeRem = 0;
            }

            const uint64_t pushedSamples = (w >= g_engine.lastObservedWriteIdx)
                                               ? (w - g_engine.lastObservedWriteIdx)
                                               : 0u;
            g_engine.lastObservedWriteIdx = w;
            const uint64_t pushedFrames = pushedSamples >> 1u;

            // Pick up any newly triggered 24 kHz overlay voice without blocking prio-150 mixer thread.
            const uint32_t ovSeq1 = g_engine.ovSeq.load(std::memory_order_acquire);
            if (ovSeq1 != g_engine.ovSeenSeq && (ovSeq1 & 1u) == 0u)
            {
                const int16_t *p = g_engine.ovPendPtr;
                const uint32_t n = g_engine.ovPendLen;
                const float g = g_engine.ovPendGain;
                std::atomic_thread_fence(std::memory_order_acquire);
                if (g_engine.ovSeq.load(std::memory_order_relaxed) == ovSeq1)
                {
                    g_engine.ovSeenSeq = ovSeq1;
                    g_engine.ovPtr = p;
                    g_engine.ovLen = n;
                    g_engine.ovPos48 = 0u;
                    g_engine.ovGain = g;
                    g_engine.ovFadeSrc = g_engine.ovLast;
                    g_engine.ovFadeRem = 128; // ~2.7 ms smooth anti-click crossfade
                }
            }

            size_t queued = (w >= r) ? static_cast<size_t>(std::min<uint64_t>(w - r, kRingSamples)) : 0u;
            auto popStereo = [&]() noexcept -> std::array<float, 2> {
                const size_t pos = static_cast<size_t>(r & kRingMask);
                std::array<float, 2> s{
                    static_cast<float>(g_engine.ring[pos]) * kInvInt16,
                    static_cast<float>(g_engine.ring[(pos + 1u) & kRingMask]) * kInvInt16
                };
                r += 2u;
                queued -= 2u;
                return s;
            };

            const size_t primeThreshold = g_engine.everPrimed ? kReprimeSamples : kPrimeSamples;
            if (!g_engine.primed && queued >= std::max<size_t>(primeThreshold, 8u))
            {
                g_engine.primed = true;
                g_engine.everPrimed = true;
                g_engine.fadePos = 0;
                g_engine.fadeSource = g_engine.lastOutput;
                g_engine.f1 = popStereo();
                g_engine.f2 = popStereo();
                g_engine.f3 = popStereo();
                g_engine.f0 = g_engine.f1;
                g_engine.frac16 = 0u;
                g_engine.smoothQ = static_cast<float>(queued);
                g_engine.blocksSincePush = 0u;
            }

            // Hard latency ceiling (256 ms -> 106.7 ms) with 4 ms anti-click float crossfade.
            // Prevents transient loading or catch-up bursts from leaving SFX/dialogue behind video.
            if (g_engine.primed && queued > kLatencyTrimTrigger)
            {
                const size_t skip = (queued - kLatencyTrimTarget) & ~size_t{1u};
                r += skip;
                queued -= skip;
                g_engine.fadePos = 0;
                g_engine.fadeSource = g_engine.lastOutput;
                g_engine.f1 = popStereo();
                g_engine.f2 = popStereo();
                g_engine.f3 = popStereo();
                g_engine.f0 = g_engine.f1;
                g_engine.frac16 = 0u;
                g_engine.smoothQ = static_cast<float>(queued);
                g_engine.latencyTrims.fetch_add(1u, std::memory_order_relaxed);
            }

            // Mix helper for P2 24 kHz mono Cat Fighter voice overlay.
            auto pullOverlaySample = [&]() noexcept -> float {
                float ov = 0.0f;
                if (g_engine.ovPtr && g_engine.ovLen > 0u)
                {
                    const uint32_t idx = g_engine.ovPos48 >> 1u;
                    if (idx < g_engine.ovLen)
                    {
                        const float a = static_cast<float>(g_engine.ovPtr[idx]);
                        const float b = (idx + 1u < g_engine.ovLen) ? static_cast<float>(g_engine.ovPtr[idx + 1u]) : 0.0f;
                        const float s24 = ((g_engine.ovPos48 & 1u) != 0u) ? (0.5f * (a + b)) : a;
                        ov = s24 * g_engine.ovGain * scale;
                        ++g_engine.ovPos48;
                    }
                    else
                    {
                        g_engine.ovPtr = nullptr;
                        g_engine.ovLen = 0u;
                    }
                }
                if (g_engine.ovFadeRem > 0)
                {
                    const float t = static_cast<float>(g_engine.ovFadeRem) * (1.0f / 128.0f);
                    ov = ov * (1.0f - t) + g_engine.ovFadeSrc * t;
                    --g_engine.ovFadeRem;
                }
                g_engine.ovLast = ov;
                return ov;
            };

            // Pass 60: Strictly monotonic forward-only Dynamic Rate Control (DRC) + 4-point Hermite
            // float resampling (fixes Pass 57 int32_t resampler overflow, 32 ms < 40 ms reprime trap,
            // NTSC 59.94 vs 60 Hz crystal drift, and -2% slowdown floor underrun cutouts).
            uint32_t step16 = 65536u;
            if (g_engine.primed)
            {
                if (pushedFrames > 0u)
                    g_engine.blocksSincePush = 0u;
                else
                    ++g_engine.blocksSincePush;

                // Only adapt playback rate while SPU2 is actively submitting audio. During genuine
                // >42.7 ms load/disc stalls, hold smoothRate steady to prevent downward pitch droop
                // and let queuedMs() drain honestly for IOP rescue / clean 4 ms fade-out.
                if (g_engine.blocksSincePush < 8u)
                {
                    const float instIn = static_cast<float>(std::min<uint64_t>(pushedFrames, 4096u)) /
                                         static_cast<float>(frames);
                    g_engine.inRate1 += (instIn - g_engine.inRate1) * (1.0f / 40.0f);
                    g_engine.inRate  += (g_engine.inRate1 - g_engine.inRate) * (1.0f / 40.0f);
                    const float inRateClamped = std::clamp(g_engine.inRate, kMinStepRatio, 1.02f);

                    const float qFloat = static_cast<float>(queued);
                    g_engine.smoothQ += (qFloat - g_engine.smoothQ) * (1.0f / 32.0f);
                    const float qErr = std::clamp((g_engine.smoothQ - kTargetSamples) / kTargetSamples, -1.0f, 1.5f);

                    float bufCorr = 0.05f * qErr;
                    float rateAlpha = 1.0f / 40.0f;
                    if (qFloat < kLowGuardSamples)
                    {
                        const float lowFrac = (kLowGuardSamples - qFloat) / kLowGuardSamples;
                        bufCorr -= 0.35f * lowFrac;
                        rateAlpha = 1.0f / 8.0f;
                    }
                    else if (qFloat > kHighGuardSamples)
                    {
                        const float hiFrac = std::min(1.0f, (qFloat - kHighGuardSamples) /
                                                            (static_cast<float>(kLatencyTrimTrigger) - kHighGuardSamples));
                        bufCorr += 0.12f * hiFrac;
                        rateAlpha = 1.0f / 16.0f;
                    }

                    const float desired = std::clamp(inRateClamped + bufCorr, kMinStepRatio, kMaxStepRatio);
                    g_engine.smoothRate += (desired - g_engine.smoothRate) * rateAlpha;
                }

                step16 = static_cast<uint32_t>(g_engine.smoothRate * 65536.0f + 0.5f);
                g_engine.ratePermille.store(static_cast<uint32_t>(g_engine.smoothRate * 1000.0f + 0.5f),
                                            std::memory_order_relaxed);
            }

            float blkOutPeak = 0.0f;
            uint32_t blkZc = 0u;
            float prevL = g_engine.prevOutL;
            for (size_t f = 0u; f < frames; ++f)
            {
                if (g_engine.primed)
                {
                    g_engine.fadePos = std::min(g_engine.fadePos + 1, kFadeFrames);
                    const int32_t fade = g_engine.fadePos;
                    const float t = static_cast<float>(g_engine.frac16) * kInv65536;
                    const float alpha = static_cast<float>(fade) * kInvFadeFrames;
                    for (size_t ch = 0u; ch < 2u; ++ch)
                    {
                        const float y0 = g_engine.f0[ch];
                        const float y1 = g_engine.f1[ch];
                        const float y2 = g_engine.f2[ch];
                        const float y3 = g_engine.f3[ch];
                        const float c0 = y1;
                        const float c1 = 0.5f * (y2 - y0);
                        const float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
                        const float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
                        float sample = std::clamp(((c3 * t + c2) * t + c1) * t + c0, -1.0f, 1.0f);
                        if (fade < kFadeFrames)
                        {
                            sample = g_engine.fadeSource[ch] + (sample - g_engine.fadeSource[ch]) * alpha;
                        }
                        g_engine.lastOutput[ch] = sample;
                    }

                    g_engine.frac16 += step16;
                    while (g_engine.frac16 >= 65536u)
                    {
                        g_engine.frac16 -= 65536u;
                        g_engine.f0 = g_engine.f1;
                        g_engine.f1 = g_engine.f2;
                        g_engine.f2 = g_engine.f3;
                        if (queued >= 2u)
                        {
                            g_engine.f3 = popStereo();
                        }
                        else
                        {
                            g_engine.primed = false;
                            g_engine.underruns.fetch_add(1u, std::memory_order_relaxed);
                            g_engine.gapRemaining = kFadeFrames;
                            g_engine.gapSource = g_engine.lastOutput;
                            g_engine.frac16 = 0u;
                            break;
                        }
                    }
                }
                else
                {
                    g_engine.gapRemaining = std::max(g_engine.gapRemaining - 1, 0);
                    const float gScale = static_cast<float>(g_engine.gapRemaining) * kInvFadeFrames;
                    g_engine.lastOutput[0] = g_engine.gapSource[0] * gScale;
                    g_engine.lastOutput[1] = g_engine.gapSource[1] * gScale;
                }

                const float ov = g_engine.primed ? pullOverlaySample() : (g_engine.ovLast *= 0.96f);
                const float outL = std::clamp(g_engine.lastOutput[0] * vol + ov, -1.0f, 1.0f);
                const float outR = std::clamp(g_engine.lastOutput[1] * vol + ov, -1.0f, 1.0f);
                dstInterleaved[f * 2u + 0u] = outL;
                dstInterleaved[f * 2u + 1u] = outR;
                const float aL = outL < 0.0f ? -outL : outL;
                const float aR = outR < 0.0f ? -outR : outR;
                const float aMax = (aL > aR) ? aL : aR;
                if (aMax > blkOutPeak)
                    blkOutPeak = aMax;
                if (prevL <= 0.0f && outL > 0.0f)
                    ++blkZc;
                prevL = outL;
            }
            g_engine.prevOutL = prevL;
            const uint32_t pkPm = static_cast<uint32_t>(blkOutPeak * 1000.0f + 0.5f);
            if (pkPm > g_engine.outPeakPermille.load(std::memory_order_relaxed))
                g_engine.outPeakPermille.store(pkPm, std::memory_order_relaxed);
            if (blkZc > 0u)
                g_engine.outZeroCrossings.fetch_add(blkZc, std::memory_order_relaxed);
            g_engine.readIdx.store(r, std::memory_order_release);
        }

#if defined(__PS3__) || defined(__PPU__)
        float *audioBlockPtr(uint32_t blockIdx) noexcept
        {
            return reinterpret_cast<float *>(static_cast<uintptr_t>(g_engine.config.audioDataStart)) +
                   static_cast<size_t>(blockIdx) * 2u * AUDIO_BLOCK_SAMPLES;
        }

        void audioMixerThread(void *)
        {
            const uint32_t numBlocks = static_cast<uint32_t>(g_engine.config.numBlocks);
            // CRITICAL: PSL1GHT audioPortConfig::readIndex points to a 64-bit big-endian
            // block counter in shared audio memory (verified against Salsa64/audio_out.c).
            const volatile uint64_t *hwReadIdx =
                reinterpret_cast<const volatile uint64_t *>(static_cast<uintptr_t>(g_engine.config.readIndex));

            const uint32_t initMod = static_cast<uint32_t>((*hwReadIdx) % numBlocks);
            uint32_t lastMod = initMod;
            uint64_t readAbs = initMod;
            uint64_t nextWrite = readAbs + 1u;

            while (!g_engine.quit.load(std::memory_order_acquire))
            {
                sys_event_t ev{};
                // 50 ms timeout guarantees responsive shutdown even if audio events pause.
                sysEventQueueReceive(g_engine.eventQueue, &ev, 50000);
                if (g_engine.quit.load(std::memory_order_acquire))
                    break;

                const uint32_t curMod = static_cast<uint32_t>((*hwReadIdx) % numBlocks);
                readAbs += (curMod + numBlocks - lastMod) % numBlocks;
                lastMod = curMod;

                if (nextWrite <= readAbs)
                {
                    nextWrite = readAbs + 1u;
                }

                while (nextWrite <= readAbs + kLeadBlocks)
                {
                    const uint32_t blockIdx = static_cast<uint32_t>(nextWrite % numBlocks);
                    pullFloatBlock(audioBlockPtr(blockIdx), AUDIO_BLOCK_SAMPLES);
                    ++nextWrite;
                    g_engine.playedBlocks.fetch_add(1u, std::memory_order_relaxed);
                }
            }

            sysThreadExit(0);
        }
#endif
    } // namespace

    bool init() noexcept
    {
        std::lock_guard<std::mutex> lock(g_lifecycleMutex);
        if (g_engine.initialized.load(std::memory_order_acquire))
            return true;

        if (const char *mute = std::getenv("PS2X_AUDIO_MUTE"); mute && *mute && *mute != '0')
            g_engine.masterVolume.store(0.0f, std::memory_order_relaxed);

#if defined(__PS3__) || defined(__PPU__)
        if (audioInit() != 0)
            return false;

        audioPortParam param{};
        param.numChannels = AUDIO_PORT_2CH;
        param.numBlocks = kAudioBlocks;
        param.attrib = AUDIO_PORT_INITLEVEL;
        param.level = 1.0f;

        if (audioPortOpen(&param, &g_engine.portNum) != 0 ||
            audioGetPortConfig(g_engine.portNum, &g_engine.config) != 0)
        {
            audioQuit();
            return false;
        }

        if (audioCreateNotifyEventQueue(&g_engine.eventQueue, &g_engine.queueKey) != 0 ||
            audioSetNotifyEventQueue(g_engine.queueKey) != 0)
        {
            audioPortClose(g_engine.portNum);
            audioQuit();
            return false;
        }

        sysEventQueueDrain(g_engine.eventQueue);
        std::memset(audioBlockPtr(0u), 0,
                    static_cast<size_t>(g_engine.config.numBlocks) * 2u * AUDIO_BLOCK_SAMPLES * sizeof(float));

        g_engine.quit.store(false, std::memory_order_release);
        if (audioPortStart(g_engine.portNum) != 0 ||
            sysThreadCreate(&g_engine.thread, audioMixerThread, nullptr,
                            150, 0x10000, THREAD_JOINABLE,
                            const_cast<char *>("gh_ps3_audio")) != 0)
        {
            audioPortStop(g_engine.portNum);
            audioRemoveNotifyEventQueue(g_engine.queueKey);
            audioPortClose(g_engine.portNum);
            sysEventQueueDestroy(g_engine.eventQueue, 0);
            audioQuit();
            return false;
        }
        g_engine.threadRunning = true;
        if (godhand::ps3::ttyLog)
        {
            godhand::ps3::ttyLog(
                "[GH-AUDIO] port=%u ch=%llu blk=%llu portSize=%u data=0x%08X readIdx=0x%08X",
                static_cast<unsigned int>(g_engine.portNum),
                static_cast<unsigned long long>(g_engine.config.channelCount),
                static_cast<unsigned long long>(g_engine.config.numBlocks),
                static_cast<unsigned int>(g_engine.config.portSize),
                static_cast<unsigned int>(g_engine.config.audioDataStart),
                static_cast<unsigned int>(g_engine.config.readIndex));
        }
#endif
        g_engine.initialized.store(true, std::memory_order_release);
        return true;
    }

    void shutdown() noexcept
    {
        std::lock_guard<std::mutex> lock(g_lifecycleMutex);
        if (!g_engine.initialized.exchange(false, std::memory_order_acq_rel))
            return;

        g_engine.quit.store(true, std::memory_order_release);
#if defined(__PS3__) || defined(__PPU__)
        if (g_engine.threadRunning)
        {
            u64 retval = 0;
            sysThreadJoin(g_engine.thread, &retval);
            g_engine.threadRunning = false;
        }
        audioPortStop(g_engine.portNum);
        audioRemoveNotifyEventQueue(g_engine.queueKey);
        audioPortClose(g_engine.portNum);
        sysEventQueueDestroy(g_engine.eventQueue, 0);
        audioQuit();
#endif
        resetRing();
        g_engine.readIdx.store(g_engine.writeIdx.load(std::memory_order_acquire), std::memory_order_release);
    }

    bool isReady() noexcept
    {
        return g_engine.initialized.load(std::memory_order_acquire);
    }

    uint32_t queuedMs() noexcept
    {
        if (!g_engine.initialized.load(std::memory_order_acquire))
            return 0u;
        const uint64_t w = g_engine.writeIdx.load(std::memory_order_acquire);
        const uint64_t r = g_engine.readIdx.load(std::memory_order_acquire);
        const uint64_t q = (w > r) ? std::min<uint64_t>(w - r, kRingSamples) : 0u;
        return static_cast<uint32_t>((q * 1000u) / 96000u);
    }

    void setMasterVolume(float volume) noexcept
    {
        g_engine.masterVolume.store(std::clamp(volume, 0.0f, 1.0f), std::memory_order_relaxed);
    }

    void playOverlayMono24k(const int16_t *pcm, uint32_t numSamples, float gain) noexcept
    {
        const uint32_t s = g_engine.ovSeq.load(std::memory_order_relaxed);
        g_engine.ovSeq.store((s + 1u) | 1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        g_engine.ovPendPtr = (pcm && numSamples > 0u) ? pcm : nullptr;
        g_engine.ovPendLen = (pcm && numSamples > 0u) ? numSamples : 0u;
        g_engine.ovPendGain = std::clamp(gain, 0.0f, 1.5f);
        g_engine.ovSeq.store(((s + 1u) | 1u) + 1u, std::memory_order_release);
    }

    void stopOverlay() noexcept
    {
        playOverlayMono24k(nullptr, 0u, 0.0f);
    }

    Stats getStats() noexcept
    {
        Stats s{};
        s.submittedFrames = g_engine.submittedFrames.load(std::memory_order_relaxed);
        s.playedBlocks = g_engine.playedBlocks.load(std::memory_order_relaxed);
        s.underruns = g_engine.underruns.load(std::memory_order_relaxed);
        s.droppedFrames = g_engine.droppedFrames.load(std::memory_order_relaxed);
        s.latencyTrims = g_engine.latencyTrims.load(std::memory_order_relaxed);
        s.queuedMs = queuedMs();
        s.ratePermille = g_engine.ratePermille.load(std::memory_order_relaxed);
        s.inPeak = g_engine.inPeak.exchange(0u, std::memory_order_relaxed);
        s.outPeakPermille = g_engine.outPeakPermille.exchange(0u, std::memory_order_relaxed);
        s.outZeroCrossings = g_engine.outZeroCrossings.exchange(0u, std::memory_order_relaxed);
        s.open = g_engine.initialized.load(std::memory_order_acquire);
        return s;
    }
} // namespace ps3::audio

// =============================================================================
// PS2AudioBackend implementation for PS3 (replaces raylib ps2_audio.cpp)
// =============================================================================

struct PS2AudioBackend::Impl
{
    uint64_t dummy = 0u;
};

PS2AudioBackend::PS2AudioBackend() : m_impl(std::make_unique<Impl>()) {}

PS2AudioBackend::~PS2AudioBackend()
{
    stopAll();
    setAudioReady(false);
}

void PS2AudioBackend::setAudioReady(bool ready)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (ready == m_audioReady)
        return;
    m_audioReady = ready;
    if (ready)
    {
        (void)ps3::audio::init();
    }
    else
    {
        ps3::audio::resetRing();
    }
}

void PS2AudioBackend::submitPcm(std::span<const int16_t> samples)
{
    if (!m_audioReady)
        return;
    ps3::audio::pushPcmSamples(samples);
}

void PS2AudioBackend::resetPcm()
{
    ps3::audio::resetRing();
}

void PS2AudioBackend::onVagTransfer(const uint8_t *rdram, uint32_t srcAddr, uint32_t sizeBytes)
{
    if (!rdram || sizeBytes < 16u)
        return;
    const uint32_t offset = srcAddr & PS2_RAM_MASK;
    if (offset >= PS2_RAM_SIZE)
        return;
    const uint32_t clamped = std::min(sizeBytes, PS2_RAM_SIZE - offset);
    onVagTransferFromBuffer(rdram + offset, clamped, srcAddr);
}

void PS2AudioBackend::onVagTransferFromBuffer(const uint8_t *data, uint32_t sizeBytes, uint32_t keyAddr)
{
    if (!data || sizeBytes < 16u)
        return;
    DecodedSample sample{};
    if (!ps2_vag::decode(data, sizeBytes, sample.pcm, sample.sampleRate) || sample.pcm.empty())
        return;
    std::lock_guard<std::mutex> lock(m_mutex);
    m_mostRecentSampleKey = keyAddr;
    m_sampleBank[keyAddr] = std::move(sample);
}

void PS2AudioBackend::onSoundCommand(uint32_t, uint32_t, const uint8_t *, uint32_t, uint8_t *, uint32_t)
{
    // God Hand audio runs natively through ps2xIOP's SPU2 -> submitPcm().
}

void PS2AudioBackend::play(uint32_t sampleAddr, float pitch, float volume, uint32_t)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_sampleBank.find(sampleAddr);
    if (it != m_sampleBank.end())
        playDecodedSample(sampleAddr, it->second, pitch, volume, false);
}

void PS2AudioBackend::stop(uint32_t) {}

void PS2AudioBackend::stopAll()
{
    ps3::audio::resetRing();
}

void PS2AudioBackend::playDecodedSample(uint32_t, DecodedSample &sample, float, float volume, bool)
{
    if (!m_audioReady || sample.pcm.empty())
        return;
    // Interleave mono VAG fallback into stereo PCM for PS3 libaudio ring.
    const float clampedVol = std::clamp(volume, 0.0f, 1.0f);
    std::vector<int16_t> stereo(sample.pcm.size() * 2u);
    for (size_t i = 0u; i < sample.pcm.size(); ++i)
    {
        const int16_t s = static_cast<int16_t>(static_cast<float>(sample.pcm[i]) * clampedVol);
        stereo[i * 2u + 0u] = s;
        stereo[i * 2u + 1u] = s;
    }
    ps3::audio::pushPcmSamples(stereo);
}

void PS2AudioBackend::pruneFinishedSounds() {}
