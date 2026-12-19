#pragma once

#include <cstdint>

namespace ps3::audio
{
    struct Stats
    {
        uint64_t submittedFrames = 0u;
        uint64_t playedBlocks = 0u;
        uint64_t underruns = 0u;
        uint64_t droppedFrames = 0u;
        uint64_t latencyTrims = 0u;
        uint32_t queuedMs = 0u;
        uint32_t ratePermille = 1000u;
        uint32_t inPeak = 0u;
        uint32_t outPeakPermille = 0u;
        uint32_t outZeroCrossings = 0u;
        bool open = false;
    };

    bool init() noexcept;
    void shutdown() noexcept;
    bool isReady() noexcept;
    uint32_t queuedMs() noexcept;
    void setMasterVolume(float volume) noexcept;
    // Lock-free monophonic 24 kHz signed 16-bit native-endian mono overlay voice (lifetime-stable pointer).
    void playOverlayMono24k(const int16_t *pcm, uint32_t numSamples, float gain = 0.85f) noexcept;
    void stopOverlay() noexcept;
    Stats getStats() noexcept;
} // namespace ps3::audio
