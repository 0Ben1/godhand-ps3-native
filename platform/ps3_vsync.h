#pragma once

#include <cstdint>

namespace ps3::vsync
{
    // Installs RSX VBlank handler and calibrates Cell PPU timebase frequency.
    // Call after RSX context initialization (idempotent).
    void init(bool installGcmVBlankHandler = true) noexcept;
    void shutdown() noexcept;

    // Can also be called directly by GSBackendRSX on each gcmSetFlip completion
    // if RSX owns its own flip/vblank handler.
    void recordVBlank() noexcept;
    void recordFlip() noexcept;

    // High-resolution PPU timebase (mftb) converted to nanoseconds.
    [[nodiscard]] uint64_t monotonicNs() noexcept;
    [[nodiscard]] uint64_t timebaseFreq() noexcept;

    // Ultra-fast inline Cell PPU timebase tick counter (single `mftb` instruction:
    // zero function call, zero atomic acquire barrier, zero 128-bit multiply).
    [[nodiscard]] static inline uint64_t fastTicks() noexcept
    {
#if defined(__PS3__) || defined(__PPU__) || defined(__lv2ppu__)
        uint64_t tb = 0u;
        __asm__ __volatile__("mftb %0" : "=r"(tb));
        return tb;
#else
        return monotonicNs();
#endif
    }

    // Convert raw fastTicks() delta/accumulated tick count to nanoseconds.
    [[nodiscard]] uint64_t ticksToNs(uint64_t ticks) noexcept;

    [[nodiscard]] uint64_t vblankCount() noexcept;
    [[nodiscard]] uint64_t flipCount() noexcept;
    [[nodiscard]] uint64_t measuredPeriodNs() noexcept;

    // PPU-side sleep-paced wait for next VBlank (never spins the RSX FIFO).
    void waitNextVBlank(uint32_t timeoutUs = 20000u) noexcept;
    void sleepUs(uint32_t usec) noexcept;
} // namespace ps3::vsync
