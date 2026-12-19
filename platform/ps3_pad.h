#pragma once

#include "ps2x/iop/iop_pad.h"

#include <cstdint>

namespace ps3::pad
{
    constexpr uint32_t kMaxPorts = 2u;

    // Initializes PSL1GHT ioPad (idempotent). Returns true on success.
    bool init() noexcept;
    void shutdown() noexcept;

    // Polls DualShock 3 / Sixaxis controllers via ioPadGetInfo2 + ioPadGetData.
    // Preserves cached padData when ioPadGetData reports len == 0 (no change).
    void poll() noexcept;

    // Returns current active-high PS2 DualShock 2 state for port 0 or 1.
    [[nodiscard]] ps2x::iop::PadInputState state(uint32_t port) noexcept;

    // Drives DualShock 3 vibration actuators (small: 0/1, large: 0..255).
    void setVibration(uint32_t port, uint8_t smallMotor, uint8_t largeMotor) noexcept;

    [[nodiscard]] bool isConnected(uint32_t port) noexcept;
} // namespace ps3::pad
