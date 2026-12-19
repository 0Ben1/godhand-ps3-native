#include "ps3_pad.h"
#include "ps3_coop.h"
#include "ps3_godhand_hooks.h"
#include "ps3_sixty_fps_decl.h"
#include "ps3_vsync.h"
#include "ps2_host_input.h"
#include "runtime/ps2_input_options.h"

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(__PS3__) || defined(__PPU__)
#include <io/pad.h>
#endif

namespace ps3::pad
{
    namespace
    {
        struct PortCache
        {
            bool connected = false;
            bool pressModeRequested = false;
            ps2x::iop::PadInputState state{};
            uint8_t lastSmallMotor = 0u;
            uint8_t lastLargeMotor = 0u;
        };

        std::mutex g_padMutex;
        std::array<PortCache, kMaxPorts> g_ports{};
        std::atomic<bool> g_initialized{false};
        std::atomic<bool> g_blocked{false};
        std::atomic<bool> g_overlayOpen{false};
        const std::atomic<uint64_t> *g_fieldCounter = nullptr;

        // The script is read once during init only when the opt-in file exists.
        constexpr const char *kAutotestScriptPath = "/dev_hdd0/game/GHPORT001/USRDIR/.autotest_script";
        struct AutotestFrame
        {
            uint64_t startMs = 0u;
            uint64_t endMs = 0u;
            uint32_t port = 0u;
            ps2x::iop::PadInputState state{};
        };
        std::vector<AutotestFrame> g_autotestFrames;
        bool g_autotestEnabled = false;
        uint64_t g_autotestStartNs = 0u;
        bool g_l3r3ComboDown = false;
        uint64_t g_l3r3CooldownUntilNs = 0u;
        uint64_t g_l3r3MaskUntilNs = 0u;

        ps2x::iop::PadInputState neutralState(bool connected) noexcept
        {
            ps2x::iop::PadInputState s{};
            s.connected = connected;
            s.buttons = 0u;
            s.rightX = 0x80u;
            s.rightY = 0x80u;
            s.leftX = 0x80u;
            s.leftY = 0x80u;
            s.pressure.fill(0u);
            return s;
        }

        bool parseAutotestButton(const char *name, uint16_t &button) noexcept
        {
            using namespace ps2x::iop;
            if (std::strcmp(name, "START") == 0) button = PadButton::Start;
            else if (std::strcmp(name, "SELECT") == 0) button = PadButton::Select;
            else if (std::strcmp(name, "CROSS") == 0) button = PadButton::Cross;
            else if (std::strcmp(name, "SQUARE") == 0) button = PadButton::Square;
            else if (std::strcmp(name, "TRIANGLE") == 0) button = PadButton::Triangle;
            else if (std::strcmp(name, "CIRCLE") == 0) button = PadButton::Circle;
            else if (std::strcmp(name, "UP") == 0) button = PadButton::Up;
            else if (std::strcmp(name, "DOWN") == 0) button = PadButton::Down;
            else if (std::strcmp(name, "LEFT") == 0) button = PadButton::Left;
            else if (std::strcmp(name, "RIGHT") == 0) button = PadButton::Right;
            else if (std::strcmp(name, "L1") == 0) button = PadButton::L1;
            else if (std::strcmp(name, "R1") == 0) button = PadButton::R1;
            else if (std::strcmp(name, "L2") == 0) button = PadButton::L2;
            else if (std::strcmp(name, "R2") == 0) button = PadButton::R2;
            else if (std::strcmp(name, "L3") == 0) button = PadButton::L3;
            else if (std::strcmp(name, "R3") == 0) button = PadButton::R3;
            else return false;
            return true;
        }

        bool parseAutotestLine(char *line, AutotestFrame &frame) noexcept
        {
            unsigned long long startMs = 0u, endMs = 0u;
            unsigned int port = 0u;
            char buttons[160]{};
            char lx[24]{}, ly[24]{}, rx[24]{}, ry[24]{};
            char extra = '\0';
            if (std::sscanf(line, " %llu %llu %u %159s %23s %23s %23s %23s %c",
                            &startMs, &endMs, &port, buttons, lx, ly, rx, ry, &extra) != 8 ||
                startMs >= endMs || port > 1u)
                return false;

            frame = AutotestFrame{};
            frame.startMs = static_cast<uint64_t>(startMs);
            frame.endMs = static_cast<uint64_t>(endMs);
            frame.port = port;
            frame.state = neutralState(true);

            if (std::strcmp(buttons, "NONE") != 0)
            {
                char *token = buttons;
                while (*token != '\0')
                {
                    char *comma = std::strchr(token, ',');
                    if (comma != nullptr)
                        *comma = '\0';
                    uint16_t mask = 0u;
                    if (!parseAutotestButton(token, mask))
                        return false;
                    frame.state.buttons |= mask;
                    if (comma == nullptr)
                        break;
                    token = comma + 1;
                }
            }

            auto parseStick = [](const char *text, uint8_t &value) noexcept {
                char *end = nullptr;
                const unsigned long parsed = std::strtoul(text, &end, 0);
                if (end == text || *end != '\0' || parsed > 255ul)
                    return false;
                value = static_cast<uint8_t>(parsed);
                return true;
            };
            if (!parseStick(lx, frame.state.leftX) || !parseStick(ly, frame.state.leftY) ||
                !parseStick(rx, frame.state.rightX) || !parseStick(ry, frame.state.rightY))
                return false;

            const uint16_t pressureButtons[] = {
                ps2x::iop::PadButton::Right, ps2x::iop::PadButton::Left,
                ps2x::iop::PadButton::Up, ps2x::iop::PadButton::Down,
                ps2x::iop::PadButton::Triangle, ps2x::iop::PadButton::Circle,
                ps2x::iop::PadButton::Cross, ps2x::iop::PadButton::Square,
                ps2x::iop::PadButton::L1, ps2x::iop::PadButton::R1,
                ps2x::iop::PadButton::L2, ps2x::iop::PadButton::R2};
            for (size_t i = 0u; i < std::size(pressureButtons); ++i)
                if ((frame.state.buttons & pressureButtons[i]) != 0u)
                    frame.state.pressure[i] = 0xFFu;
            return true;
        }

        bool loadAutotestScript() noexcept
        {
            std::FILE *fp = std::fopen(kAutotestScriptPath, "rb");
            if (fp == nullptr)
                return false;
            char line[512];
            while (std::fgets(line, sizeof(line), fp) != nullptr)
            {
                char *cursor = line;
                while (*cursor == ' ' || *cursor == '\t')
                    ++cursor;
                if (*cursor == '\0' || *cursor == '\r' || *cursor == '\n' || *cursor == '#')
                    continue;
                AutotestFrame frame{};
                if (parseAutotestLine(cursor, frame))
                    g_autotestFrames.push_back(frame);
                else
                    godhand::ps3::ttyLog("[GH-PS3] AUTOTEST: ignored malformed .autotest_script line");
            }
            std::fclose(fp);
            return !g_autotestFrames.empty();
        }

        void updateToggleFromState(ps2x::iop::PadInputState &state) noexcept
        {
            const bool l3Down = (state.buttons & ps2x::iop::PadButton::L3) != 0u;
            const bool r3Down = (state.buttons & ps2x::iop::PadButton::R3) != 0u;
            const bool comboDown = l3Down && r3Down;
            const uint64_t nowNs = ps3::vsync::monotonicNs();
            if (comboDown && !g_l3r3ComboDown && nowNs >= g_l3r3CooldownUntilNs)
            {
                ps3_sixty_fps_toggle();
                g_l3r3CooldownUntilNs = nowNs + 450000000ull;
                g_l3r3MaskUntilNs = nowNs + 200000000ull;
            }
            if (comboDown)
                g_l3r3ComboDown = true;
            else if (!l3Down && !r3Down)
                g_l3r3ComboDown = false;
            if (comboDown || nowNs < g_l3r3MaskUntilNs)
                state.buttons &= static_cast<uint16_t>(~(ps2x::iop::PadButton::L3 | ps2x::iop::PadButton::R3));
        }

        void applyAutotestInput() noexcept
        {
            const uint64_t nowNs = ps3::vsync::monotonicNs();
            std::lock_guard<std::mutex> lock(g_padMutex);
            if (g_autotestStartNs == 0u)
                g_autotestStartNs = nowNs;
            const uint64_t elapsedMs = nowNs >= g_autotestStartNs
                                           ? (nowNs - g_autotestStartNs) / 1000000ULL
                                           : 0ULL;
            g_ports[0].connected = true;
            g_ports[0].state = neutralState(true);
            g_ports[1].connected = true;
            g_ports[1].state = neutralState(true);
            for (const AutotestFrame &frame : g_autotestFrames)
            {
                if (elapsedMs >= frame.startMs && elapsedMs < frame.endMs)
                {
                    ps2x::iop::PadInputState &dst = g_ports[frame.port].state;
                    dst.buttons |= frame.state.buttons;
                    if (frame.state.leftX != 0x80u) dst.leftX = frame.state.leftX;
                    if (frame.state.leftY != 0x80u) dst.leftY = frame.state.leftY;
                    if (frame.state.rightX != 0x80u) dst.rightX = frame.state.rightX;
                    if (frame.state.rightY != 0x80u) dst.rightY = frame.state.rightY;
                    for (size_t i = 0u; i < dst.pressure.size(); ++i)
                        if (frame.state.pressure[i] > dst.pressure[i])
                            dst.pressure[i] = frame.state.pressure[i];
                }
            }
            updateToggleFromState(g_ports[0].state);
        }

#if defined(__PS3__) || defined(__PPU__)
        uint16_t decodeButtons(const padData &data) noexcept
        {
            // Read raw u16 words (avoid compiler-dependent bitfield layout).
            const uint16_t d1 = data.button[PAD_BUTTON_OFFSET_DIGITAL1];
            const uint16_t d2 = data.button[PAD_BUTTON_OFFSET_DIGITAL2];
            uint16_t buttons = 0u;

            if (d1 & PAD_CTRL_SELECT)   buttons |= ps2x::iop::PadButton::Select;
            if (d1 & PAD_CTRL_L3)       buttons |= ps2x::iop::PadButton::L3;
            if (d1 & PAD_CTRL_R3)       buttons |= ps2x::iop::PadButton::R3;
            if (d1 & PAD_CTRL_START)    buttons |= ps2x::iop::PadButton::Start;
            if (d1 & PAD_CTRL_UP)       buttons |= ps2x::iop::PadButton::Up;
            if (d1 & PAD_CTRL_RIGHT)    buttons |= ps2x::iop::PadButton::Right;
            if (d1 & PAD_CTRL_DOWN)     buttons |= ps2x::iop::PadButton::Down;
            if (d1 & PAD_CTRL_LEFT)     buttons |= ps2x::iop::PadButton::Left;

            if (d2 & PAD_CTRL_L2)       buttons |= ps2x::iop::PadButton::L2;
            if (d2 & PAD_CTRL_R2)       buttons |= ps2x::iop::PadButton::R2;
            if (d2 & PAD_CTRL_L1)       buttons |= ps2x::iop::PadButton::L1;
            if (d2 & PAD_CTRL_R1)       buttons |= ps2x::iop::PadButton::R1;
            if (d2 & PAD_CTRL_TRIANGLE) buttons |= ps2x::iop::PadButton::Triangle;
            if (d2 & PAD_CTRL_CIRCLE)   buttons |= ps2x::iop::PadButton::Circle;
            if (d2 & PAD_CTRL_CROSS)    buttons |= ps2x::iop::PadButton::Cross;
            if (d2 & PAD_CTRL_SQUARE)   buttons |= ps2x::iop::PadButton::Square;

            return buttons;
        }

        void applyPadData(const padData &data, bool hasPressure, ps2x::iop::PadInputState &out) noexcept
        {
            out.connected = true;
            out.buttons = decodeButtons(data);
            out.rightX = static_cast<uint8_t>(data.button[PAD_BUTTON_OFFSET_ANALOG_RIGHT_X] & 0xFFu);
            out.rightY = static_cast<uint8_t>(data.button[PAD_BUTTON_OFFSET_ANALOG_RIGHT_Y] & 0xFFu);
            out.leftX  = static_cast<uint8_t>(data.button[PAD_BUTTON_OFFSET_ANALOG_LEFT_X] & 0xFFu);
            out.leftY  = static_cast<uint8_t>(data.button[PAD_BUTTON_OFFSET_ANALOG_LEFT_Y] & 0xFFu);

            if (hasPressure && data.len >= 20)
            {
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::Right)]    = static_cast<uint8_t>(data.button[PAD_BUTTON_OFFSET_PRESS_RIGHT] & 0xFFu);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::Left)]     = static_cast<uint8_t>(data.button[PAD_BUTTON_OFFSET_PRESS_LEFT] & 0xFFu);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::Up)]       = static_cast<uint8_t>(data.button[PAD_BUTTON_OFFSET_PRESS_UP] & 0xFFu);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::Down)]     = static_cast<uint8_t>(data.button[PAD_BUTTON_OFFSET_PRESS_DOWN] & 0xFFu);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::Triangle)] = static_cast<uint8_t>(data.button[PAD_BUTTON_OFFSET_PRESS_TRIANGLE] & 0xFFu);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::Circle)]   = static_cast<uint8_t>(data.button[PAD_BUTTON_OFFSET_PRESS_CIRCLE] & 0xFFu);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::Cross)]    = static_cast<uint8_t>(data.button[PAD_BUTTON_OFFSET_PRESS_CROSS] & 0xFFu);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::Square)]   = static_cast<uint8_t>(data.button[PAD_BUTTON_OFFSET_PRESS_SQUARE] & 0xFFu);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::L1)]       = static_cast<uint8_t>(data.button[PAD_BUTTON_OFFSET_PRESS_L1] & 0xFFu);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::R1)]       = static_cast<uint8_t>(data.button[PAD_BUTTON_OFFSET_PRESS_R1] & 0xFFu);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::L2)]       = static_cast<uint8_t>(data.button[PAD_BUTTON_OFFSET_PRESS_L2] & 0xFFu);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::R2)]       = static_cast<uint8_t>(data.button[PAD_BUTTON_OFFSET_PRESS_R2] & 0xFFu);
            }
            else
            {
                auto synth = [b = out.buttons](uint16_t mask) noexcept -> uint8_t {
                    return (b & mask) ? 0xFFu : 0x00u;
                };
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::Right)]    = synth(ps2x::iop::PadButton::Right);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::Left)]     = synth(ps2x::iop::PadButton::Left);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::Up)]       = synth(ps2x::iop::PadButton::Up);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::Down)]     = synth(ps2x::iop::PadButton::Down);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::Triangle)] = synth(ps2x::iop::PadButton::Triangle);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::Circle)]   = synth(ps2x::iop::PadButton::Circle);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::Cross)]    = synth(ps2x::iop::PadButton::Cross);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::Square)]   = synth(ps2x::iop::PadButton::Square);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::L1)]       = synth(ps2x::iop::PadButton::L1);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::R1)]       = synth(ps2x::iop::PadButton::R1);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::L2)]       = synth(ps2x::iop::PadButton::L2);
                out.pressure[static_cast<size_t>(ps2x::iop::PadPressure::R2)]       = synth(ps2x::iop::PadButton::R2);
            }
        }
#endif
    } // namespace

    bool init() noexcept
    {
        if (g_initialized.load(std::memory_order_acquire))
            return true;

        std::lock_guard<std::mutex> lock(g_padMutex);
        if (g_initialized.load(std::memory_order_relaxed))
            return true;

        for (auto &port : g_ports)
        {
            port = PortCache{};
            port.state = neutralState(false);
        }

#if defined(__PS3__) || defined(__PPU__)
        const s32 ret = ioPadInit(MAX_PORT_NUM);
        if (ret != PAD_OK && static_cast<u32>(ret) != PAD_ERROR_ALREADY_INITIALIZED)
            return false;
#endif
        g_autotestEnabled = false;
        g_autotestStartNs = 0u;
        g_autotestFrames.clear();
        if (loadAutotestScript())
        {
            g_autotestEnabled = true;
            g_ports[0].connected = true;
            g_ports[0].state = neutralState(true);
            g_ports[1].connected = true;
            g_ports[1].state = neutralState(true);
            godhand::ps3::ttyLog("[GH-PS3] AUTOTEST: loaded %u frames from .autotest_script",
                                 static_cast<unsigned int>(g_autotestFrames.size()));
        }
        g_initialized.store(true, std::memory_order_release);
        return true;
    }

    void shutdown() noexcept
    {
        if (!g_initialized.exchange(false, std::memory_order_acq_rel))
            return;

        std::lock_guard<std::mutex> lock(g_padMutex);
#if defined(__PS3__) || defined(__PPU__)
        for (uint32_t port = 0u; port < kMaxPorts; ++port)
        {
            if (g_ports[port].connected)
            {
                padActParam act{};
                ioPadSetActDirect(port, &act);
            }
        }
        ioPadEnd();
#endif
        for (auto &port : g_ports)
            port = PortCache{};
        g_autotestEnabled = false;
        g_autotestStartNs = 0u;
        g_autotestFrames.clear();
    }

    void poll() noexcept
    {
        if (!g_initialized.load(std::memory_order_acquire))
            return;

        if (g_autotestEnabled)
        {
            applyAutotestInput();
            return;
        }

#if defined(__PS3__) || defined(__PPU__)
        padInfo2 info2{};
        if (ioPadGetInfo2(&info2) != PAD_OK)
            return;

        std::lock_guard<std::mutex> lock(g_padMutex);
        for (uint32_t port = 0u; port < kMaxPorts; ++port)
        {
            PortCache &cache = g_ports[port];
            const bool nowConnected = (info2.port_status[port] & 1u) != 0u;

            if (!nowConnected)
            {
                if (cache.connected)
                {
                    cache.connected = false;
                    cache.pressModeRequested = false;
                    cache.lastSmallMotor = 0u;
                    cache.lastLargeMotor = 0u;
                    cache.state = neutralState(false);
                }
                continue;
            }

            if (!cache.connected)
            {
                cache.connected = true;
                cache.state = neutralState(true);
            }

            const bool hasPressure = (info2.device_capability[port] & (1u << 1u)) != 0u;
            if (hasPressure && !cache.pressModeRequested)
            {
                ioPadSetPressMode(port, PAD_PRESS_MODE_ON);
                cache.pressModeRequested = true;
            }

            padData data{};
            const s32 ret = ioPadGetData(port, &data);
            // CRITICAL PSL1GHT quirk: ioPadGetData zero-fills data with len==0 when input
            // did not change since last poll. Keep cached state when len == 0.
            if (ret == PAD_OK && data.len > 0)
            {
                applyPadData(data, hasPressure, cache.state);
                if (port == 0u)
                    updateToggleFromState(cache.state);
            }
        }
#endif
    }

    ps2x::iop::PadInputState state(uint32_t port) noexcept
    {
        if (port >= kMaxPorts)
            return neutralState(false);

        std::lock_guard<std::mutex> lock(g_padMutex);
        const PortCache &cache = g_ports[port];
        // On PS3/RPCS3 headless runs (no controller connected), report port 0 as
        // connected + neutral so God Hand's libpad reaches STABLE cleanly instead
        // of blocking on "Please insert DualShock 2 controller".
        const bool connected = cache.connected || (port == 0u);
        if (g_blocked.load(std::memory_order_relaxed) || g_overlayOpen.load(std::memory_order_relaxed))
            return neutralState(connected);

        if (!cache.connected)
            return neutralState(connected);
        return cache.state;
    }

    void setVibration(uint32_t port, uint8_t smallMotor, uint8_t largeMotor) noexcept
    {
        if (port >= kMaxPorts || !g_initialized.load(std::memory_order_acquire))
            return;

        std::lock_guard<std::mutex> lock(g_padMutex);
        PortCache &cache = g_ports[port];
        if (!cache.connected)
            return;

        const bool muted = g_blocked.load(std::memory_order_relaxed) ||
                           g_overlayOpen.load(std::memory_order_relaxed);
        if (muted) {
            smallMotor = 0u;
            largeMotor = 0u;
        }
        const uint8_t normSmall = smallMotor ? 1u : 0u;
        if (cache.lastSmallMotor == normSmall && cache.lastLargeMotor == largeMotor)
            return;

        cache.lastSmallMotor = normSmall;
        cache.lastLargeMotor = largeMotor;
#if defined(__PS3__) || defined(__PPU__)
        padActParam act{};
        act.small_motor = normSmall;
        act.large_motor = largeMotor;
        ioPadSetActDirect(port, &act);
#endif
    }

    bool isConnected(uint32_t port) noexcept
    {
        if (port >= kMaxPorts)
            return false;
        std::lock_guard<std::mutex> lock(g_padMutex);
        return g_ports[port].connected;
    }
} // namespace ps3::pad

// =============================================================================
// ps2_host_input implementation for PS3 (replaces raylib/SDL3 ps2_host_input.cpp)
// =============================================================================

namespace ps3::platform
{
    void noteHostFrameAndPoll() noexcept;
} // namespace ps3::platform

namespace ps2_host_input
{
    void setFieldCounter(const std::atomic<uint64_t> *counter)
    {
        ps3::pad::g_fieldCounter = counter;
    }

    void sample()
    {
        ps3::platform::noteHostFrameAndPoll();
        ps3::pad::poll();
    }

    void releaseMouse() {}

    ps2x::iop::PadInputState padState(uint32_t port, uint32_t slot)
    {
        if (slot != 0u)
            return ps2x::iop::PadInputState{};
        return ps3::pad::state(port);
    }

    void setVibration(uint32_t port, uint32_t slot, uint8_t smallMotor, uint8_t largeMotor)
    {
        if (slot != 0u)
            return;
        if (ps3::pad::g_blocked.load(std::memory_order_relaxed) ||
            ps3::pad::g_overlayOpen.load(std::memory_order_relaxed) ||
            !ps3_coop_is_vibration_enabled(port))
        {
            smallMotor = 0u;
            largeMotor = 0u;
        }
        ps3::pad::setVibration(port, smallMotor, largeMotor);
    }

    void setBlocked(bool blocked)
    {
        ps3::pad::g_blocked.store(blocked, std::memory_order_relaxed);
        if (blocked) {
            ps3::pad::setVibration(0u, 0u, 0u);
            ps3::pad::setVibration(1u, 0u, 0u);
        }
    }

    void setOverlayOpen(bool open)
    {
        ps3::pad::g_overlayOpen.store(open, std::memory_order_relaxed);
        if (open) {
            ps3::pad::setVibration(0u, 0u, 0u);
            ps3::pad::setVibration(1u, 0u, 0u);
        }
    }

    bool overlayOpen()
    {
        return ps3::pad::g_overlayOpen.load(std::memory_order_relaxed);
    }

    bool inputHeld(uint32_t player)
    {
        const auto s = ps3::pad::state(player);
        return s.buttons != 0u;
    }

    void setChordGate(bool) {}
    void restoreShortcutKeys() {}

    void setRightStickInvertDefault(uint32_t) {}
    void setMouseCameraEnabled(bool) {}
    void setMouseStickEnabled(bool) {}
    MouseCameraInput consumeMouseCameraInput() { return MouseCameraInput{}; }
    std::vector<std::pair<std::string, std::string>> defaultPadSettings(uint32_t) { return {}; }
    void setControlsFile(const std::string &, const std::vector<std::pair<std::string, std::string>> &) {}

    namespace prompts
    {
        uint32_t generation() { return 1u; }
        Snapshot snapshot()
        {
            Snapshot s{};
            s.generation = 1u;
            return s;
        }
        Device lastDevice() { return Device::Controller; }
        PadStyle padStyle() { return PadStyle::PlayStation; }
    } // namespace prompts
} // namespace ps2_host_input
