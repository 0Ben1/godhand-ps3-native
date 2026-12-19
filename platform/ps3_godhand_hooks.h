#pragma once

// PlayStation 3 big-endian-safe port of God Hand game layer hooks & configuration.
// Replaces upstream/godhand-recomp/src/godhand/{function_hooks,game_disc,hle_bindings,
// movie_watchdog,log}.cpp on PS3, using native DualShock 3 PlayStation prompts
// (no Xbox/PC prompt sheet patching).

#include "godhand/function_hooks.h"
#include "godhand/game_disc.h"
#include "godhand/hle_bindings.h"
#include "godhand/log.h"
#include "godhand/module_registry.h"
#include "godhand/movie_watchdog.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

class PS2Runtime;

namespace godhand::ps3
{
    // Writes a single line directly to PS3 TTY0 (captured by RPCS3 TTY.log) and stdout.
    void ttyLog(const char *fmt, ...) noexcept;

    // Flushes buffered HDD file logs quickly (non-blocking w.r.t. USB). Safe on EE thread.
    void flushTtyLogs() noexcept;

    // Flushes both HDD and USB FAT32 file logs (fsyncs USB + auto-reopens on LV2 USB bus reset).
    // Call only from heartbeatThread or shutdown, never from latency-sensitive EE/IOP paths.
    void flushTtyLogsIncludingUsb() noexcept;

    // Flushes, fsyncs, and closes HDD/USB file logs right before process termination.
    void closeTtyLogs() noexcept;

    // Applies PS3-tuned default environment variables (SIO2 RECV1=2, audio stretch off,
    // native 1x RSX scale, native PlayStation button prompts). Existing env vars win.
    void applyDefaultConfig() noexcept;

    // Searches standard PS3 ISO locations (/dev_hdd0/game/GHPORT001/USRDIR/godhand_usa.iso,
    // /dev_usb000/godhand_usa.iso, /app_home/godhand_usa.iso) and returns the first readable path.
    std::filesystem::path findPs3DiscImage(const char *cliOrEnvOverride = nullptr);

    // Diagnostic check on God Hand's boot ELF SNR2 runtime relocation sites in RDRAM
    // (reads little-endian MIPS instruction words via ps3::le_load_u32).
    void verifyRuntimeRelocationInvariants(const uint8_t *rdram) noexcept;

    // Skips empty EE spin-wait cycles in God Hand's main VSync wait loop (0x30ADD8 -> 0x2B4BC0)
    // so Cell PPU hits a locked 60 Hz instead of burning 120k+ loop iterations per field.
    void installVSyncIdleSkip(PS2Runtime &runtime);

    // Reads an exact unpadded file from _DATA.AFS via PS2CdImage (automatically applying
    // ps3_premium_mod overrides). Accepts either an AFS filename ("em/em56.dat" or "pl05.dat")
    // or a direct AFS entry index.
    bool readDataAfsFile(const char *afsPath, std::vector<uint8_t> &outBytes) noexcept;
    bool readDataAfsEntryByIndex(uint32_t afsIndex, std::vector<uint8_t> &outBytes) noexcept;
} // namespace godhand::ps3
