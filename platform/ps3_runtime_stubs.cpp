// PS3 platform stubs for desktop-only ps2xRuntime subsystems excluded on PS3:
// - ps2x::controls (F1 desktop rebinding overlay)
// - ps2x::menu (F2 PCSX2 in-game menu)
// - GSSharedPresent (desktop OpenGL shared texture presentation)
// - GSPcsx2Backend (Win32 DX11 PCSX2 GS DLL wrapper)
// - GSGpuBackend (desktop OpenGL 4.3 GS renderer; PS3 uses GSBackendRSX)
// - ps3::platform host lifecycle bridge (wired to sysutil, pad, audio, vsync)

#include "ps3_host_backend.h"
#include "ps3_audio.h"
#include "ps3_pad.h"
#include "ps3_vsync.h"

#include "ps2_runtime.h"
#include "runtime/gs/gs_gpu_backend.h"
#include "runtime/gs/gs_pcsx2_backend.h"
#include "runtime/gs/gs_shared_present.h"
#include "runtime/ps2_controls_screen.h"
#include "runtime/ps2_game_menu.h"

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <unistd.h>

#if defined(__PS3__) || defined(__PPU__)
#include <sysutil/sysutil.h>

// Newlib 1.20.0 on PS3 omits readlink() and pathconf(), which GCC 13 libstdc++'s
// std::filesystem (fs_ops.o) references. Provide clean POSIX-compliant stubs.
extern "C" ssize_t readlink(const char *, char *, size_t)
{
    errno = EINVAL;
    return -1;
}

extern "C" long pathconf(const char *, int name)
{
    switch (name)
    {
    case _PC_PATH_MAX:
        return 1024;
    case _PC_NAME_MAX:
        return 255;
    default:
        errno = ENOSYS;
        return -1;
    }
}
#endif

namespace ps3::platform
{
    namespace
    {
        std::atomic<bool> g_windowReady{false};
        std::atomic<bool> g_exitRequested{false};
        std::atomic<int> g_screenW{1280};
        std::atomic<int> g_screenH{720};
        std::atomic<uint64_t> g_hostFrameCount{0u};
        std::atomic<PS2Runtime *> g_activeRuntime{nullptr};
        uint64_t g_maxFrames = 0u;
    } // namespace

    void setActiveRuntime(PS2Runtime *runtime) noexcept
    {
        g_activeRuntime.store(runtime, std::memory_order_release);
    }

    void setDisplayDimensions(int width, int height) noexcept
    {
        if (width > 0) g_screenW.store(width, std::memory_order_relaxed);
        if (height > 0) g_screenH.store(height, std::memory_order_relaxed);
    }

    void setMaxFrames(uint64_t maxFrames) noexcept
    {
        g_maxFrames = maxFrames;
    }

    uint64_t hostFrameCount() noexcept
    {
        return g_hostFrameCount.load(std::memory_order_relaxed);
    }

    void noteHostFrameAndPoll() noexcept
    {
#if defined(__PS3__) || defined(__PPU__)
        sysUtilCheckCallback();
#endif
        const uint64_t frame = g_hostFrameCount.fetch_add(1u, std::memory_order_relaxed) + 1u;
        if (g_maxFrames > 0u && frame >= g_maxFrames)
        {
            requestExitApplication();
        }
        if (g_exitRequested.load(std::memory_order_acquire))
        {
            if (PS2Runtime *rt = g_activeRuntime.load(std::memory_order_acquire))
                rt->requestStop();
        }
    }

    void initHostWindow(int width, int height, const char *) noexcept
    {
        if (width > 0) g_screenW.store(width, std::memory_order_relaxed);
        if (height > 0) g_screenH.store(height, std::memory_order_relaxed);
        (void)ps3::pad::init();
        g_windowReady.store(true, std::memory_order_release);
    }

    void shutdownHostWindow() noexcept
    {
        g_windowReady.store(false, std::memory_order_release);
    }

    bool isHostWindowReady() noexcept
    {
        return g_windowReady.load(std::memory_order_acquire);
    }

    bool shouldExitApplication() noexcept
    {
        return g_exitRequested.load(std::memory_order_acquire);
    }

    void requestExitApplication() noexcept
    {
        g_exitRequested.store(true, std::memory_order_release);
        if (PS2Runtime *rt = g_activeRuntime.load(std::memory_order_acquire))
            rt->requestStop();
    }

    void pollHostEvents() noexcept
    {
#if defined(__PS3__) || defined(__PPU__)
        sysUtilCheckCallback();
#endif
        ps3::pad::poll();
    }

    int screenWidth() noexcept
    {
        return g_screenW.load(std::memory_order_relaxed);
    }

    int screenHeight() noexcept
    {
        return g_screenH.load(std::memory_order_relaxed);
    }

    void waitFramePace() noexcept
    {
        const uint64_t frame = g_hostFrameCount.fetch_add(1u, std::memory_order_relaxed) + 1u;
        if (g_maxFrames > 0u && frame >= g_maxFrames)
        {
            requestExitApplication();
            return;
        }
        ps3::vsync::waitNextVBlank(18000u);
    }

    bool initHostAudio() noexcept
    {
        return ps3::audio::init();
    }

    void shutdownHostAudio() noexcept
    {
        ps3::audio::shutdown();
    }

    bool isHostAudioReady() noexcept
    {
        return ps3::audio::isReady();
    }

    void setHostMasterVolume(float volume) noexcept
    {
        ps3::audio::setMasterVolume(volume);
    }
} // namespace ps3::platform

// -----------------------------------------------------------------------------
// Desktop-only UI & present stubs
// -----------------------------------------------------------------------------

namespace ps2x::controls
{
    bool isOpen() noexcept { return false; }
    void hostTick(bool) {}
    void draw() {}
    void shutdown() {}
} // namespace ps2x::controls

namespace ps2x::menu
{
    void addPanel(std::string, DrawPanel) {}
    void setTitle(std::string, std::string) {}
    void setEmptyText(std::string) {}
    bool isOpen() noexcept { return false; }
    void hostTick() {}
} // namespace ps2x::menu

namespace GSSharedPresent
{
    void CaptureHostContext() {}
    void RestoreHostContext() {}
    bool Active() { return false; }
    bool Acquire(Frame &) { return false; }
    void ShutdownHost() {}
} // namespace GSSharedPresent

// -----------------------------------------------------------------------------
// Desktop-only GSPcsx2Backend stub (never active on PS3)
// -----------------------------------------------------------------------------

bool GSPcsx2Backend::Requested() { return false; }
void GSPcsx2Backend::AttachHostWindow(void *) {}
void GSPcsx2Backend::HostTick() {}
bool GSPcsx2Backend::Active() { return false; }
void GSPcsx2Backend::SetOsd(const char *, uint32_t, float, const char *) {}
void GSPcsx2Backend::SetMenu(void *, void *) {}
void GSPcsx2Backend::SetMenuInput(const void *) {}
void GSPcsx2Backend::SetHostUiVisible(bool) {}
bool GSPcsx2Backend::HostUiVisible() { return false; }
uint64_t GSPcsx2Backend::Presents() { return 0u; }

GSPcsx2Backend::GSPcsx2Backend() = default;
GSPcsx2Backend::~GSPcsx2Backend() = default;
void GSPcsx2Backend::Initialize(uint8_t *, uint32_t) {}
void GSPcsx2Backend::Reset() {}
void GSPcsx2Backend::BeginTransfer(const GSTransferCommand &) {}
uint32_t GSPcsx2Backend::ConsumeLocalToHostBytes(uint8_t *, uint32_t) { return 0u; }
void GSPcsx2Backend::SnapshotVram(std::vector<uint8_t> &out) const { out.clear(); }
GSTransferSnapshot GSPcsx2Backend::GetTransferSnapshot() const { return {}; }
bool GSPcsx2Backend::ReadTransfer(const GSTransferCommand &, std::vector<uint8_t> &) { return false; }
void GSPcsx2Backend::RawGif(const uint8_t *, uint32_t) {}
void GSPcsx2Backend::VSync(const GSVSyncRegs &) {}
void GSPcsx2Backend::GsReset() {}
bool GSPcsx2Backend::EnsureOpen() { return false; }
void GSPcsx2Backend::WriteFrameTime(std::chrono::steady_clock::time_point) {}

// -----------------------------------------------------------------------------
// Desktop-only GSGpuBackend stub (PS3 attaches GSBackendRSX directly)
// -----------------------------------------------------------------------------

struct GSGpuBackend::Impl {};
GSGpuBackend::GSGpuBackend() = default;
GSGpuBackend::~GSGpuBackend() = default;
void GSGpuBackend::Initialize(uint8_t *, uint32_t) {}
void GSGpuBackend::Reset() {}
void GSGpuBackend::Submit(const GSPrimitiveBatch &) {}
void GSGpuBackend::LoadClut(const GSTex0Reg &, const GSTexClutReg &) {}
void GSGpuBackend::BeginTransfer(const GSTransferCommand &) {}
void GSGpuBackend::UploadImage(const uint8_t *, uint32_t) {}
void GSGpuBackend::Flush() {}
void GSGpuBackend::TextureFlush() {}
void GSGpuBackend::Sync(GSSyncReason) {}
PresentationFrame GSGpuBackend::Present(const GSPresentationRequest &) { return {}; }
bool GSGpuBackend::ClearFramebuffer(const GSContext &, uint32_t) { return false; }
uint32_t GSGpuBackend::ConsumeLocalToHostBytes(uint8_t *, uint32_t) { return 0u; }
uint32_t GSGpuBackend::ReadVram(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) const { return 0u; }
void GSGpuBackend::WriteVram(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}
void GSGpuBackend::SnapshotVram(std::vector<uint8_t> &out) const { out.clear(); }
GSTransferSnapshot GSGpuBackend::GetTransferSnapshot() const { return {}; }
bool GSGpuBackend::ExportState(GSBackendState &) { return false; }
bool GSGpuBackend::ImportState(const GSBackendState &) { return false; }
void GSGpuBackend::SetAsyncPresentDefault(bool) {}
void GSGpuBackend::SetTexturePageCacheEnabled(bool) {}
void GSGpuBackend::SetFastTriangleSetupEnabled(bool) {}
void GSGpuBackend::SetHardwareRasterAllowed(bool) {}
bool GSGpuBackend::BeginDownloadAsync(const GSTransferCommand &, std::function<void(std::vector<uint8_t> &&)>) { return false; }
