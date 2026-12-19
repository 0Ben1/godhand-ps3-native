#pragma once

// PlayStation 3 drop-in replacement for ps2xRuntime's ps2_host_backend.h.
// Zero raylib, OpenGL, GLFW, or Win32 dependency. Provides only the minimal
// window/audio/input/color types and inline hooks that ps2xRuntime expects,
// wired into native PSL1GHT sysutil/pad/audio/vsync services.

#include <cstdint>
#include <cstddef>

#if defined(__PS3__) || defined(__PPU__)
#include <sys/systime.h>
#endif

// Forward declarations into ps3-port/platform native subsystems.
namespace ps3::platform
{
    void initHostWindow(int width, int height, const char *title) noexcept;
    void shutdownHostWindow() noexcept;
    bool isHostWindowReady() noexcept;
    bool shouldExitApplication() noexcept;
    void requestExitApplication() noexcept;
    void pollHostEvents() noexcept;
    int screenWidth() noexcept;
    int screenHeight() noexcept;
    void waitFramePace() noexcept;
    bool initHostAudio() noexcept;
    void shutdownHostAudio() noexcept;
    bool isHostAudioReady() noexcept;
    void setHostMasterVolume(float volume) noexcept;
} // namespace ps3::platform

// -----------------------------------------------------------------------------
// Minimal raylib-compatible POD types expected by ps2_runtime.cpp / Stubs
// -----------------------------------------------------------------------------

struct Color
{
    uint8_t r;
    uint8_t g;
    uint8_t b;
    uint8_t a;
};

struct Vector2
{
    float x;
    float y;
};

struct Rectangle
{
    float x;
    float y;
    float width;
    float height;
};

struct Image
{
    void *data = nullptr;
    int width = 0;
    int height = 0;
    int mipmaps = 0;
    int format = 0;
};

struct Texture2D
{
    unsigned int id = 0;
    int width = 0;
    int height = 0;
    int mipmaps = 0;
    int format = 0;
};

struct Wave
{
    unsigned int frameCount = 0;
    unsigned int sampleRate = 0;
    unsigned int sampleSize = 0;
    unsigned int channels = 0;
    void *data = nullptr;
};

struct AudioStream
{
    void *buffer = nullptr;
    void *processor = nullptr;
    unsigned int sampleRate = 0;
    unsigned int sampleSize = 0;
    unsigned int channels = 0;
};

struct Sound
{
    AudioStream stream{};
    unsigned int frameCount = 0;
};

using AudioCallback = void (*)(void *bufferData, unsigned int frames);

// Standard colors
inline constexpr Color BLACK{0, 0, 0, 255};
inline constexpr Color WHITE{255, 255, 255, 255};
inline constexpr Color RAYWHITE{245, 245, 245, 255};
inline constexpr Color MAROON{190, 33, 55, 255};

// Pixel format constant used by GSSharedPresent path
inline constexpr int PIXELFORMAT_UNCOMPRESSED_R8G8B8A8 = 7;

// Window flags
inline constexpr unsigned int FLAG_VSYNC_HINT = 0x00000040u;
inline constexpr unsigned int FLAG_WINDOW_RESIZABLE = 0x00000004u;
inline constexpr unsigned int FLAG_WINDOW_HIDDEN = 0x00000080u;
inline constexpr unsigned int FLAG_WINDOW_ALWAYS_RUN = 0x00000100u;
inline constexpr unsigned int FLAG_BORDERLESS_WINDOWED_MODE = 0x00008000u;

// Keyboard key constants referenced by ps2_runtime.cpp & Kernel/Stubs/Pad.cpp
enum Ps3HostKey
{
    KEY_NULL = 0,
    KEY_ONE = 49,
    KEY_THREE = 51,
    KEY_A = 65,
    KEY_C = 67,
    KEY_D = 68,
    KEY_E = 69,
    KEY_Q = 81,
    KEY_S = 83,
    KEY_V = 86,
    KEY_W = 87,
    KEY_X = 88,
    KEY_Z = 90,
    KEY_ENTER = 257,
    KEY_RIGHT = 262,
    KEY_LEFT = 263,
    KEY_DOWN = 264,
    KEY_UP = 265,
    KEY_F1 = 290,
    KEY_F2 = 291,
    KEY_F3 = 292,
    KEY_F4 = 293,
    KEY_F5 = 294,
    KEY_F6 = 295,
    KEY_F7 = 296,
    KEY_F8 = 297,
    KEY_F9 = 298,
    KEY_F10 = 299,
    KEY_F11 = 300,
    KEY_F12 = 301,
    KEY_LEFT_CONTROL = 341,
    KEY_RIGHT_SHIFT = 344,
    KEY_RIGHT_CONTROL = 345,
};

// Gamepad constants referenced by Kernel/Stubs/Pad.cpp fallback
enum Ps3HostGamepadButton
{
    GAMEPAD_BUTTON_UNKNOWN = 0,
    GAMEPAD_BUTTON_LEFT_FACE_UP,
    GAMEPAD_BUTTON_LEFT_FACE_RIGHT,
    GAMEPAD_BUTTON_LEFT_FACE_DOWN,
    GAMEPAD_BUTTON_LEFT_FACE_LEFT,
    GAMEPAD_BUTTON_RIGHT_FACE_UP,
    GAMEPAD_BUTTON_RIGHT_FACE_RIGHT,
    GAMEPAD_BUTTON_RIGHT_FACE_DOWN,
    GAMEPAD_BUTTON_RIGHT_FACE_LEFT,
    GAMEPAD_BUTTON_LEFT_TRIGGER_1,
    GAMEPAD_BUTTON_LEFT_TRIGGER_2,
    GAMEPAD_BUTTON_RIGHT_TRIGGER_1,
    GAMEPAD_BUTTON_RIGHT_TRIGGER_2,
    GAMEPAD_BUTTON_MIDDLE_LEFT,
    GAMEPAD_BUTTON_MIDDLE,
    GAMEPAD_BUTTON_MIDDLE_RIGHT,
    GAMEPAD_BUTTON_LEFT_THUMB,
    GAMEPAD_BUTTON_RIGHT_THUMB,
};

enum Ps3HostGamepadAxis
{
    GAMEPAD_AXIS_LEFT_X = 0,
    GAMEPAD_AXIS_LEFT_Y = 1,
    GAMEPAD_AXIS_RIGHT_X = 2,
    GAMEPAD_AXIS_RIGHT_Y = 3,
    GAMEPAD_AXIS_LEFT_TRIGGER = 4,
    GAMEPAD_AXIS_RIGHT_TRIGGER = 5,
};

// -----------------------------------------------------------------------------
// Window & event loop hooks (backed by PS3 RSX display + sysutil callbacks)
// -----------------------------------------------------------------------------

inline void SetConfigFlags(unsigned int) noexcept {}
inline void InitWindow(int width, int height, const char *title) noexcept
{
    ps3::platform::initHostWindow(width, height, title);
}
inline void CloseWindow() noexcept { ps3::platform::shutdownHostWindow(); }
inline bool IsWindowReady() noexcept { return ps3::platform::isHostWindowReady(); }
inline bool IsWindowMinimized() noexcept { return false; }
inline bool IsWindowMaximized() noexcept { return true; }
inline bool IsWindowState(unsigned int) noexcept { return false; }
inline bool WindowShouldClose() noexcept { return ps3::platform::shouldExitApplication(); }
inline void MaximizeWindow() noexcept {}
inline void ToggleBorderlessWindowed() noexcept {}
inline void SetExitKey(int) noexcept {}
inline void *GetWindowHandle() noexcept { return nullptr; }
inline int GetScreenWidth() noexcept { return ps3::platform::screenWidth(); }
inline int GetScreenHeight() noexcept { return ps3::platform::screenHeight(); }
inline void SetTargetFPS(int) noexcept {}

inline void PollInputEvents() noexcept
{
    ps3::platform::pollHostEvents();
}

inline void WaitTime(double seconds) noexcept
{
#if defined(__PS3__) || defined(__PPU__)
    if (seconds > 0.0)
    {
        const uint32_t usec = static_cast<uint32_t>(seconds * 1000000.0);
        if (usec > 0u)
            sysUsleep(usec);
    }
#else
    (void)seconds;
#endif
}

// -----------------------------------------------------------------------------
// Drawing stubs (RSX backend presents directly to HDMI; no raylib 2D path)
// -----------------------------------------------------------------------------

inline void BeginDrawing() noexcept {}
inline void EndDrawing() noexcept
{
    ps3::platform::pollHostEvents();
    ps3::platform::waitFramePace();
}
inline void ClearBackground(Color) noexcept {}
inline void DrawTexturePro(Texture2D, Rectangle, Rectangle, Vector2, float, Color) noexcept {}
inline void DrawRectangle(int, int, int, int, Color) noexcept {}
inline void DrawText(const char *, int, int, int, Color) noexcept {}
inline int MeasureText(const char *, int) noexcept { return 0; }
inline Color Fade(Color color, float alpha) noexcept
{
    if (alpha < 0.0f) alpha = 0.0f;
    if (alpha > 1.0f) alpha = 1.0f;
    color.a = static_cast<uint8_t>(static_cast<float>(color.a) * alpha);
    return color;
}
inline Image GenImageColor(int width, int height, Color) noexcept
{
    return Image{nullptr, width, height, 1, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8};
}
inline Texture2D LoadTextureFromImage(Image) noexcept { return Texture2D{}; }
inline void UnloadTexture(Texture2D) noexcept {}
inline void UpdateTexture(Texture2D, const void *) noexcept {}
inline Image LoadImageFromScreen() noexcept { return Image{}; }
inline bool ExportImage(Image, const char *) noexcept { return false; }
inline void UnloadImage(Image) noexcept {}

// -----------------------------------------------------------------------------
// Audio hooks (backed by ps3_audio.cpp / PSL1GHT <audio/audio.h>)
// -----------------------------------------------------------------------------

inline void InitAudioDevice() noexcept { (void)ps3::platform::initHostAudio(); }
inline void CloseAudioDevice() noexcept { ps3::platform::shutdownHostAudio(); }
inline bool IsAudioDeviceReady() noexcept { return ps3::platform::isHostAudioReady(); }
inline void SetMasterVolume(float volume) noexcept { ps3::platform::setHostMasterVolume(volume); }
inline void SetAudioStreamBufferSizeDefault(int) noexcept {}
inline AudioStream LoadAudioStream(unsigned int sampleRate, unsigned int sampleSize, unsigned int channels) noexcept
{
    return AudioStream{nullptr, nullptr, sampleRate, sampleSize, channels};
}
inline void UnloadAudioStream(AudioStream) noexcept {}
inline void PlayAudioStream(AudioStream) noexcept {}
inline void StopAudioStream(AudioStream) noexcept {}
inline void SetAudioStreamCallback(AudioStream, AudioCallback) noexcept {}
inline Wave LoadWaveFromMemory(const char *, const unsigned char *, int) noexcept { return Wave{}; }
inline void UnloadWave(Wave) noexcept {}
inline Sound LoadSoundFromWave(Wave) noexcept { return Sound{}; }
inline void UnloadSound(Sound) noexcept {}
inline void PlaySound(Sound) noexcept {}
inline void StopSound(Sound) noexcept {}
inline bool IsSoundPlaying(Sound) noexcept { return false; }
inline void SetSoundPitch(Sound, float) noexcept {}
inline void SetSoundVolume(Sound, float) noexcept {}

// -----------------------------------------------------------------------------
// Keyboard/Gamepad stubs (PS3 input flows through ps3_pad.cpp -> ps2_host_input)
// -----------------------------------------------------------------------------

inline bool IsKeyDown(int) noexcept { return false; }
inline bool IsKeyPressed(int) noexcept { return false; }
inline bool IsGamepadAvailable(int) noexcept { return false; }
inline bool IsGamepadButtonDown(int, int) noexcept { return false; }
inline float GetGamepadAxisMovement(int, int) noexcept { return 0.0f; }
