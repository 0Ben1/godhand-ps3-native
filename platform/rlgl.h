#pragma once

// Minimal PS3 shim for ps2_runtime.cpp's `#include <rlgl.h>` (zero OpenGL/raylib).
inline void rlDrawRenderBatchActive() noexcept {}
