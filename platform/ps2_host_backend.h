#pragma once

// Shadow header placed ahead of runtime/ps2xRuntime/include on PS3 builds so
// ps2xRuntime files including "ps2_host_backend.h" never pull in raylib.h.
#include "ps3_host_backend.h"
