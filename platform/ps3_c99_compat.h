#pragma once

// PS3/newlib C++20 C99 math compatibility shim.
//
// GCC 13.2.0 (powerpc64-ps3-elf / newlib) disables _GLIBCXX_USE_C99_MATH_TR1
// because newlib lacks the `long double` C99 math entry points (nearbyintl,
// lroundl, etc.). As a result, libstdc++ <cmath> omits the `double`/`float`
// C99 functions (std::nearbyintf, std::lround, std::round, std::trunc, ...)
// from namespace std even though newlib <math.h> defines them in global scope.
//
// Force-included on C++ translation units via `-include ps3_c99_compat.h`.

#if defined(__cplusplus) && (defined(__PS3__) || defined(__PPU__))
#include <cmath>

namespace std
{
    using ::cbrt;
    using ::cbrtf;
    using ::copysign;
    using ::copysignf;
    using ::exp2;
    using ::exp2f;
    using ::fma;
    using ::fmaf;
    using ::fmax;
    using ::fmaxf;
    using ::fmin;
    using ::fminf;
    using ::hypot;
    using ::hypotf;
    using ::llrint;
    using ::llrintf;
    using ::llround;
    using ::llroundf;
    using ::log2;
    using ::log2f;
    using ::lrint;
    using ::lrintf;
    using ::lround;
    using ::lroundf;
    using ::nearbyint;
    using ::nearbyintf;
    using ::remainder;
    using ::remainderf;
    using ::rint;
    using ::rintf;
    using ::round;
    using ::roundf;
    using ::trunc;
    using ::truncf;
} // namespace std
#endif
