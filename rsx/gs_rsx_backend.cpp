#include "gs_rsx_backend.h"
#include "ps3_endian.h"
#include "ps3_vsync.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/ps2_async_vif.h"

#ifdef __ALTIVEC__
#include <altivec.h>
#undef vector
#undef pixel
#undef bool
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unistd.h>

// Precompiled NV40 shaders embedded via cgcomp + bin2s + ppu-as.
extern "C" {
extern const u8 gs_main_vpo[];
extern const u32 gs_main_vpo_size;

extern const u8 gs_untex_fpo[];
extern const u32 gs_untex_fpo_size;

extern const u8 gs_untex_fast_fpo[];
extern const u32 gs_untex_fast_fpo_size;

extern const u8 gs_tex_fpo[];
extern const u32 gs_tex_fpo_size;

extern const u8 gs_tex_fast_fpo[];
extern const u32 gs_tex_fast_fpo_size;

extern const u8 gs_tex_pal_near_fpo[];
extern const u32 gs_tex_pal_near_fpo_size;

extern const u8 gs_tex_pal_lin_fpo[];
extern const u32 gs_tex_pal_lin_fpo_size;

extern const u8 gs_t8h_compose_fpo[];
extern const u32 gs_t8h_compose_fpo_size;

extern const u8 gs_blit_vpo[];
extern const u32 gs_blit_vpo_size;

extern const u8 gs_blit_fpo[];
extern const u32 gs_blit_fpo_size;
}

extern uint32_t g_gsDrawStateVersion;
extern void (*g_gsPacketScopeCallback)(GSRasterBackend *backend, bool begin);
extern uint64_t g_gsLastDirectSubmitNs;

namespace godhand::ps3 { void ttyLog(const char *fmt, ...) noexcept; }

namespace
{
constexpr uint32_t kGsVramSize      = 4u * 1024u * 1024u;
constexpr uint32_t kGsPageBytes     = 8192u;
constexpr uint32_t kGsPageCount     = kGsVramSize / kGsPageBytes;  // 512 pages
constexpr uint32_t kGsPageWords     = kGsPageCount / 64u;          // 8 x uint64_t
constexpr uint32_t kGsBlockBytes    = 256u;
constexpr uint32_t kGsBlockCount    = kGsVramSize / kGsBlockBytes; // 16384 blocks (256 B each)
constexpr uint32_t kTexCacheSets     = 512u;
constexpr uint32_t kTexCacheWays     = 8u;
constexpr uint32_t kContentCacheSets  = 256u;
constexpr uint32_t kContentCacheWays  = 8u;
constexpr uint32_t kClutPalSets      = 64u;
constexpr uint32_t kClutPalWays      = 4u;
constexpr uint32_t kClutVramSets     = 64u;
constexpr uint32_t kClutVramWays     = 4u;
constexpr uint32_t kVramHashSets     = 256u;
constexpr uint32_t kVramHashWays     = 4u;  // 512-entry CLUT-independent base-VRAM hash cache
constexpr uint32_t kPageHashBanks    = 3u;  // bank 0: raw256, bank 1: low24 (CT24/Z24), bank 2: highByte (T8H/T4HL/T4HH)
constexpr uint8_t  kChanLow24        = 1u;
constexpr uint8_t  kChanHighByte     = 2u;
constexpr uint8_t  kChanBoth         = 3u;

inline uint8_t psmWriteChannelMask(uint8_t psm) noexcept
{
    if (psm == GS_PSM_CT24 || psm == GS_PSM_Z24)
        return kChanLow24;
    if (psm == GS_PSM_T8H || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH)
        return kChanHighByte;
    return kChanBoth;
}

inline uint8_t psmReadChannelMask(uint8_t psm) noexcept
{
    if (psm == GS_PSM_CT24 || psm == GS_PSM_Z24)
        return kChanLow24;
    if (psm == GS_PSM_T8H || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH)
        return kChanHighByte;
    return kChanBoth;
}
constexpr uint32_t kUploadDedupSets  = 512u;
constexpr uint32_t kUploadDedupWays  = 2u;
constexpr uint32_t kUploadDedupSize  = kUploadDedupSets * kUploadDedupWays; // 1024 slots (2-way)
constexpr uint32_t kSrcTexHashSets   = 512u;
constexpr uint32_t kSrcTexHashWays   = 4u;
constexpr uint32_t kSrcTexHashSize   = kSrcTexHashSets * kSrcTexHashWays;   // 2048 slots (4-way)
constexpr uint32_t kSrcTexEaSets     = 256u;
constexpr uint32_t kSrcTexEaWays     = 4u;
constexpr uint32_t kSrcTexEaSize     = kSrcTexEaSets * kSrcTexEaWays;       // 1024 slots (4-way, EA+128b-hash cross-dbp)
constexpr uint32_t kMaxDeferredUploads = 512u;
constexpr uint32_t kDeferredMaskWords  = kMaxDeferredUploads / 64u;
constexpr uint32_t kDeferredPageBuckets = 64u; // 64 buckets * 8 pages/bucket = 512 PS2 VRAM pages
constexpr size_t   kMaxDeferredOwnedBytes = 6u * 1024u * 1024u;
constexpr uint32_t kRecentSrcUploads   = 32u;
constexpr uint32_t kMaxBatchVerts   = 6144u; // multiple of 3 (2048 tris)
constexpr uint32_t kMaxColorTargets = 12u;
constexpr uint32_t kMaxDepthTargets = 4u;
constexpr uint32_t kTargetMaxW      = 1024u;
constexpr uint32_t kTargetHeight    = 512u;
constexpr uint32_t kDepthTargetW    = 1024u;
constexpr uint32_t kDepthTargetH    = 512u;
constexpr uint32_t kDepthPitch      = kDepthTargetW * 4u; // 4096 bytes (128-byte aligned)
constexpr uint32_t kDispUploadW     = 1024u;
constexpr uint32_t kDispUploadH     = 512u;
constexpr uint32_t kDispUploadPitch = kDispUploadW * 4u;  // 4096 bytes (128-byte aligned)

// Continuous lightweight exclusive raw-tick profiling accumulators (inline PPU mftb).
// During an active packet/chain scope (t_lockedRsxDepth > 0), both tick timers and
// event counters accumulate in thread-local storage and flush once at scope exit
// (zero lwarx/stwcx. per kick and zero monotonicNs() call/multiply on the hot path!).
struct RsxProfAcc
{
    std::atomic<uint64_t> val{0ull};
    uint32_t              slot = 0u;
    uint64_t load(std::memory_order m) const noexcept { return val.load(m); }
};
constexpr uint32_t kRsxProfSlots              = 14u;
constexpr uint32_t kRsxProfSlotTexContentHits = 7u;
constexpr uint32_t kRsxProfSlotUpDedupHits    = 8u;
constexpr uint32_t kRsxProfSlotUpChunked      = 9u;
constexpr uint32_t kRsxProfSlotUpBlkOv        = 10u;
constexpr uint32_t kRsxProfSlotSrcTexHits     = 11u;
constexpr uint32_t kRsxProfSlotDefMat         = 12u;
constexpr uint32_t kRsxProfSlotPresGpuWait    = 13u;
RsxProfAcc g_rsxProfUpNs{0ull, 0u};
RsxProfAcc g_rsxProfResNs{0ull, 1u};
RsxProfAcc g_rsxProfSubNs{0ull, 2u};
RsxProfAcc g_rsxProfFlNs{0ull, 3u};
RsxProfAcc g_rsxProfGateNs{0ull, 4u};
RsxProfAcc g_rsxProfPresNs{0ull, 5u};
RsxProfAcc g_rsxProfPresWaitNs{0ull, 6u};
RsxProfAcc g_rsxProfTexContentHits{0ull, kRsxProfSlotTexContentHits};
RsxProfAcc g_rsxProfUpDedupHits{0ull, kRsxProfSlotUpDedupHits};
RsxProfAcc g_rsxProfUpChunked{0ull, kRsxProfSlotUpChunked};
RsxProfAcc g_rsxProfUpBlkOv{0ull, kRsxProfSlotUpBlkOv};
RsxProfAcc g_rsxProfSrcTexHits{0ull, kRsxProfSlotSrcTexHits};
RsxProfAcc g_rsxProfDefMat{0ull, kRsxProfSlotDefMat};
RsxProfAcc g_rsxProfPresGpuWaitNs{0ull, kRsxProfSlotPresGpuWait};
std::atomic<uint64_t> g_rsxProfSelfSnaps{0ull};
std::atomic<uint64_t> g_rsxProfNonSelfBars{0ull};
RsxProfAcc * const kRsxProfAccs[kRsxProfSlots] = {
    &g_rsxProfUpNs, &g_rsxProfResNs, &g_rsxProfSubNs, &g_rsxProfFlNs,
    &g_rsxProfGateNs, &g_rsxProfPresNs, &g_rsxProfPresWaitNs,
    &g_rsxProfTexContentHits, &g_rsxProfUpDedupHits, &g_rsxProfUpChunked, &g_rsxProfUpBlkOv,
    &g_rsxProfSrcTexHits, &g_rsxProfDefMat, &g_rsxProfPresGpuWaitNs
};
thread_local uint64_t t_rsxProfPending[kRsxProfSlots]{};

// Registered EE RDRAM address range so chain-scoped deferred uploads pointing directly
// into static EE RDRAM stay deferred across VIF1 chains (avoiding redundant per-chain swizzles!).
uintptr_t s_eeRdramBase = 0u;
uintptr_t s_eeRdramEnd  = 0u;
inline bool isPtrInEeRdram(const void *p) noexcept
{
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    return (s_eeRdramEnd > s_eeRdramBase) && (addr >= s_eeRdramBase) && (addr < s_eeRdramEnd);
}

// Packet-scoped lock state shared with gs_frontend.cpp (one lock/unlock per GIF packet or DMA chain).
GSRsxBackend                    *s_activeRsxBackend    = nullptr;
std::mutex                      *s_activeRsxMutex      = nullptr;
void                            *s_activeRsxImpl       = nullptr;
void                           (*s_activeRsxEndScopeFn)(void *) noexcept = nullptr;
thread_local GSRsxBackend       *t_lockedRsxBackend = nullptr;
thread_local uint32_t            t_lockedRsxDepth   = 0u;

inline void addRsxProfCounter(uint32_t slot, uint64_t delta) noexcept
{
    if (__builtin_expect(t_lockedRsxDepth > 0u, 1))
        t_rsxProfPending[slot] += delta;
    else
        kRsxProfAccs[slot]->val.fetch_add(delta, std::memory_order_relaxed);
}

inline void flushRsxProfPending() noexcept
{
    for (uint32_t i = 0u; i < kRsxProfSlots; ++i) {
        const uint64_t v = t_rsxProfPending[i];
        if (v != 0ull) {
            kRsxProfAccs[i]->val.fetch_add(v, std::memory_order_relaxed);
            t_rsxProfPending[i] = 0ull;
        }
    }
}

struct ScopedExclTimer
{
    static thread_local ScopedExclTimer *t_top;

    RsxProfAcc      *target;
    uint64_t        *outTotal;
    ScopedExclTimer *parent;
    uint64_t         startTicks;
    uint64_t         childTicks;
    uint8_t          scaleShift;

    explicit ScopedExclTimer(RsxProfAcc &acc, uint64_t *outTotalTicks = nullptr,
                             uint8_t shift = 0u, bool enabled = true) noexcept
        : target(enabled ? &acc : nullptr), outTotal(outTotalTicks), parent(enabled ? t_top : nullptr),
          startTicks(enabled ? ps3::vsync::fastTicks() : 0ull),
          childTicks(0ull), scaleShift(shift)
    {
        if (enabled)
            t_top = this;
    }

    ~ScopedExclTimer() noexcept
    {
        if (target) {
            const uint64_t total = ps3::vsync::fastTicks() - startTicks;
            const uint64_t excl  = (total > childTicks) ? (total - childTicks) : 0ull;
            if (outTotal)
                *outTotal = total;
            const uint64_t scaled = excl << scaleShift;
            if (__builtin_expect(t_lockedRsxDepth > 0u, 1))
                t_rsxProfPending[target->slot] += scaled;
            else
                target->val.fetch_add(scaled, std::memory_order_relaxed);
            if (parent)
                parent->childTicks += total;
            t_top = parent;
        }
    }

    ScopedExclTimer(const ScopedExclTimer &) = delete;
    ScopedExclTimer &operator=(const ScopedExclTimer &) = delete;
};
thread_local ScopedExclTimer *ScopedExclTimer::t_top = nullptr;

void PacketScopeCallback(GSRasterBackend *backend, bool begin) noexcept
{
    GSRsxBackend *active = s_activeRsxBackend;
    if (!active || backend != static_cast<GSRasterBackend *>(active))
        return;
    if (begin) {
        if (t_lockedRsxBackend == active) {
            ++t_lockedRsxDepth;
            return;
        }
        s_activeRsxMutex->lock();
        t_lockedRsxBackend = active;
        t_lockedRsxDepth   = 1u;
    } else {
        if (t_lockedRsxBackend != active)
            return;
        if (--t_lockedRsxDepth == 0u) {
            if (s_activeRsxEndScopeFn && s_activeRsxImpl)
                s_activeRsxEndScopeFn(s_activeRsxImpl);
            flushRsxProfPending();
            t_lockedRsxBackend = nullptr;
            s_activeRsxMutex->unlock();
        }
    }
}

bool DirectVu1StripCallback(GSRasterBackend *backend,
                            const GSPrimitiveBatch &stateBatch,
                            uint32_t drawStateVersion,
                            const Vu1DirectVert *verts,
                            uint32_t vertCount,
                            uint8_t primType,
                            uint32_t *outEmittedTris)
{
    GSRsxBackend *active = s_activeRsxBackend;
    if (!active || backend != static_cast<GSRasterBackend *>(active))
        return false;
    return active->SubmitDirectStrip(stateBatch, drawStateVersion, verts, vertCount, primType, outEmittedTris);
}

bool DirectRsxTrisCallback(GSRasterBackend *backend,
                           const GSPrimitiveBatch &stateBatch,
                           uint32_t drawStateVersion,
                           uint32_t vtxStartSlot,
                           uint32_t triVertCount,
                           uint32_t vtxEndMonotonic,
                           bool hasLowAlpha,
                           uint8_t primType,
                           uint32_t *outEmittedTris)
{
    GSRsxBackend *active = s_activeRsxBackend;
    if (!active || backend != static_cast<GSRasterBackend *>(active))
        return false;
    return active->SubmitDirectRsxTris(stateBatch, drawStateVersion, vtxStartSlot, triVertCount,
                                       vtxEndMonotonic, hasLowAlpha, primType, outEmittedTris);
}

struct ConditionalLock
{
    std::mutex *mtx;

    explicit ConditionalLock(std::mutex &m, bool alreadyLocked) noexcept
        : mtx(alreadyLocked ? nullptr : &m)
    {
        if (mtx)
            mtx->lock();
    }

    ~ConditionalLock() noexcept
    {
        if (mtx)
            mtx->unlock();
    }

    ConditionalLock(const ConditionalLock &) = delete;
    ConditionalLock &operator=(const ConditionalLock &) = delete;
};

// 32-byte, 16-byte aligned vertex streamed through triple-buffered XDR ring.
struct alignas(16) RsxGsVertex
{
    float   x, y, z, q;    // offset 0:  ATTR 0 (POS, 4xF32)
    float   u, v;          // offset 16: ATTR 8 (TEX0, 2xF32)
    uint8_t r, g, b, a;    // offset 24: ATTR 3 (COLOR0, 4xU8)
    uint8_t fog, p0, p1, p2; // offset 28: ATTR 4 (COLOR1, 4xU8)
};
static_assert(sizeof(RsxGsVertex) == 32u, "RsxGsVertex must be 32 bytes");
static_assert(sizeof(Vu1DirectVert) == 32u && alignof(Vu1DirectVert) == 16u, "Vu1DirectVert must be 32B/16B aligned");
static_assert(offsetof(Vu1DirectVert, x) == offsetof(RsxGsVertex, x));
static_assert(offsetof(Vu1DirectVert, y) == offsetof(RsxGsVertex, y));
static_assert(offsetof(Vu1DirectVert, z) == offsetof(RsxGsVertex, z));
static_assert(offsetof(Vu1DirectVert, q) == offsetof(RsxGsVertex, q));
static_assert(offsetof(Vu1DirectVert, s) == offsetof(RsxGsVertex, u));
static_assert(offsetof(Vu1DirectVert, t) == offsetof(RsxGsVertex, v));
static_assert(offsetof(Vu1DirectVert, r) == offsetof(RsxGsVertex, r));
static_assert(offsetof(Vu1DirectVert, g) == offsetof(RsxGsVertex, g));
static_assert(offsetof(Vu1DirectVert, b) == offsetof(RsxGsVertex, b));
static_assert(offsetof(Vu1DirectVert, a) == offsetof(RsxGsVertex, a));
static_assert(offsetof(Vu1DirectVert, fog) == offsetof(RsxGsVertex, fog));

// 9 contiguous vec4 constants uploaded in ONE rsxLoadVertexProgramParameterBlock call.
struct RsxGsVpConstants
{
    float vpScaleOff[4];  // u_c[0]: (2/rtW, -2/rtH, -1 + offX*2/rtW, 1 - offY*2/rtH)
    float shadeMul[4];    // u_c[1]: (mulRGB, mulA, biasRGB, biasA)
    float shadeAdd[4];    // u_c[2]: (addRGB, addA, alphaScale, zScale)
    float alphaTest[4];   // u_c[3]: (aref, linSign, absSign, bias)
    float texClamp[4];    // u_c[4]: (minU, minV, maxU, maxV)
    float fogParams[4];   // u_c[5]: (fogR, fogG, fogB, fgeEnable)
    float repScale[4];    // u_c[6]: (invSpanU, invSpanV, spanU, spanV)
    float repOff[4];      // u_c[7]: (ufixU, ufixV, repEnU, repEnV)
    float vtxXform[4];    // u_c[8]: (ofx, ofy, stScaleU, stScaleV) for SPE-direct verts
};
static_assert(sizeof(RsxGsVpConstants) == 9u * 16u, "RsxGsVpConstants must be 9 vec4s");
static_assert(offsetof(RsxGsVpConstants, alphaTest) == 3u * 16u, "alphaTest must be u_c[3]");
static_assert(offsetof(RsxGsVpConstants, vtxXform) == 8u * 16u, "vtxXform must be u_c[8]");

// -----------------------------------------------------------------------------
// PS2 GS Swizzle Tables (big-endian safe via ps3_endian.h)
// -----------------------------------------------------------------------------
constexpr uint8_t kBlockTable32[4][8] = {
    { 0,  1,  4,  5, 16, 17, 20, 21},
    { 2,  3,  6,  7, 18, 19, 22, 23},
    { 8,  9, 12, 13, 24, 25, 28, 29},
    {10, 11, 14, 15, 26, 27, 30, 31},
};

constexpr uint8_t kBlockTableZ32[4][8] = {
    {24, 25, 28, 29,  8,  9, 12, 13},
    {26, 27, 30, 31, 10, 11, 14, 15},
    {16, 17, 20, 21,  0,  1,  4,  5},
    {18, 19, 22, 23,  2,  3,  6,  7},
};

constexpr uint8_t kColumnTable32[8][8] = {
    { 0,  1,  4,  5,  8,  9, 12, 13},
    { 2,  3,  6,  7, 10, 11, 14, 15},
    {16, 17, 20, 21, 24, 25, 28, 29},
    {18, 19, 22, 23, 26, 27, 30, 31},
    {32, 33, 36, 37, 40, 41, 44, 45},
    {34, 35, 38, 39, 42, 43, 46, 47},
    {48, 49, 52, 53, 56, 57, 60, 61},
    {50, 51, 54, 55, 58, 59, 62, 63},
};

constexpr uint8_t kBlockTable16[8][4] = {
    { 0,  2,  8, 10},
    { 1,  3,  9, 11},
    { 4,  6, 12, 14},
    { 5,  7, 13, 15},
    {16, 18, 24, 26},
    {17, 19, 25, 27},
    {20, 22, 28, 30},
    {21, 23, 29, 31},
};

constexpr uint8_t kBlockTable16S[8][4] = {
    { 0,  2, 16, 18},
    { 1,  3, 17, 19},
    { 8, 10, 24, 26},
    { 9, 11, 25, 27},
    { 4,  6, 20, 22},
    { 5,  7, 21, 23},
    {12, 14, 28, 30},
    {13, 15, 29, 31},
};

constexpr uint8_t kBlockTableZ16[8][4] = {
    {24, 26, 16, 18},
    {25, 27, 17, 19},
    {28, 30, 20, 22},
    {29, 31, 21, 23},
    { 8, 10,  0,  2},
    { 9, 11,  1,  3},
    {12, 14,  4,  6},
    {13, 15,  5,  7},
};

constexpr uint8_t kBlockTableZ16S[8][4] = {
    {24, 26,  8, 10},
    {25, 27,  9, 11},
    {16, 18,  0,  2},
    {17, 19,  1,  3},
    {28, 30, 12, 14},
    {29, 31, 13, 15},
    {20, 22,  4,  6},
    {21, 23,  5,  7},
};

constexpr uint8_t kColumnTable16[2][16] = {
    { 0,  2,  8, 10, 16, 18, 24, 26,  1,  3,  9, 11, 17, 19, 25, 27},
    { 4,  6, 12, 14, 20, 22, 28, 30,  5,  7, 13, 15, 21, 23, 29, 31},
};

constexpr uint8_t kColumnTable8[16][16] = {
    {  0,   4,  16,  20,  32,  36,  48,  52,   2,   6,  18,  22,  34,  38,  50,  54},
    {  8,  12,  24,  28,  40,  44,  56,  60,  10,  14,  26,  30,  42,  46,  58,  62},
    { 33,  37,  49,  53,   1,   5,  17,  21,  35,  39,  51,  55,   3,   7,  19,  23},
    { 41,  45,  57,  61,   9,  13,  25,  29,  43,  47,  59,  63,  11,  15,  27,  31},
    { 96, 100, 112, 116,  64,  68,  80,  84,  98, 102, 114, 118,  66,  70,  82,  86},
    {104, 108, 120, 124,  72,  76,  88,  92, 106, 110, 122, 126,  74,  78,  90,  94},
    { 65,  69,  81,  85,  97, 101, 113, 117,  67,  71,  83,  87,  99, 103, 115, 119},
    { 73,  77,  89,  93, 105, 109, 121, 125,  75,  79,  91,  95, 107, 111, 123, 127},
    {128, 132, 144, 148, 160, 164, 176, 180, 130, 134, 146, 150, 162, 166, 178, 182},
    {136, 140, 152, 156, 168, 172, 184, 188, 138, 142, 154, 158, 170, 174, 186, 190},
    {161, 165, 177, 181, 129, 133, 145, 149, 163, 167, 179, 183, 131, 135, 147, 151},
    {169, 173, 185, 189, 137, 141, 153, 157, 171, 175, 187, 191, 139, 143, 155, 159},
    {224, 228, 240, 244, 192, 196, 208, 212, 226, 230, 242, 246, 194, 198, 210, 214},
    {232, 236, 248, 252, 200, 204, 216, 220, 234, 238, 250, 254, 202, 206, 218, 222},
    {193, 197, 209, 213, 225, 229, 241, 245, 195, 199, 211, 215, 227, 231, 243, 247},
    {201, 205, 217, 221, 233, 237, 249, 253, 203, 207, 219, 223, 235, 239, 251, 255},
};

constexpr uint16_t kColumnTable4[16][32] = {
    {  0,   8,  32,  40,  64,  72,  96, 104,   2,  10,  34,  42,  66,  74,  98, 106,   4,  12,  36,  44,  68,  76, 100, 108,   6,  14,  38,  46,  70,  78, 102, 110},
    { 16,  24,  48,  56,  80,  88, 112, 120,  18,  26,  50,  58,  82,  90, 114, 122,  20,  28,  52,  60,  84,  92, 116, 124,  22,  30,  54,  62,  86,  94, 118, 126},
    { 65,  73,  97, 105,   1,   9,  33,  41,  67,  75,  99, 107,   3,  11,  35,  43,  69,  77, 101, 109,   5,  13,  37,  45,  71,  79, 103, 111,   7,  15,  39,  47},
    { 81,  89, 113, 121,  17,  25,  49,  57,  83,  91, 115, 123,  19,  27,  51,  59,  85,  93, 117, 125,  21,  29,  53,  61,  87,  95, 119, 127,  23,  31,  55,  63},
    {192, 200, 224, 232, 128, 136, 160, 168, 194, 202, 226, 234, 130, 138, 162, 170, 196, 204, 228, 236, 132, 140, 164, 172, 198, 206, 230, 238, 134, 142, 166, 174},
    {208, 216, 240, 248, 144, 152, 176, 184, 210, 218, 242, 250, 146, 154, 178, 186, 212, 220, 244, 252, 148, 156, 180, 188, 214, 222, 246, 254, 150, 158, 182, 190},
    {129, 137, 161, 169, 193, 201, 225, 233, 131, 139, 163, 171, 195, 203, 227, 235, 133, 141, 165, 173, 197, 205, 229, 237, 135, 143, 167, 175, 199, 207, 231, 239},
    {145, 153, 177, 185, 209, 217, 241, 249, 147, 155, 179, 187, 211, 219, 243, 251, 149, 157, 181, 189, 213, 221, 245, 253, 151, 159, 183, 191, 215, 223, 247, 255},
    {256, 264, 288, 296, 320, 328, 352, 360, 258, 266, 290, 298, 322, 330, 354, 362, 260, 268, 292, 300, 324, 332, 356, 364, 262, 270, 294, 302, 326, 334, 358, 366},
    {272, 280, 304, 312, 336, 344, 368, 376, 274, 282, 306, 314, 338, 346, 370, 378, 276, 284, 308, 316, 340, 348, 372, 380, 278, 286, 310, 318, 342, 350, 374, 382},
    {321, 329, 353, 361, 257, 265, 289, 297, 323, 331, 355, 363, 259, 267, 291, 299, 325, 333, 357, 365, 261, 269, 293, 301, 327, 335, 359, 367, 263, 271, 295, 303},
    {337, 345, 369, 377, 273, 281, 305, 313, 339, 347, 371, 379, 275, 283, 307, 315, 341, 349, 373, 381, 277, 285, 309, 317, 343, 351, 375, 383, 279, 287, 311, 319},
    {448, 456, 480, 488, 384, 392, 416, 424, 450, 458, 482, 490, 386, 394, 418, 426, 452, 460, 484, 492, 388, 396, 420, 428, 454, 462, 486, 494, 390, 398, 422, 430},
    {464, 472, 496, 504, 400, 408, 432, 440, 466, 474, 498, 506, 402, 410, 434, 442, 468, 476, 500, 508, 404, 412, 436, 444, 470, 478, 502, 510, 406, 414, 438, 446},
    {385, 393, 417, 425, 449, 457, 481, 489, 387, 395, 419, 427, 451, 459, 483, 491, 389, 397, 421, 429, 453, 461, 485, 493, 391, 399, 423, 431, 455, 463, 487, 495},
    {401, 409, 433, 441, 465, 473, 497, 505, 403, 411, 435, 443, 467, 475, 499, 507, 405, 413, 437, 445, 469, 477, 501, 509, 407, 415, 439, 447, 471, 479, 503, 511},
};

inline uint32_t addr32Like(uint32_t base, uint32_t bw, uint32_t x, uint32_t y,
                           const uint8_t (&bt)[4][8]) noexcept
{
    const uint32_t pagesPerRow = (bw != 0u) ? bw : 1u;
    const uint32_t page = (base >> 5u) + (y >> 5u) * pagesPerRow + (x >> 6u);
    const uint32_t blockId = (base & 0x1Fu) + bt[(y >> 3u) & 3u][(x >> 3u) & 7u];
    const uint32_t addr = (page << 13u) + ((blockId >> 5u) << 13u) + (blockId & 0x1Fu) * 256u +
                          static_cast<uint32_t>(kColumnTable32[y & 7u][x & 7u]) * 4u;
    return addr & (kGsVramSize - 4u);
}

inline uint32_t addr16Like(uint32_t base, uint32_t bw, uint32_t x, uint32_t y,
                           const uint8_t (&bt)[8][4]) noexcept
{
    const uint32_t pagesPerRow = (bw != 0u) ? bw : 1u;
    const uint32_t page = (base >> 5u) + (y >> 6u) * pagesPerRow + (x >> 6u);
    const uint32_t blockId = (base & 0x1Fu) + bt[(y >> 3u) & 7u][(x >> 4u) & 3u];
    const uint32_t colOff = ((y >> 1u) & 3u) * 64u;
    const uint32_t addr = (page << 13u) + ((blockId >> 5u) << 13u) + (blockId & 0x1Fu) * 256u +
                          colOff + static_cast<uint32_t>(kColumnTable16[y & 1u][x & 15u]) * 2u;
    return addr & (kGsVramSize - 2u);
}

inline uint32_t addrPsmT8(uint32_t base, uint32_t bw, uint32_t x, uint32_t y) noexcept
{
    const uint32_t pagesPerRow = ((bw >> 1u) != 0u) ? (bw >> 1u) : 1u;
    const uint32_t page = (base >> 5u) + (y >> 6u) * pagesPerRow + (x >> 7u);
    const uint32_t blockId = (base & 0x1Fu) + kBlockTable32[(y >> 4u) & 3u][(x >> 4u) & 7u];
    const uint32_t addr = (page << 13u) + ((blockId >> 5u) << 13u) + (blockId & 0x1Fu) * 256u +
                          static_cast<uint32_t>(kColumnTable8[y & 15u][x & 15u]);
    return addr & (kGsVramSize - 1u);
}

inline uint32_t addrPsmT4Nibble(uint32_t base, uint32_t bw, uint32_t x, uint32_t y) noexcept
{
    const uint32_t pagesPerRow = ((bw >> 1u) != 0u) ? (bw >> 1u) : 1u;
    const uint32_t page = (base >> 5u) + (y >> 7u) * pagesPerRow + (x >> 7u);
    const uint32_t blockId = (base & 0x1Fu) + kBlockTable16[(y >> 4u) & 7u][(x >> 5u) & 3u];
    const uint32_t nib = (page << 14u) + ((blockId >> 5u) << 14u) + (blockId & 0x1Fu) * 512u +
                         static_cast<uint32_t>(kColumnTable4[y & 15u][x & 31u]);
    return nib & ((kGsVramSize * 2u) - 1u);
}

inline uint32_t swizzleClutIndexCSM1(uint32_t idx) noexcept
{
    return (idx & ~0x18u) | ((idx & 0x08u) << 1u) | ((idx & 0x10u) >> 1u);
}

inline bool isFourBitIndexed(uint8_t psm) noexcept
{
    return psm == GS_PSM_T4 || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH;
}

inline bool isEightBitIndexed(uint8_t psm) noexcept
{
    return psm == GS_PSM_T8 || psm == GS_PSM_T8H;
}

inline bool isColorPsm(uint8_t psm) noexcept
{
    return psm == GS_PSM_CT32 || psm == GS_PSM_CT24 ||
           psm == GS_PSM_CT16 || psm == GS_PSM_CT16S;
}

inline bool isPowerOfTwo(uint32_t v) noexcept
{
    return v != 0u && (v & (v - 1u)) == 0u;
}

inline uint32_t rgba5551ToRgba8888DisplayLe(uint16_t raw) noexcept
{
    const uint32_t r = raw & 31u;
    const uint32_t g = (raw >> 5u) & 31u;
    const uint32_t b = (raw >> 10u) & 31u;
    return ((r << 3u) | (r >> 2u)) |
           (((g << 3u) | (g >> 2u)) << 8u) |
           (((b << 3u) | (b >> 2u)) << 16u) |
           ((raw & 0x8000u) ? 0x80000000u : 0u);
}

struct CrtcCircuit
{
    bool     enabled = false;
    uint32_t fbp     = 0u;
    uint32_t fbw     = 1u;
    uint8_t  psm     = 0u;
    uint32_t dbx     = 0u;
    uint32_t dby     = 0u;
    int32_t  dx      = 0;
    int32_t  dy      = 0;
    int32_t  dw      = 0;
    int32_t  dh      = 0;
    int32_t  hdiv    = 1;
    int32_t  vdiv    = 1;
};

inline CrtcCircuit decodeCircuit(bool enabled, uint64_t dispfb, uint64_t display,
                                 bool halfHeightBuffer) noexcept
{
    CrtcCircuit c{};
    c.fbp  = static_cast<uint32_t>(dispfb & 0x1FFu);
    c.fbw  = std::max<uint32_t>(1u, static_cast<uint32_t>((dispfb >> 9u) & 0x3Fu));
    c.psm  = static_cast<uint8_t>((dispfb >> 15u) & 0x1Fu);
    c.dbx  = static_cast<uint32_t>((dispfb >> 32u) & 0x7FFu);
    c.dby  = static_cast<uint32_t>((dispfb >> 43u) & 0x7FFu);
    c.dx   = static_cast<int32_t>(display & 0xFFFu);
    c.dy   = static_cast<int32_t>((display >> 12u) & 0x7FFu);
    c.hdiv = static_cast<int32_t>((display >> 23u) & 0xFu) + 1;
    c.vdiv = (static_cast<int32_t>((display >> 27u) & 0x3u) + 1) * (halfHeightBuffer ? 2 : 1);
    c.dw   = static_cast<int32_t>((display >> 32u) & 0xFFFu) + 1;
    c.dh   = static_cast<int32_t>((display >> 44u) & 0x7FFu) + 1;
    c.enabled = enabled && display != 0u && c.dw >= c.hdiv && c.dh >= c.vdiv;
    return c;
}

struct ColorTarget
{
    uint32_t fbp             = 0u;           // PS2 page base (0..511)
    uint32_t fbw             = 10u;          // PS2 buffer width in 64px units
    uint8_t  psm             = GS_PSM_CT32;
    uint32_t width           = 640u;         // RSX surface width (clamp(fbw*64, 64, 1024))
    uint32_t height          = kTargetHeight;// RSX surface height (512 handles 224/448/512)
    uint32_t pitch           = 0u;           // align_up(width * 4, 128)
    void    *vramPtr         = nullptr;      // rsxMemalign(128, height * pitch)
    uint32_t rsxOffset       = 0u;
    uint32_t gpuWriteEpoch         = 0u;           // globalEpoch at last GPU draw/clear/sync-from-cpu
    uint32_t cpuSyncedEpoch        = 0u;
    uint32_t cpuCheckedUploadEpoch = 0u;           // cpuUploadEpoch at last negative IsTargetCpuFresher scan
    uint32_t maskHeight            = 0u;           // observed active height for pageMask
    uint64_t pageMask[kGsPageWords]{};
    bool     hasGpuContent   = false;
    bool     needsTexBarrier = false;
    uint32_t lastUseStamp    = 0u;
    bool     allocated       = false;
};

struct DepthTarget
{
    uint32_t zbp          = 0u;
    uint32_t width        = kDepthTargetW;
    uint32_t height       = kDepthTargetH;
    uint32_t pitch        = kDepthPitch;
    void    *vramPtr      = nullptr;
    uint32_t rsxOffset    = 0u;
    uint32_t lastUseStamp = 0u;
    bool     allocated    = false;
};

struct PresentDumpInfo
{
    bool           valid  = false;
    uint32_t       source = 0u; // 1=gpu_rt (A8R8G8B8 BE), 2=cpu_vram (RGBA bytes)
    uint32_t       fbp    = 0u;
    const uint8_t *pixels = nullptr;
    uint32_t       pitch  = 0u;
    uint32_t       x0     = 0u;
    uint32_t       y0     = 0u;
    uint32_t       width  = 0u;
    uint32_t       height = 0u;
};

inline uint32_t psmTransferBpp(uint8_t psm) noexcept
{
    switch (psm) {
    case GS_PSM_CT32:
    case GS_PSM_Z32:
        return 32u;
    case GS_PSM_CT24:
    case GS_PSM_Z24:
        return 24u;
    case GS_PSM_CT16:
    case GS_PSM_CT16S:
    case GS_PSM_Z16:
    case GS_PSM_Z16S:
        return 16u;
    case GS_PSM_T8:
    case GS_PSM_T8H:
        return 8u;
    case GS_PSM_T4:
    case GS_PSM_T4HL:
    case GS_PSM_T4HH:
        return 4u;
    default:
        return 32u;
    }
}

inline uint32_t rgba5551ToRgba8888Le(uint16_t c) noexcept
{
    const uint32_t r = ((c >> 0u) & 0x1Fu) << 3u;
    const uint32_t g = ((c >> 5u) & 0x1Fu) << 3u;
    const uint32_t b = ((c >> 10u) & 0x1Fu) << 3u;
    const uint32_t a = ((c >> 15u) & 0x01u) << 7u;
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

inline uint32_t applyTexaLe(const GSTexaReg &texa, uint8_t psm, uint32_t texelLe) noexcept
{
    if (psm == GS_PSM_CT32)
        return texelLe;
    const uint8_t r = static_cast<uint8_t>(texelLe & 0xFFu);
    const uint8_t g = static_cast<uint8_t>((texelLe >> 8u) & 0xFFu);
    const uint8_t b = static_cast<uint8_t>((texelLe >> 16u) & 0xFFu);
    const bool rgbZero = (r == 0u && g == 0u && b == 0u);
    uint8_t a = static_cast<uint8_t>((texelLe >> 24u) & 0xFFu);
    if (psm == GS_PSM_CT24 || psm == GS_PSM_Z24) {
        a = (texa.aem && rgbZero) ? 0u : texa.ta0;
    } else if (psm == GS_PSM_CT16 || psm == GS_PSM_CT16S || psm == GS_PSM_Z16 || psm == GS_PSM_Z16S) {
        a = ((a & 0x80u) != 0u) ? texa.ta1 : ((texa.aem && rgbZero) ? 0u : texa.ta0);
    }
    return (texelLe & 0x00FFFFFFu) | (static_cast<uint32_t>(a) << 24u);
}

// Convert logical LE RGBA (r | g<<8 | b<<16 | a<<24) to memory byte order [R, G, B, A]
// matching PS2 PSMCT32 raw words (sampled by RSX as A8R8G8B8 with REMAP(B, A, R, G)).
inline uint32_t rgbaLeToRsxRawBytes(uint32_t rgbaLe) noexcept
{
    return ps3::host_to_le32(rgbaLe);
}

inline uint64_t fnv1a64(const void *data, size_t len, uint64_t seed = 14695981039346656037ull) noexcept
{
    const auto *p = static_cast<const uint8_t *>(data);
    constexpr uint64_t kMul1 = 0x9E3779B185EBCA87ull;
    constexpr uint64_t kMul2 = 0xC2B2AE3D27D4EB4Full;
    uint64_t h1 = seed ^ (static_cast<uint64_t>(len) * kMul1);
    uint64_t h2 = seed + 0x9E3779B97F4A7C15ull;

    size_t i = 0u;
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
        const auto *w = reinterpret_cast<const uint64_t *>(p);
        const size_t nWords = len >> 3u;
        size_t wi = 0u;
        for (; wi + 4u <= nWords; wi += 4u) {
            h1 = (h1 ^ w[wi + 0u]) * kMul1;
            h2 = (h2 ^ w[wi + 1u]) * kMul2;
            h1 = (h1 ^ w[wi + 2u]) * kMul1;
            h2 = (h2 ^ w[wi + 3u]) * kMul2;
        }
        for (; wi < nWords; ++wi) {
            h1 = (h1 ^ w[wi]) * kMul1;
        }
        i = nWords << 3u;
    } else {
        for (; i + 32u <= len; i += 32u) {
            uint64_t w0 = 0ull, w1 = 0ull, w2 = 0ull, w3 = 0ull;
            std::memcpy(&w0, p + i +  0u, 8u);
            std::memcpy(&w1, p + i +  8u, 8u);
            std::memcpy(&w2, p + i + 16u, 8u);
            std::memcpy(&w3, p + i + 24u, 8u);
            h1 = (h1 ^ w0) * kMul1;
            h2 = (h2 ^ w1) * kMul2;
            h1 = (h1 ^ w2) * kMul1;
            h2 = (h2 ^ w3) * kMul2;
        }
        for (; i + 8u <= len; i += 8u) {
            uint64_t w0 = 0ull;
            std::memcpy(&w0, p + i, 8u);
            h1 = (h1 ^ w0) * kMul1;
        }
    }
    if (i < len) {
        uint64_t tail = 0ull;
        for (size_t b = 0u; i + b < len; ++b) {
            tail |= static_cast<uint64_t>(p[i + b]) << (b * 8u);
        }
        h1 = (h1 ^ tail) * kMul1;
    }
    h1 ^= (h2 >> 29u) ^ (h2 << 35u);
    h1 ^= h1 >> 33u;
    h1 *= 0xFF51AFD7ED558CCDull;
    h1 ^= h1 >> 33u;
    return h1;
}

inline uint64_t computeSampleSig(const uint8_t *data, uint32_t len, uint32_t third) noexcept
{
    if (__builtin_expect(len < 8u, 0))
        return fnv1a64(data, len);
    const uint32_t maxOff = len - 8u;
    const uint32_t o0 = 0u;
    const uint32_t o1 = third & ~7u;
    const uint32_t o2 = (third * 2u) & ~7u;
    const uint32_t o3 = maxOff;
    uint64_t w0 = 0ull, w1 = 0ull, w2 = 0ull, w3 = 0ull;
    std::memcpy(&w0, data + o0, 8u);
    std::memcpy(&w1, data + o1, 8u);
    std::memcpy(&w2, data + o2, 8u);
    std::memcpy(&w3, data + o3, 8u);
    uint64_t h = (w0 ^ 0x9E3779B185EBCA87ull) * 0xC2B2AE3D27D4EB4Full;
    h = (h ^ w1) * 0x9E3779B185EBCA87ull;
    h = (h ^ w2) * 0xC2B2AE3D27D4EB4Full;
    h = (h ^ w3) * 0x9E3779B185EBCA87ull;
    return h ^ (h >> 33u);
}

inline uint32_t fnv1a32(const void *data, size_t len, uint32_t seed = 2166136261u) noexcept
{
    const auto *p = static_cast<const uint8_t *>(data);
    uint32_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
}

#if PS3_NATIVE_BIG_ENDIAN
constexpr uint64_t kCt24Mask64 = 0xFFFFFF00FFFFFF00ull;
#else
constexpr uint64_t kCt24Mask64 = 0x00FFFFFF00FFFFFFull;
#endif

inline void ppuGddrWriteBarrier() noexcept
{
#if defined(__PPU__) || defined(__powerpc__) || defined(__powerpc64__)
    __asm__ __volatile__("eieio" ::: "memory");
#endif
}

inline uint64_t finishBlockHash128To64(uint64_t lo, uint64_t hi) noexcept
{
    uint64_t h = lo ^ ((hi >> 29u) | (hi << 35u));
    h ^= h >> 33u;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33u;
    h ^= hi;
    h *= 0xC4CEB9FE1A85EC53ull;
    h ^= h >> 33u;
    return h;
}

#ifdef __ALTIVEC__
struct BlockHash256Acc
{
    __vector unsigned int v0;
    __vector unsigned int v1;
    __vector unsigned int v2;
    __vector unsigned int v3;

    inline BlockHash256Acc() noexcept
        : v0{0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu},
          v1{0x165667B1u, 0x9E3779F9u, 0x85EBCA6Bu, 0xC2B2AE35u},
          v2{0x243F6A88u, 0x85A308D3u, 0x13198A2Eu, 0x03707344u},
          v3{0xA4093822u, 0x299F31D0u, 0x082EFA98u, 0xEC4E6C89u}
    {}

    inline void mix4(__vector unsigned int q0,
                     __vector unsigned int q1,
                     __vector unsigned int q2,
                     __vector unsigned int q3) noexcept
    {
        const __vector unsigned int r13 = {13u, 13u, 13u, 13u};
        const __vector unsigned int r17 = {17u, 17u, 17u, 17u};
        const __vector unsigned int r7  = { 7u,  7u,  7u,  7u};
        const __vector unsigned int r11 = {11u, 11u, 11u, 11u};

        v0 = vec_add(v0, q0);
        v1 = vec_add(v1, q1);
        v2 = vec_add(v2, q2);
        v3 = vec_add(v3, q3);

        v0 = vec_rl(vec_xor(v0, v1), r13);
        v2 = vec_rl(vec_xor(v2, v3), r17);
        v1 = vec_add(v1, v2);
        v3 = vec_add(v3, v0);
        const __vector unsigned int t1 = vec_rl(vec_xor(v1, v2), r7);
        const __vector unsigned int t3 = vec_rl(vec_xor(v3, v0), r11);
        v1 = vec_sld(t1, t1, 4);
        v3 = vec_sld(t3, t3, 12);
    }

    inline __vector unsigned int foldVec() const noexcept
    {
        const __vector unsigned int r15 = {15u, 15u, 15u, 15u};
        const __vector unsigned int r9  = { 9u,  9u,  9u,  9u};
        __vector unsigned int a = vec_xor(v0, vec_sld(v1, v1, 4));
        __vector unsigned int b = vec_xor(v2, vec_sld(v3, v3, 12));
        a = vec_add(a, b);
        b = vec_rl(vec_xor(b, vec_sld(a, a, 8)), r15);
        a = vec_add(a, b);
        return vec_xor(a, vec_rl(vec_sld(b, b, 4), r9));
    }
};

inline uint64_t finishFoldedU32x4(const unsigned int folded[4]) noexcept
{
#if PS3_NATIVE_BIG_ENDIAN
    uint64_t lo = 0ull, hi = 0ull;
    std::memcpy(&lo, &folded[0], 8u);
    std::memcpy(&hi, &folded[2], 8u);
    return finishBlockHash128To64(lo, hi);
#else
    const uint64_t lo = (static_cast<uint64_t>(folded[0]) << 32u) | static_cast<uint64_t>(folded[1]);
    const uint64_t hi = (static_cast<uint64_t>(folded[2]) << 32u) | static_cast<uint64_t>(folded[3]);
    return finishBlockHash128To64(lo, hi);
#endif
}

template <uint8_t Mode = 0u>
struct PendingBlockHashBatch
{
    static constexpr uint32_t kCap = 64u;
    alignas(16) unsigned int folded[kCap][4];
    uint16_t                 blks[kCap];
    uint32_t                 count = 0u;

    // Only [0, count) is live. Avoid clearing 1152 B on every small upload,
    // including CLUT transfers that never push a hash.
    PendingBlockHashBatch() noexcept {}

    inline void push(uint32_t blk, __vector unsigned int vFold,
                     uint64_t *blockHashArr, uint32_t *blockHashEpochArr,
                     uint8_t *blockHashModeArr, uint32_t nextEpoch) noexcept
    {
        const uint32_t idx = count;
        vec_st(vFold, 0, &folded[idx][0]);
        blks[idx] = static_cast<uint16_t>(blk);
        if (++count == kCap)
            flush(blockHashArr, blockHashEpochArr, blockHashModeArr, nextEpoch);
    }

    inline void flush(uint64_t *blockHashArr, uint32_t *blockHashEpochArr,
                      uint8_t *blockHashModeArr, uint32_t nextEpoch) noexcept
    {
        if (count == 0u)
            return;
        if (nextEpoch != UINT32_MAX) {
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t blk     = blks[i];
                blockHashArr[blk]      = finishFoldedU32x4(folded[i]);
                blockHashEpochArr[blk] = nextEpoch;
                blockHashModeArr[blk]  = Mode;
            }
        }
        count = 0u;
    }
};

template <bool AlignedSrc>
inline __vector unsigned char loadVec16(const uint8_t *p, __vector unsigned char perm) noexcept
{
    if constexpr (AlignedSrc) {
        (void)perm;
        return vec_ld(0, p);
    } else {
        const __vector unsigned char v0 = vec_ld( 0, p);
        const __vector unsigned char v1 = vec_ld(15, p);
        return vec_perm(v0, v1, perm);
    }
}

template <bool AlignedSrc>
inline void loadVec32(const uint8_t *p, __vector unsigned char perm,
                      __vector unsigned char &out0, __vector unsigned char &out1) noexcept
{
    if constexpr (AlignedSrc) {
        (void)perm;
        out0 = vec_ld( 0, p);
        out1 = vec_ld(16, p);
    } else {
        const __vector unsigned char v0 = vec_ld( 0, p);
        const __vector unsigned char v1 = vec_ld(16, p);
        const __vector unsigned char v2 = vec_ld(31, p);
        out0 = vec_perm(v0, v1, perm);
        out1 = vec_perm(v1, v2, perm);
    }
}

// Block-major AltiVec swizzlers: write 16 contiguous 16B qwords to 16B-aligned dstBlk
// and return the folded 128-bit vector hash computed directly in registers.
template <bool AlignedSrc, bool DoHash = true>
inline __vector unsigned int swizzleBlockCT32Vec(const uint8_t *srcBase, uint32_t rowStride,
                                                 uint8_t *dstBlk,
                                                 __vector unsigned char perm) noexcept
{
    const __vector unsigned char kPermLo64 = {
         0, 1, 2, 3, 4, 5, 6, 7, 16,17,18,19,20,21,22,23
    };
    const __vector unsigned char kPermHi64 = {
         8, 9,10,11,12,13,14,15, 24,25,26,27,28,29,30,31
    };

    BlockHash256Acc acc;
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint8_t *row0 = srcBase + static_cast<size_t>(c * 2u) * rowStride;
        const uint8_t *row1 = row0 + rowStride;
        __vector unsigned char r0a, r0b, r1a, r1b;
        loadVec32<AlignedSrc>(row0, perm, r0a, r0b);
        loadVec32<AlignedSrc>(row1, perm, r1a, r1b);

        const __vector unsigned char q0 = vec_perm(r0a, r1a, kPermLo64);
        const __vector unsigned char q1 = vec_perm(r0a, r1a, kPermHi64);
        const __vector unsigned char q2 = vec_perm(r0b, r1b, kPermLo64);
        const __vector unsigned char q3 = vec_perm(r0b, r1b, kPermHi64);

        const int off = static_cast<int>(c * 64u);
        vec_st(q0, off +  0, dstBlk);
        vec_st(q1, off + 16, dstBlk);
        vec_st(q2, off + 32, dstBlk);
        vec_st(q3, off + 48, dstBlk);
        if constexpr (DoHash) {
            acc.mix4((__vector unsigned int)q0, (__vector unsigned int)q1,
                     (__vector unsigned int)q2, (__vector unsigned int)q3);
        }
    }
    if constexpr (DoHash)
        return acc.foldVec();
    else
        return (__vector unsigned int){0u, 0u, 0u, 0u};
}

template <bool AlignedSrc, bool DoHash = true>
inline __vector unsigned int swizzleBlockT8Vec(const uint8_t *srcBase, uint32_t rowStride,
                                               uint8_t *dstBlk,
                                               __vector unsigned char perm) noexcept
{
    const __vector unsigned char kPermLo64 = {
         0, 1, 2, 3, 4, 5, 6, 7, 16,17,18,19,20,21,22,23
    };
    const __vector unsigned char kPermHi64 = {
         8, 9,10,11,12,13,14,15, 24,25,26,27,28,29,30,31
    };
    const __vector unsigned char kT8PermA = {
         0,20, 8,28, 1,21, 9,29,  2,22,10,30, 3,23,11,31
    };
    const __vector unsigned char kT8PermB = {
         4,16,12,24, 5,17,13,25,  6,18,14,26, 7,19,15,27
    };

    BlockHash256Acc acc;
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint8_t *row0 = srcBase + static_cast<size_t>(c * 4u) * rowStride;
        const uint8_t *row1 = row0 + rowStride;
        const uint8_t *row2 = row1 + rowStride;
        const uint8_t *row3 = row2 + rowStride;

        const __vector unsigned char r0 = loadVec16<AlignedSrc>(row0, perm);
        const __vector unsigned char r1 = loadVec16<AlignedSrc>(row1, perm);
        const __vector unsigned char r2 = loadVec16<AlignedSrc>(row2, perm);
        const __vector unsigned char r3 = loadVec16<AlignedSrc>(row3, perm);

        const __vector unsigned char e02_a = vec_perm(r0, r2, kT8PermA);
        const __vector unsigned char e02_b = vec_perm(r0, r2, kT8PermB);
        const __vector unsigned char e13_a = vec_perm(r1, r3, kT8PermA);
        const __vector unsigned char e13_b = vec_perm(r1, r3, kT8PermB);

        const __vector unsigned char q0 = vec_perm(e02_a, e13_a, kPermLo64);
        const __vector unsigned char q1 = vec_perm(e02_a, e13_a, kPermHi64);
        const __vector unsigned char q2 = vec_perm(e02_b, e13_b, kPermLo64);
        const __vector unsigned char q3 = vec_perm(e02_b, e13_b, kPermHi64);

        const int off = static_cast<int>(c * 64u);
        if ((c & 1u) == 0u) {
            vec_st(q0, off +  0, dstBlk);
            vec_st(q1, off + 16, dstBlk);
            vec_st(q2, off + 32, dstBlk);
            vec_st(q3, off + 48, dstBlk);
            if constexpr (DoHash) {
                acc.mix4((__vector unsigned int)q0, (__vector unsigned int)q1,
                         (__vector unsigned int)q2, (__vector unsigned int)q3);
            }
        } else {
            vec_st(q2, off +  0, dstBlk);
            vec_st(q3, off + 16, dstBlk);
            vec_st(q0, off + 32, dstBlk);
            vec_st(q1, off + 48, dstBlk);
            if constexpr (DoHash) {
                acc.mix4((__vector unsigned int)q2, (__vector unsigned int)q3,
                         (__vector unsigned int)q0, (__vector unsigned int)q1);
            }
        }
    }
    if constexpr (DoHash)
        return acc.foldVec();
    else
        return (__vector unsigned int){0u, 0u, 0u, 0u};
}

template <bool AlignedSrc, bool DoHash = true>
inline __vector unsigned int swizzleBlockT4Vec(const uint8_t *srcBase, uint32_t rowStride,
                                               uint8_t *dstBlk,
                                               __vector unsigned char perm) noexcept
{
    const __vector unsigned char kPermLo64 = {
         0, 1, 2, 3, 4, 5, 6, 7, 16,17,18,19,20,21,22,23
    };
    const __vector unsigned char kPermHi64 = {
         8, 9,10,11,12,13,14,15, 24,25,26,27,28,29,30,31
    };
    const __vector unsigned char kT4Transpose = {
         0, 4, 8,12, 1, 5, 9,13,  2, 6,10,14, 3, 7,11,15
    };
    const __vector unsigned char kT4PairA = {
         0, 1, 2, 3,16,17,18,19,  4, 5, 6, 7,20,21,22,23
    };
    const __vector unsigned char kT4PairB = {
         8, 9,10,11,24,25,26,27, 12,13,14,15,28,29,30,31
    };
    const __vector unsigned char v0F = {
        0x0F,0x0F,0x0F,0x0F, 0x0F,0x0F,0x0F,0x0F,
        0x0F,0x0F,0x0F,0x0F, 0x0F,0x0F,0x0F,0x0F
    };
    const __vector unsigned char vF0 = {
        0xF0,0xF0,0xF0,0xF0, 0xF0,0xF0,0xF0,0xF0,
        0xF0,0xF0,0xF0,0xF0, 0xF0,0xF0,0xF0,0xF0
    };
    const __vector unsigned char v4 = {
        4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4
    };

    BlockHash256Acc acc;
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint8_t *row0 = srcBase + static_cast<size_t>(c * 4u) * rowStride;
        const uint8_t *row1 = row0 + rowStride;
        const uint8_t *row2 = row1 + rowStride;
        const uint8_t *row3 = row2 + rowStride;

        const __vector unsigned char r0 = loadVec16<AlignedSrc>(row0, perm);
        const __vector unsigned char r1 = loadVec16<AlignedSrc>(row1, perm);
        const __vector unsigned char r2 = loadVec16<AlignedSrc>(row2, perm);
        const __vector unsigned char r3 = loadVec16<AlignedSrc>(row3, perm);

        const __vector unsigned char t0 = vec_perm(r0, r0, kT4Transpose);
        const __vector unsigned char t1 = vec_perm(r1, r1, kT4Transpose);
        const __vector unsigned char t2 = vec_perm(r2, r2, kT4Transpose);
        const __vector unsigned char t3 = vec_perm(r3, r3, kT4Transpose);

        const __vector unsigned char lo0 = vec_and(t0, v0F);
        const __vector unsigned char hi0 = vec_sr(t0, v4);
        const __vector unsigned char lo1 = vec_and(t1, v0F);
        const __vector unsigned char hi1 = vec_sr(t1, v4);
        const __vector unsigned char p0A = vec_perm(lo0, hi0, kT4PairA);
        const __vector unsigned char p0B = vec_perm(lo0, hi0, kT4PairB);
        const __vector unsigned char p1A = vec_perm(lo1, hi1, kT4PairA);
        const __vector unsigned char p1B = vec_perm(lo1, hi1, kT4PairB);

        const __vector unsigned char h2lo = vec_sl(t2, v4);
        const __vector unsigned char h2hi = vec_and(t2, vF0);
        const __vector unsigned char h3lo = vec_sl(t3, v4);
        const __vector unsigned char h3hi = vec_and(t3, vF0);
        const __vector unsigned char h2A  = vec_perm(h2lo, h2hi, kT4PairB);
        const __vector unsigned char h2B  = vec_perm(h2lo, h2hi, kT4PairA);
        const __vector unsigned char h3A  = vec_perm(h3lo, h3hi, kT4PairB);
        const __vector unsigned char h3B  = vec_perm(h3lo, h3hi, kT4PairA);

        const __vector unsigned char e02_a = vec_or(p0A, h2A);
        const __vector unsigned char e02_b = vec_or(p0B, h2B);
        const __vector unsigned char e13_a = vec_or(p1A, h3A);
        const __vector unsigned char e13_b = vec_or(p1B, h3B);

        const __vector unsigned char q0 = vec_perm(e02_a, e13_a, kPermLo64);
        const __vector unsigned char q1 = vec_perm(e02_a, e13_a, kPermHi64);
        const __vector unsigned char q2 = vec_perm(e02_b, e13_b, kPermLo64);
        const __vector unsigned char q3 = vec_perm(e02_b, e13_b, kPermHi64);

        const int off = static_cast<int>(c * 64u);
        if ((c & 1u) == 0u) {
            vec_st(q0, off +  0, dstBlk);
            vec_st(q1, off + 16, dstBlk);
            vec_st(q2, off + 32, dstBlk);
            vec_st(q3, off + 48, dstBlk);
            if constexpr (DoHash) {
                acc.mix4((__vector unsigned int)q0, (__vector unsigned int)q1,
                         (__vector unsigned int)q2, (__vector unsigned int)q3);
            }
        } else {
            vec_st(q2, off +  0, dstBlk);
            vec_st(q3, off + 16, dstBlk);
            vec_st(q0, off + 32, dstBlk);
            vec_st(q1, off + 48, dstBlk);
            if constexpr (DoHash) {
                acc.mix4((__vector unsigned int)q2, (__vector unsigned int)q3,
                         (__vector unsigned int)q0, (__vector unsigned int)q1);
            }
        }
    }
    if constexpr (DoHash)
        return acc.foldVec();
    else
        return (__vector unsigned int){0u, 0u, 0u, 0u};
}

// Block-major AltiVec CT16/CT16S/Z16/Z16S swizzler (16x8 pixels -> 256B VRAM block + Mode 0 hash fold).
template <bool AlignedSrc, bool DoHash = true>
inline __vector unsigned int swizzleBlockCT16Vec(const uint8_t *srcBase, uint32_t rowStride,
                                                 uint8_t *dstBlk,
                                                 __vector unsigned char perm) noexcept
{
    const __vector unsigned char kPermLo64 = {
         0, 1, 2, 3, 4, 5, 6, 7, 16,17,18,19,20,21,22,23
    };
    const __vector unsigned char kPermHi64 = {
         8, 9,10,11,12,13,14,15, 24,25,26,27,28,29,30,31
    };

    BlockHash256Acc acc;
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint8_t *row0 = srcBase + static_cast<size_t>(c * 2u) * rowStride;
        const uint8_t *row1 = row0 + rowStride;
        __vector unsigned char r0a, r0b, r1a, r1b;
        loadVec32<AlignedSrc>(row0, perm, r0a, r0b);
        loadVec32<AlignedSrc>(row1, perm, r1a, r1b);

        const __vector unsigned char m0_lo =
            (__vector unsigned char)vec_mergeh((__vector unsigned short)r0a, (__vector unsigned short)r0b);
        const __vector unsigned char m0_hi =
            (__vector unsigned char)vec_mergel((__vector unsigned short)r0a, (__vector unsigned short)r0b);
        const __vector unsigned char m1_lo =
            (__vector unsigned char)vec_mergeh((__vector unsigned short)r1a, (__vector unsigned short)r1b);
        const __vector unsigned char m1_hi =
            (__vector unsigned char)vec_mergel((__vector unsigned short)r1a, (__vector unsigned short)r1b);

        const __vector unsigned char q0 = vec_perm(m0_lo, m1_lo, kPermLo64);
        const __vector unsigned char q1 = vec_perm(m0_lo, m1_lo, kPermHi64);
        const __vector unsigned char q2 = vec_perm(m0_hi, m1_hi, kPermLo64);
        const __vector unsigned char q3 = vec_perm(m0_hi, m1_hi, kPermHi64);

        const int off = static_cast<int>(c * 64u);
        vec_st(q0, off +  0, dstBlk);
        vec_st(q1, off + 16, dstBlk);
        vec_st(q2, off + 32, dstBlk);
        vec_st(q3, off + 48, dstBlk);
        if constexpr (DoHash) {
            acc.mix4((__vector unsigned int)q0, (__vector unsigned int)q1,
                     (__vector unsigned int)q2, (__vector unsigned int)q3);
        }
    }
    if constexpr (DoHash)
        return acc.foldVec();
    else
        return (__vector unsigned int){0u, 0u, 0u, 0u};
}

// Block-major AltiVec CT24/Z24 swizzler (8x8 RGB24 pixels -> preserves byte 3 in VRAM + Mode 1 hash fold).
template <bool DoHash = true>
inline __vector unsigned int swizzleBlockCT24Vec(const uint8_t *srcBase, uint32_t rowStride,
                                                 uint8_t *dstBlk) noexcept
{
    const __vector unsigned char kPermLo64 = {
         0, 1, 2, 3, 4, 5, 6, 7, 16,17,18,19,20,21,22,23
    };
    const __vector unsigned char kPermHi64 = {
         8, 9,10,11,12,13,14,15, 24,25,26,27,28,29,30,31
    };
    const __vector unsigned char kPermRgbA = {
         0, 1, 2, 0,  3, 4, 5, 0,  6, 7, 8, 0,  9,10,11, 0
    };
    const __vector unsigned char kPermRgbB = {
        12,13,14, 0, 15,16,17, 0, 18,19,20, 0, 21,22,23, 0
    };
    const __vector unsigned char kRgbMask = {
        0xFF,0xFF,0xFF,0x00, 0xFF,0xFF,0xFF,0x00,
        0xFF,0xFF,0xFF,0x00, 0xFF,0xFF,0xFF,0x00
    };

    BlockHash256Acc acc;
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint8_t *row0 = srcBase + static_cast<size_t>(c * 2u) * rowStride;
        const uint8_t *row1 = row0 + rowStride;

        const __vector unsigned char p0 = vec_lvsl(0, row0);
        const __vector unsigned char s0_0 = vec_ld( 0, row0);
        const __vector unsigned char s0_1 = vec_ld(16, row0);
        const __vector unsigned char s0_2 = vec_ld(23, row0);
        const __vector unsigned char l0   = vec_perm(s0_0, s0_1, p0);
        const __vector unsigned char h0   = vec_perm(s0_1, s0_2, p0);
        const __vector unsigned char r0a  = vec_and(vec_perm(l0, h0, kPermRgbA), kRgbMask);
        const __vector unsigned char r0b  = vec_and(vec_perm(l0, h0, kPermRgbB), kRgbMask);

        const __vector unsigned char p1 = vec_lvsl(0, row1);
        const __vector unsigned char s1_0 = vec_ld( 0, row1);
        const __vector unsigned char s1_1 = vec_ld(16, row1);
        const __vector unsigned char s1_2 = vec_ld(23, row1);
        const __vector unsigned char l1   = vec_perm(s1_0, s1_1, p1);
        const __vector unsigned char h1   = vec_perm(s1_1, s1_2, p1);
        const __vector unsigned char r1a  = vec_and(vec_perm(l1, h1, kPermRgbA), kRgbMask);
        const __vector unsigned char r1b  = vec_and(vec_perm(l1, h1, kPermRgbB), kRgbMask);

        const __vector unsigned char q0 = vec_perm(r0a, r1a, kPermLo64);
        const __vector unsigned char q1 = vec_perm(r0a, r1a, kPermHi64);
        const __vector unsigned char q2 = vec_perm(r0b, r1b, kPermLo64);
        const __vector unsigned char q3 = vec_perm(r0b, r1b, kPermHi64);

        const int off = static_cast<int>(c * 64u);
        vec_st(vec_sel(vec_ld(off +  0, dstBlk), q0, kRgbMask), off +  0, dstBlk);
        vec_st(vec_sel(vec_ld(off + 16, dstBlk), q1, kRgbMask), off + 16, dstBlk);
        vec_st(vec_sel(vec_ld(off + 32, dstBlk), q2, kRgbMask), off + 32, dstBlk);
        vec_st(vec_sel(vec_ld(off + 48, dstBlk), q3, kRgbMask), off + 48, dstBlk);

        if constexpr (DoHash) {
            acc.mix4((__vector unsigned int)q0, (__vector unsigned int)q1,
                     (__vector unsigned int)q2, (__vector unsigned int)q3);
        }
    }
    if constexpr (DoHash)
        return acc.foldVec();
    else
        return (__vector unsigned int){0u, 0u, 0u, 0u};
}

// Block-major AltiVec T8H swizzler (8x8 alpha8 pixels -> preserves low 24 bits in VRAM + Mode 2 hash fold).
template <bool DoHash = true>
inline __vector unsigned int swizzleBlockT8HVec(const uint8_t *srcBase, uint32_t rowStride,
                                                uint8_t *dstBlk) noexcept
{
    const __vector unsigned char kPermColAlpha = {
         0, 1,16,17,  2, 3,18,19,  4, 5,20,21,  6, 7,22,23
    };
    const __vector unsigned char kSplatQ0 = {
         0, 0, 0, 0,  0, 0, 0, 1,  0, 0, 0, 2,  0, 0, 0, 3
    };
    const __vector unsigned char kSplatQ1 = {
         0, 0, 0, 4,  0, 0, 0, 5,  0, 0, 0, 6,  0, 0, 0, 7
    };
    const __vector unsigned char kSplatQ2 = {
         0, 0, 0, 8,  0, 0, 0, 9,  0, 0, 0,10,  0, 0, 0,11
    };
    const __vector unsigned char kSplatQ3 = {
         0, 0, 0,12,  0, 0, 0,13,  0, 0, 0,14,  0, 0, 0,15
    };
    const __vector unsigned char kAlphaOnlyMask = {
        0x00,0x00,0x00,0xFF, 0x00,0x00,0x00,0xFF,
        0x00,0x00,0x00,0xFF, 0x00,0x00,0x00,0xFF
    };

    __vector unsigned int colAlpha[4];
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint8_t *row0 = srcBase + static_cast<size_t>(c * 2u) * rowStride;
        const uint8_t *row1 = row0 + rowStride;

        const __vector unsigned char v0 = vec_perm(vec_ld(0, row0), vec_ld(7, row0), vec_lvsl(0, row0));
        const __vector unsigned char v1 = vec_perm(vec_ld(0, row1), vec_ld(7, row1), vec_lvsl(0, row1));
        const __vector unsigned char a  = vec_perm(v0, v1, kPermColAlpha);
        if constexpr (DoHash)
            colAlpha[c] = (__vector unsigned int)a;

        const int off = static_cast<int>(c * 64u);
        vec_st(vec_sel(vec_ld(off +  0, dstBlk), vec_perm(a, a, kSplatQ0), kAlphaOnlyMask), off +  0, dstBlk);
        vec_st(vec_sel(vec_ld(off + 16, dstBlk), vec_perm(a, a, kSplatQ1), kAlphaOnlyMask), off + 16, dstBlk);
        vec_st(vec_sel(vec_ld(off + 32, dstBlk), vec_perm(a, a, kSplatQ2), kAlphaOnlyMask), off + 32, dstBlk);
        vec_st(vec_sel(vec_ld(off + 48, dstBlk), vec_perm(a, a, kSplatQ3), kAlphaOnlyMask), off + 48, dstBlk);
    }

    if constexpr (DoHash) {
        BlockHash256Acc acc;
        acc.mix4(colAlpha[0], colAlpha[1], colAlpha[2], colAlpha[3]);
        return acc.foldVec();
    } else {
        return (__vector unsigned int){0u, 0u, 0u, 0u};
    }
}
#endif

// Contiguous 16-byte aligned VMX burst copy to write-combined GDDR3 (64-byte unrolled).
inline void copyRowToGddr3(uint8_t *dst, const uint32_t *src, size_t rowBytes) noexcept
{
#ifdef __ALTIVEC__
    const auto *sp = reinterpret_cast<const uint8_t *>(src);
    size_t i = 0u;
    if (__builtin_expect(((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(sp)) & 15u) == 0u, 1)) {
        for (; i + 64u <= rowBytes; i += 64u) {
            const __vector unsigned char q0 = vec_ld(static_cast<int>(i +  0u), sp);
            const __vector unsigned char q1 = vec_ld(static_cast<int>(i + 16u), sp);
            const __vector unsigned char q2 = vec_ld(static_cast<int>(i + 32u), sp);
            const __vector unsigned char q3 = vec_ld(static_cast<int>(i + 48u), sp);
            vec_st(q0, static_cast<int>(i +  0u), dst);
            vec_st(q1, static_cast<int>(i + 16u), dst);
            vec_st(q2, static_cast<int>(i + 32u), dst);
            vec_st(q3, static_cast<int>(i + 48u), dst);
        }
        for (; i + 16u <= rowBytes; i += 16u) {
            vec_st(vec_ld(static_cast<int>(i), sp), static_cast<int>(i), dst);
        }
    }
    if (i < rowBytes)
        std::memcpy(dst + i, sp + i, rowBytes - i);
#else
    std::memcpy(dst, src, rowBytes);
#endif
}

#ifdef __ALTIVEC__
// Pure-VMX 256-byte block fold returning a 128-bit vector accumulator (no stvx->ld LHS stall).
// Callers batch vec_st() across up to 32 blocks before scalar finishFoldedU32x4() extraction.
template <uint8_t Mode>
[[gnu::always_inline]] inline __vector unsigned int hashBlock256FoldVec(const uint8_t *p) noexcept
{
    __builtin_prefetch(p + 512, 0, 0);
    BlockHash256Acc acc;
    if constexpr (Mode == 0u) {
        if (__builtin_expect((reinterpret_cast<uintptr_t>(p) & 15u) == 0u, 1)) {
            const uint8_t *cur = p;
            for (uint32_t iter = 0u; iter < 4u; ++iter, cur += 64u) {
                const __vector unsigned char q0 = vec_ld( 0, cur);
                const __vector unsigned char q1 = vec_ld(16, cur);
                const __vector unsigned char q2 = vec_ld(32, cur);
                const __vector unsigned char q3 = vec_ld(48, cur);
                acc.mix4((__vector unsigned int)q0, (__vector unsigned int)q1,
                         (__vector unsigned int)q2, (__vector unsigned int)q3);
            }
        } else {
            const __vector unsigned char perm = vec_lvsl(0, p);
            __vector unsigned char prev = vec_ld(0, p);
            const uint8_t *cur = p;
            for (uint32_t iter = 0u; iter < 4u; ++iter, cur += 64u) {
                const __vector unsigned char c1 = vec_ld(16, cur);
                const __vector unsigned char q0 = vec_perm(prev, c1, perm);
                const __vector unsigned char c2 = vec_ld(32, cur);
                const __vector unsigned char q1 = vec_perm(c1, c2, perm);
                const __vector unsigned char c3 = vec_ld(48, cur);
                const __vector unsigned char q2 = vec_perm(c2, c3, perm);
                const __vector unsigned char c4 = vec_ld(63, cur);
                const __vector unsigned char q3 = vec_perm(c3, c4, perm);
                prev = c4;
                acc.mix4((__vector unsigned int)q0, (__vector unsigned int)q1,
                         (__vector unsigned int)q2, (__vector unsigned int)q3);
            }
        }
    } else if constexpr (Mode == 1u) {
        const __vector unsigned char kRgbMask = {
            0xFF, 0xFF, 0xFF, 0x00, 0xFF, 0xFF, 0xFF, 0x00,
            0xFF, 0xFF, 0xFF, 0x00, 0xFF, 0xFF, 0xFF, 0x00
        };
        const uint8_t *cur = p;
        for (uint32_t iter = 0u; iter < 4u; ++iter, cur += 64u) {
            const __vector unsigned char q0 = vec_and(vec_ld( 0, cur), kRgbMask);
            const __vector unsigned char q1 = vec_and(vec_ld(16, cur), kRgbMask);
            const __vector unsigned char q2 = vec_and(vec_ld(32, cur), kRgbMask);
            const __vector unsigned char q3 = vec_and(vec_ld(48, cur), kRgbMask);
            acc.mix4((__vector unsigned int)q0, (__vector unsigned int)q1,
                     (__vector unsigned int)q2, (__vector unsigned int)q3);
        }
    } else {
        const __vector unsigned char kA8Lo = {
            3, 7, 11, 15, 19, 23, 27, 31, 0, 0, 0, 0, 0, 0, 0, 0
        };
        const __vector unsigned char kJoin8 = {
            0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23
        };
        const __vector unsigned char kMaskLo = {
            0x0F,0x0F,0x0F,0x0F, 0x0F,0x0F,0x0F,0x0F,
            0x0F,0x0F,0x0F,0x0F, 0x0F,0x0F,0x0F,0x0F
        };
        const __vector unsigned char kMaskHi = {
            0xF0,0xF0,0xF0,0xF0, 0xF0,0xF0,0xF0,0xF0,
            0xF0,0xF0,0xF0,0xF0, 0xF0,0xF0,0xF0,0xF0
        };
        const __vector unsigned char kMask = (Mode == 3u) ? kMaskLo : kMaskHi;
        auto gather16 = [&](const uint8_t *c) noexcept -> __vector unsigned int {
            const __vector unsigned char a01 = vec_perm(vec_ld( 0, c), vec_ld(16, c), kA8Lo);
            const __vector unsigned char a23 = vec_perm(vec_ld(32, c), vec_ld(48, c), kA8Lo);
            __vector unsigned char a = vec_perm(a01, a23, kJoin8);
            if constexpr (Mode != 2u)
                a = vec_and(a, kMask);
            return (__vector unsigned int)a;
        };
        acc.mix4(gather16(p +   0u), gather16(p +  64u),
                 gather16(p + 128u), gather16(p + 192u));
    }
    return acc.foldVec();
}
#endif

inline uint64_t hashBlock256Vec(const uint8_t *p) noexcept
{
#ifdef __ALTIVEC__
    alignas(16) unsigned int folded[4];
    vec_st(hashBlock256FoldVec<0u>(p), 0, folded);
    return finishFoldedU32x4(folded);
#else
    constexpr uint64_t kMul1 = 0x9E3779B185EBCA87ull;
    constexpr uint64_t kMul2 = 0xC2B2AE3D27D4EB4Full;
    uint64_t a = 0xCBF29CE484222325ull;
    uint64_t b = 0x9E3779B97F4A7C15ull;
    for (uint32_t i = 0u; i < 256u; i += 32u) {
        uint64_t w0 = 0ull, w1 = 0ull, w2 = 0ull, w3 = 0ull;
        std::memcpy(&w0, p + i +  0u, 8u);
        std::memcpy(&w1, p + i +  8u, 8u);
        std::memcpy(&w2, p + i + 16u, 8u);
        std::memcpy(&w3, p + i + 24u, 8u);
        a = (a ^ w0) * kMul1;
        b = (b ^ w1) * kMul2;
        a = (a ^ w2) * kMul1;
        b = (b ^ w3) * kMul2;
    }
    return finishBlockHash128To64(a, b);
#endif
}

// AltiVec-vectorized 256-byte block hashes for sub-channel PS2 formats
// (CT24 = mode 1, T8H = mode 2, T4HL = mode 3, T4HH = mode 4).
template <uint8_t Mode>
inline uint64_t hashBlock256SubVec(const uint8_t *p) noexcept
{
#ifdef __ALTIVEC__
    alignas(16) unsigned int folded[4];
    vec_st(hashBlock256FoldVec<Mode>(p), 0, folded);
    return finishFoldedU32x4(folded);
#else
    Hash128State hs{};
    if constexpr (Mode == 1u) {
        hs.feedBlock256MaskedUnaligned(p, kCt24Mask64);
    } else if constexpr (Mode == 2u) {
        for (uint32_t k = 0u; k < 8u; k += 2u) {
            const uint8_t *p0 = p + k * 32u;
            const uint8_t *p1 = p0 + 32u;
            uint64_t w0 = 0ull, w1 = 0ull;
            for (uint32_t j = 0u; j < 8u; ++j) {
                w0 |= static_cast<uint64_t>(p0[j * 4u + 3u]) << (j * 8u);
                w1 |= static_cast<uint64_t>(p1[j * 4u + 3u]) << (j * 8u);
            }
            hs.mixWord(w0, w1);
        }
    } else {
        const uint8_t mask = (Mode == 3u) ? 0x0Fu : 0xF0u;
        for (uint32_t k = 0u; k < 8u; k += 2u) {
            const uint8_t *p0 = p + k * 32u;
            const uint8_t *p1 = p0 + 32u;
            uint64_t w0 = 0ull, w1 = 0ull;
            for (uint32_t j = 0u; j < 8u; ++j) {
                w0 |= static_cast<uint64_t>(p0[j * 4u + 3u] & mask) << (j * 8u);
                w1 |= static_cast<uint64_t>(p1[j * 4u + 3u] & mask) << (j * 8u);
            }
            hs.mixWord(w0, w1);
        }
    }
    uint64_t lo = 0ull, hi = 0ull;
    hs.finalize(lo, hi);
    return finishBlockHash128To64(lo, hi);
#endif
}

struct Hash128State
{
    static constexpr uint64_t kMul1 = 0x9E3779B185EBCA87ull;
    static constexpr uint64_t kMul2 = 0xC2B2AE3D27D4EB4Full;
    static constexpr uint64_t kMul3 = 0x165667B19E3779F9ull;
    uint64_t h1 = 0xCBF29CE484222325ull;
    uint64_t h2 = 0x9E3779B97F4A7C15ull;

    inline void mixWord(uint64_t w0, uint64_t w1) noexcept
    {
        h1 = (h1 ^ w0) * kMul1;
        h2 = (h2 ^ w1) * kMul2;
        h1 ^= (h2 >> 31u);
        h2 ^= (h1 >> 29u);
    }

    inline void mixSingle(uint64_t w) noexcept
    {
        h1 = (h1 ^ w) * kMul1;
        h2 = (h2 ^ (w + kMul3)) * kMul2;
    }

    inline void feedBlock256MaskedAligned(const uint64_t *w, uint64_t mask) noexcept
    {
        uint64_t a = h1;
        uint64_t b = h2;
        for (uint32_t i = 0u; i < 32u; i += 4u) {
            a = (a ^ (w[i + 0u] & mask)) * kMul1;
            b = (b ^ (w[i + 1u] & mask)) * kMul2;
            a = (a ^ (w[i + 2u] & mask)) * kMul1;
            b = (b ^ (w[i + 3u] & mask)) * kMul2;
        }
        a ^= (b >> 29u);
        b ^= (a >> 31u);
        h1 = a;
        h2 = b;
    }

    inline void feedBlock256MaskedUnaligned(const uint8_t *p, uint64_t mask) noexcept
    {
        uint64_t tmp[32];
        std::memcpy(tmp, p, 256u);
        feedBlock256MaskedAligned(tmp, mask);
    }

    inline void feedBytes(const void *data, size_t len) noexcept
    {
        const auto *p = static_cast<const uint8_t *>(data);
        size_t i = 0u;
        uint64_t a = h1;
        uint64_t b = h2;
#ifdef __ALTIVEC__
        alignas(16) uint64_t folded64[2];
        bool hasFolded = false;
        // Threshold 256 B avoids the Cell PPU 40-cycle VMX->GPR LHS stall on small buffers
        // (for <256 B, scalar 16B GPR multiply-xor is faster and stall-free).
        if (len >= 256u) {
            BlockHash256Acc acc;
            const uint8_t *cur = p;
            if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
                for (; i + 64u <= len; i += 64u, cur += 64u) {
                    if (i + 256u < len)
                        __builtin_prefetch(cur + 256u, 0, 0);
                    const __vector unsigned char q0 = vec_ld( 0, cur);
                    const __vector unsigned char q1 = vec_ld(16, cur);
                    const __vector unsigned char q2 = vec_ld(32, cur);
                    const __vector unsigned char q3 = vec_ld(48, cur);
                    acc.mix4((__vector unsigned int)q0, (__vector unsigned int)q1,
                             (__vector unsigned int)q2, (__vector unsigned int)q3);
                }
            } else {
                const __vector unsigned char perm = vec_lvsl(0, p);
                __vector unsigned char prev = vec_ld(0, p);
                for (; i + 64u <= len; i += 64u, cur += 64u) {
                    if (i + 256u < len)
                        __builtin_prefetch(cur + 256u, 0, 0);
                    const __vector unsigned char c1 = vec_ld(16, cur);
                    const __vector unsigned char q0 = vec_perm(prev, c1, perm);
                    const __vector unsigned char c2 = vec_ld(32, cur);
                    const __vector unsigned char q1 = vec_perm(c1, c2, perm);
                    const __vector unsigned char c3 = vec_ld(48, cur);
                    const __vector unsigned char q2 = vec_perm(c2, c3, perm);
                    const __vector unsigned char c4 = vec_ld(63, cur);
                    const __vector unsigned char q3 = vec_perm(c3, c4, perm);
                    prev = c4;
                    acc.mix4((__vector unsigned int)q0, (__vector unsigned int)q1,
                             (__vector unsigned int)q2, (__vector unsigned int)q3);
                }
            }
            // Store VMX accumulator BEFORE running the scalar tail so the store clears
            // the store queue before folded64[0..1] are read (hides Cell PPU LHS latency!).
            vec_st((__vector unsigned char)acc.foldVec(), 0, reinterpret_cast<unsigned char *>(folded64));
            hasFolded = true;
        }
#endif
        for (; i + 16u <= len; i += 16u) {
            uint64_t w0 = 0ull, w1 = 0ull;
            std::memcpy(&w0, p + i, 8u);
            std::memcpy(&w1, p + i + 8u, 8u);
            a = (a ^ w0) * kMul1;
            b = (b ^ w1) * kMul2;
        }
        if (i + 8u <= len) {
            uint64_t w0 = 0ull;
            std::memcpy(&w0, p + i, 8u);
            a = (a ^ w0) * kMul1;
            b = (b ^ (w0 + kMul3)) * kMul2;
            i += 8u;
        }
        if (i < len) {
            uint64_t tail = 0ull;
            std::memcpy(&tail, p + i, len - i);
            a = (a ^ tail) * kMul1;
            b = (b ^ (tail + kMul3)) * kMul2;
        }
#ifdef __ALTIVEC__
        if (hasFolded) {
            a = (a ^ folded64[0]) * kMul1;
            b = (b ^ folded64[1]) * kMul2;
        }
#endif
        a ^= (b >> 29u);
        b ^= (a >> 31u);
        h1 = a;
        h2 = b;
    }

    inline void finalize(uint64_t &outLo, uint64_t &outHi) const noexcept
    {
        uint64_t a = h1 ^ (h2 >> 29u) ^ (h2 << 35u);
        uint64_t b = h2 ^ (h1 >> 31u) ^ (h1 << 33u);
        a ^= a >> 33u;
        a *= 0xFF51AFD7ED558CCDull;
        a ^= a >> 33u;
        b ^= b >> 33u;
        b *= 0xC4CEB9FE1A85EC53ull;
        b ^= b >> 33u;
        outLo = a;
        outHi = b;
    }
};

// Pass 18: Fast 16B-aligned AltiVec strided fingerprint for Tier-2 static upload dedup.
// Uses 16 qwords (256 B) for [1 KiB, 4 KiB) and 32 qwords (512 B) for >= 4 KiB, with a
// single vec_ld fast path whenever data & len are 16-byte aligned (99%+ of PS2 DMA buffers).
inline void computeStrideSigFast(const uint8_t *data, size_t len, uint64_t &outLo, uint64_t &outHi) noexcept
{
    const size_t span = (len >= 16u) ? (len - 16u) : 0u;
    const bool use8   = (len >= 2048u);
    const uint32_t groups = use8 ? 2u : 1u;
#ifdef __ALTIVEC__
    BlockHash256Acc acc;
    if (__builtin_expect(((reinterpret_cast<uintptr_t>(data) & 15u) == 0u) && ((len & 15u) == 0u), 1)) {
        const size_t step = (use8 ? (span >> 3u) : (span >> 2u)) & ~static_cast<size_t>(15u);
        size_t off = 0u;
        for (uint32_t g = 0u; g < groups; ++g) {
            const __vector unsigned int q0 = (__vector unsigned int)vec_ld(0, data + off); off += step;
            const __vector unsigned int q1 = (__vector unsigned int)vec_ld(0, data + off); off += step;
            const __vector unsigned int q2 = (__vector unsigned int)vec_ld(0, data + off); off += step;
            const __vector unsigned int q3 = (__vector unsigned int)vec_ld(0, data + off); off += step;
            acc.mix4(q0, q1, q2, q3);
        }
        const __vector unsigned int qEnd = (__vector unsigned int)vec_ld(0, data + span);
        acc.mix4(qEnd, qEnd, qEnd, qEnd);
    } else {
        const size_t step = use8 ? (span >> 3u) : (span >> 2u);
        auto loadUnaligned16 = [](const uint8_t *p) noexcept -> __vector unsigned int {
            const __vector unsigned char lo = vec_ld(0, p);
            const __vector unsigned char hi = vec_ld(15, p);
            return (__vector unsigned int)vec_perm(lo, hi, vec_lvsl(0, p));
        };
        size_t off = 0u;
        for (uint32_t g = 0u; g < groups; ++g) {
            const __vector unsigned int q0 = loadUnaligned16(data + off); off += step;
            const __vector unsigned int q1 = loadUnaligned16(data + off); off += step;
            const __vector unsigned int q2 = loadUnaligned16(data + off); off += step;
            const __vector unsigned int q3 = loadUnaligned16(data + off); off += step;
            acc.mix4(q0, q1, q2, q3);
        }
        const __vector unsigned int qEnd = loadUnaligned16(data + span);
        acc.mix4(qEnd, qEnd, qEnd, qEnd);
    }
    alignas(16) uint64_t f64[2];
    vec_st((__vector unsigned char)acc.foldVec(), 0, reinterpret_cast<unsigned char *>(f64));
    uint64_t a = f64[0] ^ (static_cast<uint64_t>(len) * Hash128State::kMul1);
    uint64_t b = f64[1] ^ Hash128State::kMul2;
    a ^= a >> 33u; a *= 0xFF51AFD7ED558CCDull; a ^= a >> 33u;
    b ^= b >> 33u; b *= 0xC4CEB9FE1A85EC53ull; b ^= b >> 33u;
    outLo = a;
    outHi = b;
#else
    const size_t step = use8 ? (span >> 3u) : (span >> 2u);
    const uint32_t count = groups * 4u;
    Hash128State h{};
    h.h1 ^= static_cast<uint64_t>(len) * Hash128State::kMul1;
    size_t off = 0u;
    for (uint32_t i = 0u; i < count; ++i, off += step) {
        uint64_t w0 = 0ull, w1 = 0ull;
        std::memcpy(&w0, data + off, 8u);
        std::memcpy(&w1, data + off + 8u, 8u);
        h.mixWord(w0, w1);
    }
    uint64_t w0 = 0ull, w1 = 0ull;
    std::memcpy(&w0, data + span, 8u);
    std::memcpy(&w1, data + span + 8u, 8u);
    h.mixWord(w0, w1);
    h.finalize(outLo, outHi);
#endif
}

inline void hashBytes128(const void *data, size_t len, uint64_t &outLo, uint64_t &outHi) noexcept
{
    Hash128State h{};
    h.h1 ^= static_cast<uint64_t>(len) * Hash128State::kMul1;
    h.feedBytes(data, len);
    h.finalize(outLo, outHi);
}

// Batches up to 32 block misses so VMX vec_st() and scalar finishFoldedU32x4() are
// decoupled across dozens of blocks (eliminates Cell PPU 40-cycle stvx->ld LHS stalls).
template <uint8_t Mode>
struct PendingBlockReadBatch
{
    static constexpr uint32_t kCap = 32u;
    alignas(16) unsigned int folded[kCap][4];
    uint64_t hashes[kCap];
    uint16_t missBlk[kCap];
    uint8_t  missPos[kCap];
    uint32_t winCount  = 0u;
    uint32_t missCount = 0u;

    inline void push(uint32_t blk, const uint8_t *vram,
                     const uint32_t *blkEpArr,
                     uint64_t *blkHashArr, uint32_t *blkHashEpArr, uint8_t *blkHashModeArr,
                     Hash128State &h, uint32_t &hitCnt, uint32_t &missCnt) noexcept
    {
        const uint32_t pos   = winCount;
        const uint32_t curEp = blkEpArr[blk];
        if (blkHashEpArr[blk] == curEp && blkHashModeArr[blk] == Mode) {
            hashes[pos] = blkHashArr[blk];
            ++hitCnt;
        } else {
#ifdef __ALTIVEC__
            const __vector unsigned int vFold = hashBlock256FoldVec<Mode>(vram + (blk << 8u));
            vec_st(vFold, 0, &folded[missCount][0]);
            missBlk[missCount] = static_cast<uint16_t>(blk);
            missPos[missCount] = static_cast<uint8_t>(pos);
            ++missCount;
#else
            uint64_t bh;
            if constexpr (Mode == 0u)
                bh = hashBlock256Vec(vram + (blk << 8u));
            else
                bh = hashBlock256SubVec<Mode>(vram + (blk << 8u));
            blkHashArr[blk]     = bh;
            blkHashEpArr[blk]   = curEp;
            blkHashModeArr[blk] = Mode;
            hashes[pos]         = bh;
#endif
            ++missCnt;
        }
        if (++winCount == kCap)
            flush(blkEpArr, blkHashArr, blkHashEpArr, blkHashModeArr, h);
    }

    inline void flush(const uint32_t *blkEpArr,
                      uint64_t *blkHashArr, uint32_t *blkHashEpArr, uint8_t *blkHashModeArr,
                      Hash128State &h) noexcept
    {
        if (winCount == 0u)
            return;
#ifdef __ALTIVEC__
        for (uint32_t m = 0u; m < missCount; ++m) {
            const uint32_t blk  = missBlk[m];
            const uint64_t bh   = finishFoldedU32x4(folded[m]);
            blkHashArr[blk]     = bh;
            blkHashEpArr[blk]   = blkEpArr[blk];
            blkHashModeArr[blk] = Mode;
            hashes[missPos[m]]  = bh;
        }
        missCount = 0u;
#else
        (void)blkEpArr; (void)blkHashArr; (void)blkHashEpArr; (void)blkHashModeArr;
#endif
        for (uint32_t i = 0u; i < winCount; ++i)
            h.mixSingle(hashes[i]);
        winCount = 0u;
    }
};

struct BlockMask
{
    static constexpr uint32_t kWords     = 32u;
    static constexpr uint32_t kMaxBlocks = kWords * 64u; // 2048 blocks = 512 KiB = 64 pages

    uint32_t wordMask  = 0u; // Bit w set iff bits[w] is initialized & non-zero (O(popcount) scan!)
    uint16_t baseBlock = 0u;
    bool     hasBase   = false;
    bool     overflow  = false;
    uint64_t bits[kWords];   // Pass 18: Lazily initialized per wordMask bit (avoids 256B zeroing/copying!)

    // A defaulted constructor causes BlockMask{} to zero all 32 words before
    // initializing the header. Only words selected by wordMask may be read.
    BlockMask() noexcept {}
    BlockMask(const BlockMask &src) noexcept { copyFrom(src); }
    BlockMask &operator=(const BlockMask &src) noexcept { copyFrom(src); return *this; }

    inline void clear() noexcept
    {
        wordMask  = 0u;
        baseBlock = 0u;
        hasBase   = false;
        overflow  = false;
    }

    inline void copyFrom(const BlockMask &src) noexcept
    {
        wordMask  = src.wordMask;
        baseBlock = src.baseBlock;
        hasBase   = src.hasBase;
        overflow  = src.overflow;
        if (hasBase && !overflow) {
            uint32_t wm = wordMask;
            while (wm != 0u) {
                const uint32_t w = static_cast<uint32_t>(__builtin_ctz(wm));
                bits[w] = src.bits[w];
                wm &= (wm - 1u);
            }
        }
    }

    inline bool isExact() const noexcept { return hasBase && !overflow; }

    inline void initBase(uint32_t blk) noexcept
    {
        baseBlock = static_cast<uint16_t>((blk & ~31u) & (kGsBlockCount - 1u));
        wordMask  = 0u;
        hasBase   = true;
        overflow  = false;
    }

    inline void markPageBlocks(uint32_t pg) noexcept
    {
        if (overflow)
            return;
        const uint32_t blk = (pg << 5u) & (kGsBlockCount - 1u);
        if (!hasBase) {
            baseBlock = static_cast<uint16_t>(blk);
            hasBase   = true;
            bits[0]   = 0xFFFFFFFFull;
            wordMask  = 1u;
            return;
        }
        const uint32_t rel = (blk - static_cast<uint32_t>(baseBlock)) & (kGsBlockCount - 1u);
        if (rel < kMaxBlocks) {
            const uint32_t wi = rel >> 6u;
            const uint32_t wb = 1u << wi;
            const uint64_t mv = 0xFFFFFFFFull << (rel & 32u);
            if ((wordMask & wb) == 0u) {
                bits[wi] = mv;
                wordMask |= wb;
            } else {
                bits[wi] |= mv;
            }
        } else {
            overflow = true;
        }
    }

    inline void markAddr(uint32_t byteAddr) noexcept
    {
        if (overflow)
            return;
        const uint32_t blk = (byteAddr >> 8u) & (kGsBlockCount - 1u);
        if (!hasBase) {
            baseBlock = static_cast<uint16_t>(blk & ~31u);
            hasBase   = true;
            bits[0]   = (1ull << (blk & 31u));
            wordMask  = 1u;
            return;
        }
        const uint32_t rel = (blk - static_cast<uint32_t>(baseBlock)) & (kGsBlockCount - 1u);
        if (rel < kMaxBlocks) {
            const uint32_t wi = rel >> 6u;
            const uint32_t wb = 1u << wi;
            const uint64_t mv = 1ull << (rel & 63u);
            if ((wordMask & wb) == 0u) {
                bits[wi] = mv;
                wordMask |= wb;
            } else {
                bits[wi] |= mv;
            }
        } else {
            overflow = true;
        }
    }
};

struct PageAndBlockMask
{
    uint64_t  pages[kGsPageWords]{};
    BlockMask blocks{};

    inline void clear() noexcept
    {
        std::memset(pages, 0, sizeof(pages));
        blocks.clear();
    }
};

static inline bool blockMaskHasBlock(const BlockMask &bm, uint32_t blk) noexcept
{
    if (!bm.isExact())
        return true;
    const uint32_t rel = (blk - static_cast<uint32_t>(bm.baseBlock)) & (kGsBlockCount - 1u);
    if (rel >= BlockMask::kMaxBlocks)
        return false;
    const uint32_t wi = rel >> 6u;
    if ((bm.wordMask & (1u << wi)) == 0u)
        return false;
    return ((bm.bits[wi] >> (rel & 63u)) & 1ull) != 0ull;
}

static inline uint32_t blockMaskGetPage32(const BlockMask &bm, uint32_t pageAlignedBlk) noexcept
{
    const uint32_t rel = (pageAlignedBlk - static_cast<uint32_t>(bm.baseBlock)) & (kGsBlockCount - 1u);
    if (rel >= BlockMask::kMaxBlocks)
        return 0u;
    const uint32_t wi = rel >> 6u;
    if ((bm.wordMask & (1u << wi)) == 0u)
        return 0u;
    return static_cast<uint32_t>(bm.bits[wi] >> (rel & 32u));
}

static inline bool blockMasksOverlap(const BlockMask &a, const BlockMask &b) noexcept
{
    if (!a.isExact() || !b.isExact())
        return true;
    uint32_t wm = a.wordMask;
    while (wm != 0u) {
        const uint32_t w = static_cast<uint32_t>(__builtin_ctz(wm));
        wm &= (wm - 1u);
        const uint64_t v = a.bits[w];
        const uint32_t blk0 = (static_cast<uint32_t>(a.baseBlock) + (w << 6u)) & (kGsBlockCount - 1u);
        const uint32_t lo = static_cast<uint32_t>(v);
        if (lo != 0u && (lo & blockMaskGetPage32(b, blk0)) != 0u)
            return true;
        const uint32_t hi = static_cast<uint32_t>(v >> 32u);
        if (hi != 0u && (hi & blockMaskGetPage32(b, (blk0 + 32u) & (kGsBlockCount - 1u))) != 0u)
            return true;
    }
    return false;
}

static inline bool blockMaskCovers(const BlockMask &cover, const BlockMask &sub) noexcept
{
    if (!cover.isExact() || !sub.isExact())
        return false;
    uint32_t wm = sub.wordMask;
    while (wm != 0u) {
        const uint32_t w = static_cast<uint32_t>(__builtin_ctz(wm));
        wm &= (wm - 1u);
        const uint64_t v = sub.bits[w];
        const uint32_t blk0 = (static_cast<uint32_t>(sub.baseBlock) + (w << 6u)) & (kGsBlockCount - 1u);
        const uint32_t lo = static_cast<uint32_t>(v);
        if (lo != 0u && (lo & ~blockMaskGetPage32(cover, blk0)) != 0u)
            return false;
        const uint32_t hi = static_cast<uint32_t>(v >> 32u);
        if (hi != 0u && (hi & ~blockMaskGetPage32(cover, (blk0 + 32u) & (kGsBlockCount - 1u))) != 0u)
            return false;
    }
    return true;
}

static inline bool blockMaskSubtractAndRebuildPages(BlockMask &dst,
                                                    const BlockMask &sub,
                                                    uint64_t outPages[kGsPageWords]) noexcept
{
    if (!dst.isExact() || !sub.isExact())
        return true;
    std::memset(outPages, 0, sizeof(uint64_t) * kGsPageWords);
    uint32_t newWordMask = 0u;
    uint32_t wm = dst.wordMask;
    while (wm != 0u) {
        const uint32_t w = static_cast<uint32_t>(__builtin_ctz(wm));
        wm &= (wm - 1u);
        const uint32_t blk0 = (static_cast<uint32_t>(dst.baseBlock) + (w << 6u)) & (kGsBlockCount - 1u);
        const uint32_t blk1 = (blk0 + 32u) & (kGsBlockCount - 1u);
        const uint64_t oldV = dst.bits[w];
        const uint32_t lo = static_cast<uint32_t>(oldV) & ~blockMaskGetPage32(sub, blk0);
        const uint32_t hi = static_cast<uint32_t>(oldV >> 32u) & ~blockMaskGetPage32(sub, blk1);
        const uint64_t nv = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
        if (nv != 0ull) {
            dst.bits[w] = nv;
            newWordMask |= (1u << w);
            if (lo != 0u) {
                const uint32_t pg0 = blk0 >> 5u;
                outPages[pg0 >> 6u] |= (1ull << (pg0 & 63u));
            }
            if (hi != 0u) {
                const uint32_t pg1 = blk1 >> 5u;
                outPages[pg1 >> 6u] |= (1ull << (pg1 & 63u));
            }
        }
    }
    dst.wordMask = newWordMask;
    return newWordMask != 0u;
}

static inline void rotatePageMask(const uint64_t src[kGsPageWords], uint32_t deltaPages,
                                  uint64_t dst[kGsPageWords]) noexcept
{
    const uint32_t dp = deltaPages & (kGsPageCount - 1u);
    if (dp == 0u) {
        std::memcpy(dst, src, sizeof(uint64_t) * kGsPageWords);
        return;
    }
    const uint32_t wordShift = dp >> 6u;
    const uint32_t bitShift  = dp & 63u;
    if (bitShift == 0u) {
        for (uint32_t w = 0u; w < kGsPageWords; ++w)
            dst[(w + wordShift) & (kGsPageWords - 1u)] = src[w];
    } else {
        for (uint32_t w = 0u; w < kGsPageWords; ++w) {
            const uint32_t sw0 = (w - wordShift) & (kGsPageWords - 1u);
            const uint32_t sw1 = (sw0 - 1u) & (kGsPageWords - 1u);
            dst[w] = (src[sw0] << bitShift) | (src[sw1] >> (64u - bitShift));
        }
    }
}

static inline bool isUploadBlockAligned(uint8_t dpsm, uint32_t dsax, uint32_t dsay,
                                        uint32_t rrw, uint32_t rrh) noexcept
{
    switch (dpsm) {
    case GS_PSM_CT32:
    case GS_PSM_Z32:
        return ((dsax | dsay | rrw | rrh) & 7u) == 0u;
    case GS_PSM_CT16:
    case GS_PSM_CT16S:
    case GS_PSM_Z16:
    case GS_PSM_Z16S:
        return ((dsax | rrw) & 15u) == 0u && ((dsay | rrh) & 7u) == 0u;
    case GS_PSM_T8:
        return ((dsax | dsay | rrw | rrh) & 15u) == 0u;
    case GS_PSM_T4:
        return ((dsax | rrw) & 31u) == 0u && ((dsay | rrh) & 15u) == 0u;
    default:
        return false;
    }
}

static inline void BuildUploadBlockMask(uint32_t dbp, uint32_t dbw, uint8_t dpsm,
                                        uint32_t dsax, uint32_t dsay,
                                        uint32_t rrw, uint32_t rrh,
                                        BlockMask &out) noexcept
{
    out.clear();
    if (rrw == 0u || rrh == 0u)
        return;
    const uint32_t basePage = dbp >> 5u;
    const uint32_t baseBlk  = dbp & 0x1Fu;
    const uint32_t effDbw   = (dbw != 0u) ? dbw : 1u;
    const uint32_t endX     = dsax + rrw;
    const uint32_t endY     = dsay + rrh;
    out.initBase(dbp & ~31u);
    switch (dpsm) {
    case GS_PSM_CT32:
    case GS_PSM_CT24:
    case GS_PSM_T8H:
    case GS_PSM_T4HL:
    case GS_PSM_T4HH:
    case GS_PSM_Z32:
    case GS_PSM_Z24: {
        const auto &bt = (dpsm == GS_PSM_Z32 || dpsm == GS_PSM_Z24) ? kBlockTableZ32 : kBlockTable32;
        for (uint32_t y = dsay & ~7u; y < endY; y += 8u) {
            const uint32_t pRow = basePage + (y >> 5u) * effDbw;
            const uint8_t *bRow = bt[(y >> 3u) & 3u];
            for (uint32_t x = dsax & ~7u; x < endX; x += 8u) {
                const uint32_t blk = ((pRow + (x >> 6u)) << 5u) + baseBlk + bRow[(x >> 3u) & 7u];
                out.markAddr((blk & (kGsBlockCount - 1u)) << 8u);
            }
        }
        break;
    }
    case GS_PSM_CT16:
    case GS_PSM_CT16S:
    case GS_PSM_Z16:
    case GS_PSM_Z16S: {
        const auto &bt = (dpsm == GS_PSM_CT16S) ? kBlockTable16S
                       : (dpsm == GS_PSM_Z16)   ? kBlockTableZ16
                       : (dpsm == GS_PSM_Z16S)  ? kBlockTableZ16S
                                                : kBlockTable16;
        for (uint32_t y = dsay & ~7u; y < endY; y += 8u) {
            const uint32_t pRow = basePage + (y >> 6u) * effDbw;
            const uint8_t *bRow = bt[(y >> 3u) & 7u];
            for (uint32_t x = dsax & ~15u; x < endX; x += 16u) {
                const uint32_t blk = ((pRow + (x >> 6u)) << 5u) + baseBlk + bRow[(x >> 4u) & 3u];
                out.markAddr((blk & (kGsBlockCount - 1u)) << 8u);
            }
        }
        break;
    }
    case GS_PSM_T8: {
        const uint32_t pagesPerRow = ((effDbw >> 1u) != 0u) ? (effDbw >> 1u) : 1u;
        for (uint32_t y = dsay & ~15u; y < endY; y += 16u) {
            const uint32_t pRow = basePage + (y >> 6u) * pagesPerRow;
            const uint8_t *bRow = kBlockTable32[(y >> 4u) & 3u];
            for (uint32_t x = dsax & ~15u; x < endX; x += 16u) {
                const uint32_t blk = ((pRow + (x >> 7u)) << 5u) + baseBlk + bRow[(x >> 4u) & 7u];
                out.markAddr((blk & (kGsBlockCount - 1u)) << 8u);
            }
        }
        break;
    }
    case GS_PSM_T4: {
        const uint32_t pagesPerRow = ((effDbw >> 1u) != 0u) ? (effDbw >> 1u) : 1u;
        for (uint32_t y = dsay & ~15u; y < endY; y += 16u) {
            const uint32_t pRow = basePage + (y >> 7u) * pagesPerRow;
            const uint8_t *bRow = kBlockTable16[(y >> 4u) & 7u];
            for (uint32_t x = dsax & ~31u; x < endX; x += 32u) {
                const uint32_t blk = ((pRow + (x >> 7u)) << 5u) + baseBlk + bRow[(x >> 5u) & 3u];
                out.markAddr((blk & (kGsBlockCount - 1u)) << 8u);
            }
        }
        break;
    }
    default:
        out.overflow = true;
        break;
    }
}

inline bool isProfDrawEnabled() noexcept
{
    static const bool s_enabled =
        (std::getenv("GH_PS3_PROF_DRAW") != nullptr) ||
        (::access("/dev_hdd0/game/GHPORT001/USRDIR/.profdraw", F_OK) == 0);
    return s_enabled;
}

inline void markPageBit(uint64_t mask[kGsPageWords], uint32_t byteAddr) noexcept
{
    const uint32_t page = (byteAddr >> 13u) & (kGsPageCount - 1u);
    mask[page >> 6u] |= (1ull << (page & 63u));
}

inline void markPageBit(PageAndBlockMask &m, uint32_t byteAddr) noexcept
{
    const uint32_t page = (byteAddr >> 13u) & (kGsPageCount - 1u);
    m.pages[page >> 6u] |= (1ull << (page & 63u));
    m.blocks.markAddr(byteAddr);
}

inline float depthInvMaxZ(uint8_t zpsm) noexcept
{
    if (zpsm == GS_PSM_Z16 || zpsm == GS_PSM_Z16S)
        return 1.0f / 65535.0f;
    if (zpsm == GS_PSM_Z32)
        return 1.0f / 4294967295.0f;
    return 1.0f / 16777215.0f;
}

inline float normalizeDepthFast(float z, float invMaxZ) noexcept
{
    if (z <= 0.0f)
        return 0.0f;
    const float n = z * invMaxZ;
    return (n >= 1.0f) ? 1.0f : n;
}

inline float normalizeDepth(float z, uint8_t zpsm) noexcept
{
    return normalizeDepthFast(z, depthInvMaxZ(zpsm));
}

inline uint8_t invertAtst(uint8_t atst) noexcept
{
    switch (atst & 7u) {
    case 0: return 1u; // NEVER    <-> ALWAYS
    case 1: return 0u; // ALWAYS   <-> NEVER
    case 2: return 5u; // LESS     <-> GEQUAL
    case 3: return 6u; // LEQUAL   <-> GREATER
    case 4: return 7u; // EQUAL    <-> NOTEQUAL
    case 5: return 2u; // GEQUAL   <-> LESS
    case 6: return 3u; // GREATER  <-> LEQUAL
    case 7: return 4u; // NOTEQUAL <-> EQUAL
    default: return 0u;
    }
}

inline void encodeAlphaTestParams(bool ate, uint8_t atst, uint8_t aref, float out[4]) noexcept
{
    constexpr float kEps = 0.5f / 255.0f;
    const float refN = static_cast<float>(aref) / 255.0f;
    if (!ate) {
        out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 1.0f;
        return;
    }
    switch (atst & 7u) {
    case 0: // NEVER
        out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = -1.0f;
        break;
    case 1: // ALWAYS
        out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 1.0f;
        break;
    case 2: // LESS: A < AREF
        out[0] = refN; out[1] = -1.0f; out[2] = 0.0f; out[3] = -kEps;
        break;
    case 3: // LEQUAL: A <= AREF
        out[0] = refN; out[1] = -1.0f; out[2] = 0.0f; out[3] = kEps;
        break;
    case 4: // EQUAL: A == AREF
        out[0] = refN; out[1] = 0.0f; out[2] = -1.0f; out[3] = kEps;
        break;
    case 5: // GEQUAL: A >= AREF
        out[0] = refN; out[1] = 1.0f; out[2] = 0.0f; out[3] = kEps;
        break;
    case 6: // GREATER: A > AREF
        out[0] = refN; out[1] = 1.0f; out[2] = 0.0f; out[3] = -kEps;
        break;
    case 7: // NOTEQUAL: A != AREF
        out[0] = refN; out[1] = 0.0f; out[2] = 1.0f; out[3] = -kEps;
        break;
    }
}

struct RsxBlendConfig
{
    bool     enabled      = false;
    uint16_t eqRgb        = GCM_FUNC_ADD;
    uint16_t eqAlpha      = GCM_FUNC_ADD;
    uint16_t srcRgb       = GCM_ONE;
    uint16_t dstRgb       = GCM_ZERO;
    uint16_t srcAlpha     = GCM_ONE;
    uint16_t dstAlpha     = GCM_ZERO;
    uint32_t blendColor   = 0u;
    bool     usesBlendCol = false;
    float    alphaScale   = 1.0f;
};

inline bool isOpaquePass1Blend(bool abe, uint64_t alphaReg, bool ate, uint8_t atst, uint8_t aref) noexcept
{
    if (!abe || !ate)
        return false;
    // Standard PS2 alpha blend Cs*As + Cd*(1-As): a=0, b=1, c=0, d=1 -> low byte 0x44.
    // Whenever ATST passes only pixels with c.a >= 128 (0x80), As >= 1.0 so Cs*1 + Cd*0 = Cs.
    // Disabling RSX blend & setting alphaScale=1.0 writes exact RGB AND preserves exact unscaled
    // PS2 framebuffer alpha (128 stays 128 -> rejected by bloom > 0x80; >128 stays >128 -> bloomed!).
    if ((alphaReg & 0xFFull) != 0x44ull)
        return false;
    return (atst == 6u && aref >= 0x7Fu) || (atst == 5u && aref >= 0x80u);
}

RsxBlendConfig mapGsBlend(bool abe, uint64_t alphaReg) noexcept
{
    RsxBlendConfig bc{};
    if (!abe)
        return bc;

    const uint8_t a   = static_cast<uint8_t>((alphaReg >> 0u) & 3u);
    const uint8_t b   = static_cast<uint8_t>((alphaReg >> 2u) & 3u);
    const uint8_t c   = static_cast<uint8_t>((alphaReg >> 4u) & 3u);
    const uint8_t d   = static_cast<uint8_t>((alphaReg >> 6u) & 3u);
    const uint8_t fix = static_cast<uint8_t>((alphaReg >> 32u) & 0xFFu);

    bc.enabled  = true;
    bc.eqRgb    = GCM_FUNC_ADD;
    bc.eqAlpha  = GCM_FUNC_ADD;
    bc.srcAlpha = GCM_ONE;
    bc.dstAlpha = GCM_ZERO;

    if (a == b) {
        // Cout = D
        bc.srcRgb = (d == 0u) ? GCM_ONE : GCM_ZERO;
        bc.dstRgb = (d == 1u) ? GCM_ONE : GCM_ZERO;
        if (d == 0u)
            bc.enabled = false;
        return bc;
    }

    uint16_t cFactor = GCM_SRC_ALPHA;
    uint16_t invCFactor = GCM_ONE_MINUS_SRC_ALPHA;
    if (c == 0u) {
        cFactor    = GCM_SRC_ALPHA;
        invCFactor = GCM_ONE_MINUS_SRC_ALPHA;
        bc.alphaScale = 255.0f / 128.0f;
        // Fragment outputs saturate(c.a * 255/128) for RGB blend; rescale alpha channel back by
        // 128/255 via CONSTANT_ALPHA (free when c==0) so framebuffer Ad receives exact min(c.a, 128)
        // instead of falsely saturating normal alpha=128 pixels to 255!
        bc.srcAlpha     = GCM_CONSTANT_ALPHA;
        bc.dstAlpha     = GCM_ZERO;
        bc.blendColor   = 0x80808080u;
        bc.usesBlendCol = true;
    } else if (c == 1u) {
        cFactor    = GCM_DST_ALPHA;
        invCFactor = GCM_ONE_MINUS_DST_ALPHA;
    } else {
        const uint32_t fixScaled = std::min<uint32_t>(255u, static_cast<uint32_t>(fix) * 2u);
        cFactor    = GCM_CONSTANT_ALPHA;
        invCFactor = GCM_ONE_MINUS_CONSTANT_ALPHA;
        bc.blendColor = (fixScaled << 24u) | (fixScaled << 16u) | (fixScaled << 8u) | fixScaled;
        bc.usesBlendCol = true;
    }

    // Complete PS2 (A, B, D) blend table mapping to RSX hardware blend unit.
    if (a == 0u && b == 1u && d == 1u) {
        // Cs*C + Cd*(1-C)
        bc.eqRgb  = GCM_FUNC_ADD;
        bc.srcRgb = cFactor;
        bc.dstRgb = invCFactor;
    } else if (a == 0u && b == 2u && d == 1u) {
        // Cs*C + Cd (additive)
        bc.eqRgb  = GCM_FUNC_ADD;
        bc.srcRgb = cFactor;
        bc.dstRgb = GCM_ONE;
    } else if (a == 0u && b == 2u && d == 2u) {
        // Cs*C
        bc.eqRgb  = GCM_FUNC_ADD;
        bc.srcRgb = cFactor;
        bc.dstRgb = GCM_ZERO;
    } else if (a == 2u && b == 0u && d == 1u) {
        // Cd - Cs*C (subtractive)
        bc.eqRgb  = GCM_FUNC_REVERSE_SUBTRACT;
        bc.srcRgb = cFactor;
        bc.dstRgb = GCM_ONE;
    } else if (a == 1u && b == 0u && d == 0u) {
        // Cs*(1-C) + Cd*C
        bc.eqRgb  = GCM_FUNC_ADD;
        bc.srcRgb = invCFactor;
        bc.dstRgb = cFactor;
    } else if (a == 1u && b == 2u && d == 2u) {
        // Cd*C (multiply/darken)
        bc.eqRgb  = GCM_FUNC_ADD;
        bc.srcRgb = GCM_ZERO;
        bc.dstRgb = cFactor;
    } else if (a == 1u && b == 2u && d == 0u) {
        // Cs + Cd*C
        bc.eqRgb  = GCM_FUNC_ADD;
        bc.srcRgb = GCM_ONE;
        bc.dstRgb = cFactor;
    } else if (a == 2u && b == 1u && d == 0u) {
        // Cs - Cd*C
        bc.eqRgb  = GCM_FUNC_SUBTRACT;
        bc.srcRgb = GCM_ONE;
        bc.dstRgb = cFactor;
    } else if (a == 0u && b == 1u && d == 2u) {
        // (Cs - Cd)*C
        bc.eqRgb  = GCM_FUNC_SUBTRACT;
        bc.srcRgb = cFactor;
        bc.dstRgb = cFactor;
    } else if (a == 1u && b == 0u && d == 2u) {
        // (Cd - Cs)*C
        bc.eqRgb  = GCM_FUNC_REVERSE_SUBTRACT;
        bc.srcRgb = cFactor;
        bc.dstRgb = cFactor;
    } else if (a == 2u && b == 1u && d == 1u) {
        // Cd*(1-C) (exact shadow/darken)
        bc.eqRgb  = GCM_FUNC_ADD;
        bc.srcRgb = GCM_ZERO;
        bc.dstRgb = invCFactor;
    } else if (a == 2u && b == 0u && d == 0u) {
        // Cs*(1-C)
        bc.eqRgb  = GCM_FUNC_ADD;
        bc.srcRgb = invCFactor;
        bc.dstRgb = GCM_ZERO;
    } else if (a == 2u && d == 2u) {
        // max(0, -Cs*C) or max(0, -Cd*C) == 0
        bc.eqRgb  = GCM_FUNC_ADD;
        bc.srcRgb = GCM_ZERO;
        bc.dstRgb = GCM_ZERO;
    } else if (a == 1u && b == 2u && d == 1u) {
        // Cd*(1+C) brighten -> closest border-safe RSX blend: Cd + Cs*C
        bc.eqRgb  = GCM_FUNC_ADD;
        bc.srcRgb = cFactor;
        bc.dstRgb = GCM_ONE;
    } else if (a == 0u && b == 2u && d == 0u) {
        // Cs*(1+C) -> Cs (saturated)
        bc.eqRgb  = GCM_FUNC_ADD;
        bc.srcRgb = GCM_ONE;
        bc.dstRgb = GCM_ZERO;
    } else if (a == 0u && b == 1u && d == 0u) {
        // Cs*(1+C) - Cd*C -> Cs - Cd*C
        bc.eqRgb  = GCM_FUNC_SUBTRACT;
        bc.srcRgb = GCM_ONE;
        bc.dstRgb = cFactor;
    } else if (a == 1u && b == 0u && d == 1u) {
        // Cd*(1+C) - Cs*C -> Cd - Cs*C
        bc.eqRgb  = GCM_FUNC_REVERSE_SUBTRACT;
        bc.srcRgb = cFactor;
        bc.dstRgb = GCM_ONE;
    } else {
        // Safe fallback: standard alpha blend
        bc.eqRgb  = GCM_FUNC_ADD;
        bc.srcRgb = cFactor;
        bc.dstRgb = invCFactor;
    }
    return bc;
}

uint32_t mapZtstToGcm(uint32_t ztst) noexcept
{
    switch (ztst & 3u) {
    case 0u: return GCM_NEVER;
    case 1u: return GCM_ALWAYS;
    case 2u: return GCM_GEQUAL;
    case 3u: return GCM_GREATER;
    default: return GCM_ALWAYS;
    }
}

uint32_t mapColorMask(uint32_t fbmsk, uint8_t framePsm) noexcept
{
    uint32_t mask = 0u;
    if ((fbmsk & 0x000000FFu) != 0x000000FFu) mask |= GCM_COLOR_MASK_R;
    if ((fbmsk & 0x0000FF00u) != 0x0000FF00u) mask |= GCM_COLOR_MASK_G;
    if ((fbmsk & 0x00FF0000u) != 0x00FF0000u) mask |= GCM_COLOR_MASK_B;
    if ((fbmsk & 0xFF000000u) != 0xFF000000u && framePsm != GS_PSM_CT24)
        mask |= GCM_COLOR_MASK_A;
    return mask;
}

struct TexCacheKey
{
    uint32_t tbp0       = 0u;
    uint16_t tbw        = 0u;
    uint16_t texW       = 0u;
    uint16_t texH       = 0u;
    uint8_t  psm        = 0u;
    uint8_t  isB8       = 0u;
    uint32_t texaPacked = 0u;
    uint64_t clutHash   = 0u;

    bool operator==(const TexCacheKey &o) const noexcept
    {
        return tbp0 == o.tbp0 && tbw == o.tbw && texW == o.texW && texH == o.texH &&
               psm == o.psm && isB8 == o.isB8 && texaPacked == o.texaPacked && clutHash == o.clutHash;
    }
};

struct ContentTexKey
{
    uint64_t hashLo     = 0ull;
    uint64_t hashHi     = 0ull;
    uint64_t clutHash   = 0ull;
    uint32_t texaPacked = 0u;
    uint16_t texW       = 0u;
    uint16_t texH       = 0u;
    uint8_t  psm        = 0u;
    uint8_t  isB8       = 0u;
    uint8_t  pad[2]{};

    bool operator==(const ContentTexKey &o) const noexcept
    {
        return hashLo == o.hashLo && hashHi == o.hashHi && clutHash == o.clutHash &&
               texaPacked == o.texaPacked && texW == o.texW && texH == o.texH &&
               psm == o.psm && isB8 == o.isB8;
    }
};

// Compact 32-byte hot L2 tag array (8 ways = 256 bytes = 2 Cell PPU cache lines).
// Bit 7 of psm encodes isB8 (all PS2 PSMs are 6-bit 0..0x3F).
struct alignas(32) ContentTexTag
{
    uint64_t hashLo   = 0ull;
    uint64_t hashHi   = 0ull;
    uint64_t clutHash = 0ull;
    uint32_t ringGen  = 0u;
    uint16_t texW     = 0u;
    uint8_t  psm      = 0u;
    uint8_t  valid    = 0u;
};
static_assert(sizeof(ContentTexTag) == 32u, "ContentTexTag must be 32 bytes");

struct ContentTexEntry
{
    ContentTexKey key{};
    void         *cpuPtr        = nullptr;
    uint32_t      rsxOffset     = 0u;
    uint32_t      poolOffset    = 0u;
    uint32_t      pitch         = 0u;
    uint32_t      ringGen       = 0u;
    uint32_t      gen           = 1u; // Monotonic generation; bumped on evict/steal/wrap
    uint32_t      lruStamp      = 0u;
    uint32_t      lastUseVtxSeq = 0u;
    uint8_t       buddyOrder     = 0u;
    bool          allOpaqueAlpha = false;
    bool          valid          = false;
};

// Compact 32-byte hot L1 tag array (8 ways = 256 bytes = 2 Cell PPU cache lines).
// Bit 7 of psm encodes isB8.
struct alignas(32) TexCacheTag
{
    uint64_t clutHash   = 0ull;
    uint32_t tbp0       = 0u;
    uint32_t texaPacked = 0u;
    uint32_t l2Idx      = UINT32_MAX;
    uint32_t ringGen    = 0u;
    uint16_t tbw        = 0u;
    uint16_t texW       = 0u;
    uint16_t texH       = 0u;
    uint8_t  psm        = 0u;
    uint8_t  valid      = 0u;
};
static_assert(sizeof(TexCacheTag) == 32u, "TexCacheTag must be 32 bytes");

struct TexCacheEntry
{
    TexCacheKey key{};
    uint32_t    l2Idx                 = UINT32_MAX;
    uint32_t    l2Gen                 = 0u;
    uint32_t    rsxOffset             = 0u;
    uint32_t    pitch                 = 0u;
    uint32_t    ringGen               = 0u;
    uint32_t    decodedEpoch          = 0u;
    uint32_t    cpuCheckedUploadEpoch = 0u;
    uint32_t    lruStamp              = 0u;
    bool        allOpaqueAlpha        = false;
    bool        valid                 = false;
    // Keep validity/alpha beside the L2 generation even on an epoch hit.
    uint64_t    pageMask[kGsPageWords]{};
    BlockMask   blkMask{};
};

// Quarantine FIFO entry for evicted GDDR3 buddy blocks awaiting RSX vertex-ring fence retirement.
struct TexQuarantineSlot
{
    uint32_t poolOffset = 0u;
    uint32_t pitch      = 0u;
    uint32_t ringGen    = 0u;
    uint32_t retireSeq  = 0u;
    uint16_t texW       = 0u;
    uint16_t texH       = 0u;
    uint8_t  buddyOrder = 0u;
    uint8_t  bpp        = 4u;
    uint8_t  pad[2]{};
};

// GPU-retired exact-(W,H,bpp) ready slot (prevents RPCS3 VkImage dimension/format aliasing on reuse).
struct TexReadySlot
{
    uint32_t poolOffset = 0u;
    uint32_t pitch      = 0u;
    uint32_t ringGen    = 0u;
    uint32_t stamp      = 0u;
    uint16_t texW       = 0u;
    uint16_t texH       = 0u;
    uint8_t  buddyOrder = 0u;
    uint8_t  bpp        = 4u;
    bool     valid      = false;
};

// O(1) Power-of-Two Buddy Allocator over GDDR3 texture pool (4 KiB .. 4 MiB blocks, up to 192 MiB).
// Supports arbitrary multiples of 4 KiB (e.g. 176 MiB = 44 x 4 MiB root blocks) with zero heap allocs.
struct TexBuddyAllocator
{
    static constexpr uint32_t kMinShift   = 12u; // 4 KiB
    static constexpr uint32_t kMaxShift   = 22u; // 4 MiB
    static constexpr uint32_t kOrders     = (kMaxShift - kMinShift) + 1u; // 11 orders (0..10)
    static constexpr uint32_t kMinBytes   = 1u << kMinShift;
    static constexpr uint32_t kMaxBytes   = 1u << kMaxShift;
    static constexpr uint32_t kMaxLeaves  = 49152u; // Up to 192 MiB (fits uint16_t < 0xFFFF)
    static constexpr uint16_t kNullNode   = 0xFFFFu;
    static constexpr uint8_t  kStateNone  = 0xFFu;
    static constexpr uint8_t  kStateFree  = 0x80u;

    uint32_t numLeaves   = 0u;
    uint32_t totalBytes  = 0u;
    uint32_t usedBytes   = 0u; // Live + quarantine + ready
    uint32_t readyBytes  = 0u; // Subset currently parked in TexReadySlot
    uint16_t freeHead[kOrders]{};
    uint16_t freeNext[kMaxLeaves]{};
    uint16_t freePrev[kMaxLeaves]{};
    uint8_t  blockState[kMaxLeaves]{};

    static inline uint8_t sizeToOrder(uint32_t bytes) noexcept
    {
        if (bytes <= kMinBytes)
            return 0u;
        uint32_t v = (bytes - 1u) >> kMinShift;
        uint8_t ord = 0u;
        while (v != 0u && ord + 1u < kOrders) {
            v >>= 1u;
            ++ord;
        }
        return ord;
    }

    inline void pushFree(uint16_t leaf, uint8_t ord) noexcept
    {
        const uint16_t oldHead = freeHead[ord];
        freePrev[leaf] = kNullNode;
        freeNext[leaf] = oldHead;
        if (oldHead != kNullNode)
            freePrev[oldHead] = leaf;
        freeHead[ord]    = leaf;
        blockState[leaf] = static_cast<uint8_t>(kStateFree | ord);
    }

    inline void unlinkFree(uint16_t leaf, uint8_t ord) noexcept
    {
        const uint16_t p = freePrev[leaf];
        const uint16_t n = freeNext[leaf];
        if (p != kNullNode)
            freeNext[p] = n;
        else
            freeHead[ord] = n;
        if (n != kNullNode)
            freePrev[n] = p;
        freePrev[leaf]   = kNullNode;
        freeNext[leaf]   = kNullNode;
        blockState[leaf] = kStateNone;
    }

    void Init(uint32_t poolBytes) noexcept
    {
        numLeaves  = std::min<uint32_t>(poolBytes >> kMinShift, kMaxLeaves);
        totalBytes = numLeaves << kMinShift;
        usedBytes  = 0u;
        readyBytes = 0u;
        for (uint32_t o = 0u; o < kOrders; ++o)
            freeHead[o] = kNullNode;
        if (numLeaves > 0u)
            std::memset(blockState, kStateNone, numLeaves);

        uint32_t leaf = 0u;
        while (leaf < numLeaves) {
            uint8_t ord = static_cast<uint8_t>(kOrders - 1u);
            while (ord > 0u) {
                const uint32_t span = 1u << ord;
                if ((leaf & (span - 1u)) == 0u && leaf + span <= numLeaves)
                    break;
                --ord;
            }
            pushFree(static_cast<uint16_t>(leaf), ord);
            leaf += (1u << ord);
        }
    }

    bool Alloc(uint32_t reqBytes, uint32_t &outOffset, uint8_t &outOrder) noexcept
    {
        if (reqBytes == 0u || reqBytes > kMaxBytes || numLeaves == 0u)
            return false;
        const uint8_t wantOrd = sizeToOrder(reqBytes);
        uint8_t o = wantOrd;
        while (o < kOrders && freeHead[o] == kNullNode)
            ++o;
        if (o >= kOrders)
            return false;

        const uint16_t leaf = freeHead[o];
        unlinkFree(leaf, o);
        while (o > wantOrd) {
            --o;
            const uint16_t buddy = static_cast<uint16_t>(leaf + (1u << o));
            pushFree(buddy, o);
        }
        blockState[leaf] = wantOrd;
        usedBytes       += (kMinBytes << wantOrd);
        outOffset        = static_cast<uint32_t>(leaf) << kMinShift;
        outOrder         = wantOrd;
        return true;
    }

    void Free(uint32_t poolOffset, uint8_t ord) noexcept
    {
        if (ord >= kOrders || numLeaves == 0u)
            return;
        uint32_t leaf = poolOffset >> kMinShift;
        if (leaf >= numLeaves || blockState[leaf] != ord)
            return;
        const uint32_t bytes = kMinBytes << ord;
        usedBytes = (usedBytes >= bytes) ? (usedBytes - bytes) : 0u;
        blockState[leaf] = kStateNone;

        while (ord + 1u < kOrders) {
            const uint32_t buddy = leaf ^ (1u << ord);
            if (buddy >= numLeaves || blockState[buddy] != static_cast<uint8_t>(kStateFree | ord))
                break;
            unlinkFree(static_cast<uint16_t>(buddy), ord);
            if (buddy < leaf)
                leaf = buddy;
            ++ord;
        }
        pushFree(static_cast<uint16_t>(leaf), ord);
    }
};

struct UploadDedupKey
{
    uint32_t dbp  = 0u;
    uint16_t dsax = 0u;
    uint16_t dsay = 0u;
    uint16_t rrw  = 0u;
    uint16_t rrh  = 0u;
    uint8_t  dbw  = 0u;
    uint8_t  dpsm = 0u;
    uint16_t pad  = 0u;

    bool operator==(const UploadDedupKey &o) const noexcept
    {
        return dbp == o.dbp && dsax == o.dsax && dsay == o.dsay &&
               rrw == o.rrw && rrh == o.rrh && dbw == o.dbw && dpsm == o.dpsm;
    }
};

// The parallel tag owns the key, byte count, sample and LRU. Keep validation
// and the first exact block words together in the first 128-byte line.
struct alignas(128) UploadDedupSlot
{
    uint64_t       hashLo         = 0ull;
    uint64_t       hashHi         = 0ull;
    uint64_t       srcEa          = 0ull;
    uint64_t       strideSigLo    = 0ull;
    uint64_t       strideSigHi    = 0ull;
    uint32_t       epochAtUpload      = 0u;
    uint32_t       checkedGlobalEpoch = 0u;
    uint16_t       fastHitCount       = 0u;
    uint8_t        missStreak         = 0u;
    uint8_t        exactHitStreak     = 0u;
    bool           hasFullHash        = false;
    BlockMask      blkMask{};
    uint64_t       pageMask[kGsPageWords]{};
};
static_assert(sizeof(UploadDedupSlot) == 384u);

// Compact 32-byte parallel tag for uploadDedup (2 ways = 64 B -> 2 sets fit in ONE Cell PPU cache line!)
struct alignas(32) UploadDedupTag
{
    uint64_t       sampleSig = 0ull;
    UploadDedupKey key{};
    uint32_t       byteSize  = 0u;
    uint32_t       useStamp  = 0u;
};
static_assert(sizeof(UploadDedupTag) == 32u, "UploadDedupTag must be 32 bytes");

// Compact 32-byte parallel lookup tags (4 ways = 128 B = ONE Cell PPU cache line!)
// so 4-way UploadImage probes never touch 728 B cold mask fields on miss!
struct alignas(32) SrcTexHashTag
{
    uint64_t sampleSig = 0ull;
    uint32_t dbp       = 0u;
    uint32_t byteSize  = 0u;
    uint32_t useStamp  = 0u;
    uint16_t rrw       = 0u;
    uint16_t rrh       = 0u;
    uint8_t  dbw       = 0u;
    uint8_t  dpsm      = 0u;
    uint8_t  valid     = 0u;
    uint8_t  pad[5]{};
};
static_assert(sizeof(SrcTexHashTag) == 32u, "SrcTexHashTag must be 32 bytes");

struct alignas(32) SrcTexEaTag
{
    uint64_t srcEa     = 0ull;
    uint64_t sampleSig = 0ull;
    uint32_t byteSize  = 0u;
    uint32_t useStamp  = 0u;
    uint16_t rrw       = 0u;
    uint16_t rrh       = 0u;
    uint8_t  dbw       = 0u;
    uint8_t  dpsm      = 0u;
    uint8_t  valid     = 0u;
    uint8_t  pad       = 0u;
};
static_assert(sizeof(SrcTexEaTag) == 32u, "SrcTexEaTag must be 32 bytes");

struct alignas(128) SrcTexHashSlot
{
    uint64_t         srcEa             = 0ull;
    uint64_t         sampleSig         = 0ull;
    uint64_t         strideSigLo       = 0ull;
    uint64_t         strideSigHi       = 0ull;
    uint64_t         srcHashLo         = 0ull;
    uint64_t         srcHashHi         = 0ull;
    uint64_t         consumedHashLo    = 0ull;
    uint64_t         consumedHashHi    = 0ull;
    uint32_t         dbp               = 0u;
    uint32_t         byteSize          = 0u;
    uint32_t         useStamp          = 0u;
    uint32_t         cachedL2Idx       = UINT32_MAX;
    uint32_t         cachedL2Gen       = 0u;
    uint16_t         rrw               = 0u;
    uint16_t         rrh               = 0u;
    uint16_t         consumedTbw       = 0u;
    uint16_t         consumedTexW      = 0u;
    uint16_t         consumedTexH      = 0u;
    uint16_t         fastHitCount      = 0u;
    uint8_t          dbw               = 0u;
    uint8_t          dpsm              = 0u;
    uint8_t          consumedPsm       = 0u;
    uint8_t          exactStreak       = 0u;
    bool             hasSrcHash        = false;
    bool             hasConsumed       = false;
    bool             multiUse          = false;
    bool             valid             = false;
    uint64_t         bucketBits        = 0ull;
    uint64_t         pageMask[kGsPageWords]{};
    BlockMask        blkMask{};
    PageAndBlockMask consumedReadPages{};
};
static_assert(sizeof(SrcTexHashSlot) == 768u);

struct SrcTexEaSlot
{
    uint64_t         srcEa             = 0ull;
    uint64_t         sampleSig         = 0ull;
    uint64_t         strideSigLo       = 0ull;
    uint64_t         strideSigHi       = 0ull;
    uint64_t         srcHashLo         = 0ull;
    uint64_t         srcHashHi         = 0ull;
    uint64_t         consumedHashLo    = 0ull;
    uint64_t         consumedHashHi    = 0ull;
    uint32_t         baseDbp           = 0u;
    uint32_t         byteSize          = 0u;
    uint32_t         useStamp          = 0u;
    uint32_t         cachedL2Idx       = UINT32_MAX;
    uint32_t         cachedL2Gen       = 0u;
    uint16_t         fastPromoteCount  = 0u;
    uint16_t         rrw               = 0u;
    uint16_t         rrh               = 0u;
    uint16_t         consumedTbw       = 0u;
    uint16_t         consumedTexW      = 0u;
    uint16_t         consumedTexH      = 0u;
    uint8_t          dbw               = 0u;
    uint8_t          dpsm              = 0u;
    uint8_t          consumedPsm       = 0u;
    bool             valid             = false;
    uint64_t         pageMask[kGsPageWords]{};
    BlockMask        blkMask{};
    PageAndBlockMask consumedReadPages{};
};

struct DeferredUploadSlot
{
    const uint8_t *data           = nullptr;
    uint32_t       sizeBytes      = 0u;
    uint32_t       dbp            = 0u;
    uint32_t       dbw            = 1u;
    uint32_t       srcSlotIdx     = UINT32_MAX;
    uint16_t       rrw            = 0u;
    uint16_t       rrh            = 0u;
    uint8_t        dpsm           = 0u;
    bool           active         = false;
    bool           isOwnedCopy    = false;
    bool           blkMaskTrimmed = false;
    bool           isNonRdram     = false;
    uint32_t       orderStamp         = 0u;
    uint32_t       writeEpoch         = 0u;
    uint32_t       checkedGlobalEpoch = 0u;
    uint64_t       bucketBits         = 0ull; // bit b set iff any page in [b*8 .. b*8+7] is set in pageMask
    uint64_t       sampleSig   = 0ull;
    uint64_t       strideSigLo = 0ull;
    uint64_t       strideSigHi = 0ull;
    uint64_t       pageMask[kGsPageWords]{};
    BlockMask      blkMask{};
    std::vector<uint8_t> ownedCopy;
};

struct alignas(16) CachedSubmitState
{
    alignas(16) float vecScale0[4]    = {1.0f, 1.0f, 1.0f / 16777215.0f, 1.0f};
    alignas(16) float vecBias0[4]     = {0.0f, 0.0f, 0.0f, 0.0f};
    alignas(16) float vecStScale[4]   = {1.0f, 1.0f, 0.0f, 0.0f};
    alignas(16) float vecSprScale0[4] = {1.0f, 1.0f, 1.0f / 16777215.0f, 0.0f};
    alignas(16) float vecSprBias0[4]  = {0.0f, 0.0f, 0.0f, 1.0f};
    bool     valid          = false;
    bool     skipDraw       = false;
    bool     scissorSkip    = false;
    bool     isSelfRtt      = false;
    bool     isSpuDirect    = false;
    bool     unitSt         = true;
    uint32_t drawStateVer   = 0u;
    uint32_t cpuUploadEpoch = 0u;
    uint64_t clutVersion    = 0ull;
    uint32_t texRingGen     = 0u;
    uint8_t  primType       = 0u;
    bool     iip            = false;
    bool     tme            = false;
    bool     fst            = false;
    float    ofx            = 0.0f;
    float    ofy            = 0.0f;
    float    invMaxZ        = 1.0f / 16777215.0f;
    float    uvScaleU       = 0.0f;
    float    uvScaleV       = 0.0f;
    float    stScaleU       = 1.0f;
    float    stScaleV       = 1.0f;

    void syncVecConstants() noexcept
    {
        const float effStU = fst ? uvScaleU : stScaleU;
        const float effStV = fst ? uvScaleV : stScaleV;
        vecScale0[0]    = 1.0f;   vecScale0[1]    = 1.0f;   vecScale0[2]    = invMaxZ; vecScale0[3]    = 1.0f;
        vecBias0[0]     = -ofx;   vecBias0[1]     = -ofy;   vecBias0[2]     = 0.0f;    vecBias0[3]     = 0.0f;
        vecStScale[0]   = effStU; vecStScale[1]   = effStV; vecStScale[2]   = 0.0f;    vecStScale[3]   = 0.0f;
        vecSprScale0[0] = 1.0f;   vecSprScale0[1] = 1.0f;   vecSprScale0[2] = invMaxZ; vecSprScale0[3] = 0.0f;
        vecSprBias0[0]  = -ofx;   vecSprBias0[1]  = -ofy;   vecSprBias0[2]  = 0.0f;    vecSprBias0[3]  = 1.0f;
        unitSt          = (effStU == 1.0f && effStV == 1.0f);
    }
};

struct DrawBatchKey
{
    uint32_t dstFbp      = 0u;
    uint32_t dstZbp      = 0u;
    uint16_t rtW         = 640u;
    uint16_t rtH         = 512u;
    bool     textured    = false;
    bool     texIsRtt    = false;
    bool     texIsB8      = false;
    bool     rttOpaqueA   = false;
    bool     texAllOpaque = false;
    uint8_t  texPsm       = 0u;
    uint8_t  t8hSelfAlphaOp  = 0u; // 0=normal, 1=const, 2=bitOr, 3=addSat, 4=bitAnd
    uint8_t  t8hSelfAlphaArg = 0u;
    bool     linearFilt  = false;
    bool     abe         = false;
    bool     ate         = false;
    uint8_t  atst        = 1u;
    uint8_t  aref        = 0u;
    uint8_t  afail       = 0u;
    uint8_t  zte         = 0u;
    uint8_t  ztst        = 1u;
    bool     zwrite      = false;
    uint8_t  wrapS       = 0u;
    uint8_t  wrapT       = 0u;
    uint16_t scX         = 0u;
    uint16_t scY         = 0u;
    uint16_t scW         = 0u;
    uint16_t scH         = 0u;
    uint16_t clutRow     = 0u;
    uint32_t colorMask   = 0u;
    uint64_t alphaReg    = 0u;
    uint32_t texFbp      = 0u;
    uint32_t texOffset   = 0u;
    uint32_t texPitch    = 0u;
    uint16_t texW        = 0u;
    uint16_t texH        = 0u;
    RsxGsVpConstants vp{};

    bool equalExceptScissor(const DrawBatchKey &o) const noexcept
    {
        return texOffset == o.texOffset &&
               clutRow == o.clutRow &&
               dstFbp == o.dstFbp &&
               dstZbp == o.dstZbp &&
               textured == o.textured &&
               texIsB8 == o.texIsB8 &&
               texIsRtt == o.texIsRtt &&
               rtW == o.rtW &&
               rtH == o.rtH &&
               rttOpaqueA == o.rttOpaqueA &&
               texAllOpaque == o.texAllOpaque &&
               texPsm == o.texPsm &&
               t8hSelfAlphaOp == o.t8hSelfAlphaOp &&
               t8hSelfAlphaArg == o.t8hSelfAlphaArg &&
               linearFilt == o.linearFilt &&
               abe == o.abe &&
               ate == o.ate &&
               atst == o.atst &&
               aref == o.aref &&
               afail == o.afail &&
               zte == o.zte &&
               ztst == o.ztst &&
               zwrite == o.zwrite &&
               wrapS == o.wrapS &&
               wrapT == o.wrapT &&
               colorMask == o.colorMask &&
               alphaReg == o.alphaReg &&
               texFbp == o.texFbp &&
               texPitch == o.texPitch &&
               texW == o.texW &&
               texH == o.texH &&
               std::memcmp(&vp, &o.vp, sizeof(vp)) == 0;
    }

    bool sameScissor(const DrawBatchKey &o) const noexcept
    {
        return scX == o.scX &&
               scY == o.scY &&
               scW == o.scW &&
               scH == o.scH;
    }

    bool operator==(const DrawBatchKey &o) const noexcept
    {
        return sameScissor(o) && equalExceptScissor(o);
    }
};

} // namespace

struct GSRsxBackend::Impl
{
    mutable std::mutex mutex;
    RsxBackendConfig  cfg{};
    RsxDevice         dev{};
    std::atomic<bool> rsxReady{false};

    // GS shaders (main VP + untex/tex/pal_near/pal_lin FPs)
    const rsxVertexProgram   *mainVp          = nullptr;
    void                     *mainVpUcode     = nullptr;
    uint32_t                  mainVpConst0    = 0u;
    const rsxFragmentProgram *untexFp         = nullptr;
    void                     *untexFpVram     = nullptr;
    uint32_t                  untexFpOff      = 0u;
    const rsxFragmentProgram *untexFastFp     = nullptr;
    void                     *untexFastFpVram = nullptr;
    uint32_t                  untexFastFpOff  = 0u;
    const rsxFragmentProgram *texFp           = nullptr;
    void                     *texFpVram       = nullptr;
    uint32_t                  texFpOff        = 0u;
    const rsxFragmentProgram *texFastFp       = nullptr;
    void                     *texFastFpVram   = nullptr;
    uint32_t                  texFastFpOff    = 0u;
    const rsxFragmentProgram *texPalNearFp    = nullptr;
    void                     *texPalNearFpVram = nullptr;
    uint32_t                  texPalNearFpOff = 0u;
    const rsxFragmentProgram *texPalLinFp     = nullptr;
    void                     *texPalLinFpVram = nullptr;
    uint32_t                  texPalLinFpOff  = 0u;
    const rsxFragmentProgram *t8hComposeFp     = nullptr;
    void                     *t8hComposeFpVram = nullptr;
    uint32_t                  t8hComposeFpOff  = 0u;

    // Runtime feature switches (Pass 17c: B8+CLUT defaults OFF on NV40 RSX because 8-fetch dependent
    // bilinear CLUT shader chokes real PS3 fillrate; opt-in via PS2X_RSX_B8_PAL=1. FMV bypass ON.)
    bool enableB8Pal     = false;
    bool enableFmvBypass = true;

    // 256x256 A8R8G8B8 (256 KiB) GDDR3 CLUT Atlas for native RSX B8 + TEXUNIT1 palette lookups.
    // Each row r (0..255) is 1024-byte aligned (8x128B) and bound directly as a 256x1 view!
    static constexpr uint32_t kClutAtlasRows  = 256u;
    static constexpr uint32_t kClutAtlasPitch = 256u * 4u; // 1024 B
    void    *clutAtlasVram   = nullptr;
    uint32_t clutAtlasOff    = 0u;
    uint32_t clutAtlasGen    = 1u;
    uint32_t clutAtlasCursor = 0u;
    std::array<uint32_t, kClutAtlasRows> clutRowUseSeq{};
    std::array<uint16_t, kClutAtlasRows> clutRowOwnerPal{};
    std::array<uint64_t, kClutAtlasRows> clutRowHash{};

    // 4-slot 256x8 A8R8G8B8 GDDR3 ring (32 KiB total) for bit-exact 2D-LUT multi-pass
    // self-RTT T8H alpha composition (collapses God Hand's 6 DoF Z-slices into 1 copy + 1 pass!).
    static constexpr uint32_t kT8hLutSlots = 4u;
    static constexpr uint32_t kT8hLutPitch = 256u * 4u;
    static constexpr uint32_t kT8hLutBytes = kT8hLutPitch * 8u; // 8 KiB per 256x8 slot
    struct T8hLutSlot
    {
        uint64_t clutHash   = 0ull;
        uint32_t lastUseSeq = 0u;
        uint32_t lruStamp   = 0u;
        bool     valid      = false;
    };
    void    *t8hLutRingVram = nullptr;
    uint32_t t8hLutRingOff  = 0u;
    uint32_t t8hLutClock    = 0u;
    std::array<T8hLutSlot, kT8hLutSlots> t8hLutSlots{};

    struct PendingT8hCompose
    {
        bool     active        = false;
        uint32_t dstFbp        = 0u;
        uint32_t dstZbp        = 0u;
        uint16_t clutRow       = 0u;
        uint64_t clutHash      = 0ull;
        uint32_t passCount     = 0u;
        uint32_t boundSliceIdx = UINT32_MAX;
        uint32_t boundSliceSeq = UINT32_MAX;
        uint16_t scX           = 0u;
        uint16_t scY           = 0u;
        uint16_t scW           = 0u;
        uint16_t scH           = 0u;
        uint8_t  ztst          = 0u;
        bool     scDirty       = true;
        bool     depthDirty    = true;
        uint8_t  fAlpha[256]{};
    } pendingT8h{};

    // Guarded Direct Linear FMV Bypass (double-buffered 2 x 2 MiB GDDR3 + 2 MiB cached XDR mirror)
    static constexpr uint32_t kFmvBufW     = 1024u;
    static constexpr uint32_t kFmvBufH     = 512u;
    static constexpr uint32_t kFmvBufPitch = kFmvBufW * 4u; // 4096 B
    static constexpr uint32_t kFmvBufBytes = kFmvBufPitch * kFmvBufH; // 2 MiB
    struct LinearFmvSlot
    {
        bool                 active           = false;
        bool                 vramMaterialized = true;
        bool                 boundSinceWrite  = false;
        uint32_t             dbp              = 0u;
        uint32_t             dbw              = 0u;
        uint16_t             maxW             = 0u;
        uint16_t             maxH             = 0u;
        uint32_t             writeEpoch       = 0u;
        uint32_t             activeBuf        = 0u;
        void                *gddrBuf[2]{};
        uint32_t             gddrOff[2]{};
        uint32_t             bufUseSeq[2]{};
        std::vector<uint8_t> xdrMirror;
        uint64_t             pageMask[kGsPageWords]{};
        TexCacheEntry        texEntry{};
    };
    LinearFmvSlot fmvSlot{};

    // Multi-FBP color target pool & Multi-ZBP depth target pool
    std::array<ColorTarget, kMaxColorTargets> colorTargets{};
    std::array<DepthTarget, kMaxDepthTargets> depthTargets{};
    ColorTarget *lastColorTarget = nullptr;
    DepthTarget *lastDepthTarget = nullptr;
    uint64_t allColorTargetPages[kGsPageWords]{};
    bool     hasAnyColorTarget = false;
    uint32_t rtUseClock = 1u;

    // Dedicated reusable scratch ColorTarget (2 MiB GDDR3) breaking self-RTT cyclic feedback
    void    *scratchRtPtr         = nullptr;
    uint32_t scratchRtOff         = 0u;
    uint32_t scratchRtSourceFbp   = UINT32_MAX;
    uint32_t scratchRtSourceEpoch = 0u;
    uint32_t scratchRtWidth       = 0u;
    uint32_t scratchRtHeight      = 0u;
    uint32_t scratchRtPitch       = 0u;

    // Triple-buffered CPU-VRAM display staging buffers (1024x512x4 = 2 MiB each).
    // Pass 67: Round-robin across dispUpload[0..RSX_DISPLAY_BUFFERS-1] in SyncCpuVramToColorTarget
    // so Stage Clear / CPU-synced menus never stall on double rsx_finish per frame!
    void    *dispUpload[RSX_DISPLAY_BUFFERS]{};
    uint32_t dispUploadOff[RSX_DISPLAY_BUFFERS]{};
    uint32_t dispUploadPitch = kDispUploadPitch;
    uint32_t dispUploadSyncSeq[RSX_DISPLAY_BUFFERS]{};
    uint32_t dispUploadSyncCursor = 0u;

    // One-shot frame & cpuSync diagnostic metadata (zero steady-state overhead)
    struct PageUploadMeta
    {
        uint32_t dbp = 0u;
        uint16_t dsax = 0u, dsay = 0u, rrw = 0u, rrh = 0u;
        uint8_t  dbw = 0u, dpsm = 0u, fromDedup = 0u, pad = 0u;
    };
    std::array<PageUploadMeta, kGsPageCount> pageUploadMeta{};
    uint32_t profCpuSyncLogs = 0u;
    int      profFrameState  = 0; // 0=idle, 1=armed, 2=recording, 3=done
    uint32_t profDrawIdx     = 0u;
    uint32_t profRttLogs     = 0u;
    uint32_t profTexMissLogs = 0u;
    uint32_t profSelfSnaps   = 0u;
    uint32_t profNonSelfBars = 0u;
    uint32_t profScMerged    = 0u;
    uint32_t profCopySkipped = 0u;
    int      profPhase       = 0; // 0=cutscene prof pending, 1=gameplay prof pending, 2=all done
    uint32_t profSplitDst = 0u, profSplitTex = 0u, profSplitSc = 0u, profSplitBlend = 0u;
    uint32_t profSplitDepth = 0u, profSplitMask = 0u, profSplitVp = 0u, profSplitSelfOv = 0u;
    uint32_t profSplitVtx = 0u, profSplitOther = 0u;
    uint32_t profFlushXfer = 0u, profFlushGate = 0u, profFlushSync = 0u, profFlushPres = 0u, profPass2 = 0u;
    uint32_t profTexContentHits = 0u, profTexMissStale = 0u, profTexMissEvict = 0u, profTexMissCold = 0u;
    uint32_t profTexChStale = 0u, profTexChEvict = 0u, profTexChCold = 0u;
    uint32_t profTexBlkHit = 0u, profTexBlkMiss = 0u;
    uint32_t profTexBlkOv = 0u, profTexReuse = 0u;
    uint32_t profBlkOvLogs = 0u;
    uint64_t profResFastNs = 0ull, profResClutNs = 0ull, profResL1Ns = 0ull, profResHashNs = 0ull, profResDecNs = 0ull;
    uint32_t profResFastCnt = 0u, profResClutCnt = 0u, profResL1Cnt = 0u, profResHashCnt = 0u;
    uint64_t profSnapUpNs = 0ull, profSnapResNs = 0ull, profSnapSubNs = 0ull, profSnapFlNs = 0ull;
    uint64_t profSnapGateNs = 0ull, profSnapPresNs = 0ull, profSnapPresWaitNs = 0ull;
    const char *profLastSplit = "init";
    struct ProfDrawMeta {
        uint8_t  dstPsm = 0u, primType = 0u, tfx = 0u, tcc = 0u, ta0 = 0u, aem = 0u;
        uint8_t  date = 0u, datm = 0u, fba = 0u, pabe = 0u, colclamp = 0u, fge = 0u;
        uint32_t fbmsk = 0u;
        uint64_t rawTest = 0ull, rawAlpha = 0ull, rawClamp = 0ull;
    };
    ProfDrawMeta profCurMeta{};
    uint32_t profDateDraws = 0u, profFbaDraws = 0u, profPabeDraws = 0u, profAdDraws = 0u, profUnmappedBlend = 0u, profWrapClamp = 0u;

    // Optional debug PPM frame dumper (enabled only when GH_PS3_DUMP_DIR is set)
    const char *dumpDir      = nullptr;
    uint32_t    dumpsWritten = 0u;

    // 4 MiB PS2 GS VRAM mirror (little-endian swizzled PS2 memory layout)
    uint8_t              *vram     = nullptr;
    uint32_t              vramSize = 0u;
    std::vector<uint8_t>  ownedVram;

    // 512 x 8 KiB page + 16384 x 256 B block-granular dirty/epoch tracking (channel-aware!)
    uint32_t globalEpoch                   = 1u;
    uint32_t cpuUploadEpoch                = 1u;
    uint32_t lastCpuUploadGlobalEpoch      = 0u;
    uint32_t lastColorUploadGlobalEpoch    = 0u;
    uint32_t lastHighByteUploadGlobalEpoch = 0u;
    uint32_t lastLow24UploadGlobalEpoch    = 0u;
    alignas(16) std::array<uint32_t, kGsPageCount>          pageEpoch{};
    // The 32 block epochs of a GS page fit exactly in one PPU cache line.
    alignas(128) std::array<uint32_t, kGsBlockCount>        blockEpoch{};
    alignas(16) mutable std::array<uint32_t, kGsPageCount>  pageEpochHighByte{};
    alignas(128) mutable std::array<uint32_t, kGsBlockCount> blockEpochHighByte{};
    alignas(16) mutable std::array<uint32_t, kGsPageCount>  pageEpochLow24{};
    alignas(128) mutable std::array<uint32_t, kGsBlockCount> blockEpochLow24{};
    // Pass 67: Per-page bitmask tracking which pages have ever used split-channel (T8H/CT24/T4HL/T4HH/Z24).
    // Pages with bit==0 have identical HighByte/Low24/full epochs -> CommitDirtyPages skips 128 KiB of
    // blockEpochHighByte/blockEpochLow24 writes on normal T8/T4/CT32 uploads!
    mutable std::array<uint64_t, kGsPageWords>              splitChanPages{};
    // 8-word (1 per 64 GS pages = 512 KiB) region epoch summary for O(1) PagesFreshForMask fast-skip!
    std::array<uint32_t, kGsPageWords>  pageGroupEpoch{};
    std::array<uint32_t, kGsPageWords>  pageGroupEpochHighByte{};
    std::array<uint32_t, kGsPageWords>  pageGroupEpochLow24{};
    std::array<uint32_t, kGsPageCount>  colorUploadPageEpoch{};
    std::array<uint64_t, kGsPageWords>  cpuDirtyPages{};

    // CLUT cache (exact 512 x u16 PS2 GS CLUT layout for CSM1/CSM2 + state export)
    alignas(16) std::array<uint16_t, 512> clut{};
    std::array<uint32_t, 2>               clutCbp{};
    uint64_t                              clutVersion = 1u;

    // Fast-skip cache for repeated identical LoadClut calls
    bool     lastClutLoadValid       = false;
    uint32_t lastClutLoadCpuEpoch    = 0u;
    uint32_t lastClutLoadGlobalEpoch = 0u;
    uint32_t lastClutCbp             = 0u;
    uint8_t  lastClutCpsm            = 0u;
    uint8_t  lastClutCsm             = 0u;
    uint8_t  lastClutCsa             = 0u;
    bool     lastClutFourBit         = false;
    uint32_t lastClutCbw             = 0u;
    uint32_t lastClutCou             = 0u;
    uint32_t lastClutCov             = 0u;
    uint8_t  lastClutBlockCount      = 0u;
    uint16_t lastClutBlocks[4]{};

    // 256-entry (64 sets x 4 ways) CSM1 VRAM-to-CLUT unswizzle cache: skips 256-pixel
    // swizzled VRAM gathers AND skips ComputeRawClutHash on LoadClut material cycling!
    struct ClutVramSlot
    {
        bool     valid               = false;
        bool     fourBit             = false;
        bool     sixteenBit          = false;
        bool     loadCsm1Suffix      = false;
        bool     hasRawHash          = false;
        uint8_t  cpsm                = 0u;
        uint8_t  csa                 = 0u;
        uint8_t  blockCount          = 0u;
        uint16_t blocks[8]{};
        uint32_t cbp                 = 0u;
        uint32_t loadEpoch           = 0u;
        uint32_t lastCheckedCpuEpoch = 0u;
        uint32_t lruStamp            = 0u;
        uint32_t firstEntry          = 0u;
        uint32_t entryCount          = 0u;
        uint32_t dstBase             = 0u;
        uint64_t rawHashLo           = 0ull;
        uint64_t rawHashHi           = 0ull;
        uint32_t lastPalIdx          = UINT32_MAX;
        uint32_t lastPalTexa         = 0u;
        alignas(16) uint16_t rawLo[256]{};
        alignas(16) uint16_t rawHi[256]{};
    };
    std::array<ClutVramSlot, kClutVramSets * kClutVramWays> clutVramCache{};
    uint32_t clutVramClock       = 1u;
    int32_t  activeClutVramIdx   = -1;
    int32_t  pendingClutVramIdx  = -1; // Lazy LoadClut(): deferred clut[] copy materialized only if clut[] is read
    bool     fastClutHashValid   = false;
    uint64_t fastClutHashVer     = 0ull;
    uint8_t  fastClutCpsm        = 0u;
    uint8_t  fastClutCsm         = 0u;
    uint8_t  fastClutCsa         = 0u;
    bool     fastClutFourBit     = false;
    uint64_t fastClutRawLo       = 0ull;
    uint64_t fastClutRawHi       = 0ull;
    uint32_t fastClutVramSlotIdx = UINT32_MAX;

    // Content-hashed 256-entry (64 sets x 4 ways) decoded CLUT palette cache (survives LoadClut cycling!)
    struct CachedClutPal
    {
        bool     valid       = false;
        uint64_t clutVersion = 0ull;
        uint64_t rawHashLo   = 0ull;
        uint64_t rawHashHi   = 0ull;
        uint32_t texaPacked  = 0u;
        uint32_t lruStamp    = 0u;
        uint8_t  cpsm        = 0u;
        uint8_t  csm         = 0u;
        uint8_t  csa         = 0u;
        uint8_t  minAlpha    = 0u;
        uint8_t  alphaOp     = 0u; // 0=general, 1=const, 2=bitOr, 3=addSat, 4=bitAnd
        uint8_t  alphaArg    = 0u;
        bool     fourBit     = false;
        uint16_t atlasRow    = UINT16_MAX;
        uint32_t atlasGen    = 0u;
        uint64_t hash64      = 0ull;
        uint32_t paletteRsx[256]{};
    };
    std::array<CachedClutPal, kClutPalSets * kClutPalWays> clutPalCache{};
    CachedClutPal *lastClutPal  = nullptr;
    uint32_t       clutPalClock = 1u;

    // O(1) last-resolved texture fast path (hits ~95%+ of triangles in strips)
    TexCacheEntry       *lastResolvedEntry    = nullptr;
    uint64_t             lastResolvedClutVer  = 0ull;
    uint32_t             lastResolvedCpuEpoch = 0u;
    uint32_t             lastResolvedRingGen  = 0u;
    uint32_t             lastResolvedTbp0     = 0u;
    uint16_t             lastResolvedTexW     = 0u;
    uint16_t             lastResolvedTexH     = 0u;
    uint8_t              lastResolvedTbw      = 0u;
    uint8_t              lastResolvedPsm      = 0u;
    uint8_t              lastResolvedCpsm     = 0u;
    uint8_t              lastResolvedCsm      = 0u;
    uint8_t              lastResolvedCsa      = 0u;
    uint8_t              lastResolvedIsB8     = 0u;
    uint32_t             lastResolvedTexa     = 0u;

    // Transfer state (Host->Local, Local->Local, Local->Host)
    GSTransferCommand    transfer{};
    GSTransferSnapshot   transferState{};
    std::vector<uint8_t> localToHostBuffer;
    size_t               localToHostReadPos = 0u;

    // ARUS Pillar 1 upload dedup table (512 sets x 2 ways = 1024 slots)
    alignas(128) std::array<UploadDedupTag, kUploadDedupSize> uploadDedupTags{};
    std::array<UploadDedupSlot, kUploadDedupSize>             uploadDedup{};
    uint32_t uploadDedupClock = 1u;

    // Pass 24: Consumed-format-aware source-EA texture hash cache + chain-scoped deferred swizzle
    // Learns exact ResolveTexture (psm, tbw, texW, texH, hashLo, hashHi, readPages) on Frame 1,
    // double-verifies 128-bit source bytes on Frames 2-3, then skips both CPU swizzle & VRAM hash!
    struct RecentSrcUpload
    {
        uint32_t dbp     = 0u;
        uint32_t slotIdx = UINT32_MAX;
        uint32_t epoch   = 0u;
    };
    alignas(128) std::array<SrcTexHashTag, kSrcTexHashSize> srcTexHashTags{};
    std::array<SrcTexHashSlot, kSrcTexHashSize>             srcTexHashCache{};
    uint32_t                                                srcTexHashClock       = 1u;
    alignas(128) std::array<SrcTexEaTag, kSrcTexEaSize>     srcTexEaTags{};
    std::array<SrcTexEaSlot, kSrcTexEaSize>                 srcTexEaCache{};
    uint32_t                                                srcTexEaClock         = 1u;
    std::array<RecentSrcUpload, kRecentSrcUploads>      recentSrcUploads{};
    uint32_t                                            recentSrcUploadCursor = 0u;
    std::array<DeferredUploadSlot, kMaxDeferredUploads> deferredUploads{};
    uint64_t                                            deferredActiveMask[kDeferredMaskWords]{};
    uint64_t                                            deferredBucketMask[kDeferredPageBuckets][kDeferredMaskWords]{};
    uint32_t                                            deferredUploadCount   = 0u;
    uint32_t                                            deferredNonRdramCount = 0u;
    uint32_t                                            deferredUploadClock   = 1u;
    size_t                                              deferredOwnedBytes    = 0u;

    // Per-block (256-byte swizzled PS2 VRAM) hash cache (mode 0=raw256, 1=CT24, 2=T8H, 3=T4HL, 4=T4HH).
    // Valid iff blockHashEpoch[blk] == channelBlockEpoch[blk] && blockHashMode[blk] == mode.
    mutable std::array<uint64_t, kGsBlockCount> blockHash{};
    mutable std::array<uint32_t, kGsBlockCount> blockHashEpoch{};
    mutable std::array<uint8_t,  kGsBlockCount> blockHashMode{};

    // Per-page (8 KiB = 32 blocks) hash cache across 3 disjoint channel banks so CT24/T8H/CT32
    // sharing pages NEVER evict each other (128-page 512x512 T8H checks 1.6 KiB in L1D!).
    mutable std::array<std::array<uint64_t, kGsPageCount>, kPageHashBanks> pageHash{};
    mutable std::array<std::array<uint32_t, kGsPageCount>, kPageHashBanks> pageHashEpoch{};
    mutable std::array<std::array<uint8_t,  kGsPageCount>, kPageHashBanks> pageHashMode{};

    // 64-entry (16 sets x 4 ways) CLUT-independent base-VRAM hash cache: eliminates duplicate
    // VRAM hashing when multi-CLUT textures (e.g. pg320 512x512 T8H) probe L1/L2!
    struct VramHashKey
    {
        uint32_t tbp0 = 0u;
        uint16_t tbw  = 0u;
        uint16_t texW = 0u;
        uint16_t texH = 0u;
        uint8_t  psm  = 0u;
        uint8_t  pad  = 0u;

        bool operator==(const VramHashKey &o) const noexcept
        {
            return tbp0 == o.tbp0 && tbw == o.tbw && texW == o.texW &&
                   texH == o.texH && psm == o.psm;
        }
    };
    struct VramHashEntry
    {
        VramHashKey      key{};
        uint64_t         hashLo                = 0ull;
        uint64_t         hashHi                = 0ull;
        uint32_t         hashedEpoch           = 0u;
        uint32_t         cpuCheckedUploadEpoch = 0u;
        uint32_t         lruStamp              = 0u;
        uint32_t         cachedL2Idx           = UINT32_MAX;
        uint32_t         cachedL2Gen           = 0u;
        uint8_t          streamMissStreak      = 0u;
        bool             fromSrcTexSeed        = false;
        bool             valid                 = false;
        PageAndBlockMask readPages{};
    };
    alignas(128) std::array<VramHashEntry, kVramHashSets * kVramHashWays> vramHashCache{};
    uint32_t vramHashClock = 1u;
    uint64_t streamTexSeq  = 1ull;

    // Two-level texture cache:
    //   L1: VRAM-address cache (512 sets x 8 ways = 4,096 entries) -> points to L2 via (l2Idx, l2Gen)
    //       Split hot 32B TexCacheTag array (2 Cell cache lines per 8-way set!) + cold TexCacheEntry metadata.
    //   L2: Content-hashed GDDR3 cache (256 sets x 8 ways = 2,048 entries) -> owns GDDR3 buddy allocation!
    //       Split hot 32B ContentTexTag array (2 Cell cache lines per 8-way set!) + cold ContentTexEntry.
    //   GDDR3 Buddy Allocator (4 KiB..4 MiB, up to 112 MiB) + Fence Quarantine FIFO + Exact-(W,H) Ready Pool.
    std::array<TexCacheTag, kTexCacheSets * kTexCacheWays>               texCacheTags{};
    std::array<TexCacheEntry, kTexCacheSets * kTexCacheWays>             texCache{};
    std::array<ContentTexTag, kContentCacheSets * kContentCacheWays>     contentTags{};
    std::array<ContentTexEntry, kContentCacheSets * kContentCacheWays>   contentCache{};
    static constexpr uint32_t kTexQuarantineCap = 4096u;
    static constexpr uint32_t kTexReadyCap      = 512u;
    std::array<TexQuarantineSlot, kTexQuarantineCap> texQuarantine{};
    uint32_t texQuarantineHead = 0u;
    uint32_t texQuarantineTail = 0u;
    std::array<TexReadySlot, kTexReadyCap> texReadyPool{};
    uint32_t texReadyClock = 1u;
    TexBuddyAllocator texBuddy{};
    uint32_t texLruClock = 1u;
    uint32_t l2ReclaimClockHand = 0u;
    bool     texCacheNeedsInvalidate = false;

    // 64-entry PrepareBatchUnlocked memoization cache keyed by immutable GS render-state tuple
    // (hits across consecutive material/texture draws to skip mapColorMask/mapGsBlend/LHS/fdivs!).
    struct PreparedKeyCacheEntry
    {
        bool              valid      = false;
        uint32_t          dstFbp     = 0u;
        uint32_t          dstZbp     = 0u;
        uint32_t          fbmsk      = 0u;
        uint32_t          fogRgb     = 0u;
        uint64_t          testReg    = 0ull;
        uint64_t          alphaReg   = 0ull;
        uint64_t          clampReg   = 0ull;
        uint32_t          primPacked = 0u; // primType, tme, abe, fge, iip, fst, lin, tfx, tcc, rtt, b8, rttA, zmask, fpsm, zpsm
        uint16_t          rtW        = 0u;
        uint16_t          rtH        = 0u;
        uint16_t          scX0       = 0u;
        uint16_t          scY0       = 0u;
        uint16_t          scX1       = 0u;
        uint16_t          scY1       = 0u;
        uint16_t          ofx        = 0u;
        uint16_t          ofy        = 0u;
        uint16_t          keyTexW    = 0u;
        uint16_t          keyTexH    = 0u;
        uint16_t          rawTexW      = 0u;
        uint16_t          rawTexH      = 0u;
        uint16_t          rttClampH    = 0u;
        uint8_t           rttTa0       = 0u;
        bool              texAllOpaque = false;
        DrawBatchKey      key{};
        CachedSubmitState cs{};
    };
    std::array<PreparedKeyCacheEntry, 64u> prepCache{};

    // Direct-to-dev.vtx_mem draw batch accumulator (ZERO batchVerts scratch copy!) + disjoint bbox tracking
    static constexpr uint32_t kSpuRsxVtxSliceId = RSX_VTX_RING_SLICES; // Virtual slice 3 -> dev.spu_vtx_mem
    static constexpr uint32_t kMaxSpuBatchVerts = 32766u;              // Multiple of 3 (10,922 tris)
    static constexpr uint32_t kSpuVtxFenceCap   = 64u;
    struct SpuVtxFence
    {
        uint32_t vtxSeq          = 0u;
        uint32_t vtxEndMonotonic = 0u;
    };
    uint32_t                 spuVtxWrapGen            = 1u;
    uint32_t                 spuVtxCapCached          = 0u;
    uint32_t                 spuVtxCapShift           = 0u; // non-zero when spuVtxCapCached is a power of 2 (524288 -> 19, 262144 -> 18)
    uint32_t                 spuVtxGenStart           = 0u;
    uint32_t                 spuVtxGenEnd             = 0u;
    uint32_t                 spuVtxLastSlot           = 0u;
    uint32_t                 spuVtxRetiredMonotonic   = 0u;
    uint32_t                 spuVtxSubmittedMonotonic = 0u;
    uint32_t                 spuVtxLastFencedMonotonic = 0u;
    SpuVtxFence              spuVtxFences[kSpuVtxFenceCap]{};
    uint32_t                 spuVtxFenceHead          = 0u;
    uint32_t                 spuVtxFenceTail          = 0u;

    // -------------------------------------------------------------------------
    // 2P Split-Screen Ping-Pong Offscreen Buffers & Tiny Bitmap Badge Overlays
    // Lazy-allocated on first 2P join (0 bytes VRAM in normal 1P mode).
    // -------------------------------------------------------------------------
    static constexpr uint32_t kCoopMaxW      = 640u;
    static constexpr uint32_t kCoopMaxH      = 512u;
    static constexpr uint32_t kCoopPitch     = ((kCoopMaxW * 4u) + 127u) & ~127u; // 2560 B
    static constexpr uint32_t kCoopSlotCount = 17u; // 0..4 co-op HUD/toast, 5..16 modal menu lines (Stage Warp)
    static constexpr uint32_t kCoopMenuSlotBase = 5u;
    static constexpr uint32_t kCoopMenuSlotCount = 12u;
    static constexpr uint32_t kCoopOvlW      = 512u;
    static constexpr uint32_t kCoopOvlH      = 24u;
    static constexpr uint32_t kCoopOvlPitch  = ((kCoopOvlW * 4u) + 127u) & ~127u; // 2048 B

    struct CoopHalfTex
    {
        void    *vramPtr   = nullptr;
        uint32_t rsxOffset = 0u;
        uint32_t srcW      = 512u;
        uint32_t srcH      = 448u;
        bool     valid     = false;
    };

    struct CoopOverlayTex
    {
        void    *vramPtr       = nullptr;
        uint32_t rsxOffset     = 0u;
        uint32_t textPxW       = 0u;
        uint32_t colorArgb     = 0u;
        uint32_t bgArgb        = 0u;
        char     text[64]{};
        bool     active        = false;
        bool     dirtyTexCache = false;
    };

    CoopHalfTex              coopHalves[2][2]{}; // [pingPong][0=top P1, 1=bot P2]
    std::mutex               coopOverlayMutex{}; // leaf lock (lock order: mutex -> coopOverlayMutex)
    CoopOverlayTex           coopOverlays[kCoopSlotCount]{};
    std::atomic<uint32_t>    coopOverlayActiveMask{0u};
    uint32_t                 coopHalfWriteIdx[2]{0u, 0u};
    std::atomic<uint32_t>    coopHalfFrontIdx[2]{0u, 0u};
    std::atomic<int>         coopMode{0};        // 0=off, 1=both, 2=P1 dead spec P2, 3=P2 dead spec P1
    std::atomic<uint64_t>    coopCommitSeq{0ull};
    uint64_t                 lastPresentedCoopSeq  = 0ull;
    int                      lastPresentedCoopMode = 0;
    std::atomic<uint32_t>    coopCropW{512u};
    std::atomic<uint32_t>    coopCropH{448u};
    bool                     coopHalvesAllocated = false;

    bool EnsureCoopHalvesAllocated() noexcept
    {
        if (coopHalvesAllocated)
            return true;
        if (!rsxReady.load(std::memory_order_acquire))
            return false;
        const uint32_t bytes = kCoopPitch * kCoopMaxH;
        for (uint32_t b = 0u; b < 2u; ++b) {
            for (uint32_t h = 0u; h < 2u; ++h) {
                void *ptr = rsxMemalign(128u, bytes);
                u32 off = 0u;
                if (!ptr || rsxAddressToOffset(ptr, &off) != 0) {
                    if (ptr)
                        rsxFree(ptr);
                    FreeCoopResources();
                    return false;
                }
                std::memset(ptr, 0, bytes);
                coopHalves[b][h].vramPtr   = ptr;
                coopHalves[b][h].rsxOffset = off;
                coopHalves[b][h].valid     = false;
            }
        }
        coopHalvesAllocated = true;
        return true;
    }

    bool EnsureCoopOverlayAllocated(uint32_t slot) noexcept
    {
        if (slot >= kCoopSlotCount || !rsxReady.load(std::memory_order_acquire))
            return false;
        CoopOverlayTex &ov = coopOverlays[slot];
        if (ov.vramPtr)
            return true;
        const uint32_t bytes = kCoopOvlPitch * kCoopOvlH;
        void *ptr = rsxMemalign(128u, bytes);
        u32 off = 0u;
        if (!ptr || rsxAddressToOffset(ptr, &off) != 0) {
            if (ptr)
                rsxFree(ptr);
            return false;
        }
        std::memset(ptr, 0, bytes);
        ov.vramPtr   = ptr;
        ov.rsxOffset = off;
        return true;
    }

    void FreeCoopResources() noexcept
    {
        coopMode.store(0, std::memory_order_release);
        for (uint32_t b = 0u; b < 2u; ++b) {
            for (uint32_t h = 0u; h < 2u; ++h) {
                if (coopHalves[b][h].vramPtr) {
                    rsxFree(coopHalves[b][h].vramPtr);
                    coopHalves[b][h].vramPtr   = nullptr;
                    coopHalves[b][h].rsxOffset = 0u;
                    coopHalves[b][h].valid     = false;
                }
            }
        }
        coopHalvesAllocated = false;
        coopOverlayActiveMask.store(0u, std::memory_order_release);
        std::lock_guard<std::mutex> ovLk(coopOverlayMutex);
        for (uint32_t s = 0u; s < kCoopSlotCount; ++s) {
            if (coopOverlays[s].vramPtr) {
                rsxFree(coopOverlays[s].vramPtr);
                coopOverlays[s].vramPtr   = nullptr;
                coopOverlays[s].rsxOffset = 0u;
            }
            coopOverlays[s].active        = false;
            coopOverlays[s].dirtyTexCache = false;
            coopOverlays[s].text[0]       = '\0';
        }
    }

    static void lookupGlyph5x7(char c, uint8_t rows[7]) noexcept
    {
        if (c >= 'a' && c <= 'z')
            c = static_cast<char>(c - ('a' - 'A'));
        static constexpr uint8_t kBlank[7] = {0,0,0,0,0,0,0};
        const uint8_t *g = kBlank;
        switch (c) {
            case 'A': { static constexpr uint8_t d[7]={0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}; g=d; break; }
            case 'B': { static constexpr uint8_t d[7]={0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}; g=d; break; }
            case 'C': { static constexpr uint8_t d[7]={0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}; g=d; break; }
            case 'D': { static constexpr uint8_t d[7]={0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}; g=d; break; }
            case 'E': { static constexpr uint8_t d[7]={0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}; g=d; break; }
            case 'F': { static constexpr uint8_t d[7]={0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}; g=d; break; }
            case 'G': { static constexpr uint8_t d[7]={0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}; g=d; break; }
            case 'H': { static constexpr uint8_t d[7]={0x11,0x11,0x11,0x1F,0x11,0x11,0x11}; g=d; break; }
            case 'I': { static constexpr uint8_t d[7]={0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}; g=d; break; }
            case 'J': { static constexpr uint8_t d[7]={0x07,0x02,0x02,0x02,0x12,0x12,0x0C}; g=d; break; }
            case 'K': { static constexpr uint8_t d[7]={0x11,0x12,0x14,0x18,0x14,0x12,0x11}; g=d; break; }
            case 'L': { static constexpr uint8_t d[7]={0x10,0x10,0x10,0x10,0x10,0x10,0x1F}; g=d; break; }
            case 'M': { static constexpr uint8_t d[7]={0x11,0x1B,0x15,0x15,0x11,0x11,0x11}; g=d; break; }
            case 'N': { static constexpr uint8_t d[7]={0x11,0x19,0x15,0x13,0x11,0x11,0x11}; g=d; break; }
            case 'O': { static constexpr uint8_t d[7]={0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}; g=d; break; }
            case 'P': { static constexpr uint8_t d[7]={0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}; g=d; break; }
            case 'Q': { static constexpr uint8_t d[7]={0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}; g=d; break; }
            case 'R': { static constexpr uint8_t d[7]={0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}; g=d; break; }
            case 'S': { static constexpr uint8_t d[7]={0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}; g=d; break; }
            case 'T': { static constexpr uint8_t d[7]={0x1F,0x04,0x04,0x04,0x04,0x04,0x04}; g=d; break; }
            case 'U': { static constexpr uint8_t d[7]={0x11,0x11,0x11,0x11,0x11,0x11,0x0E}; g=d; break; }
            case 'V': { static constexpr uint8_t d[7]={0x11,0x11,0x11,0x11,0x11,0x0A,0x04}; g=d; break; }
            case 'W': { static constexpr uint8_t d[7]={0x11,0x11,0x11,0x15,0x15,0x1B,0x11}; g=d; break; }
            case 'X': { static constexpr uint8_t d[7]={0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}; g=d; break; }
            case 'Y': { static constexpr uint8_t d[7]={0x11,0x11,0x0A,0x04,0x04,0x04,0x04}; g=d; break; }
            case 'Z': { static constexpr uint8_t d[7]={0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}; g=d; break; }
            case '0': { static constexpr uint8_t d[7]={0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}; g=d; break; }
            case '1': { static constexpr uint8_t d[7]={0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}; g=d; break; }
            case '2': { static constexpr uint8_t d[7]={0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}; g=d; break; }
            case '3': { static constexpr uint8_t d[7]={0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E}; g=d; break; }
            case '4': { static constexpr uint8_t d[7]={0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}; g=d; break; }
            case '5': { static constexpr uint8_t d[7]={0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}; g=d; break; }
            case '6': { static constexpr uint8_t d[7]={0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}; g=d; break; }
            case '7': { static constexpr uint8_t d[7]={0x1F,0x01,0x02,0x04,0x08,0x08,0x08}; g=d; break; }
            case '8': { static constexpr uint8_t d[7]={0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}; g=d; break; }
            case '9': { static constexpr uint8_t d[7]={0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}; g=d; break; }
            case '-': { static constexpr uint8_t d[7]={0x00,0x00,0x00,0x1F,0x00,0x00,0x00}; g=d; break; }
            case '+': { static constexpr uint8_t d[7]={0x00,0x04,0x04,0x1F,0x04,0x04,0x00}; g=d; break; }
            case '=': { static constexpr uint8_t d[7]={0x00,0x00,0x1F,0x00,0x1F,0x00,0x00}; g=d; break; }
            case ':': { static constexpr uint8_t d[7]={0x00,0x04,0x00,0x00,0x00,0x04,0x00}; g=d; break; }
            case '.': { static constexpr uint8_t d[7]={0x00,0x00,0x00,0x00,0x00,0x00,0x04}; g=d; break; }
            case '!': { static constexpr uint8_t d[7]={0x04,0x04,0x04,0x04,0x04,0x00,0x04}; g=d; break; }
            case '/': { static constexpr uint8_t d[7]={0x01,0x02,0x02,0x04,0x08,0x08,0x10}; g=d; break; }
            case '(': { static constexpr uint8_t d[7]={0x02,0x04,0x08,0x08,0x08,0x04,0x02}; g=d; break; }
            case ')': { static constexpr uint8_t d[7]={0x08,0x04,0x02,0x02,0x02,0x04,0x08}; g=d; break; }
            case '<': { static constexpr uint8_t d[7]={0x02,0x04,0x08,0x10,0x08,0x04,0x02}; g=d; break; }
            case '>': { static constexpr uint8_t d[7]={0x10,0x08,0x04,0x02,0x04,0x08,0x10}; g=d; break; }
            case '[': { static constexpr uint8_t d[7]={0x0E,0x08,0x08,0x08,0x08,0x08,0x0E}; g=d; break; }
            case ']': { static constexpr uint8_t d[7]={0x0E,0x02,0x02,0x02,0x02,0x02,0x0E}; g=d; break; }
            case '*': { static constexpr uint8_t d[7]={0x00,0x15,0x0E,0x1F,0x0E,0x15,0x00}; g=d; break; }
            case '|': { static constexpr uint8_t d[7]={0x04,0x04,0x04,0x04,0x04,0x04,0x04}; g=d; break; }
            default: g = kBlank; break;
        }
        std::memcpy(rows, g, 7u);
    }

    void DrawCoopOverlaySlot(uint32_t slot, float pxX, float pxY, float scale) noexcept
    {
        if (slot >= kCoopSlotCount)
            return;
        if ((coopOverlayActiveMask.load(std::memory_order_acquire) & (1u << slot)) == 0u)
            return;
        uint32_t rsxOff = 0u;
        uint32_t pxW    = 0u;
        bool     dirty  = false;
        {
            std::lock_guard<std::mutex> ovLk(coopOverlayMutex);
            CoopOverlayTex &ov = coopOverlays[slot];
            if (!ov.active || !ov.vramPtr || ov.textPxW == 0u)
                return;
            rsxOff = ov.rsxOffset;
            pxW    = ov.textPxW;
            dirty  = ov.dirtyTexCache;
            ov.dirtyTexCache = false;
        }
        if (dirty && dev.ctx && dev.initialized) {
            rsxkit_reserve(dev.ctx, 16u);
            rsxInvalidateTextureCache(dev.ctx, GCM_INVALIDATE_TEXTURE);
        }
        const float dw = static_cast<float>(dev.disp_w > 0u ? dev.disp_w : 1280u);
        const float dh = static_cast<float>(dev.disp_h > 0u ? dev.disp_h : 720u);
        const float wPx = static_cast<float>(pxW) * scale;
        const float hPx = static_cast<float>(kCoopOvlH) * scale;
        float x0Px = pxX;
        if (x0Px < 0.0f) // negative sentinel => horizontally centered
            x0Px = (dw - wPx) * 0.5f;
        const float nx0 = (x0Px / dw) * 2.0f - 1.0f;
        const float nx1 = ((x0Px + wPx) / dw) * 2.0f - 1.0f;
        const float ny1 = 1.0f - (pxY / dh) * 2.0f;
        const float ny0 = 1.0f - ((pxY + hPx) / dh) * 2.0f;
        const float u1  = static_cast<float>(pxW) / static_cast<float>(kCoopOvlW);
        const uint32_t remapAlpha = GCM_TEXTURE_REMAP_MODE(
            GCM_TEXTURE_REMAP_ORDER_XYXY,
            GCM_TEXTURE_REMAP_COLOR_A, GCM_TEXTURE_REMAP_COLOR_R,
            GCM_TEXTURE_REMAP_COLOR_G, GCM_TEXTURE_REMAP_COLOR_B,
            GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP,
            GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP);
        rsx_blit_texture_to_display_rect(&dev, rsxOff, kCoopOvlPitch,
                                         kCoopOvlW, kCoopOvlH, remapAlpha,
                                         0.0f, 0.0f, u1, 1.0f,
                                         nx0, ny0, nx1, ny1,
                                         0, 0, 0u,
                                         2 /* src alpha */, 0x00FFFFFFu,
                                         0 /* crisp nearest */, 0);
    }

    void DrainRetiredSpuVtxFences() noexcept
    {
        if (spuVtxFenceHead == spuVtxFenceTail)
            return;
        const uint32_t doneSeq = rsx_vtx_done_seq();
        while (spuVtxFenceHead != spuVtxFenceTail) {
            const SpuVtxFence &f = spuVtxFences[spuVtxFenceHead & (kSpuVtxFenceCap - 1u)];
            if (static_cast<int32_t>(doneSeq - f.vtxSeq) < 0)
                break;
            if (static_cast<int32_t>(f.vtxEndMonotonic - spuVtxRetiredMonotonic) > 0)
                spuVtxRetiredMonotonic = f.vtxEndMonotonic;
            ++spuVtxFenceHead;
        }
    }

    void RecordSpuVtxFence(uint32_t vtxSeq) noexcept
    {
        DrainRetiredSpuVtxFences();
        if (spuVtxSubmittedMonotonic == spuVtxLastFencedMonotonic)
            return;
        if ((spuVtxFenceTail - spuVtxFenceHead) >= kSpuVtxFenceCap) {
            const SpuVtxFence &oldest = spuVtxFences[spuVtxFenceHead & (kSpuVtxFenceCap - 1u)];
            rsx_wait_label(&dev, RSX_LABEL_VTX_RING, oldest.vtxSeq);
            if (static_cast<int32_t>(oldest.vtxEndMonotonic - spuVtxRetiredMonotonic) > 0)
                spuVtxRetiredMonotonic = oldest.vtxEndMonotonic;
            ++spuVtxFenceHead;
        }
        SpuVtxFence &dst = spuVtxFences[spuVtxFenceTail++ & (kSpuVtxFenceCap - 1u)];
        dst.vtxSeq          = vtxSeq;
        dst.vtxEndMonotonic = spuVtxSubmittedMonotonic;
        spuVtxLastFencedMonotonic = spuVtxSubmittedMonotonic;
    }

    [[gnu::noinline]] void EmitSpuVtxMidFrameFence() noexcept
    {
        if (!dev.ctx || spuVtxSubmittedMonotonic == spuVtxLastFencedMonotonic)
            return;
        if (hasBatch && batchSliceIdx == kSpuRsxVtxSliceId)
            FlushBatch();
        ++dev.vtx_seq;
        rsx_emit_label(&dev, RSX_LABEL_VTX_RING, dev.vtx_seq, 1);
        RecordSpuVtxFence(dev.vtx_seq);
    }

    void RetireAllSpuVtxFences() noexcept
    {
        spuVtxFenceHead = 0u;
        spuVtxFenceTail = 0u;
        if (static_cast<int32_t>(spuVtxSubmittedMonotonic - spuVtxRetiredMonotonic) > 0)
            spuVtxRetiredMonotonic = spuVtxSubmittedMonotonic;
        spuVtxLastFencedMonotonic = spuVtxSubmittedMonotonic;
    }

    uint32_t QueryRetiredSpuVtxTail(uint32_t curPpuVtxTail) noexcept
    {
        DrainRetiredSpuVtxFences();
        if (spuVtxFenceHead == spuVtxFenceTail &&
            spuVtxSubmittedMonotonic == spuVtxLastFencedMonotonic) {
            if (static_cast<int32_t>(curPpuVtxTail - spuVtxRetiredMonotonic) > 0)
                spuVtxRetiredMonotonic = curPpuVtxTail;
            return curPpuVtxTail;
        }
        return spuVtxRetiredMonotonic;
    }

    RsxGsVertex             *batchBasePtr            = nullptr;
    uint32_t                 batchStartVert          = 0u;
    uint32_t                 batchSliceIdx           = 0u;
    uint32_t                 batchCapVerts           = 0u;
    uint32_t                 batchVertCount          = 0u;
    DrawBatchKey             batchKey{};
    bool                     hasBatch                = false;
    bool                     batchVertsInsideScissor = false;
    bool                     batchHasLowVtxAlpha     = false;
    bool                     selfRttActive           = false;
    float                    selfRttMinX   = 0.0f;
    float                    selfRttMinY   = 0.0f;
    float                    selfRttMaxX   = 0.0f;
    float                    selfRttMaxY   = 0.0f;
    CachedSubmitState        cachedSubmit{};

    // Deferred exact disjoint-particle refraction-copy coalescer (collapses Event.rel
    // heat-haze 40x RT_112 -> RT_480 -> RT_112 ping-pong into minimal exact batches).
    struct RefractRect { float x0, y0, x1, y1; };
    static constexpr uint32_t kMaxRefractRects = 32u;
    static constexpr uint32_t kMaxCopyVerts    = 64u;
    bool         lastRttCopyValid         = false;
    bool         lastRttCopyUsedByRefract = false;
    DrawBatchKey lastRttCopyKey{};
    RsxGsVertex  lastRttCopyVerts[kMaxCopyVerts]{};
    uint32_t     lastRttCopyVertCount = 0u;
    bool         deferredCopyActive   = false;
    DrawBatchKey deferredCopyKey{};
    RsxGsVertex  deferredCopyVerts[kMaxCopyVerts]{};
    uint32_t     deferredCopyVertCount = 0u;
    RefractRect  refractRects[kMaxRefractRects]{};
    uint32_t     refractRectCount     = 0u;

    // Granular cached RSX pipeline state (reset after Present / RT sync / target realloc)
    bool         rtTargetBound      = false;
    uint32_t     boundDstFbp        = UINT32_MAX;
    uint32_t     boundDstZbp        = UINT32_MAX;
    uint32_t     boundRtW           = 0u;
    uint32_t     boundRtH           = 0u;
    bool         mainVpBound        = false;
    int          boundFpId          = -1; // 0 = untex, 1 = tex
    bool         vtxSliceBound      = false;
    uint32_t     boundVtxSliceIdx   = UINT32_MAX;
    uint32_t     boundVtxSliceSeq   = UINT32_MAX;
    bool         scissorDirty       = true;
    bool         blendDirty         = true;
    bool         depthDirty         = true;
    bool         colorMaskDirty     = true;
    bool         hwAlphaTestDirty   = true;
    bool         hwAlphaTestEnabled = false;
    u32          hwAlphaFunc        = GCM_ALWAYS;
    u32          hwAlphaRef         = 0u;
    bool         tex0ImgDirty       = true;
    bool         tex0FiltDirty      = true;
    bool         tex0WrapDirty      = true;
    bool         tex1Bound          = false;
    bool         vpConstsDirty      = true;
    uint32_t     boundTexOffset     = UINT32_MAX;
    uint32_t     boundTexPitch      = 0u;
    uint16_t     boundTexW          = 0u;
    uint16_t     boundTexH          = 0u;
    uint32_t     boundTexRemap      = 0u;
    uint32_t     boundTexFormat     = 0u;
    uint8_t      boundTexFilt       = 0xFFu;
    uint8_t      boundTexWrapS      = 0xFFu;
    uint8_t      boundTexWrapT      = 0xFFu;
    uint16_t     boundClutRow       = UINT16_MAX;
    RsxGsVpConstants lastUploadedVp{};
    DrawBatchKey lastRsxKey{};

    // Vulkan/RSX backpressure pacing (prevents RPCS3 on_vram_exhausted on heavy 3D frames & cold texture bursts)
    uint32_t              drawsSinceFlush       = 0u;
    uint32_t              drawsSinceGate        = 0u;
    uint32_t              texMissesSinceGate    = 0u;
    uint32_t              texMissBytesSinceGate = 0u;
    std::atomic<uint32_t> lastPresentGateSeq{0u};
    std::atomic<uint32_t> prevPresentGateSeq{0u};

    RsxBackendStats stats{};

    Impl()
    {
        ResetSoftwareState();
    }

    ~Impl()
    {
        ShutdownRsx();
    }

    void ResetSoftwareState()
    {
        clut.fill(0u);
        clutCbp.fill(0u);
        ++clutVersion;
        lastClutLoadValid  = false;
        lastClutBlockCount = 0u;
        for (auto &cv : clutVramCache) {
            cv.valid      = false;
            cv.lastPalIdx = UINT32_MAX;
        }
        clutVramClock       = 1u;
        activeClutVramIdx   = -1;
        pendingClutVramIdx  = -1;
        fastClutHashValid   = false;
        fastClutVramSlotIdx = UINT32_MAX;
        for (auto &cp : clutPalCache) {
            cp.valid    = false;
            cp.atlasRow = UINT16_MAX;
            cp.atlasGen = 0u;
        }
        ++clutAtlasGen;
        if (clutAtlasGen == 0u)
            clutAtlasGen = 1u;
        clutAtlasCursor = 0u;
        clutRowUseSeq.fill(0u);
        clutRowOwnerPal.fill(UINT16_MAX);
        lastClutPal  = nullptr;
        clutPalClock = 1u;
        lastResolvedEntry = nullptr;
        fmvSlot.active           = false;
        fmvSlot.vramMaterialized = true;
        fmvSlot.boundSinceWrite  = false;
        fmvSlot.maxW             = 0u;
        fmvSlot.maxH             = 0u;
        fmvSlot.writeEpoch       = 0u;
        for (auto &pc : prepCache)
            pc.valid = false;
        transfer = {};
        transfer.direction = 3u;
        transferState = {};
        transferState.direction = 3u;
        localToHostBuffer.clear();
        localToHostReadPos = 0u;
        pageEpoch.fill(0u);
        blockEpoch.fill(0u);
        pageEpochHighByte.fill(0u);
        blockEpochHighByte.fill(0u);
        pageEpochLow24.fill(0u);
        blockEpochLow24.fill(0u);
        splitChanPages.fill(0ull);
        std::memset(allColorTargetPages, 0, sizeof(allColorTargetPages));
        hasAnyColorTarget = false;
        pageGroupEpoch.fill(0u);
        pageGroupEpochHighByte.fill(0u);
        pageGroupEpochLow24.fill(0u);
        colorUploadPageEpoch.fill(0u);
        cpuDirtyPages.fill(0u);
        globalEpoch = 1u;
        cpuUploadEpoch = 1u;
        lastCpuUploadGlobalEpoch = 0u;
        lastColorUploadGlobalEpoch = 0u;
        lastHighByteUploadGlobalEpoch = 0u;
        lastLow24UploadGlobalEpoch = 0u;
        texMissesSinceGate = 0u;
        texMissBytesSinceGate = 0u;
        uploadDedupClock = 1u;
        uploadDedupTags.fill(UploadDedupTag{});
        for (auto &slot : uploadDedup) {
            slot.hasFullHash = false;
            slot.missStreak = 0u;
            slot.exactHitStreak = 0u;
            slot.fastHitCount = 0u;
            slot.srcEa = 0ull;
            slot.blkMask = BlockMask{};
        }
        srcTexHashClock = 1u;
        srcTexHashTags.fill(SrcTexHashTag{});
        for (auto &slot : srcTexHashCache) {
            slot.valid       = false;
            slot.hasSrcHash  = false;
            slot.hasConsumed = false;
            slot.multiUse    = false;
            slot.exactStreak = 0u;
            slot.fastHitCount = 0u;
            slot.blkMask     = BlockMask{};
        }
        srcTexEaClock = 1u;
        srcTexEaTags.fill(SrcTexEaTag{});
        for (auto &ea : srcTexEaCache) {
            ea.valid   = false;
            ea.blkMask = BlockMask{};
        }
        for (auto &ru : recentSrcUploads) {
            ru.dbp     = 0u;
            ru.slotIdx = UINT32_MAX;
            ru.epoch   = 0u;
        }
        recentSrcUploadCursor = 0u;
        for (auto &du : deferredUploads) {
            du.active         = false;
            du.isOwnedCopy    = false;
            du.blkMaskTrimmed = false;
            du.isNonRdram     = false;
            du.bucketBits     = 0ull;
            du.srcSlotIdx     = UINT32_MAX;
        }
        for (uint32_t w = 0u; w < kDeferredMaskWords; ++w)
            deferredActiveMask[w] = 0ull;
        std::memset(deferredBucketMask, 0, sizeof(deferredBucketMask));
        deferredUploadCount   = 0u;
        deferredNonRdramCount = 0u;
        deferredUploadClock   = 1u;
        deferredOwnedBytes    = 0u;
        blockHash.fill(0ull);
        blockHashEpoch.fill(UINT32_MAX);
        blockHashMode.fill(0u);
        for (uint32_t b = 0u; b < kPageHashBanks; ++b) {
            pageHash[b].fill(0ull);
            pageHashEpoch[b].fill(UINT32_MAX);
            pageHashMode[b].fill(0u);
        }
        for (auto &vh : vramHashCache)
            vh.valid = false;
        vramHashClock = 1u;
        ResetTexCacheAndAllocator();
        batchBasePtr = nullptr;
        batchStartVert = 0u;
        batchSliceIdx = 0u;
        batchCapVerts = 0u;
        batchVertCount = 0u;
        hasBatch = false;
        batchVertsInsideScissor = false;
        selfRttActive = false;
        lastRttCopyValid = false;
        lastRttCopyUsedByRefract = false;
        deferredCopyActive = false;
        deferredCopyVertCount = 0u;
        refractRectCount = 0u;
        cachedSubmit.valid = false;
        InvalidateRsxStateCache();
    }

    void ResetTexCacheAndAllocator() noexcept
    {
        lastResolvedEntry = nullptr;
        for (auto &tag : texCacheTags) {
            tag.valid = 0u;
            tag.l2Idx = UINT32_MAX;
        }
        for (auto &entry : texCache) {
            entry.valid  = false;
            entry.l2Idx  = UINT32_MAX;
            entry.l2Gen  = 0u;
            entry.cpuCheckedUploadEpoch = 0u;
            entry.blkMask = BlockMask{};
        }
        for (auto &ct : contentTags)
            ct.valid = 0u;
        for (auto &ce : contentCache) {
            ce.valid  = false;
            ce.cpuPtr = nullptr;
            if (++ce.gen == 0u)
                ce.gen = 1u;
        }
        texQuarantineHead = 0u;
        texQuarantineTail = 0u;
        for (auto &rs : texReadyPool)
            rs.valid = false;
        texReadyClock = 1u;
        l2ReclaimClockHand = 0u;
        if (dev.tex_pool && dev.tex_pool_size > 0u)
            texBuddy.Init(dev.tex_pool_size);
    }

    // -------------------------------------------------------------------------
    // Direct Linear FMV Bypass (double-buffered 2x2 MiB GDDR3 + 2 MiB XDR mirror)
    // -------------------------------------------------------------------------
    bool EnsureFmvSlotBuffers() noexcept
    {
        if (fmvSlot.gddrBuf[0] && fmvSlot.gddrBuf[1] && fmvSlot.xdrMirror.size() == kFmvBufBytes)
            return true;
        if (!fmvSlot.gddrBuf[0]) {
            fmvSlot.gddrBuf[0] = rsxMemalign(128, kFmvBufBytes);
            if (!fmvSlot.gddrBuf[0])
                return false;
            rsxAddressToOffset(fmvSlot.gddrBuf[0], &fmvSlot.gddrOff[0]);
        }
        if (!fmvSlot.gddrBuf[1]) {
            fmvSlot.gddrBuf[1] = rsxMemalign(128, kFmvBufBytes);
            if (!fmvSlot.gddrBuf[1])
                return false;
            rsxAddressToOffset(fmvSlot.gddrBuf[1], &fmvSlot.gddrOff[1]);
        }
        if (fmvSlot.xdrMirror.size() != kFmvBufBytes)
            fmvSlot.xdrMirror.assign(kFmvBufBytes, 0u);
        return true;
    }

    static inline bool pageMasksOverlap(const uint64_t a[kGsPageWords], const uint64_t b[kGsPageWords]) noexcept
    {
        uint64_t any = 0ull;
        for (uint32_t w = 0u; w < kGsPageWords; ++w)
            any |= (a[w] & b[w]);
        return any != 0ull;
    }

    bool FmvPageOverlap(uint32_t pageIdx) const noexcept
    {
        if (!fmvSlot.active || fmvSlot.vramMaterialized)
            return false;
        const uint32_t pg = pageIdx & (kGsPageCount - 1u);
        return (fmvSlot.pageMask[pg >> 6u] & (1ull << (pg & 63u))) != 0ull;
    }

    void MaterializeFmvSlotToVram(bool deactivate) noexcept
    {
        if (fmvSlot.vramMaterialized) {
            if (deactivate)
                fmvSlot.active = false;
            return;
        }
        if (vram && fmvSlot.xdrMirror.size() == kFmvBufBytes &&
            fmvSlot.maxW > 0u && fmvSlot.maxH > 0u) {
            const uint32_t w = std::min<uint32_t>(fmvSlot.maxW, kFmvBufW);
            const uint32_t h = std::min<uint32_t>(fmvSlot.maxH, kFmvBufH);
            const uint32_t basePage = fmvSlot.dbp >> 5u;
            const uint32_t baseBlk  = fmvSlot.dbp & 0x1Fu;
            const uint32_t dbw      = std::max<uint32_t>(fmvSlot.dbw, 1u);
            const uint8_t *srcBase  = fmvSlot.xdrMirror.data();
            uint32_t y = 0u;
#ifdef __ALTIVEC__
            if ((reinterpret_cast<uintptr_t>(vram) & 15u) == 0u &&
                (reinterpret_cast<uintptr_t>(srcBase) & 15u) == 0u &&
                (w & 7u) == 0u && (h & 7u) == 0u) {
                const __vector unsigned char perm = vec_lvsl(0, srcBase);
                for (; y + 8u <= h; y += 8u) {
                    const uint32_t pRow = basePage + (y >> 5u) * dbw;
                    const uint8_t *bRow = kBlockTable32[(y >> 3u) & 3u];
                    const uint8_t *strip = srcBase + static_cast<size_t>(y) * kFmvBufPitch;
                    for (uint32_t x = 0u; x < w; x += 8u) {
                        const uint32_t page = pRow + (x >> 6u);
                        const uint32_t blk  = baseBlk + bRow[(x >> 3u) & 7u];
                        const uint32_t addr = (((page + (blk >> 5u)) << 13u) + ((blk & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        (void)swizzleBlockCT32Vec<true, false>(strip + x * 4u, kFmvBufPitch, vram + addr, perm);
                    }
                }
            }
#endif
            for (; y < h; ++y) {
                const uint8_t *row = srcBase + static_cast<size_t>(y) * kFmvBufPitch;
                for (uint32_t x = 0u; x < w; ++x) {
                    const uint32_t a = addr32Like(fmvSlot.dbp, dbw, x, y, kBlockTable32);
                    std::memcpy(vram + a, row + x * 4u, 4u);
                }
            }
            // Invalidate cached block/page hashes on these pages so any subsequent reader hashes fresh VRAM.
            for (uint32_t pw = 0u; pw < kGsPageWords; ++pw) {
                uint64_t m = fmvSlot.pageMask[pw];
                while (m != 0ull) {
                    const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                    const uint32_t pg  = (pw << 6u) + bit;
                    m &= (m - 1ull);
                    for (uint32_t b = 0u; b < kPageHashBanks; ++b)
                        pageHashEpoch[b][pg] = UINT32_MAX;
                    const uint32_t blkBase = pg << 5u;
                    for (uint32_t b = 0u; b < 32u; ++b)
                        blockHashEpoch[blkBase + b] = UINT32_MAX;
                }
            }
        }
        fmvSlot.vramMaterialized = true;
        if (deactivate)
            fmvSlot.active = false;
    }

    inline void CheckMaterializeFmvOverlap(const uint64_t mask[kGsPageWords], bool deactivate) noexcept
    {
        if (__builtin_expect(fmvSlot.active && !fmvSlot.vramMaterialized, 0)) {
            if (pageMasksOverlap(mask, fmvSlot.pageMask))
                MaterializeFmvSlotToVram(deactivate);
        }
    }

    static inline bool pageMaskCovers(const uint64_t cover[kGsPageWords],
                                      const uint64_t target[kGsPageWords]) noexcept
    {
        uint64_t uncovered = 0ull;
        for (uint32_t w = 0u; w < kGsPageWords; ++w)
            uncovered |= (target[w] & ~cover[w]);
        return uncovered == 0ull;
    }

    static inline uint64_t computePageBucketBits(const uint64_t pm[kGsPageWords]) noexcept
    {
        uint64_t bits = 0ull;
        for (uint32_t w = 0u; w < kGsPageWords; ++w) {
            uint64_t v = pm[w];
            if (v == 0ull)
                continue;
            v |= (v >> 4u);
            v |= (v >> 2u);
            v |= (v >> 1u);
            v &= 0x0101010101010101ull;
            const uint64_t byte8 = ((v * 0x0102040810204080ull) >> 56u) & 0xFFull;
            bits |= (byte8 << (w << 3u));
        }
        return bits;
    }

    inline void UpdateDeferredSlotBuckets(uint32_t slotIdx, uint64_t newBits) noexcept
    {
        DeferredUploadSlot &du = deferredUploads[slotIdx];
        const uint64_t oldBits = du.bucketBits;
        if (oldBits == newBits)
            return;
        const uint32_t sw = slotIdx >> 6u;
        const uint64_t sm = 1ull << (slotIdx & 63u);
        uint64_t clr = oldBits & ~newBits;
        while (clr != 0ull) {
            const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(clr));
            clr &= (clr - 1ull);
            deferredBucketMask[b][sw] &= ~sm;
        }
        uint64_t add = newBits & ~oldBits;
        while (add != 0ull) {
            const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(add));
            add &= (add - 1ull);
            deferredBucketMask[b][sw] |= sm;
        }
        du.bucketBits = newBits;
    }

    inline void MarkDeferredSlotActive(uint32_t slotIdx, uint64_t bucketBits) noexcept
    {
        DeferredUploadSlot &du = deferredUploads[slotIdx];
        du.active     = true;
        du.bucketBits = 0ull;
        UpdateDeferredSlotBuckets(slotIdx, bucketBits);
        du.isNonRdram = (!du.isOwnedCopy && !isPtrInEeRdram(du.data));
        if (du.isNonRdram)
            ++deferredNonRdramCount;
        deferredActiveMask[slotIdx >> 6u] |= (1ull << (slotIdx & 63u));
        ++deferredUploadCount;
    }

    inline void DeactivateDeferredSlot(uint32_t slotIdx) noexcept
    {
        DeferredUploadSlot &du = deferredUploads[slotIdx];
        if (!du.active)
            return;
        du.active             = false;
        du.blkMaskTrimmed     = false;
        du.writeEpoch         = 0u;
        du.checkedGlobalEpoch = 0u;
        UpdateDeferredSlotBuckets(slotIdx, 0ull);
        if (du.isNonRdram) {
            if (deferredNonRdramCount > 0u)
                --deferredNonRdramCount;
            du.isNonRdram = false;
        }
        if (du.isOwnedCopy) {
            if (deferredOwnedBytes >= du.sizeBytes)
                deferredOwnedBytes -= du.sizeBytes;
            else
                deferredOwnedBytes = 0u;
            du.isOwnedCopy = false;
        }
        deferredActiveMask[slotIdx >> 6u] &= ~(1ull << (slotIdx & 63u));
        if (deferredUploadCount > 0u)
            --deferredUploadCount;
    }

    template <typename Fn>
    inline void ForEachActiveDeferred(Fn &&fn) noexcept
    {
        for (uint32_t w = 0u; w < kDeferredMaskWords; ++w) {
            uint64_t m = deferredActiveMask[w];
            while (m != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                m &= (m - 1ull);
                fn((w << 6u) + bit);
            }
        }
    }

    template <typename Fn>
    inline void ForEachDeferredInBuckets(uint64_t bBits, Fn &&fn) noexcept
    {
        if (bBits == 0ull)
            return;
        if (__builtin_expect((bBits & (bBits - 1ull)) == 0ull, 1)) {
            // Fast path (~95% of uploads): single 8-page bucket, zero temporary merge array!
            const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bBits));
            const uint64_t *const bm = deferredBucketMask[b];
            for (uint32_t w = 0u; w < kDeferredMaskWords; ++w) {
                uint64_t m = bm[w];
                while (m != 0ull) {
                    const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                    m &= (m - 1ull);
                    fn((w << 6u) + bit);
                }
            }
            return;
        }
        uint64_t cand[kDeferredMaskWords]{};
        uint64_t bb = bBits;
        while (bb != 0ull) {
            const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bb));
            bb &= (bb - 1ull);
            const uint64_t *const bm = deferredBucketMask[b];
            for (uint32_t w = 0u; w < kDeferredMaskWords; ++w)
                cand[w] |= bm[w];
        }
        for (uint32_t w = 0u; w < kDeferredMaskWords; ++w) {
            uint64_t m = cand[w];
            while (m != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                m &= (m - 1ull);
                fn((w << 6u) + bit);
            }
        }
    }

    void MaterializeDeferredSlot(uint32_t slotIdx) noexcept
    {
        DeferredUploadSlot &du = deferredUploads[slotIdx];
        if (!du.active)
            return;
        const uint8_t *data = du.data;
        const bool trimmed  = du.blkMaskTrimmed;
        DeactivateDeferredSlot(slotIdx);
        if (!vram || !data || du.rrw == 0u || du.rrh == 0u)
            return;
        addRsxProfCounter(kRsxProfSlotDefMat, 1ull);

        const uint32_t dbp  = du.dbp;
        const uint32_t dbw  = std::max<uint32_t>(du.dbw, 1u);
        const uint32_t rrw  = du.rrw;
        const uint32_t rrh  = du.rrh;
        const uint32_t basePage = dbp >> 5u;
        const uint32_t baseBlk  = dbp & 0x1Fu;

        switch (du.dpsm) {
        case GS_PSM_T8: {
            const uint32_t pagesPerRow = ((dbw >> 1u) != 0u) ? (dbw >> 1u) : 1u;
#ifdef __ALTIVEC__
            if ((reinterpret_cast<uintptr_t>(vram) & 15u) == 0u &&
                (rrw & 15u) == 0u && (rrh & 15u) == 0u) {
                const bool alignedSrc = (reinterpret_cast<uintptr_t>(data) & 15u) == 0u;
                const __vector unsigned char perm = vec_lvsl(0, data);
                const uint32_t stripBytes = rrw * 16u;
                auto runT8 = [&]<bool AlignedSrc>() noexcept {
                    for (uint32_t y = 0u; y < rrh; y += 16u) {
                        const uint32_t pRow = basePage + (y >> 6u) * pagesPerRow;
                        const uint8_t *bRow = kBlockTable32[(y >> 4u) & 3u];
                        const uint8_t *stripBase = data + static_cast<size_t>(y >> 4u) * stripBytes;
                        for (uint32_t lx = 0u; lx < rrw; lx += 16u) {
                            const uint32_t page = pRow + (lx >> 7u);
                            const uint32_t blockId = baseBlk + bRow[(lx >> 4u) & 7u];
                            const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                      ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                            if (trimmed && !blockMaskHasBlock(du.blkMask, blkAddr >> 8u))
                                continue;
                            (void)swizzleBlockT8Vec<AlignedSrc, false>(stripBase + lx, rrw, vram + blkAddr, perm);
                        }
                    }
                };
                if (alignedSrc) runT8.template operator()<true>();
                else            runT8.template operator()<false>();
                break;
            }
#endif
            for (uint32_t y = 0u; y < rrh; ++y) {
                const uint8_t *row = data + static_cast<size_t>(y) * rrw;
                for (uint32_t x = 0u; x < rrw; ++x)
                    (void)WriteVramRaw(GS_PSM_T8, dbp, dbw, x, y, row[x]);
            }
            break;
        }
        case GS_PSM_T4: {
            const uint32_t pagesPerRow = ((dbw >> 1u) != 0u) ? (dbw >> 1u) : 1u;
#ifdef __ALTIVEC__
            if ((reinterpret_cast<uintptr_t>(vram) & 15u) == 0u &&
                (rrw & 31u) == 0u && (rrh & 15u) == 0u) {
                const bool alignedSrc = (reinterpret_cast<uintptr_t>(data) & 15u) == 0u;
                const __vector unsigned char perm = vec_lvsl(0, data);
                const uint32_t rowStride  = rrw >> 1u;
                const uint32_t stripBytes = rowStride * 16u;
                auto runT4 = [&]<bool AlignedSrc>() noexcept {
                    for (uint32_t y = 0u; y < rrh; y += 16u) {
                        const uint32_t pRow = basePage + (y >> 7u) * pagesPerRow;
                        const uint8_t *bRow = kBlockTable16[(y >> 4u) & 7u];
                        const uint8_t *stripBase = data + static_cast<size_t>(y >> 4u) * stripBytes;
                        for (uint32_t lx = 0u; lx < rrw; lx += 32u) {
                            const uint32_t page = pRow + (lx >> 7u);
                            const uint32_t blockId = baseBlk + bRow[(lx >> 5u) & 3u];
                            const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                      ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                            if (trimmed && !blockMaskHasBlock(du.blkMask, blkAddr >> 8u))
                                continue;
                            (void)swizzleBlockT4Vec<AlignedSrc, false>(stripBase + (lx >> 1u), rowStride, vram + blkAddr, perm);
                        }
                    }
                };
                if (alignedSrc) runT4.template operator()<true>();
                else            runT4.template operator()<false>();
                break;
            }
#endif
            for (uint32_t y = 0u; y < rrh; ++y) {
                const uint8_t *row = data + static_cast<size_t>(y) * (rrw >> 1u);
                for (uint32_t x = 0u; x < rrw; x += 2u) {
                    const uint8_t p = row[x >> 1u];
                    (void)WriteVramRaw(GS_PSM_T4, dbp, dbw, x,      y, p & 0x0Fu);
                    (void)WriteVramRaw(GS_PSM_T4, dbp, dbw, x + 1u, y, p >> 4u);
                }
            }
            break;
        }
        case GS_PSM_CT32: {
#ifdef __ALTIVEC__
            if ((reinterpret_cast<uintptr_t>(vram) & 15u) == 0u &&
                (rrw & 7u) == 0u && (rrh & 7u) == 0u) {
                const bool alignedSrc = (reinterpret_cast<uintptr_t>(data) & 15u) == 0u;
                const __vector unsigned char perm = vec_lvsl(0, data);
                const uint32_t rowStride  = rrw * 4u;
                const uint32_t stripBytes = rowStride * 8u;
                auto run32 = [&]<bool AlignedSrc>() noexcept {
                    for (uint32_t y = 0u; y < rrh; y += 8u) {
                        const uint32_t pRow = basePage + (y >> 5u) * dbw;
                        const uint8_t *bRow = kBlockTable32[(y >> 3u) & 3u];
                        const uint8_t *stripBase = data + static_cast<size_t>(y >> 3u) * stripBytes;
                        for (uint32_t lx = 0u; lx < rrw; lx += 8u) {
                            const uint32_t page = pRow + (lx >> 6u);
                            const uint32_t blockId = baseBlk + bRow[(lx >> 3u) & 7u];
                            const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                      ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                            if (trimmed && !blockMaskHasBlock(du.blkMask, blkAddr >> 8u))
                                continue;
                            (void)swizzleBlockCT32Vec<AlignedSrc, false>(stripBase + lx * 4u, rowStride, vram + blkAddr, perm);
                        }
                    }
                };
                if (alignedSrc) run32.template operator()<true>();
                else            run32.template operator()<false>();
                break;
            }
#endif
            for (uint32_t y = 0u; y < rrh; ++y) {
                const uint8_t *row = data + static_cast<size_t>(y) * rrw * 4u;
                for (uint32_t x = 0u; x < rrw; ++x) {
                    const uint32_t a = addr32Like(dbp, dbw, x, y, kBlockTable32);
                    std::memcpy(vram + a, row + x * 4u, 4u);
                }
            }
            break;
        }
        default:
            break;
        }

        // Invalidate cached block/page hashes on materialized pages so fresh VRAM is hashed if needed.
        for (uint32_t pw = 0u; pw < kGsPageWords; ++pw) {
            uint64_t m = du.pageMask[pw];
            while (m != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                const uint32_t pg  = (pw << 6u) + bit;
                m &= (m - 1ull);
                for (uint32_t b = 0u; b < kPageHashBanks; ++b)
                    pageHashEpoch[b][pg] = UINT32_MAX;
                const uint32_t blkBase = pg << 5u;
                for (uint32_t b = 0u; b < 32u; ++b)
                    blockHashEpoch[blkBase + b] = UINT32_MAX;
            }
        }
    }

    void MaterializeAllDeferredUploads() noexcept
    {
        while (__builtin_expect(deferredUploadCount > 0u, 0)) {
            uint32_t bestIdx = UINT32_MAX;
            uint32_t bestStamp = UINT32_MAX;
            ForEachActiveDeferred([&](uint32_t i) noexcept {
                if (deferredUploads[i].orderStamp < bestStamp) {
                    bestStamp = deferredUploads[i].orderStamp;
                    bestIdx   = i;
                }
            });
            if (bestIdx == UINT32_MAX) {
                deferredUploadCount   = 0u;
                deferredNonRdramCount = 0u;
                for (uint32_t w = 0u; w < kDeferredMaskWords; ++w)
                    deferredActiveMask[w] = 0ull;
                std::memset(deferredBucketMask, 0, sizeof(deferredBucketMask));
                deferredOwnedBytes    = 0u;
                break;
            }
            MaterializeDeferredSlot(bestIdx);
        }
    }

    // At the end of a VIF1/GIF chain scope, only materialize deferred slots pointing into
    // transient non-RDRAM buffers that were not snapshotted into ownedCopy.
    void MaterializeNonRdramDeferredUploads() noexcept
    {
        if (__builtin_expect(deferredNonRdramCount == 0u, 1))
            return;
        for (;;) {
            uint32_t bestIdx = UINT32_MAX;
            uint32_t bestStamp = UINT32_MAX;
            ForEachActiveDeferred([&](uint32_t i) noexcept {
                const DeferredUploadSlot &du = deferredUploads[i];
                if (!du.isOwnedCopy && !isPtrInEeRdram(du.data) && du.orderStamp < bestStamp) {
                    bestStamp = du.orderStamp;
                    bestIdx   = i;
                }
            });
            if (bestIdx == UINT32_MAX) {
                deferredNonRdramCount = 0u;
                break;
            }
            MaterializeDeferredSlot(bestIdx);
        }
    }

    // At Present(), keep verified static EE RDRAM deferred slots (exactStreak >= 3 at identical srcEa)
    // zero-copy across frames (ZERO memcpy under m_impl->mutex, ZERO swizzle!). Only snapshot
    // newly-seen (exactStreak < 3) or non-RDRAM slots into private ownedCopy.
    void SnapshotDeferredForPresent() noexcept
    {
        if (__builtin_expect(deferredUploadCount == 0u, 1))
            return;
        ForEachActiveDeferred([&](uint32_t i) noexcept {
            DeferredUploadSlot &du = deferredUploads[i];
            if (du.isOwnedCopy)
                return;
            if (du.data && isPtrInEeRdram(du.data) && du.srcSlotIdx < srcTexHashCache.size()) {
                const SrcTexHashSlot &sc = srcTexHashCache[du.srcSlotIdx];
                if (sc.valid && sc.exactStreak >= 3u &&
                    sc.srcEa == reinterpret_cast<uintptr_t>(du.data) &&
                    sc.sampleSig == du.sampleSig)
                    return;
            }
            if (du.data && du.sizeBytes > 0u &&
                deferredOwnedBytes + du.sizeBytes <= kMaxDeferredOwnedBytes) {
                du.ownedCopy.assign(du.data, du.data + du.sizeBytes);
                du.data        = du.ownedCopy.data();
                du.isOwnedCopy = true;
                if (du.isNonRdram) {
                    if (deferredNonRdramCount > 0u)
                        --deferredNonRdramCount;
                    du.isNonRdram = false;
                }
                deferredOwnedBytes += du.sizeBytes;
            } else {
                MaterializeDeferredSlot(i);
            }
        });
    }

    inline void MaterializeDeferredPage(uint32_t pageIdx) noexcept
    {
        if (__builtin_expect(deferredUploadCount == 0u, 1))
            return;
        const uint32_t pg  = pageIdx & (kGsPageCount - 1u);
        const uint32_t w   = pg >> 6u;
        const uint64_t bit = 1ull << (pg & 63u);
        ForEachDeferredInBuckets(1ull << (pg >> 3u), [&](uint32_t i) noexcept {
            if ((deferredUploads[i].pageMask[w] & bit) != 0ull)
                MaterializeDeferredSlot(i);
        });
    }

    inline void MaterializeDeferredBlockRange(uint32_t firstBlk, uint32_t count) noexcept
    {
        if (__builtin_expect(deferredUploadCount == 0u, 1))
            return;
        const uint32_t b0  = firstBlk & (kGsBlockCount - 1u);
        const uint32_t b1  = (firstBlk + count - 1u) & (kGsBlockCount - 1u);
        const uint32_t pg0 = b0 >> 5u;
        const uint32_t pg1 = b1 >> 5u;
        const uint32_t w0  = pg0 >> 6u;
        const uint64_t m0  = 1ull << (pg0 & 63u);
        const uint32_t w1  = pg1 >> 6u;
        const uint64_t m1  = 1ull << (pg1 & 63u);
        const uint64_t bBits = (1ull << (pg0 >> 3u)) | (1ull << (pg1 >> 3u));
        ForEachDeferredInBuckets(bBits, [&](uint32_t i) noexcept {
            const DeferredUploadSlot &du = deferredUploads[i];
            if (((du.pageMask[w0] & m0) | (du.pageMask[w1] & m1)) == 0ull)
                return;
            if (!du.blkMask.isExact()) {
                MaterializeDeferredSlot(i);
                return;
            }
            for (uint32_t b = 0u; b < count; ++b) {
                if (blockMaskHasBlock(du.blkMask, b0 + b)) {
                    MaterializeDeferredSlot(i);
                    return;
                }
            }
        });
    }

    inline void MaterializeDeferredOverlappingPages(const uint64_t mask[kGsPageWords]) noexcept
    {
        if (__builtin_expect(deferredUploadCount == 0u, 1))
            return;
        ForEachDeferredInBuckets(computePageBucketBits(mask), [&](uint32_t i) noexcept {
            if (pageMasksOverlap(mask, deferredUploads[i].pageMask))
                MaterializeDeferredSlot(i);
        });
    }

    static inline void ComputeTexPageMaskConservative(uint8_t psm, uint32_t tbp, uint32_t tbw,
                                                      uint16_t texW, uint16_t texH,
                                                      uint64_t outMask[kGsPageWords]) noexcept
    {
        std::memset(outMask, 0, sizeof(uint64_t) * kGsPageWords);
        uint32_t xShift = 6u, yShift = 5u;
        uint32_t pagesPerRow = (tbw != 0u) ? tbw : 1u;
        switch (psm) {
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
            yShift = 6u;
            break;
        case GS_PSM_T8:
            xShift = 7u; yShift = 6u;
            pagesPerRow = ((tbw >> 1u) != 0u) ? (tbw >> 1u) : 1u;
            break;
        case GS_PSM_T4:
            xShift = 7u; yShift = 7u;
            pagesPerRow = ((tbw >> 1u) != 0u) ? (tbw >> 1u) : 1u;
            break;
        default:
            break;
        }
        const uint32_t basePage = tbp >> 5u;
        const bool     hasSubBlk = (tbp & 0x1Fu) != 0u;
        const uint32_t nx = (static_cast<uint32_t>(texW) + (1u << xShift) - 1u) >> xShift;
        const uint32_t ny = (static_cast<uint32_t>(texH) + (1u << yShift) - 1u) >> yShift;
        for (uint32_t py = 0u; py < ny; ++py) {
            const uint32_t rowBase = basePage + py * pagesPerRow;
            for (uint32_t px = 0u; px < nx; ++px) {
                const uint32_t pg = (rowBase + px) & (kGsPageCount - 1u);
                outMask[pg >> 6u] |= (1ull << (pg & 63u));
                if (hasSubBlk) {
                    const uint32_t pg1 = (pg + 1u) & (kGsPageCount - 1u);
                    outMask[pg1 >> 6u] |= (1ull << (pg1 & 63u));
                }
            }
        }
    }

    void DiscardOrMaterializeDeferredForUpload(uint32_t dbp, uint32_t dbw, uint8_t dpsm,
                                               uint16_t rrw, uint16_t rrh,
                                               uint32_t dsax, uint32_t dsay,
                                               bool wholeUpload,
                                               const uint64_t newPages[kGsPageWords], uint64_t bBits,
                                               const BlockMask *newBlocks = nullptr,
                                               uint32_t *outReuseDu = nullptr,
                                               const uint8_t *reuseData = nullptr,
                                               uint64_t reuseSampleSig = 0ull,
                                               uint64_t reuseStrideLo = 0ull,
                                               uint64_t reuseStrideHi = 0ull) noexcept
    {
        if (deferredUploadCount == 0u || bBits == 0ull)
            return;
        const bool fullChan     = (psmWriteChannelMask(dpsm) == kChanBoth);
        const bool alignedCover = wholeUpload && dsax == 0u && dsay == 0u && fullChan &&
                                  isUploadBlockAligned(dpsm, 0u, 0u, rrw, rrh);
        BlockMask localBlocks{};
        bool builtLocalBlocks = false;

        ForEachDeferredInBuckets(bBits, [&](uint32_t i) noexcept {
            DeferredUploadSlot &du = deferredUploads[i];
            if (!pageMasksOverlap(newPages, du.pageMask))
                return;
            const bool exactSameRegion =
                wholeUpload && dsax == 0u && dsay == 0u &&
                du.dbp == dbp && du.dbw == dbw && du.dpsm == dpsm &&
                du.rrw == rrw && du.rrh == rrh;
            if (outReuseDu && *outReuseDu == UINT32_MAX && exactSameRegion &&
                (du.isOwnedCopy || du.data == reuseData) &&
                du.sampleSig == reuseSampleSig &&
                du.strideSigLo == reuseStrideLo && du.strideSigHi == reuseStrideHi) {
                *outReuseDu = i;
                return;
            }
            // A deferred slot is always a complete origin upload or a subset
            // left by trimming. Replacing that same rectangle covers both.
            if (exactSameRegion) {
                DeactivateDeferredSlot(i);
                return;
            }

            const BlockMask *effNewBlocks = newBlocks;
            if (!effNewBlocks && du.blkMask.isExact()) {
                if (!builtLocalBlocks) {
                    BuildUploadBlockMask(dbp, dbw, dpsm, dsax, dsay, rrw, rrh, localBlocks);
                    builtLocalBlocks = true;
                }
                effNewBlocks = &localBlocks;
            }
            if (effNewBlocks && effNewBlocks->isExact() && du.blkMask.isExact()) {
                if (!blockMasksOverlap(*effNewBlocks, du.blkMask))
                    return; // Disjoint 256B blocks on the same 8 KiB page — zero materialization!
                if (alignedCover && blockMaskCovers(*effNewBlocks, du.blkMask)) {
                    DeactivateDeferredSlot(i);
                    return;
                }
#ifdef __ALTIVEC__
                if (alignedCover &&
                    (reinterpret_cast<uintptr_t>(vram) & 15u) == 0u &&
                    (du.dpsm == GS_PSM_T8 || du.dpsm == GS_PSM_T4 || du.dpsm == GS_PSM_CT32) &&
                    isUploadBlockAligned(du.dpsm, 0u, 0u, du.rrw, du.rrh)) {
                    if (!blockMaskSubtractAndRebuildPages(du.blkMask, *effNewBlocks, du.pageMask)) {
                        DeactivateDeferredSlot(i);
                    } else {
                        du.blkMaskTrimmed = true;
                        UpdateDeferredSlotBuckets(i, computePageBucketBits(du.pageMask));
                    }
                    return; // Overwritten 256B blocks subtracted cleanly — zero swizzle!
                }
#endif
            }
            const bool fullPageCover =
                wholeUpload && dsax == 0u && dsay == 0u && fullChan &&
                ((dbp & 31u) == 0u) && pageMaskCovers(newPages, du.pageMask);
            if (fullPageCover) {
                // New upload completely overwrites all bytes of the deferred slot:
                // discard it with ZERO CPU swizzle!
                DeactivateDeferredSlot(i);
            } else {
                MaterializeDeferredSlot(i);
            }
        });
    }

    static inline uint32_t srcTexEaSetBase(uint64_t ea, uint32_t byteSize, uint8_t dpsm, uint8_t dbw) noexcept
    {
        uint64_t h = (ea * 0x9E3779B97F4A7C15ull) ^
                     (static_cast<uint64_t>(byteSize) * 0xBF58476D1CE4E5B9ull) ^
                     (static_cast<uint64_t>(dpsm) << 8u) ^
                     static_cast<uint64_t>(dbw);
        h ^= h >> 32u;
        return (static_cast<uint32_t>(h ^ (h >> 16u)) & (kSrcTexEaSets - 1u)) * kSrcTexEaWays;
    }

    void PublishSrcTexEa(const SrcTexHashSlot &sc) noexcept
    {
        if (!sc.valid || !sc.hasConsumed || sc.multiUse || !sc.hasSrcHash || sc.exactStreak < 3u)
            return;
        if ((sc.dbp & 31u) != 0u || sc.srcEa == 0ull)
            return;
        if (!isPtrInEeRdram(reinterpret_cast<const void *>(static_cast<uintptr_t>(sc.srcEa))))
            return;
        if (!sc.blkMask.isExact() || !sc.consumedReadPages.blocks.isExact())
            return;
        const uint32_t base = srcTexEaSetBase(sc.srcEa, sc.byteSize, sc.dpsm, sc.dbw);
        uint32_t target = base;
        for (uint32_t w = 0u; w < kSrcTexEaWays; ++w) {
            const uint32_t idx = base + w;
            const SrcTexEaTag &et = srcTexEaTags[idx];
            if (et.valid && et.srcEa == sc.srcEa && et.byteSize == sc.byteSize &&
                et.dpsm == sc.dpsm && et.dbw == sc.dbw && et.rrw == sc.rrw && et.rrh == sc.rrh) {
                target = idx;
                break;
            }
            if (!et.valid) {
                target = idx;
            } else if (srcTexEaTags[target].valid && et.useStamp < srcTexEaTags[target].useStamp) {
                target = idx;
            }
        }
        SrcTexEaSlot &dst = srcTexEaCache[target];
        dst.srcEa             = sc.srcEa;
        dst.sampleSig         = sc.sampleSig;
        dst.strideSigLo       = sc.strideSigLo;
        dst.strideSigHi       = sc.strideSigHi;
        dst.srcHashLo         = sc.srcHashLo;
        dst.srcHashHi         = sc.srcHashHi;
        dst.consumedHashLo    = sc.consumedHashLo;
        dst.consumedHashHi    = sc.consumedHashHi;
        dst.baseDbp           = sc.dbp;
        dst.byteSize          = sc.byteSize;
        dst.useStamp          = ++srcTexEaClock;
        dst.cachedL2Idx       = sc.cachedL2Idx;
        dst.cachedL2Gen       = sc.cachedL2Gen;
        dst.fastPromoteCount  = 0u;
        dst.rrw               = sc.rrw;
        dst.rrh               = sc.rrh;
        dst.consumedTbw       = sc.consumedTbw;
        dst.consumedTexW      = sc.consumedTexW;
        dst.consumedTexH      = sc.consumedTexH;
        dst.dbw               = sc.dbw;
        dst.dpsm              = sc.dpsm;
        dst.consumedPsm       = sc.consumedPsm;
        std::memcpy(dst.pageMask, sc.pageMask, sizeof(sc.pageMask));
        dst.blkMask           = sc.blkMask;
        dst.consumedReadPages = sc.consumedReadPages;
        dst.valid             = true;
        SrcTexEaTag &tag      = srcTexEaTags[target];
        tag.srcEa             = sc.srcEa;
        tag.sampleSig         = sc.sampleSig;
        tag.byteSize          = sc.byteSize;
        tag.useStamp          = dst.useStamp;
        tag.rrw               = sc.rrw;
        tag.rrh               = sc.rrh;
        tag.dbw               = sc.dbw;
        tag.dpsm              = sc.dpsm;
        tag.valid             = 1u;
    }

    void InvalidateSrcTexEa(uint64_t ea, uint32_t byteSize, uint8_t dpsm, uint8_t dbw) noexcept
    {
        if (ea == 0ull)
            return;
        const uint32_t base = srcTexEaSetBase(ea, byteSize, dpsm, dbw);
        for (uint32_t w = 0u; w < kSrcTexEaWays; ++w) {
            const uint32_t idx = base + w;
            SrcTexEaTag &et = srcTexEaTags[idx];
            if (et.valid && et.srcEa == ea && et.byteSize == byteSize && et.dpsm == dpsm && et.dbw == dbw) {
                et.valid = 0u;
                srcTexEaCache[idx].valid = false;
            }
        }
    }

    void SeedVramHashCacheEntry(uint8_t dpsm, uint32_t dbp, uint32_t dbw,
                                uint16_t rrw, uint16_t rrh,
                                uint64_t hashLo, uint64_t hashHi,
                                const uint64_t pages[kGsPageWords],
                                const BlockMask &blkMask,
                                uint32_t newEpoch) noexcept
    {
        const VramHashKey vhKey{dbp, static_cast<uint16_t>(dbw), rrw, rrh, dpsm, 0u};
        const uint32_t vhMix = (dbp * 2654435761u) ^
                               (static_cast<uint32_t>(rrw) * 40503u) ^
                               (static_cast<uint32_t>(rrh) * 12289u) ^
                               (static_cast<uint32_t>(dpsm) * 251u) ^
                               (dbw * 65521u);
        const uint32_t vhBase = (((vhMix >> 16u) ^ vhMix) & (kVramHashSets - 1u)) * kVramHashWays;
        VramHashEntry *vhVictim = &vramHashCache[vhBase];
        bool sameKey = false;
        for (uint32_t w = 0u; w < kVramHashWays; ++w) {
            VramHashEntry &e = vramHashCache[vhBase + w];
            if (e.valid && e.key == vhKey) {
                vhVictim = &e;
                sameKey  = true;
                break;
            }
            if (!e.valid) {
                vhVictim = &e;
            } else if (vhVictim->valid && e.lruStamp < vhVictim->lruStamp) {
                vhVictim = &e;
            }
        }
        std::memcpy(vhVictim->readPages.pages, pages, sizeof(vhVictim->readPages.pages));
        vhVictim->readPages.blocks      = blkMask;
        vhVictim->key                   = vhKey;
        vhVictim->hashLo                = hashLo;
        vhVictim->hashHi                = hashHi;
        vhVictim->hashedEpoch           = newEpoch;
        vhVictim->cpuCheckedUploadEpoch = cpuUploadEpoch;
        vhVictim->lruStamp              = ++vramHashClock;
        if (!sameKey)
            vhVictim->streamMissStreak = 0u;
        vhVictim->valid                 = true;
    }

    void ArmLinearFmvSlot(uint32_t dbp, uint32_t dbw, uint16_t texW, uint16_t texH) noexcept
    {
        if (!enableFmvBypass || !rsxReady.load(std::memory_order_acquire))
            return;
        if ((dbp & 31u) != 0u || dbw < 8u || texW > kFmvBufW || texH > kFmvBufH)
            return;
        if (fmvSlot.active && fmvSlot.dbp == dbp && fmvSlot.dbw == dbw)
            return;
        // Never bypass over an active GPU ColorTarget's pages.
        uint64_t candPages[kGsPageWords]{};
        BuildRegionPageMask(dbp >> 5u, dbw, GS_PSM_CT32, texH, kGsPageCount, candPages);
        for (const auto &t : colorTargets) {
            if (t.allocated && t.hasGpuContent && pageMasksOverlap(t.pageMask, candPages))
                return;
        }
        if (fmvSlot.active && !fmvSlot.vramMaterialized)
            MaterializeFmvSlotToVram(true);
        if (!EnsureFmvSlotBuffers())
            return;
        fmvSlot.active           = true;
        fmvSlot.vramMaterialized = true;
        fmvSlot.boundSinceWrite  = false;
        fmvSlot.dbp              = dbp;
        fmvSlot.dbw              = dbw;
        fmvSlot.maxW             = texW;
        fmvSlot.maxH             = texH;
        fmvSlot.writeEpoch       = 0u;
        std::memcpy(fmvSlot.pageMask, candPages, sizeof(candPages));
    }

    // Reserve a contiguous direct-emission window inside the active XDR vertex ring slice.
    // Keeps 256 bytes of slice headroom so isSelfRtt blit quads never trigger a mid-batch slice wrap.
    bool BeginBatchInVtxRing(uint32_t minVerts) noexcept
    {
        constexpr uint32_t kBlitHeadroomBytes = 256u;
        const uint32_t needVerts = std::max<uint32_t>(minVerts, 6u);
        uint32_t availBytes =
            (dev.vtx_slice_used + kBlitHeadroomBytes <= dev.vtx_slice_size)
                ? (dev.vtx_slice_size - kBlitHeadroomBytes - dev.vtx_slice_used)
                : 0u;
        uint32_t availVerts = availBytes / static_cast<uint32_t>(sizeof(RsxGsVertex));
        availVerts -= (availVerts % 3u);
        if (__builtin_expect(availVerts < needVerts, 0)) {
            {
                ScopedExclTimer profGate(g_rsxProfGateNs);
                rsx_vtx_next_slice(&dev);
            }
            if (lastResolvedEntry && IsL1BackingAlive(*lastResolvedEntry))
                contentCache[lastResolvedEntry->l2Idx].lastUseVtxSeq = dev.vtx_seq + 2u;
            availBytes = (dev.vtx_slice_size > kBlitHeadroomBytes)
                             ? (dev.vtx_slice_size - kBlitHeadroomBytes)
                             : 0u;
            availVerts = availBytes / static_cast<uint32_t>(sizeof(RsxGsVertex));
            availVerts -= (availVerts % 3u);
            if (availVerts < needVerts)
                return false;
        }
        batchSliceIdx  = dev.vtx_slice_idx;
        batchStartVert = dev.vtx_slice_used / static_cast<uint32_t>(sizeof(RsxGsVertex));
        batchBasePtr   = reinterpret_cast<RsxGsVertex *>(
            static_cast<uint8_t *>(dev.vtx_mem) +
            static_cast<size_t>(batchSliceIdx) * dev.vtx_slice_size +
            dev.vtx_slice_used);
        batchCapVerts       = std::min<uint32_t>(availVerts, kMaxBatchVerts);
        batchVertCount      = 0u;
        batchHasLowVtxAlpha = false;
        return true;
    }

    // Materialize any lazily deferred LoadClut() copy into m_impl->clut[] before reading clut[].
    void MaterializePendingClut() noexcept
    {
        if (__builtin_expect(pendingClutVramIdx < 0, 1))
            return;
        const uint32_t idx = static_cast<uint32_t>(pendingClutVramIdx);
        pendingClutVramIdx = -1;
        if (idx >= clutVramCache.size())
            return;
        const ClutVramSlot &s = clutVramCache[idx];
        if (!s.valid)
            return;
        uint16_t * const dstClut = clut.data();
        if (s.sixteenBit) {
            const uint32_t dst0 = s.dstBase & 0x1FFu;
            const uint32_t n0   = std::min<uint32_t>(s.entryCount, 512u - dst0);
            std::memcpy(dstClut + dst0, s.rawLo, n0 * sizeof(uint16_t));
            if (n0 < s.entryCount) {
                const uint32_t n1 = s.entryCount - n0;
                std::memcpy(dstClut, s.rawLo + n0, n1 * sizeof(uint16_t));
            }
        } else {
            const uint32_t dst0 = (s.loadCsm1Suffix ? s.firstEntry : s.dstBase) & 0xFFu;
            const uint32_t cnt  = s.entryCount - s.firstEntry;
            const uint32_t n0   = std::min<uint32_t>(cnt, 256u - dst0);
            std::memcpy(dstClut + dst0, s.rawLo + s.firstEntry, n0 * sizeof(uint16_t));
            std::memcpy(dstClut + 256u + dst0, s.rawHi + s.firstEntry, n0 * sizeof(uint16_t));
            if (n0 < cnt) {
                const uint32_t n1 = cnt - n0;
                std::memcpy(dstClut, s.rawLo + s.firstEntry + n0, n1 * sizeof(uint16_t));
                std::memcpy(dstClut + 256u, s.rawHi + s.firstEntry + n0, n1 * sizeof(uint16_t));
            }
        }
    }

    void FreeScratchRt() noexcept
    {
        if (scratchRtPtr) {
            rsxFree(scratchRtPtr);
            scratchRtPtr = nullptr;
        }
        scratchRtOff         = 0u;
        scratchRtSourceFbp   = UINT32_MAX;
        scratchRtSourceEpoch = 0u;
        scratchRtWidth       = 0u;
        scratchRtHeight      = 0u;
        scratchRtPitch       = 0u;
    }

    bool EnsureScratchRt() noexcept
    {
        if (scratchRtPtr)
            return true;
        const uint32_t bytes = kTargetHeight * (kTargetMaxW * 4u);
        void *mem = rsxMemalign(128, bytes);
        if (!mem)
            return false;
        std::memset(mem, 0, bytes);
        uint32_t off = 0u;
        rsxAddressToOffset(mem, &off);
        scratchRtPtr         = mem;
        scratchRtOff         = off;
        scratchRtSourceFbp   = UINT32_MAX;
        scratchRtSourceEpoch = 0u;
        scratchRtWidth       = 0u;
        scratchRtHeight      = 0u;
        scratchRtPitch       = 0u;
        return true;
    }

    void ResetGpuTargets()
    {
        lastColorTarget = nullptr;
        lastDepthTarget = nullptr;
        for (auto &t : colorTargets) {
            if (!t.allocated)
                continue;
            t.gpuWriteEpoch         = 0u;
            t.cpuSyncedEpoch        = 0u;
            t.cpuCheckedUploadEpoch = 0u;
            t.hasGpuContent         = false;
            t.needsTexBarrier       = false;
            if (t.vramPtr)
                std::memset(t.vramPtr, 0, static_cast<size_t>(t.height) * t.pitch);
        }
        for (auto &d : depthTargets) {
            if (!d.allocated || !d.vramPtr)
                continue;
            std::memset(d.vramPtr, 0, static_cast<size_t>(d.height) * d.pitch);
        }
        FreeScratchRt();
        pendingT8h.active  = false;
        cachedSubmit.valid = false;
        InvalidateRsxStateCache();
    }

    void InvalidateRsxStateCache()
    {
        rtTargetBound      = false;
        boundDstFbp        = UINT32_MAX;
        boundDstZbp        = UINT32_MAX;
        boundRtW           = 0u;
        boundRtH           = 0u;
        mainVpBound        = false;
        boundFpId          = -1;
        vtxSliceBound      = false;
        boundVtxSliceIdx   = UINT32_MAX;
        boundVtxSliceSeq   = UINT32_MAX;
        scissorDirty       = true;
        blendDirty         = true;
        depthDirty         = true;
        colorMaskDirty     = true;
        hwAlphaTestDirty   = true;
        hwAlphaTestEnabled = false;
        hwAlphaFunc        = GCM_ALWAYS;
        hwAlphaRef         = 0u;
        tex0ImgDirty       = true;
        tex0FiltDirty      = true;
        tex0WrapDirty      = true;
        tex1Bound          = false;
        vpConstsDirty      = true;
        boundTexOffset     = UINT32_MAX;
        boundTexPitch      = 0u;
        boundTexW          = 0u;
        boundTexH          = 0u;
        boundTexRemap      = 0u;
        boundTexFormat     = 0u;
        boundTexFilt       = 0xFFu;
        boundTexWrapS      = 0xFFu;
        boundTexWrapT      = 0xFFu;
        boundClutRow       = UINT16_MAX;
    }

    [[gnu::always_inline]] bool EnsureRsxInit()
    {
        if (__builtin_expect(rsxReady.load(std::memory_order_acquire), 1))
            return true;
        return InitializeRsxDevice();
    }

    [[gnu::noinline]] bool InitializeRsxDevice()
    {
        if (const char *v = std::getenv("PS2X_RSX_B8_PAL"); v && v[0] == '1' && v[1] == '\0')
            enableB8Pal = true;
        else
            enableB8Pal = false;
        if (const char *v = std::getenv("PS2X_RSX_FMV_BYPASS"); v && v[0] == '0' && v[1] == '\0')
            enableFmvBypass = false;
        else
            enableFmvBypass = true;

        RsxDeviceConfig dcfg{};
        dcfg.cmd_size          = 1u * 1024u * 1024u;
        dcfg.host_size         = 4u * 1024u * 1024u;
        dcfg.vtx_slice_size    = cfg.vtxSliceBytes;
        dcfg.tex_pool_size     = (cfg.texPoolBytes < 176u * 1024u * 1024u)
                                     ? (176u * 1024u * 1024u)
                                     : cfg.texPoolBytes;
        dcfg.ps2_width         = cfg.ps2Width;
        dcfg.ps2_height        = cfg.ps2Height;
        dcfg.target_resolution = cfg.targetResolution;

        if (rsx_device_init(&dev, &dcfg, gs_blit_vpo, gs_blit_fpo) != RSX_OK)
            return false;

        spuVtxCapCached = dev.spu_vtx_size / static_cast<uint32_t>(sizeof(RsxGsVertex));
        spuVtxCapShift  = (spuVtxCapCached > 0u && isPowerOfTwo(spuVtxCapCached))
                              ? static_cast<uint32_t>(__builtin_ctz(spuVtxCapCached))
                              : 0u;

        ResetTexCacheAndAllocator();

        mainVp = reinterpret_cast<const rsxVertexProgram *>(gs_main_vpo);
        u32 vpSize = 0u;
        rsxVertexProgramGetUCode(mainVp, &mainVpUcode, &vpSize);
        stats.shaderMainVpUcodeBytes = vpSize;

        u32 blitVpSize = 0u;
        void *blitVpUcode = nullptr;
        rsxVertexProgramGetUCode(dev.blit_vp, &blitVpUcode, &blitVpSize);
        stats.shaderBlitVpUcodeBytes = blitVpSize;
        stats.shaderBlitFpUcodeBytes = dev.blit_fp_size;

        rsxProgramConst *c0 = rsxVertexProgramGetConst(mainVp, "u_c[0]");
        mainVpConst0 = mainVp->const_start + (c0 ? c0->index : 0u);

        untexFp      = reinterpret_cast<const rsxFragmentProgram *>(gs_untex_fpo);
        untexFastFp  = reinterpret_cast<const rsxFragmentProgram *>(gs_untex_fast_fpo);
        texFp        = reinterpret_cast<const rsxFragmentProgram *>(gs_tex_fpo);
        texFastFp    = reinterpret_cast<const rsxFragmentProgram *>(gs_tex_fast_fpo);
        texPalNearFp = reinterpret_cast<const rsxFragmentProgram *>(gs_tex_pal_near_fpo);
        texPalLinFp  = reinterpret_cast<const rsxFragmentProgram *>(gs_tex_pal_lin_fpo);
        t8hComposeFp = reinterpret_cast<const rsxFragmentProgram *>(gs_t8h_compose_fpo);

        u32 untexSize = 0u, untexFastSize = 0u, texSize = 0u, texFastSize = 0u, palNearSize = 0u, palLinSize = 0u, t8hCompSize = 0u;
        untexFpVram      = rsx_fp_upload(untexFp, &untexFpOff, &untexSize);
        untexFastFpVram  = rsx_fp_upload(untexFastFp, &untexFastFpOff, &untexFastSize);
        texFpVram        = rsx_fp_upload(texFp, &texFpOff, &texSize);
        texFastFpVram    = rsx_fp_upload(texFastFp, &texFastFpOff, &texFastSize);
        texPalNearFpVram = rsx_fp_upload(texPalNearFp, &texPalNearFpOff, &palNearSize);
        texPalLinFpVram  = rsx_fp_upload(texPalLinFp, &texPalLinFpOff, &palLinSize);
        t8hComposeFpVram = rsx_fp_upload(t8hComposeFp, &t8hComposeFpOff, &t8hCompSize);
        stats.shaderUntexFpUcodeBytes = untexSize;
        stats.shaderTexFpUcodeBytes   = texSize;

        if (!mainVpUcode || !untexFpVram || !untexFastFpVram || !texFpVram || !texFastFpVram || !texPalNearFpVram || !texPalLinFpVram || !t8hComposeFpVram) {
            ShutdownRsx();
            return false;
        }

        // Always allocate the tiny 256x256 A8R8G8B8 (256 KiB) CLUT Atlas in GDDR3 so GPU-to-GPU
        // T8H RTT palette lookups (God Hand DoF Z-slices & focus LUT) work even when enableB8Pal=false!
        const uint32_t clutAtlasBytes = kClutAtlasRows * kClutAtlasPitch;
        clutAtlasVram = rsxMemalign(128, clutAtlasBytes);
        if (clutAtlasVram) {
            std::memset(clutAtlasVram, 0, clutAtlasBytes);
            rsxAddressToOffset(clutAtlasVram, &clutAtlasOff);
            clutAtlasGen    = 1u;
            clutAtlasCursor = 0u;
            clutRowUseSeq.fill(0u);
            clutRowOwnerPal.fill(UINT16_MAX);
            clutRowHash.fill(0ull);
        } else {
            enableB8Pal = false;
        }

        const uint32_t t8hLutTotalBytes = kT8hLutSlots * kT8hLutBytes;
        t8hLutRingVram = rsxMemalign(128, t8hLutTotalBytes);
        if (t8hLutRingVram) {
            std::memset(t8hLutRingVram, 0, t8hLutTotalBytes);
            rsxAddressToOffset(t8hLutRingVram, &t8hLutRingOff);
            t8hLutClock = 0u;
            for (auto &s : t8hLutSlots)
                s = T8hLutSlot{};
        }

        // Allocate double-buffered CPU-VRAM display staging buffers (2 x 2 MiB GDDR3).
        const uint32_t dispUploadBytes = kDispUploadH * kDispUploadPitch;
        for (uint32_t i = 0u; i < RSX_DISPLAY_BUFFERS; ++i) {
            dispUpload[i] = rsxMemalign(128, dispUploadBytes);
            if (!dispUpload[i]) {
                ShutdownRsx();
                return false;
            }
            std::memset(dispUpload[i], 0, dispUploadBytes);
            rsxAddressToOffset(dispUpload[i], &dispUploadOff[i]);
        }
        dispUploadPitch = kDispUploadPitch;

        // Update VRAM layout accounting to include GS fragment shaders + CLUT atlas.
        const uint32_t gsFpBytes = ((untexSize + 63u) & ~63u) + ((untexFastSize + 63u) & ~63u) +
                                   ((texSize + 63u) & ~63u) + ((texFastSize + 63u) & ~63u) +
                                   ((palNearSize + 63u) & ~63u) + ((palLinSize + 63u) & ~63u) +
                                   (clutAtlasVram ? clutAtlasBytes : 0u);
        dev.layout.shader_vbo_bytes  += gsFpBytes;
        dev.layout.total_gddr3_bytes += gsFpBytes;

        const char *envDump = std::getenv("GH_PS3_DUMP_DIR");
        dumpDir = (envDump && envDump[0] != '\0') ? envDump : nullptr;
        dumpsWritten = 0u;

        rsx_bind_ps2_target(&dev);
        rsxkit_reserve(dev.ctx, 32u);
        rsxSetColorMask(dev.ctx, GCM_COLOR_MASK_B | GCM_COLOR_MASK_G |
                                 GCM_COLOR_MASK_R | GCM_COLOR_MASK_A);
        rsxSetClearColor(dev.ctx, 0x00000000u);
        rsxSetClearDepthStencil(dev.ctx, 0x00000000u);
        rsxClearSurface(dev.ctx, GCM_CLEAR_R | GCM_CLEAR_G | GCM_CLEAR_B |
                                 GCM_CLEAR_A | GCM_CLEAR_Z | GCM_CLEAR_S);
        InvalidateRsxStateCache();
        rsxReady.store(true, std::memory_order_release);
        return true;
    }

    void ShutdownRsx()
    {
        if (dev.ctx) {
            rsx_finish(&dev);
        }
        lastColorTarget = nullptr;
        lastDepthTarget = nullptr;
        for (auto &t : colorTargets) {
            if (t.vramPtr) {
                rsxFree(t.vramPtr);
                t.vramPtr = nullptr;
            }
            t.allocated = false;
            t.hasGpuContent = false;
        }
        for (auto &d : depthTargets) {
            if (d.vramPtr) {
                rsxFree(d.vramPtr);
                d.vramPtr = nullptr;
            }
            d.allocated = false;
        }
        FreeScratchRt();
        for (uint32_t i = 0u; i < RSX_DISPLAY_BUFFERS; ++i) {
            if (dispUpload[i]) {
                rsxFree(dispUpload[i]);
                dispUpload[i] = nullptr;
                dispUploadOff[i] = 0u;
            }
            dispUploadSyncSeq[i] = 0u;
        }
        dispUploadSyncCursor = 0u;
        std::memset(allColorTargetPages, 0, sizeof(allColorTargetPages));
        hasAnyColorTarget = false;
        if (clutAtlasVram)    { rsxFree(clutAtlasVram);    clutAtlasVram    = nullptr; clutAtlasOff = 0u; }
        if (t8hLutRingVram)   { rsxFree(t8hLutRingVram);   t8hLutRingVram   = nullptr; t8hLutRingOff = 0u; }
        pendingT8h.active = false;
        for (auto &s : t8hLutSlots)
            s = T8hLutSlot{};
        for (uint32_t i = 0u; i < 2u; ++i) {
            if (fmvSlot.gddrBuf[i]) {
                rsxFree(fmvSlot.gddrBuf[i]);
                fmvSlot.gddrBuf[i] = nullptr;
                fmvSlot.gddrOff[i] = 0u;
            }
            fmvSlot.bufUseSeq[i] = 0u;
        }
        fmvSlot.active           = false;
        fmvSlot.vramMaterialized = true;
        fmvSlot.boundSinceWrite  = false;
        fmvSlot.xdrMirror.clear();
        if (untexFpVram)      { rsxFree(untexFpVram);      untexFpVram      = nullptr; }
        if (untexFastFpVram)  { rsxFree(untexFastFpVram);  untexFastFpVram  = nullptr; }
        if (texFpVram)        { rsxFree(texFpVram);        texFpVram        = nullptr; }
        if (texFastFpVram)    { rsxFree(texFastFpVram);    texFastFpVram    = nullptr; }
        if (texPalNearFpVram) { rsxFree(texPalNearFpVram); texPalNearFpVram = nullptr; }
        if (texPalLinFpVram)  { rsxFree(texPalLinFpVram);  texPalLinFpVram  = nullptr; }
        if (t8hComposeFpVram) { rsxFree(t8hComposeFpVram); t8hComposeFpVram = nullptr; }
        FreeCoopResources();
        rsx_device_shutdown(&dev);
        rsxReady.store(false, std::memory_order_release);
        stats.activeColorTargets = 0u;
        cachedSubmit.valid = false;
        InvalidateRsxStateCache();
    }

    // -------------------------------------------------------------------------
    // Endian-safe PS2 VRAM pixel read / write (4 MiB XDR mirror)
    // -------------------------------------------------------------------------
    uint32_t ReadVramUnlocked(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const noexcept
    {
        if (!vram)
            return 0u;
        switch (psm & 0x3Fu) {
        case GS_PSM_CT32: {
            const uint32_t a = addr32Like(base, bw, x, y, kBlockTable32);
            return ps3::le_load_u32_aligned(vram + a);
        }
        case GS_PSM_CT24: {
            const uint32_t a = addr32Like(base, bw, x, y, kBlockTable32);
            return ps3::le_load_u32_aligned(vram + a) & 0x00FFFFFFu;
        }
        case GS_PSM_Z32: {
            const uint32_t a = addr32Like(base, bw, x, y, kBlockTableZ32);
            return ps3::le_load_u32_aligned(vram + a);
        }
        case GS_PSM_Z24: {
            const uint32_t a = addr32Like(base, bw, x, y, kBlockTableZ32);
            return ps3::le_load_u32_aligned(vram + a) & 0x00FFFFFFu;
        }
        case GS_PSM_CT16: {
            const uint32_t a = addr16Like(base, bw, x, y, kBlockTable16);
            return ps3::le_load_u16_aligned(vram + a);
        }
        case GS_PSM_CT16S: {
            const uint32_t a = addr16Like(base, bw, x, y, kBlockTable16S);
            return ps3::le_load_u16_aligned(vram + a);
        }
        case GS_PSM_Z16: {
            const uint32_t a = addr16Like(base, bw, x, y, kBlockTableZ16);
            return ps3::le_load_u16_aligned(vram + a);
        }
        case GS_PSM_Z16S: {
            const uint32_t a = addr16Like(base, bw, x, y, kBlockTableZ16S);
            return ps3::le_load_u16_aligned(vram + a);
        }
        case GS_PSM_T8: {
            const uint32_t a = addrPsmT8(base, bw, x, y);
            return vram[a];
        }
        case GS_PSM_T8H: {
            const uint32_t a = addr32Like(base, bw, x, y, kBlockTable32);
            return vram[a + 3u];
        }
        case GS_PSM_T4: {
            const uint32_t nib = addrPsmT4Nibble(base, bw, x, y);
            return (static_cast<uint32_t>(vram[nib >> 1u]) >> ((nib & 1u) * 4u)) & 0x0Fu;
        }
        case GS_PSM_T4HL: {
            const uint32_t a = addr32Like(base, bw, x, y, kBlockTable32);
            return vram[a + 3u] & 0x0Fu;
        }
        case GS_PSM_T4HH: {
            const uint32_t a = addr32Like(base, bw, x, y, kBlockTable32);
            return (vram[a + 3u] >> 4u) & 0x0Fu;
        }
        default:
            return 0u;
        }
    }

    uint32_t WriteVramRaw(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) noexcept
    {
        if (!vram)
            return 0u;
        switch (psm & 0x3Fu) {
        case GS_PSM_CT32: {
            const uint32_t a = addr32Like(base, bw, x, y, kBlockTable32);
            ps3::le_store_u32_aligned(vram + a, value);
            return a;
        }
        case GS_PSM_CT24: {
            const uint32_t a = addr32Like(base, bw, x, y, kBlockTable32);
            const uint32_t old = ps3::le_load_u32_aligned(vram + a);
            ps3::le_store_u32_aligned(vram + a, (old & 0xFF000000u) | (value & 0x00FFFFFFu));
            return a;
        }
        case GS_PSM_Z32: {
            const uint32_t a = addr32Like(base, bw, x, y, kBlockTableZ32);
            ps3::le_store_u32_aligned(vram + a, value);
            return a;
        }
        case GS_PSM_Z24: {
            const uint32_t a = addr32Like(base, bw, x, y, kBlockTableZ32);
            const uint32_t old = ps3::le_load_u32_aligned(vram + a);
            ps3::le_store_u32_aligned(vram + a, (old & 0xFF000000u) | (value & 0x00FFFFFFu));
            return a;
        }
        case GS_PSM_CT16: {
            const uint32_t a = addr16Like(base, bw, x, y, kBlockTable16);
            ps3::le_store_u16_aligned(vram + a, static_cast<uint16_t>(value));
            return a;
        }
        case GS_PSM_CT16S: {
            const uint32_t a = addr16Like(base, bw, x, y, kBlockTable16S);
            ps3::le_store_u16_aligned(vram + a, static_cast<uint16_t>(value));
            return a;
        }
        case GS_PSM_Z16: {
            const uint32_t a = addr16Like(base, bw, x, y, kBlockTableZ16);
            ps3::le_store_u16_aligned(vram + a, static_cast<uint16_t>(value));
            return a;
        }
        case GS_PSM_Z16S: {
            const uint32_t a = addr16Like(base, bw, x, y, kBlockTableZ16S);
            ps3::le_store_u16_aligned(vram + a, static_cast<uint16_t>(value));
            return a;
        }
        case GS_PSM_T8: {
            const uint32_t a = addrPsmT8(base, bw, x, y);
            vram[a] = static_cast<uint8_t>(value);
            return a;
        }
        case GS_PSM_T8H: {
            const uint32_t a = addr32Like(base, bw, x, y, kBlockTable32);
            vram[a + 3u] = static_cast<uint8_t>(value);
            return a;
        }
        case GS_PSM_T4: {
            const uint32_t nib = addrPsmT4Nibble(base, bw, x, y);
            const uint32_t byteAddr = nib >> 1u;
            const uint32_t shift = (nib & 1u) * 4u;
            vram[byteAddr] = static_cast<uint8_t>((vram[byteAddr] & ~(0x0Fu << shift)) | ((value & 0x0Fu) << shift));
            return byteAddr;
        }
        case GS_PSM_T4HL: {
            const uint32_t a = addr32Like(base, bw, x, y, kBlockTable32);
            vram[a + 3u] = static_cast<uint8_t>((vram[a + 3u] & 0xF0u) | (value & 0x0Fu));
            return a;
        }
        case GS_PSM_T4HH: {
            const uint32_t a = addr32Like(base, bw, x, y, kBlockTable32);
            vram[a + 3u] = static_cast<uint8_t>((vram[a + 3u] & 0x0Fu) | ((value & 0x0Fu) << 4u));
            return a;
        }
        default:
            return 0u;
        }
    }

    // Lazily initializes split-channel epoch mirrors for page `pg` on its first T8H/CT24/T4HL/T4HH/Z24 touch.
    inline void EnsureSplitChanPage(uint32_t pg) const noexcept
    {
        const uint32_t w   = pg >> 6u;
        const uint64_t bit = 1ull << (pg & 63u);
        if (__builtin_expect((splitChanPages[w] & bit) != 0ull, 1))
            return;
        splitChanPages[w] |= bit;
        const uint32_t pe = pageEpoch[pg];
        pageEpochHighByte[pg] = pe;
        pageEpochLow24[pg]    = pe;
        const uint32_t blkBase = pg << 5u;
        std::memcpy(&blockEpochHighByte[blkBase], &blockEpoch[blkBase], 32u * sizeof(uint32_t));
        std::memcpy(&blockEpochLow24[blkBase],    &blockEpoch[blkBase], 32u * sizeof(uint32_t));
    }

    inline void EnsureSplitChanPagesMask(const uint64_t mask[kGsPageWords]) const noexcept
    {
        for (uint32_t w = 0u; w < kGsPageWords; ++w) {
            uint64_t need = mask[w] & ~splitChanPages[w];
            while (need != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(need));
                EnsureSplitChanPage((w << 6u) + bit);
                need &= (need - 1ull);
            }
        }
    }

    uint32_t CommitDirtyPages(const uint64_t touchedMask[kGsPageWords],
                              bool isColorRtUpload = true,
                              const BlockMask *blkMask = nullptr,
                              uint8_t chanMask = kChanBoth) noexcept
    {
        const uint32_t epoch = ++globalEpoch;
        ++cpuUploadEpoch;
        lastCpuUploadGlobalEpoch = epoch;
        if (isColorRtUpload)
            lastColorUploadGlobalEpoch = epoch;
        const bool modHigh    = (chanMask & kChanHighByte) != 0u;
        const bool modLow     = (chanMask & kChanLow24) != 0u;
        const bool isPartial  = (chanMask != kChanBoth);
        if (modHigh)
            lastHighByteUploadGlobalEpoch = epoch;
        if (modLow)
            lastLow24UploadGlobalEpoch = epoch;
        if (__builtin_expect(isPartial, 0))
            EnsureSplitChanPagesMask(touchedMask);
        const bool exactBlocks = (blkMask != nullptr && blkMask->isExact());
        bool anySplitTouched = isPartial;
        for (uint32_t w = 0u; w < kGsPageWords; ++w) {
            uint64_t m = touchedMask[w];
            if (m == 0ull)
                continue;
            const uint64_t splitW = splitChanPages[w];
            if ((m & splitW) != 0ull)
                anySplitTouched = true;
            cpuDirtyPages[w] |= m;
            pageGroupEpoch[w] = epoch;
            if (modHigh)
                pageGroupEpochHighByte[w] = epoch;
            if (modLow)
                pageGroupEpochLow24[w] = epoch;
            while (m != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                const uint32_t pg  = (w << 6u) + bit;
                const bool pgSplit = ((splitW >> bit) & 1ull) != 0ull;
                pageEpoch[pg] = epoch;
                if (__builtin_expect(pgSplit, 0)) {
                    if (modHigh)
                        pageEpochHighByte[pg] = epoch;
                    if (modLow)
                        pageEpochLow24[pg] = epoch;
                }
                if (isColorRtUpload)
                    colorUploadPageEpoch[pg] = epoch;
                if (!exactBlocks) {
                    const uint32_t blkStart = pg << 5u;
                    for (uint32_t b = 0u; b < 32u; ++b)
                        blockEpoch[blkStart + b] = epoch;
                    if (__builtin_expect(pgSplit, 0)) {
                        if (modHigh) {
                            for (uint32_t b = 0u; b < 32u; ++b)
                                blockEpochHighByte[blkStart + b] = epoch;
                        }
                        if (modLow) {
                            for (uint32_t b = 0u; b < 32u; ++b)
                                blockEpochLow24[blkStart + b] = epoch;
                        }
                    }
                }
                m &= (m - 1ull);
            }
        }
        if (exactBlocks) {
            const uint32_t base = static_cast<uint32_t>(blkMask->baseBlock);
            uint32_t wm = blkMask->wordMask;
            // CLUTs and small textures often modify one aligned run of 2, 4,
            // 8 or 16 blocks. Keep the epoch in GPRs and write pairs without
            // a scalar-to-VMX spill or a per-block count-trailing-zeros loop.
            if (!anySplitTouched && wm == 1u) {
                const uint64_t bits = blkMask->bits[0];
                if (bits != 0ull) {
                    const uint32_t first = static_cast<uint32_t>(__builtin_ctzll(bits));
                    const uint64_t run = bits >> first;
                    const uint32_t start = base + first;
                    if ((start & 1u) == 0u && start <= kGsBlockCount - 16u &&
                        (run == 3u || run == 15u || run == 255u || run == 65535u)) {
                        const uint64_t pair = (static_cast<uint64_t>(epoch) << 32u) | epoch;
                        const uint32_t count = 64u - static_cast<uint32_t>(__builtin_clzll(run));
                        for (uint32_t i = 0u; i < count; i += 2u)
                            std::memcpy(&blockEpoch[start + i], &pair, sizeof(pair));
                        return epoch;
                    }
                }
            }
#ifdef __ALTIVEC__
            const __vector unsigned int vEp = {epoch, epoch, epoch, epoch};
            auto fill32BlocksVec = [&](uint32_t startBlk) noexcept {
                uint32_t *be = blockEpoch.data() + startBlk;
                vec_st(vEp,  0, be); vec_st(vEp, 16, be); vec_st(vEp, 32, be); vec_st(vEp, 48, be);
                vec_st(vEp, 64, be); vec_st(vEp, 80, be); vec_st(vEp, 96, be); vec_st(vEp, 112, be);
                if (__builtin_expect(anySplitTouched, 0)) {
                    const uint32_t pg = startBlk >> 5u;
                    if ((splitChanPages[pg >> 6u] & (1ull << (pg & 63u))) != 0ull) {
                        if (modHigh) {
                            uint32_t *bh = blockEpochHighByte.data() + startBlk;
                            vec_st(vEp,  0, bh); vec_st(vEp, 16, bh); vec_st(vEp, 32, bh); vec_st(vEp, 48, bh);
                            vec_st(vEp, 64, bh); vec_st(vEp, 80, bh); vec_st(vEp, 96, bh); vec_st(vEp, 112, bh);
                        }
                        if (modLow) {
                            uint32_t *bl = blockEpochLow24.data() + startBlk;
                            vec_st(vEp,  0, bl); vec_st(vEp, 16, bl); vec_st(vEp, 32, bl); vec_st(vEp, 48, bl);
                            vec_st(vEp, 64, bl); vec_st(vEp, 80, bl); vec_st(vEp, 96, bl); vec_st(vEp, 112, bl);
                        }
                    }
                }
            };
#endif
            while (wm != 0u) {
                const uint32_t w = static_cast<uint32_t>(__builtin_ctz(wm));
                uint64_t m = blkMask->bits[w];
#ifdef __ALTIVEC__
                const uint32_t blkW = (base + (w << 6u)) & (kGsBlockCount - 1u);
                if (__builtin_expect((blkW & 3u) == 0u, 1)) {
                    if (static_cast<uint32_t>(m) == 0xFFFFFFFFu && blkW <= (kGsBlockCount - 32u)) {
                        fill32BlocksVec(blkW);
                        m &= 0xFFFFFFFF00000000ull;
                    }
                    const uint32_t blkHi = (blkW + 32u) & (kGsBlockCount - 1u);
                    if (static_cast<uint32_t>(m >> 32u) == 0xFFFFFFFFu && blkHi <= (kGsBlockCount - 32u)) {
                        fill32BlocksVec(blkHi);
                        m &= 0x00000000FFFFFFFFull;
                    }
                }
#endif
                if (__builtin_expect(!anySplitTouched, 1)) {
                    while (m != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                        const uint32_t blk = (base + (w << 6u) + bit) & (kGsBlockCount - 1u);
                        blockEpoch[blk] = epoch;
                        m &= (m - 1ull);
                    }
                } else {
                    while (m != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                        const uint32_t blk = (base + (w << 6u) + bit) & (kGsBlockCount - 1u);
                        blockEpoch[blk] = epoch;
                        const uint32_t pg = blk >> 5u;
                        if ((splitChanPages[pg >> 6u] & (1ull << (pg & 63u))) != 0ull) {
                            if (modHigh)
                                blockEpochHighByte[blk] = epoch;
                            if (modLow)
                                blockEpochLow24[blk] = epoch;
                        }
                        m &= (m - 1ull);
                    }
                }
                wm &= (wm - 1u);
            }
        }
        return epoch;
    }

    bool BlocksOrPagesMatchEpoch(const uint64_t mask[kGsPageWords],
                                 const BlockMask &bm,
                                 uint32_t expectedEpoch) const noexcept
    {
        if (bm.isExact()) {
            const uint32_t basePage = static_cast<uint32_t>(bm.baseBlock) >> 5u;
            uint32_t wm = bm.wordMask;
            while (wm != 0u) {
                const uint32_t w = static_cast<uint32_t>(__builtin_ctz(wm));
                const uint64_t m = bm.bits[w];
                uint32_t lo = static_cast<uint32_t>(m);
                if (lo != 0u) {
                    const uint32_t pg   = (basePage + (w << 1u)) & (kGsPageCount - 1u);
                    const uint32_t pgEp = pageEpoch[pg];
                    if (pgEp < expectedEpoch)
                        return false;
                    if (pgEp > expectedEpoch) {
                        const uint32_t blkBase = pg << 5u;
                        while (lo != 0u) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(lo));
                            if (blockEpoch[blkBase + bit] != expectedEpoch)
                                return false;
                            lo &= (lo - 1u);
                        }
                    }
                }
                uint32_t hi = static_cast<uint32_t>(m >> 32u);
                if (hi != 0u) {
                    const uint32_t pg   = (basePage + (w << 1u) + 1u) & (kGsPageCount - 1u);
                    const uint32_t pgEp = pageEpoch[pg];
                    if (pgEp < expectedEpoch)
                        return false;
                    if (pgEp > expectedEpoch) {
                        const uint32_t blkBase = pg << 5u;
                        while (hi != 0u) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(hi));
                            if (blockEpoch[blkBase + bit] != expectedEpoch)
                                return false;
                            hi &= (hi - 1u);
                        }
                    }
                }
                wm &= (wm - 1u);
            }
            return true;
        }
        for (uint32_t w = 0u; w < kGsPageWords; ++w) {
            uint64_t m = mask[w];
            while (m != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                if (pageEpoch[(w << 6u) + bit] != expectedEpoch)
                    return false;
                m &= (m - 1ull);
            }
        }
        return true;
    }

    bool PagesFreshForMask(uint8_t psm,
                           const uint64_t pageMask[kGsPageWords],
                           const BlockMask &blkMask,
                           uint32_t refEpoch,
                           uint32_t &checkedCpuEpoch) const noexcept
    {
        if (checkedCpuEpoch == cpuUploadEpoch)
            return true;
        const uint8_t readChan = psmReadChannelMask(psm);
        const uint32_t lastChanGlobalEp =
            (readChan == kChanHighByte) ? lastHighByteUploadGlobalEpoch :
            (readChan == kChanLow24)    ? lastLow24UploadGlobalEpoch    :
                                          lastCpuUploadGlobalEpoch;
        if (lastChanGlobalEp <= refEpoch) {
            checkedCpuEpoch = cpuUploadEpoch;
            return true;
        }
        // O(1) 8-word (512 KiB/group) early-out: skips blkMask/pageMask scans when
        // recent uploads touched unrelated regions of PS2 GS VRAM!
        const uint32_t *grpEpArr =
            (readChan == kChanHighByte) ? pageGroupEpochHighByte.data() :
            (readChan == kChanLow24)    ? pageGroupEpochLow24.data()    :
                                          pageGroupEpoch.data();
        bool anyGroupDirty = false;
        for (uint32_t w = 0u; w < kGsPageWords; ++w) {
            if (pageMask[w] != 0ull && grpEpArr[w] > refEpoch) {
                anyGroupDirty = true;
                break;
            }
        }
        if (!anyGroupDirty) {
            checkedCpuEpoch = cpuUploadEpoch;
            return true;
        }

        if (__builtin_expect(readChan != kChanBoth, 0))
            EnsureSplitChanPagesMask(pageMask);
        const uint32_t *pgEpArr =
            (readChan == kChanHighByte) ? pageEpochHighByte.data() :
            (readChan == kChanLow24)    ? pageEpochLow24.data()    :
                                          pageEpoch.data();
        const uint32_t *blkEpArr =
            (readChan == kChanHighByte) ? blockEpochHighByte.data() :
            (readChan == kChanLow24)    ? blockEpochLow24.data()    :
                                          blockEpoch.data();
        if (blkMask.isExact()) {
            const uint32_t basePage = static_cast<uint32_t>(blkMask.baseBlock) >> 5u;
            uint32_t wm = blkMask.wordMask;
            while (wm != 0u) {
                const uint32_t w = static_cast<uint32_t>(__builtin_ctz(wm));
                const uint64_t m = blkMask.bits[w];
                uint32_t lo = static_cast<uint32_t>(m);
                if (lo != 0u) {
                    const uint32_t pg = (basePage + (w << 1u)) & (kGsPageCount - 1u);
                    if (pgEpArr[pg] > refEpoch) {
                        const uint32_t blkBase = pg << 5u;
                        while (lo != 0u) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(lo));
                            if (blkEpArr[blkBase + bit] > refEpoch)
                                return false;
                            lo &= (lo - 1u);
                        }
                    }
                }
                uint32_t hi = static_cast<uint32_t>(m >> 32u);
                if (hi != 0u) {
                    const uint32_t pg = (basePage + (w << 1u) + 1u) & (kGsPageCount - 1u);
                    if (pgEpArr[pg] > refEpoch) {
                        const uint32_t blkBase = pg << 5u;
                        while (hi != 0u) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(hi));
                            if (blkEpArr[blkBase + bit] > refEpoch)
                                return false;
                            hi &= (hi - 1u);
                        }
                    }
                }
                wm &= (wm - 1u);
            }
            checkedCpuEpoch = cpuUploadEpoch;
            return true;
        }
        for (uint32_t w = 0u; w < kGsPageWords; ++w) {
            if (grpEpArr[w] <= refEpoch)
                continue;
            uint64_t m = pageMask[w];
            while (m != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                if (pgEpArr[(w << 6u) + bit] > refEpoch)
                    return false;
                m &= (m - 1ull);
            }
        }
        checkedCpuEpoch = cpuUploadEpoch;
        return true;
    }

    bool PagesFreshForTexture(TexCacheEntry &e) const noexcept
    {
        return PagesFreshForMask(e.key.psm, e.pageMask, e.blkMask, e.decodedEpoch, e.cpuCheckedUploadEpoch);
    }

    uint32_t MaxPageEpoch(const uint64_t mask[kGsPageWords]) const noexcept
    {
        uint32_t best = 0u;
        for (uint32_t w = 0u; w < kGsPageWords; ++w) {
            uint64_t m = mask[w];
            while (m != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                const uint32_t ep = pageEpoch[(w << 6u) + bit];
                if (ep > best)
                    best = ep;
                m &= (m - 1ull);
            }
        }
        return best;
    }

    void BuildRegionPageMask(uint32_t fbp, uint32_t fbw, uint8_t psm, uint32_t height,
                             uint32_t maxPagesLimit, uint64_t outMask[kGsPageWords]) const noexcept
    {
        std::memset(outMask, 0, sizeof(uint64_t) * kGsPageWords);
        const uint32_t pagesPerRow = std::max<uint32_t>(fbw, 1u);
        const bool is16Bit = (psm == GS_PSM_CT16 || psm == GS_PSM_CT16S);
        const uint32_t pageRows = is16Bit ? ((height + 63u) / 64u) : ((height + 31u) / 32u);
        uint32_t totalPages = pagesPerRow * std::max<uint32_t>(pageRows, 1u);
        const uint32_t cap = std::min<uint32_t>(maxPagesLimit, kGsPageCount);
        if (totalPages > cap)
            totalPages = cap;
        if (totalPages == 0u)
            totalPages = 1u;
        for (uint32_t p = 0u; p < totalPages; ++p) {
            const uint32_t page = (fbp + p) & (kGsPageCount - 1u);
            outMask[page >> 6u] |= (1ull << (page & 63u));
        }
    }

    void UpdateColorTargetPageMask(ColorTarget &t) noexcept
    {
        uint32_t maxPagesLimit = kGsPageCount;
        for (const auto &other : colorTargets) {
            if (!other.allocated || other.fbp <= t.fbp)
                continue;
            maxPagesLimit = std::min<uint32_t>(maxPagesLimit, other.fbp - t.fbp);
        }
        for (const auto &d : depthTargets) {
            if (!d.allocated || d.zbp <= t.fbp)
                continue;
            maxPagesLimit = std::min<uint32_t>(maxPagesLimit, d.zbp - t.fbp);
        }
        const uint32_t effH = (t.maskHeight > 0u) ? t.maskHeight : 32u;
        BuildRegionPageMask(t.fbp, t.fbw, t.psm, effH, maxPagesLimit, t.pageMask);
        t.cpuCheckedUploadEpoch = 0u;
    }

    void RebuildAllColorTargetPagesMask() noexcept
    {
        std::memset(allColorTargetPages, 0, sizeof(allColorTargetPages));
        bool any = false;
        for (const auto &t : colorTargets) {
            if (!t.allocated)
                continue;
            any = true;
            for (uint32_t w = 0u; w < kGsPageWords; ++w)
                allColorTargetPages[w] |= t.pageMask[w];
        }
        hasAnyColorTarget = any;
    }

    void RecomputeAllTargetPageMasks() noexcept
    {
        for (auto &t : colorTargets) {
            if (t.allocated)
                UpdateColorTargetPageMask(t);
        }
        RebuildAllColorTargetPagesMask();
    }

    void ObserveTargetHeight(ColorTarget &t, uint32_t rawY1) noexcept
    {
        const uint32_t obsH = (rawY1 <= kTargetHeight)
                                  ? std::max<uint32_t>(rawY1, 32u)
                                  : std::min<uint32_t>(cfg.ps2Height, 448u);
        if (obsH > t.maskHeight) {
            t.maskHeight = obsH;
            UpdateColorTargetPageMask(t);
            RebuildAllColorTargetPagesMask();
        }
    }

    uint32_t MaxColorUploadPageEpoch(const uint64_t mask[kGsPageWords]) const noexcept
    {
        uint32_t best = 0u;
        for (uint32_t w = 0u; w < kGsPageWords; ++w) {
            uint64_t m = mask[w];
            while (m != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                const uint32_t ep = colorUploadPageEpoch[(w << 6u) + bit];
                if (ep > best)
                    best = ep;
                m &= (m - 1ull);
            }
        }
        return best;
    }

    bool IsTargetCpuFresher(ColorTarget &t) const noexcept
    {
        if (lastColorUploadGlobalEpoch <= t.gpuWriteEpoch || t.cpuCheckedUploadEpoch == cpuUploadEpoch)
            return false;
        if (MaxColorUploadPageEpoch(t.pageMask) > t.gpuWriteEpoch)
            return true;
        t.cpuCheckedUploadEpoch = cpuUploadEpoch;
        return false;
    }

    bool DoesTransferOverlapAnyColorTarget(const GSTransferCommand &cmd) const noexcept
    {
        if (__builtin_expect(!hasAnyColorTarget, 0))
            return false;
        const uint32_t rrw = cmd.trxreg.rrw;
        const uint32_t rrh = cmd.trxreg.rrh;
        if (__builtin_expect(rrw == 0u || rrh == 0u, 0))
            return false;

        const uint32_t dbp  = cmd.bitbltbuf.dbp;
        const uint32_t dbw  = std::max<uint32_t>(cmd.bitbltbuf.dbw, 1u);
        const uint8_t  dpsm = cmd.bitbltbuf.dpsm;
        const uint32_t endX = cmd.trxpos.dsax + rrw;
        const uint32_t endY = cmd.trxpos.dsay + rrh;

        const uint32_t startPage = (dbp >> 5u) & (kGsPageCount - 1u);
        uint32_t pagesPerRow = dbw;
        uint32_t xPages      = (endX + 63u) >> 6u;
        uint32_t pageRows    = 1u;
        if (dpsm == GS_PSM_T4) {
            pagesPerRow = std::max<uint32_t>(dbw >> 1u, 1u);
            xPages      = (endX + 127u) >> 7u;
            pageRows    = (endY + 127u) >> 7u;
        } else if (dpsm == GS_PSM_T8) {
            pagesPerRow = std::max<uint32_t>(dbw >> 1u, 1u);
            xPages      = (endX + 127u) >> 7u;
            pageRows    = (endY + 63u) >> 6u;
        } else if (dpsm == GS_PSM_CT16 || dpsm == GS_PSM_CT16S ||
                   dpsm == GS_PSM_Z16  || dpsm == GS_PSM_Z16S) {
            pageRows    = (endY + 63u) >> 6u;
        } else {
            pageRows    = (endY + 31u) >> 5u;
        }
        const uint32_t rowSpan    = std::max<uint32_t>(pagesPerRow, std::max<uint32_t>(xPages, 1u));
        const uint32_t extra      = ((dbp & 31u) != 0u) ? 1u : 0u;
        const uint32_t totalPages = std::min<uint32_t>(
            rowSpan * std::max<uint32_t>(pageRows, 1u) + extra, kGsPageCount);

        // Pass 67: O(1) contiguous-range test against precomputed allColorTargetPages[8] (zero colorTargets scans!).
        uint32_t cur = startPage;
        uint32_t rem = totalPages;
        while (rem > 0u) {
            const uint32_t w   = cur >> 6u;
            const uint32_t bit = cur & 63u;
            const uint32_t take = std::min<uint32_t>(rem, 64u - bit);
            const uint64_t m = (take == 64u) ? ~0ull : (((1ull << take) - 1ull) << bit);
            if ((allColorTargetPages[w] & m) != 0ull)
                return true;
            cur = (cur + take) & (kGsPageCount - 1u);
            rem -= take;
        }
        return false;
    }

    bool HasGpuTargetOverlapSince(const uint64_t mask[kGsPageWords], uint32_t sinceEpoch) const noexcept
    {
        for (const auto &t : colorTargets) {
            if (!t.allocated || !t.hasGpuContent || t.gpuWriteEpoch < sinceEpoch)
                continue;
            for (uint32_t w = 0u; w < kGsPageWords; ++w) {
                if ((t.pageMask[w] & mask[w]) != 0ull)
                    return true;
            }
        }
        return false;
    }

    bool HasFbw1ColorTarget() const noexcept
    {
        for (const auto &t : colorTargets) {
            if (t.allocated && t.fbw == 1u)
                return true;
        }
        return false;
    }

    ColorTarget *FindColorTarget(uint32_t fbp) noexcept
    {
        fbp &= 0x1FFu;
        if (__builtin_expect(lastColorTarget != nullptr && lastColorTarget->allocated && lastColorTarget->fbp == fbp, 1))
            return lastColorTarget;
        for (auto &t : colorTargets) {
            if (t.allocated && t.fbp == fbp) {
                lastColorTarget = &t;
                return &t;
            }
        }
        return nullptr;
    }

    ColorTarget *FindMostRecentGpuColorTarget() noexcept
    {
        ColorTarget *best = nullptr;
        for (auto &t : colorTargets) {
            if (!t.allocated || !t.hasGpuContent)
                continue;
            if (!best || t.lastUseStamp > best->lastUseStamp)
                best = &t;
        }
        return best;
    }

    DepthTarget *FindDepthTarget(uint32_t zbp) noexcept
    {
        zbp &= 0x1FFu;
        if (__builtin_expect(lastDepthTarget != nullptr && lastDepthTarget->allocated && lastDepthTarget->zbp == zbp, 1))
            return lastDepthTarget;
        for (auto &d : depthTargets) {
            if (d.allocated && d.zbp == zbp) {
                lastDepthTarget = &d;
                return &d;
            }
        }
        return nullptr;
    }

    uint32_t CountActiveColorTargets() const noexcept
    {
        uint32_t n = 0u;
        for (const auto &t : colorTargets) {
            if (t.allocated)
                ++n;
        }
        return n;
    }

    [[gnu::always_inline]] ColorTarget *GetOrCreateColorTarget(uint32_t fbp, uint32_t fbw, uint8_t psm)
    {
        fbp &= 0x1FFu;
        const uint32_t effFbw = std::max<uint32_t>(fbw, 1u);
        const uint32_t needW = std::clamp<uint32_t>(effFbw * 64u, 64u, kTargetMaxW);
        if (__builtin_expect(lastColorTarget != nullptr && lastColorTarget->allocated &&
                             lastColorTarget->fbp == fbp && lastColorTarget->width >= needW &&
                             lastColorTarget->fbw == effFbw && lastColorTarget->psm == psm, 1)) {
            lastColorTarget->lastUseStamp = ++rtUseClock;
            return lastColorTarget;
        }
        return ResolveColorTarget(fbp, effFbw, psm, needW);
    }

    [[gnu::noinline]] ColorTarget *ResolveColorTarget(uint32_t fbp, uint32_t effFbw, uint8_t psm,
                                                     uint32_t needW)
    {
        const uint32_t needPitch = (needW * 4u + 127u) & ~127u;

        if (ColorTarget *existing = FindColorTarget(fbp)) {
            if (existing->width < needW) {
                {
                    ScopedExclTimer profGate(g_rsxProfGateNs);
                    rsx_finish(&dev);
                }
                if (existing->vramPtr) {
                    rsxFree(existing->vramPtr);
                    existing->vramPtr = nullptr;
                }
                const uint32_t bytes = kTargetHeight * needPitch;
                void *mem = rsxMemalign(128, bytes);
                if (!mem) {
                    if (lastColorTarget == existing)
                        lastColorTarget = nullptr;
                    existing->allocated = false;
                    existing->hasGpuContent = false;
                    stats.activeColorTargets = CountActiveColorTargets();
                    InvalidateRsxStateCache();
                    return nullptr;
                }
                std::memset(mem, 0, bytes);
                rsxAddressToOffset(mem, &existing->rsxOffset);
                existing->vramPtr         = mem;
                existing->width           = needW;
                existing->height          = kTargetHeight;
                existing->pitch           = needPitch;
                existing->fbw             = effFbw;
                existing->psm             = psm;
                existing->needsTexBarrier = true;
                if (scratchRtSourceFbp == existing->fbp) {
                    scratchRtSourceFbp   = UINT32_MAX;
                    scratchRtSourceEpoch = 0u;
                }
                InvalidateRsxStateCache();
                UpdateColorTargetPageMask(*existing);
            } else if (existing->fbw != effFbw || existing->psm != psm) {
                existing->fbw = effFbw;
                existing->psm = psm;
                UpdateColorTargetPageMask(*existing);
            }
            existing->lastUseStamp = ++rtUseClock;
            return existing;
        }

        ColorTarget *slot = nullptr;
        for (auto &t : colorTargets) {
            if (!t.allocated) {
                slot = &t;
                break;
            }
        }
        if (!slot) {
            // Evict LRU target (preferring not to evict currently bound FBP).
            for (auto &t : colorTargets) {
                if (t.fbp == boundDstFbp)
                    continue;
                if (!slot || t.lastUseStamp < slot->lastUseStamp)
                    slot = &t;
            }
            if (!slot)
                slot = &colorTargets[0];
            {
                ScopedExclTimer profGate(g_rsxProfGateNs);
                rsx_finish(&dev);
            }
            if (slot->vramPtr) {
                rsxFree(slot->vramPtr);
                slot->vramPtr = nullptr;
            }
            if (lastColorTarget == slot)
                lastColorTarget = nullptr;
            if (scratchRtSourceFbp == slot->fbp) {
                scratchRtSourceFbp   = UINT32_MAX;
                scratchRtSourceEpoch = 0u;
            }
            slot->allocated = false;
            slot->hasGpuContent = false;
            InvalidateRsxStateCache();
        }

        const uint32_t bytes = kTargetHeight * needPitch;
        void *mem = rsxMemalign(128, bytes);
        if (!mem) {
            stats.activeColorTargets = CountActiveColorTargets();
            return nullptr;
        }
        std::memset(mem, 0, bytes);
        uint32_t rsxOff = 0u;
        rsxAddressToOffset(mem, &rsxOff);

        *slot = ColorTarget{};
        slot->fbp             = fbp;
        slot->fbw             = effFbw;
        slot->psm             = psm;
        slot->width           = needW;
        slot->height          = kTargetHeight;
        slot->pitch           = needPitch;
        slot->vramPtr         = mem;
        slot->rsxOffset       = rsxOff;
        slot->gpuWriteEpoch   = 0u;
        slot->cpuSyncedEpoch  = 0u;
        slot->maskHeight      = 0u;
        slot->hasGpuContent   = false;
        slot->needsTexBarrier = false;
        slot->lastUseStamp    = ++rtUseClock;
        slot->allocated       = true;

        RecomputeAllTargetPageMasks();
        stats.activeColorTargets = CountActiveColorTargets();
        lastColorTarget = slot;
        return slot;
    }

    [[gnu::always_inline]] DepthTarget *GetOrCreateDepthTarget(uint32_t zbp, uint32_t pairedColorW)
    {
        zbp &= 0x1FFu;
        const uint32_t needW     = std::clamp<uint32_t>(pairedColorW, 64u, kTargetMaxW);
        if (__builtin_expect(lastDepthTarget != nullptr && lastDepthTarget->allocated &&
                             lastDepthTarget->zbp == zbp && lastDepthTarget->width >= needW, 1)) {
            lastDepthTarget->lastUseStamp = ++rtUseClock;
            return lastDepthTarget;
        }
        return ResolveDepthTarget(zbp, needW);
    }

    [[gnu::noinline]] DepthTarget *ResolveDepthTarget(uint32_t zbp, uint32_t needW)
    {
        const uint32_t needPitch = (needW * 4u + 127u) & ~127u;

        if (DepthTarget *existing = FindDepthTarget(zbp)) {
            if (existing->width < needW) {
                // Upgrade cleanly if a wider ColorTarget later pairs with the same zbp (never shrink mid-frame).
                {
                    ScopedExclTimer profGate(g_rsxProfGateNs);
                    rsx_finish(&dev);
                }
                const uint32_t newBytes = kDepthTargetH * needPitch;
                void *mem = rsxMemalign(128, newBytes);
                if (!mem)
                    return nullptr;
                if (existing->vramPtr) {
                    const uint32_t copyRowBytes = existing->width * 4u;
                    const uint32_t padBytes     = needPitch - copyRowBytes;
                    for (uint32_t y = 0u; y < kDepthTargetH; ++y) {
                        uint8_t *dstRow = static_cast<uint8_t *>(mem) + static_cast<size_t>(y) * needPitch;
                        const uint8_t *srcRow = static_cast<const uint8_t *>(existing->vramPtr) +
                                                static_cast<size_t>(y) * existing->pitch;
                        std::memcpy(dstRow, srcRow, copyRowBytes);
                        if (padBytes > 0u)
                            std::memset(dstRow + copyRowBytes, 0, padBytes);
                    }
                    rsxFree(existing->vramPtr);
                } else {
                    std::memset(mem, 0, newBytes);
                }
                rsxAddressToOffset(mem, &existing->rsxOffset);
                existing->vramPtr = mem;
                existing->width   = needW;
                existing->height  = kDepthTargetH;
                existing->pitch   = needPitch;
                InvalidateRsxStateCache();
            }
            existing->lastUseStamp = ++rtUseClock;
            return existing;
        }

        DepthTarget *slot = nullptr;
        for (auto &d : depthTargets) {
            if (!d.allocated) {
                slot = &d;
                break;
            }
        }
        const uint32_t bytes = kDepthTargetH * needPitch;
        if (!slot) {
            for (auto &d : depthTargets) {
                if (d.zbp == boundDstZbp)
                    continue;
                if (!slot || d.lastUseStamp < slot->lastUseStamp)
                    slot = &d;
            }
            if (!slot)
                slot = &depthTargets[0];
            {
                ScopedExclTimer profGate(g_rsxProfGateNs);
                rsx_finish(&dev);
            }
            if (lastDepthTarget == slot)
                lastDepthTarget = nullptr;
            if (slot->vramPtr && slot->pitch != needPitch) {
                rsxFree(slot->vramPtr);
                slot->vramPtr = nullptr;
            } else if (slot->vramPtr) {
                std::memset(slot->vramPtr, 0, bytes);
            }
            InvalidateRsxStateCache();
        }

        if (!slot->vramPtr) {
            void *mem = rsxMemalign(128, bytes);
            if (!mem)
                return nullptr;
            std::memset(mem, 0, bytes);
            uint32_t rsxOff = 0u;
            rsxAddressToOffset(mem, &rsxOff);
            slot->vramPtr   = mem;
            slot->rsxOffset = rsxOff;
        }

        slot->zbp          = zbp;
        slot->width        = needW;
        slot->height       = kDepthTargetH;
        slot->pitch        = needPitch;
        slot->lastUseStamp = ++rtUseClock;
        slot->allocated    = true;

        RecomputeAllTargetPageMasks();
        lastDepthTarget = slot;
        return slot;
    }

    void UnswizzleVramRectToRgbaBytes(uint8_t psm, uint32_t baseBlocks, uint32_t bw,
                                      uint32_t srcX, uint32_t srcY,
                                      uint32_t w, uint32_t h,
                                      uint8_t *dstBase, uint32_t dstPitch,
                                      bool forDisplay) const noexcept
    {
        if (!vram || !dstBase || w == 0u || h == 0u)
            return;
        alignas(128) uint32_t rowBuf[1024];
        const uint32_t effBw   = std::max<uint32_t>(bw, 1u);
        const uint32_t basePage = baseBlocks >> 5u;
        const uint32_t baseBlk  = baseBlocks & 0x1Fu;
        const uint8_t  effPsm   = static_cast<uint8_t>(psm & 0x3Fu);

        switch (effPsm) {
        case GS_PSM_CT32: {
            for (uint32_t y = 0u; y < h; ++y) {
                const uint32_t sy      = (srcY + y) & 0x7FFu;
                const uint32_t pageRow = basePage + (sy >> 5u) * effBw;
                const uint8_t *btRow   = kBlockTable32[(sy >> 3u) & 3u];
                const uint8_t *colRow  = kColumnTable32[sy & 7u];
                const uint32_t colBase = static_cast<uint32_t>(colRow[0]) * 4u;
                uint8_t *dstRowBytes   = dstBase + static_cast<size_t>(y) * dstPitch;

                for (uint32_t chunkX = 0u; chunkX < w; chunkX += 1024u) {
                    const uint32_t chunkW = std::min<uint32_t>(w - chunkX, 1024u);
                    uint32_t lx = 0u;
                    while (lx < chunkW && (((srcX + chunkX + lx) & 7u) != 0u)) {
                        const uint32_t sx = (srcX + chunkX + lx) & 0x7FFu;
                        const uint32_t page = pageRow + (sx >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(sx >> 3u) & 7u];
                        const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                            static_cast<uint32_t>(colRow[sx & 7u]) * 4u) & (kGsVramSize - 4u);
                        std::memcpy(&rowBuf[lx], vram + a, 4u);
                        ++lx;
                    }
                    while (lx + 8u <= chunkW) {
                        const uint32_t sx = (srcX + chunkX + lx) & 0x7FFu;
                        const uint32_t page = pageRow + (sx >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(sx >> 3u) & 7u];
                        const uint32_t a0 = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                             colBase) & (kGsVramSize - 4u);
                        const uint8_t *src = vram + a0;
                        std::memcpy(&rowBuf[lx + 0u], src +  0u, 8u);
                        std::memcpy(&rowBuf[lx + 2u], src + 16u, 8u);
                        std::memcpy(&rowBuf[lx + 4u], src + 32u, 8u);
                        std::memcpy(&rowBuf[lx + 6u], src + 48u, 8u);
                        lx += 8u;
                    }
                    while (lx < chunkW) {
                        const uint32_t sx = (srcX + chunkX + lx) & 0x7FFu;
                        const uint32_t page = pageRow + (sx >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(sx >> 3u) & 7u];
                        const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                            static_cast<uint32_t>(colRow[sx & 7u]) * 4u) & (kGsVramSize - 4u);
                        std::memcpy(&rowBuf[lx], vram + a, 4u);
                        ++lx;
                    }
                    std::memcpy(dstRowBytes + static_cast<size_t>(chunkX) * 4u, rowBuf,
                                static_cast<size_t>(chunkW) * 4u);
                }
            }
            break;
        }
        case GS_PSM_CT24: {
            for (uint32_t y = 0u; y < h; ++y) {
                const uint32_t sy      = (srcY + y) & 0x7FFu;
                const uint32_t pageRow = basePage + (sy >> 5u) * effBw;
                const uint8_t *btRow   = kBlockTable32[(sy >> 3u) & 3u];
                const uint8_t *colRow  = kColumnTable32[sy & 7u];
                const uint32_t colBase = static_cast<uint32_t>(colRow[0]) * 4u;
                uint8_t *dstRowBytes   = dstBase + static_cast<size_t>(y) * dstPitch;

                for (uint32_t chunkX = 0u; chunkX < w; chunkX += 1024u) {
                    const uint32_t chunkW = std::min<uint32_t>(w - chunkX, 1024u);
                    if (forDisplay) {
                        uint32_t lx = 0u;
                        while (lx < chunkW && (((srcX + chunkX + lx) & 7u) != 0u)) {
                            const uint32_t sx = (srcX + chunkX + lx) & 0x7FFu;
                            const uint32_t page = pageRow + (sx >> 6u);
                            const uint32_t blockId = baseBlk + btRow[(sx >> 3u) & 7u];
                            const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                                static_cast<uint32_t>(colRow[sx & 7u]) * 4u) & (kGsVramSize - 4u);
                            std::memcpy(&rowBuf[lx], vram + a, 4u);
                            ++lx;
                        }
                        while (lx + 8u <= chunkW) {
                            const uint32_t sx = (srcX + chunkX + lx) & 0x7FFu;
                            const uint32_t page = pageRow + (sx >> 6u);
                            const uint32_t blockId = baseBlk + btRow[(sx >> 3u) & 7u];
                            const uint32_t a0 = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                                 colBase) & (kGsVramSize - 4u);
                            const uint8_t *src = vram + a0;
                            std::memcpy(&rowBuf[lx + 0u], src +  0u, 8u);
                            std::memcpy(&rowBuf[lx + 2u], src + 16u, 8u);
                            std::memcpy(&rowBuf[lx + 4u], src + 32u, 8u);
                            std::memcpy(&rowBuf[lx + 6u], src + 48u, 8u);
                            lx += 8u;
                        }
                        while (lx < chunkW) {
                            const uint32_t sx = (srcX + chunkX + lx) & 0x7FFu;
                            const uint32_t page = pageRow + (sx >> 6u);
                            const uint32_t blockId = baseBlk + btRow[(sx >> 3u) & 7u];
                            const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                                static_cast<uint32_t>(colRow[sx & 7u]) * 4u) & (kGsVramSize - 4u);
                            std::memcpy(&rowBuf[lx], vram + a, 4u);
                            ++lx;
                        }
                    } else {
                        for (uint32_t lx = 0u; lx < chunkW; ++lx) {
                            const uint32_t sx = (srcX + chunkX + lx) & 0x7FFu;
                            const uint32_t page = pageRow + (sx >> 6u);
                            const uint32_t blockId = baseBlk + btRow[(sx >> 3u) & 7u];
                            const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                                static_cast<uint32_t>(colRow[sx & 7u]) * 4u) & (kGsVramSize - 4u);
                            const uint32_t val = (ps3::le_load_u32_aligned(vram + a) & 0x00FFFFFFu) | 0x80000000u;
                            rowBuf[lx] = rgbaLeToRsxRawBytes(val);
                        }
                    }
                    std::memcpy(dstRowBytes + static_cast<size_t>(chunkX) * 4u, rowBuf,
                                static_cast<size_t>(chunkW) * 4u);
                }
            }
            break;
        }
        case GS_PSM_CT16:
        case GS_PSM_CT16S: {
            const auto &bt = (effPsm == GS_PSM_CT16S) ? kBlockTable16S : kBlockTable16;
            for (uint32_t y = 0u; y < h; ++y) {
                const uint32_t sy      = (srcY + y) & 0x7FFu;
                const uint32_t pageRow = basePage + (sy >> 6u) * effBw;
                const uint8_t *btRow   = bt[(sy >> 3u) & 7u];
                const uint32_t colOff  = ((sy >> 1u) & 3u) * 64u;
                const uint8_t *colRow  = kColumnTable16[sy & 1u];
                uint8_t *dstRowBytes   = dstBase + static_cast<size_t>(y) * dstPitch;

                for (uint32_t chunkX = 0u; chunkX < w; chunkX += 1024u) {
                    const uint32_t chunkW = std::min<uint32_t>(w - chunkX, 1024u);
                    for (uint32_t lx = 0u; lx < chunkW; ++lx) {
                        const uint32_t sx = (srcX + chunkX + lx) & 0x7FFu;
                        const uint32_t page = pageRow + (sx >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(sx >> 4u) & 3u];
                        const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                            colOff + static_cast<uint32_t>(colRow[sx & 15u]) * 2u) &
                                           (kGsVramSize - 2u);
                        const uint16_t raw16 = ps3::le_load_u16_aligned(vram + a);
                        rowBuf[lx] = rgbaLeToRsxRawBytes(rgba5551ToRgba8888DisplayLe(raw16));
                    }
                    std::memcpy(dstRowBytes + static_cast<size_t>(chunkX) * 4u, rowBuf,
                                static_cast<size_t>(chunkW) * 4u);
                }
            }
            break;
        }
        default: {
            for (uint32_t y = 0u; y < h; ++y) {
                const uint32_t sy = (srcY + y) & 0x7FFu;
                uint8_t *dstRowBytes = dstBase + static_cast<size_t>(y) * dstPitch;
                for (uint32_t chunkX = 0u; chunkX < w; chunkX += 1024u) {
                    const uint32_t chunkW = std::min<uint32_t>(w - chunkX, 1024u);
                    for (uint32_t lx = 0u; lx < chunkW; ++lx) {
                        const uint32_t val = ReadVramUnlocked(psm, baseBlocks, effBw,
                                                              (srcX + chunkX + lx) & 0x7FFu, sy);
                        rowBuf[lx] = rgbaLeToRsxRawBytes(val);
                    }
                    std::memcpy(dstRowBytes + static_cast<size_t>(chunkX) * 4u, rowBuf,
                                static_cast<size_t>(chunkW) * 4u);
                }
            }
            break;
        }
        }
    }

    void SyncCpuVramToColorTarget(ColorTarget &rt, DepthTarget &zt)
    {
        if (!vram || !rt.allocated || !zt.allocated || !dispUpload[0])
            return;
        if (__builtin_expect(deferredUploadCount > 0u, 0))
            MaterializeDeferredOverlappingPages(rt.pageMask);

        if (stats.presents >= 1500u && profCpuSyncLogs < 12u) {
            uint32_t bestPage = 0u, bestEp = 0u;
            for (uint32_t w = 0u; w < kGsPageWords; ++w) {
                uint64_t m = rt.pageMask[w];
                while (m != 0ull) {
                    const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                    const uint32_t pg  = (w << 6u) + bit;
                    if (colorUploadPageEpoch[pg] > bestEp) {
                        bestEp = colorUploadPageEpoch[pg];
                        bestPage = pg;
                    }
                    m &= (m - 1ull);
                }
            }
            const PageUploadMeta &pm = pageUploadMeta[bestPage];
            godhand::ps3::ttyLog(
                "[PROF-CPUSYNC #%u] pres=%llu rt(fbp=%u fbw=%u psm=%u %ux%u maskH=%u gpuEp=%u) "
                "hitPage=%u ep=%u up(dbp=%u dbw=%u dpsm=%u %u,%u %ux%u dedup=%u)",
                profCpuSyncLogs, static_cast<unsigned long long>(stats.presents),
                rt.fbp, rt.fbw, rt.psm, rt.width, rt.height, rt.maskHeight, rt.gpuWriteEpoch,
                bestPage, bestEp, pm.dbp, pm.dbw, pm.dpsm, pm.dsax, pm.dsay, pm.rrw, pm.rrh, pm.fromDedup);
            ++profCpuSyncLogs;
        }

        // Pass 67: Round-robin across triple-buffered dispUpload[0..RSX_DISPLAY_BUFFERS-1]
        // (eliminates Stage Clear's double rsx_finish stall per frame!).
        uint32_t syncSlot    = dispUploadSyncCursor;
        if (!dispUpload[syncSlot])
            syncSlot = 0u;
        uint32_t srcTexOff   = dispUploadOff[syncSlot];
        uint32_t srcTexPitch = dispUploadPitch;
        uint32_t srcTexW     = kDispUploadW;
        uint32_t srcTexH     = kDispUploadH;
        bool directFmvBlit   = false;
        if (fmvSlot.active && !fmvSlot.vramMaterialized && pageMasksOverlap(rt.pageMask, fmvSlot.pageMask)) {
            if (rt.psm == GS_PSM_CT32 && (rt.fbp * 32u) == fmvSlot.dbp &&
                rt.fbw == fmvSlot.dbw && rt.width <= kFmvBufW && rt.height <= kFmvBufH) {
                // Direct RSX blit from active linear FMV buffer (ZERO CPU unswizzle!).
                srcTexOff     = fmvSlot.gddrOff[fmvSlot.activeBuf];
                srcTexPitch   = kFmvBufPitch;
                srcTexW       = kFmvBufW;
                srcTexH       = kFmvBufH;
                directFmvBlit = true;
                fmvSlot.boundSinceWrite = true;
                fmvSlot.bufUseSeq[fmvSlot.activeBuf] = dev.vtx_seq + 1u;
            } else {
                MaterializeFmvSlotToVram(true);
            }
        }
        if (!directFmvBlit) {
            if (dispUploadSyncSeq[syncSlot] != 0u &&
                static_cast<int32_t>(rsx_vtx_done_seq() - dispUploadSyncSeq[syncSlot]) < 0) {
                ScopedExclTimer profGate(g_rsxProfGateNs);
                rsx_finish(&dev);
            }

            UnswizzleVramRectToRgbaBytes(rt.psm, rt.fbp * 32u, rt.fbw,
                                         0u, 0u, rt.width, rt.height,
                                         static_cast<uint8_t *>(dispUpload[syncSlot]), dispUploadPitch,
                                         false);
            ppuGddrWriteBarrier();
        }

        rsx_bind_color_depth_target(&dev,
                                    rt.rsxOffset, rt.pitch,
                                    zt.rsxOffset, zt.pitch,
                                    rt.width, rt.height);

        const uint32_t remap = GCM_TEXTURE_REMAP_MODE(
            GCM_TEXTURE_REMAP_ORDER_XYXY,
            GCM_TEXTURE_REMAP_COLOR_B, GCM_TEXTURE_REMAP_COLOR_A,
            GCM_TEXTURE_REMAP_COLOR_R, GCM_TEXTURE_REMAP_COLOR_G,
            GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP,
            GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP);

        const float u1 = static_cast<float>(rt.width) / static_cast<float>(srcTexW);
        const float v1 = static_cast<float>(rt.height) / static_cast<float>(srcTexH);
        rsx_blit_texture_to_current_target_ex(&dev,
                                              srcTexOff, srcTexPitch,
                                              srcTexW, srcTexH, remap,
                                              0.0f, 0.0f, u1, v1, 0, 1);
        texCacheNeedsInvalidate = false;
        if (!directFmvBlit) {
            dispUploadSyncSeq[syncSlot] = dev.vtx_seq + 1u;
            dispUploadSyncCursor = (syncSlot + 1u) % RSX_DISPLAY_BUFFERS;
        }

        rt.cpuSyncedEpoch        = MaxColorUploadPageEpoch(rt.pageMask);
        rt.gpuWriteEpoch         = ++globalEpoch;
        rt.cpuCheckedUploadEpoch = cpuUploadEpoch;
        rt.hasGpuContent         = true;
        rt.needsTexBarrier       = true;
        rt.lastUseStamp          = ++rtUseClock;
        ++stats.cpuVramSyncs;
        InvalidateRsxStateCache();
    }

    void BlitColorTargetToDisplay(const ColorTarget &rt, uint32_t x0, uint32_t y0,
                                  uint32_t cropW, uint32_t cropH,
                                  uint32_t bgRgb, bool clearFirst, int alphaBlend256,
                                  PresentDumpInfo &dumpInfo)
    {
        const uint32_t cx0 = std::min<uint32_t>(x0, rt.width > 0u ? rt.width - 1u : 0u);
        const uint32_t cy0 = std::min<uint32_t>(y0, rt.height > 0u ? rt.height - 1u : 0u);
        const uint32_t cx1 = std::min<uint32_t>(cx0 + std::max<uint32_t>(cropW, 1u), rt.width);
        const uint32_t cy1 = std::min<uint32_t>(cy0 + std::max<uint32_t>(cropH, 1u), rt.height);
        const uint32_t effW = std::max<uint32_t>(cx1 > cx0 ? (cx1 - cx0) : 1u, 1u);
        const uint32_t effH = std::max<uint32_t>(cy1 > cy0 ? (cy1 - cy0) : 1u, 1u);

        const float fW = static_cast<float>(rt.width);
        const float fH = static_cast<float>(rt.height);
        const float u0 = (static_cast<float>(cx0) + ((cx0 > 0u) ? 0.5f : 0.0f)) / fW;
        const float v0 = (static_cast<float>(cy0) + ((cy0 > 0u) ? 0.5f : 0.0f)) / fH;
        const float u1 = (static_cast<float>(cx0 + effW) - ((cx0 + effW < rt.width) ? 0.5f : 0.0f)) / fW;
        const float v1 = (static_cast<float>(cy0 + effH) - ((cy0 + effH < rt.height) ? 0.5f : 0.0f)) / fH;

        const uint32_t remap = GCM_TEXTURE_REMAP_MODE(
            GCM_TEXTURE_REMAP_ORDER_XYXY,
            GCM_TEXTURE_REMAP_COLOR_A, GCM_TEXTURE_REMAP_COLOR_R,
            GCM_TEXTURE_REMAP_COLOR_G, GCM_TEXTURE_REMAP_COLOR_B,
            GCM_TEXTURE_REMAP_TYPE_ONE, GCM_TEXTURE_REMAP_TYPE_REMAP,
            GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP);

        rsx_blit_texture_to_display(&dev, rt.rsxOffset, rt.pitch,
                                    rt.width, rt.height, remap,
                                    u0, v0, u1, v1,
                                    cfg.widescreen16x9 ? 1 : 0, bgRgb,
                                    clearFirst ? 1 : 0, alphaBlend256);

        stats.lastDispFbp    = rt.fbp;
        stats.lastDispW      = effW;
        stats.lastDispH      = effH;
        stats.lastDispSource = 1u;

        dumpInfo.valid  = (rt.vramPtr != nullptr);
        dumpInfo.source = 1u;
        dumpInfo.fbp    = rt.fbp;
        dumpInfo.pixels = static_cast<const uint8_t *>(rt.vramPtr);
        dumpInfo.pitch  = rt.pitch;
        dumpInfo.x0     = cx0;
        dumpInfo.y0     = cy0;
        dumpInfo.width  = effW;
        dumpInfo.height = effH;
    }

    bool BlitCircuitToDisplay(const CrtcCircuit &c, uint32_t bgRgb,
                              bool clearFirst, int alphaBlend256,
                              bool &usedCpuStagingThisPresent,
                              PresentDumpInfo &dumpInfo)
    {
        const uint32_t dispW = std::clamp<uint32_t>(static_cast<uint32_t>(c.dw / c.hdiv), 1u, kDispUploadW);
        const uint32_t dispH = std::clamp<uint32_t>(static_cast<uint32_t>(c.dh / c.vdiv), 1u, kDispUploadH);

        uint64_t dispPages[kGsPageWords]{};
        BuildRegionPageMask(c.fbp, c.fbw, c.psm, c.dby + dispH, kGsPageCount, dispPages);
        const uint32_t cpuEpoch = MaxPageEpoch(dispPages);

        // 1. GPU Render Target path when GPU drew to c.fbp more recently than CPU VRAM uploads.
        if (ColorTarget *rt = FindColorTarget(c.fbp)) {
            if (rt->hasGpuContent && cpuEpoch <= rt->gpuWriteEpoch) {
                BlitColorTargetToDisplay(*rt, c.dbx, c.dby, dispW, dispH,
                                         bgRgb, clearFirst, alphaBlend256, dumpInfo);
                return true;
            }
        }

        // 2. CPU VRAM path (IPU movies & 2D VRAM uploads directly into DISPFB.fbp!).
        if (vram && cpuEpoch > 0u && dispUpload[dev.cur_fb] != nullptr) {
            // Direct RSX blit from LinearFmvSlot if active & exact match; otherwise materialize safely.
            if (fmvSlot.active && !fmvSlot.vramMaterialized && pageMasksOverlap(dispPages, fmvSlot.pageMask)) {
                if (c.psm == GS_PSM_CT32 && (c.fbp * 32u) == fmvSlot.dbp &&
                    c.fbw == fmvSlot.dbw && (c.dbx + dispW) <= kFmvBufW && (c.dby + dispH) <= kFmvBufH) {
                    const uint32_t remap = GCM_TEXTURE_REMAP_MODE(
                        GCM_TEXTURE_REMAP_ORDER_XYXY,
                        GCM_TEXTURE_REMAP_COLOR_B, GCM_TEXTURE_REMAP_COLOR_A,
                        GCM_TEXTURE_REMAP_COLOR_R, GCM_TEXTURE_REMAP_COLOR_G,
                        GCM_TEXTURE_REMAP_TYPE_ONE, GCM_TEXTURE_REMAP_TYPE_REMAP,
                        GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP);
                    const float u0 = static_cast<float>(c.dbx) / static_cast<float>(kFmvBufW);
                    const float v0 = static_cast<float>(c.dby) / static_cast<float>(kFmvBufH);
                    const float u1 = static_cast<float>(c.dbx + dispW) / static_cast<float>(kFmvBufW);
                    const float v1 = static_cast<float>(c.dby + dispH) / static_cast<float>(kFmvBufH);
                    rsx_blit_texture_to_display(&dev, fmvSlot.gddrOff[fmvSlot.activeBuf], kFmvBufPitch,
                                                kFmvBufW, kFmvBufH, remap,
                                                u0, v0, u1, v1,
                                                cfg.widescreen16x9 ? 1 : 0, bgRgb,
                                                clearFirst ? 1 : 0, alphaBlend256);
                    fmvSlot.boundSinceWrite = true;
                    fmvSlot.bufUseSeq[fmvSlot.activeBuf] = dev.vtx_seq + 1u;
                    ++stats.vramBlits;
                    stats.lastDispFbp    = c.fbp;
                    stats.lastDispW      = dispW;
                    stats.lastDispH      = dispH;
                    stats.lastDispSource = 2u;
                    dumpInfo.valid  = true;
                    dumpInfo.source = 2u;
                    dumpInfo.fbp    = c.fbp;
                    dumpInfo.pixels = fmvSlot.xdrMirror.data();
                    dumpInfo.pitch  = kFmvBufPitch;
                    dumpInfo.x0     = c.dbx;
                    dumpInfo.y0     = c.dby;
                    dumpInfo.width  = dispW;
                    dumpInfo.height = dispH;
                    return true;
                }
                MaterializeFmvSlotToVram(true);
            }
            if (__builtin_expect(deferredUploadCount > 0u, 0))
                MaterializeAllDeferredUploads();
            const uint32_t curDispSlot = dev.cur_fb;
            if (usedCpuStagingThisPresent ||
                (dispUploadSyncSeq[curDispSlot] != 0u &&
                 static_cast<int32_t>(rsx_vtx_done_seq() - dispUploadSyncSeq[curDispSlot]) < 0)) {
                // Rare dual-circuit CPU VRAM overlay or sync reuse: retire prior blit before overwriting.
                ScopedExclTimer profGate(g_rsxProfGateNs);
                rsx_finish(&dev);
            }
            const uint32_t slot = dev.cur_fb;
            auto *dstBase = static_cast<uint8_t *>(dispUpload[slot]);
            UnswizzleVramRectToRgbaBytes(c.psm, c.fbp * 32u, c.fbw,
                                         c.dbx, c.dby, dispW, dispH,
                                         dstBase, dispUploadPitch, true);

            // Clamp 1px right/bottom border so linear filtering never bleeds stale staging pixels.
            if (dispW < kDispUploadW) {
                for (uint32_t y = 0u; y < dispH; ++y) {
                    uint8_t *row = dstBase + static_cast<size_t>(y) * dispUploadPitch;
                    std::memcpy(row + static_cast<size_t>(dispW) * 4u,
                                row + static_cast<size_t>(dispW - 1u) * 4u, 4u);
                }
            }
            if (dispH < kDispUploadH) {
                const uint32_t copyCols = std::min<uint32_t>(dispW + 1u, kDispUploadW);
                std::memcpy(dstBase + static_cast<size_t>(dispH) * dispUploadPitch,
                            dstBase + static_cast<size_t>(dispH - 1u) * dispUploadPitch,
                            static_cast<size_t>(copyCols) * 4u);
            }
            ppuGddrWriteBarrier();

            const uint32_t remap = GCM_TEXTURE_REMAP_MODE(
                GCM_TEXTURE_REMAP_ORDER_XYXY,
                GCM_TEXTURE_REMAP_COLOR_B, GCM_TEXTURE_REMAP_COLOR_A,
                GCM_TEXTURE_REMAP_COLOR_R, GCM_TEXTURE_REMAP_COLOR_G,
                GCM_TEXTURE_REMAP_TYPE_ONE, GCM_TEXTURE_REMAP_TYPE_REMAP,
                GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP);

            // Always bind dispUpload at its fixed allocation dimensions (kDispUploadW x kDispUploadH)
            // with cropped UVs to prevent RPCS3 texture-dimension aliasing warnings.
            const float u1 = static_cast<float>(dispW) / static_cast<float>(kDispUploadW);
            const float v1 = static_cast<float>(dispH) / static_cast<float>(kDispUploadH);
            rsx_blit_texture_to_display(&dev, dispUploadOff[slot], dispUploadPitch,
                                        kDispUploadW, kDispUploadH, remap,
                                        0.0f, 0.0f, u1, v1,
                                        cfg.widescreen16x9 ? 1 : 0, bgRgb,
                                        clearFirst ? 1 : 0, alphaBlend256);

            usedCpuStagingThisPresent = true;
            ++stats.vramBlits;
            stats.lastDispFbp    = c.fbp;
            stats.lastDispW      = dispW;
            stats.lastDispH      = dispH;
            stats.lastDispSource = 2u;

            dumpInfo.valid  = true;
            dumpInfo.source = 2u;
            dumpInfo.fbp    = c.fbp;
            dumpInfo.pixels = dstBase;
            dumpInfo.pitch  = dispUploadPitch;
            dumpInfo.x0     = 0u;
            dumpInfo.y0     = 0u;
            dumpInfo.width  = dispW;
            dumpInfo.height = dispH;
            return true;
        }

        return false;
    }

    void DumpFramePpmIfEnabled(const PresentDumpInfo &info)
    {
        if (!dumpDir || dumpsWritten >= 8u || !info.valid || !info.pixels ||
            info.width == 0u || info.height == 0u)
            return;

        static constexpr uint64_t kDumpPresents[8] = {
            30u, 90u, 180u, 300u, 450u, 600u, 750u, 900u
        };
        bool shouldDump = false;
        for (uint64_t p : kDumpPresents) {
            if (stats.presents == p) {
                shouldDump = true;
                break;
            }
        }
        if (!shouldDump)
            return;

        {
            ScopedExclTimer profGate(g_rsxProfGateNs);
            rsx_finish(&dev);
        }

        char path[512];
        std::snprintf(path, sizeof(path), "%s/frame_%llu_fbp%u_src%u.ppm",
                      dumpDir,
                      static_cast<unsigned long long>(stats.presents),
                      static_cast<unsigned>(info.fbp),
                      static_cast<unsigned>(info.source));
        std::FILE *fp = std::fopen(path, "wb");
        if (!fp)
            return;

        std::fprintf(fp, "P6\n%u %u\n255\n", info.width, info.height);
        std::vector<uint8_t> rowRgb(static_cast<size_t>(info.width) * 3u);
        for (uint32_t y = 0u; y < info.height; ++y) {
            const uint8_t *srcRow = info.pixels + static_cast<size_t>(info.y0 + y) * info.pitch +
                                    static_cast<size_t>(info.x0) * 4u;
            if (info.source == 1u) {
                // GPU RT: big-endian A8R8G8B8 bytes [A, R, G, B]
                for (uint32_t x = 0u; x < info.width; ++x) {
                    rowRgb[x * 3u + 0u] = srcRow[x * 4u + 1u];
                    rowRgb[x * 3u + 1u] = srcRow[x * 4u + 2u];
                    rowRgb[x * 3u + 2u] = srcRow[x * 4u + 3u];
                }
            } else {
                // CPU VRAM staging: [R, G, B, A]
                for (uint32_t x = 0u; x < info.width; ++x) {
                    rowRgb[x * 3u + 0u] = srcRow[x * 4u + 0u];
                    rowRgb[x * 3u + 1u] = srcRow[x * 4u + 1u];
                    rowRgb[x * 3u + 2u] = srcRow[x * 4u + 2u];
                }
            }
            std::fwrite(rowRgb.data(), 1u, rowRgb.size(), fp);
        }
        std::fclose(fp);
        ++dumpsWritten;
    }

    // -------------------------------------------------------------------------
    // CLUT decoding (CSM1 + CSM2, 32/24/16/16S)
    // -------------------------------------------------------------------------
    uint32_t LookupClutLe(uint8_t index, const GSTex0Reg &tex0, const GSTexaReg &texa) const noexcept
    {
        const bool sixteenBit = (tex0.cpsm == GS_PSM_CT16 || tex0.cpsm == GS_PSM_CT16S);
        const uint32_t csaMask = sixteenBit ? 0x1Fu : 0x0Fu;
        const uint32_t clutBase = (static_cast<uint32_t>(tex0.csa) & csaMask) << 4u;
        const uint32_t srcIdx = isFourBitIndexed(tex0.psm)
                                    ? (static_cast<uint32_t>(index) & 0x0Fu)
                                    : static_cast<uint32_t>(index);

        uint32_t clutIdx = (clutBase + srcIdx) & (sixteenBit ? 0x1FFu : 0x0FFu);
        if (!sixteenBit && tex0.csm == 0u && isEightBitIndexed(tex0.psm)) {
            const uint32_t block = std::min<uint32_t>((srcIdx & 0xF0u) + clutBase, 240u);
            clutIdx = block + (srcIdx & 0x0Fu);
        }

        switch (tex0.cpsm) {
        case GS_PSM_CT32: {
            const uint32_t raw = static_cast<uint32_t>(clut[clutIdx]) |
                                 (static_cast<uint32_t>(clut[clutIdx + 256u]) << 16u);
            return applyTexaLe(texa, tex0.cpsm, raw);
        }
        case GS_PSM_CT24: {
            const uint32_t raw = static_cast<uint32_t>(clut[clutIdx]) |
                                 (static_cast<uint32_t>(clut[clutIdx + 256u]) << 16u);
            return applyTexaLe(texa, tex0.cpsm, raw & 0x00FFFFFFu);
        }
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
            return applyTexaLe(texa, tex0.cpsm, rgba5551ToRgba8888Le(clut[clutIdx]));
        default:
            return 0xFFFF00FFu;
        }
    }

    uint64_t BuildClutPalette(const GSTex0Reg &tex0, const GSTexaReg &texa,
                              uint32_t *outRsxPalette, uint32_t &outCount,
                              uint8_t *outMinAlpha = nullptr,
                              uint8_t *outAlphaOp = nullptr,
                              uint8_t *outAlphaArg = nullptr) const noexcept
    {
        const uint32_t count = isFourBitIndexed(tex0.psm) ? 16u : 256u;
        outCount = count;
        uint8_t minA = 255u;
        uint8_t a0 = 0u;
        uint8_t a255 = 0u;
        bool allConstA  = (count == 256u);
        bool allBitOrA  = (count == 256u);
        bool allAddSatA = (count == 256u);
        uint8_t alphas[256];
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t le = LookupClutLe(static_cast<uint8_t>(i), tex0, texa);
            const uint8_t  a  = static_cast<uint8_t>(le >> 24u);
            alphas[i] = a;
            if (i == 0u)
                a0 = a;
            if (i == 255u)
                a255 = a;
            if (a < minA)
                minA = a;
            if (allConstA && a != a0)
                allConstA = false;
            if (allBitOrA && a != static_cast<uint8_t>(i | a0))
                allBitOrA = false;
            if (allAddSatA) {
                if (a0 == 0u || a0 >= 128u) {
                    allAddSatA = false;
                } else if (i + a0 <= 255u) {
                    if (a != static_cast<uint8_t>(i + a0))
                        allAddSatA = false;
                } else {
                    if (a != 255u && a != 0u)
                        allAddSatA = false;
                }
            }
            outRsxPalette[i] = rgbaLeToRsxRawBytes(le);
        }
        uint8_t alphaOp = 0u;
        uint8_t alphaArg = 0u;
        if (count == 256u) {
            if (allConstA) {
                alphaOp = 1u;
                alphaArg = a0;
            } else if (allBitOrA) {
                alphaOp = 2u;
                alphaArg = a0;
            } else if (allAddSatA) {
                alphaOp = 3u;
                alphaArg = a0;
            } else {
                bool allBitAndA = true;
                for (uint32_t i = 0u; i < 256u; ++i) {
                    if (alphas[i] != static_cast<uint8_t>(i & a255)) {
                        allBitAndA = false;
                        break;
                    }
                }
                if (allBitAndA) {
                    alphaOp = 4u;
                    alphaArg = a255;
                }
            }
        }
        if (outMinAlpha)
            *outMinAlpha = minA;
        if (outAlphaOp)
            *outAlphaOp = alphaOp;
        if (outAlphaArg)
            *outAlphaArg = alphaArg;
        if (count < 256u)
            std::memset(outRsxPalette + count, 0, (256u - count) * sizeof(uint32_t));
        uint64_t h = fnv1a64(outRsxPalette, count * sizeof(uint32_t));
        h ^= (static_cast<uint64_t>(tex0.cpsm) << 40u) |
             (static_cast<uint64_t>(tex0.csm)  << 32u) |
             (static_cast<uint64_t>(tex0.csa)  << 24u);
        return h;
    }

    void ComputeRawClutHash(const GSTex0Reg &tex0, bool fourBit,
                            uint64_t &outLo, uint64_t &outHi) const noexcept
    {
        const bool sixteenBit = (tex0.cpsm == GS_PSM_CT16 || tex0.cpsm == GS_PSM_CT16S);
        const uint32_t csaMask  = sixteenBit ? 0x1Fu : 0x0Fu;
        const uint32_t clutBase = (static_cast<uint32_t>(tex0.csa) & csaMask) << 4u;

        Hash128State h{};
        if (fourBit) {
            if (sixteenBit) {
                h.feedBytes(&clut[clutBase], 16u * sizeof(uint16_t));
            } else {
                h.feedBytes(&clut[clutBase], 16u * sizeof(uint16_t));
                h.feedBytes(&clut[clutBase + 256u], 16u * sizeof(uint16_t));
            }
        } else {
            if (sixteenBit) {
                if (clutBase <= 256u) {
                    h.feedBytes(&clut[clutBase], 256u * sizeof(uint16_t));
                } else {
                    const uint32_t firstEntries = 512u - clutBase;
                    h.feedBytes(&clut[clutBase], firstEntries * sizeof(uint16_t));
                    h.feedBytes(&clut[0], (256u - firstEntries) * sizeof(uint16_t));
                }
            } else if (tex0.csm == 0u && clutBase > 0u) {
                const uint32_t entries = 256u - clutBase;
                h.feedBytes(&clut[clutBase], entries * sizeof(uint16_t));
                h.feedBytes(&clut[clutBase + 256u], entries * sizeof(uint16_t));
            } else {
                h.feedBytes(&clut[0], 512u * sizeof(uint16_t));
            }
        }
        h.finalize(outLo, outHi);
    }

    CachedClutPal &GetOrBuildClutPalette(const GSTex0Reg &tex0, const GSTexaReg &texa,
                                         uint32_t texaPacked) noexcept
    {
        const bool fourBit = isFourBitIndexed(tex0.psm);
        // O(1) MRU fast path when CLUT contents and parameters are unchanged.
        if (lastClutPal &&
            lastClutPal->valid &&
            lastClutPal->clutVersion == clutVersion &&
            lastClutPal->texaPacked == texaPacked &&
            lastClutPal->cpsm == tex0.cpsm &&
            lastClutPal->csm == tex0.csm &&
            lastClutPal->csa == tex0.csa &&
            lastClutPal->fourBit == fourBit) {
            return *lastClutPal;
        }

        // O(1) LoadClut->ClutPalCache direct fast path (zero ComputeRawClutHash, zero 4-way scan!).
        uint64_t rawLo = 0ull, rawHi = 0ull;
        ClutVramSlot *vramSlot = nullptr;
        if (fastClutHashValid &&
            fastClutHashVer == clutVersion &&
            fastClutCpsm == tex0.cpsm &&
            fastClutCsm == tex0.csm &&
            fastClutCsa == tex0.csa &&
            fastClutFourBit == fourBit) {
            rawLo = fastClutRawLo;
            rawHi = fastClutRawHi;
            if (fastClutVramSlotIdx < clutVramCache.size()) {
                vramSlot = &clutVramCache[fastClutVramSlotIdx];
                if (vramSlot->lastPalIdx < clutPalCache.size() && vramSlot->lastPalTexa == texaPacked) {
                    CachedClutPal &direct = clutPalCache[vramSlot->lastPalIdx];
                    if (direct.valid &&
                        direct.rawHashLo == rawLo &&
                        direct.rawHashHi == rawHi &&
                        direct.texaPacked == texaPacked &&
                        direct.cpsm == tex0.cpsm &&
                        direct.csm == tex0.csm &&
                        direct.csa == tex0.csa &&
                        direct.fourBit == fourBit) {
                        direct.clutVersion = clutVersion;
                        direct.lruStamp    = ++clutPalClock;
                        lastClutPal        = &direct;
                        return direct;
                    }
                }
            }
        } else {
            MaterializePendingClut();
            ComputeRawClutHash(tex0, fourBit, rawLo, rawHi);
        }

        // Content-hashed lookup across 256-entry (64 sets x 4 ways) palette cache so LoadClut
        // cycling across multiple palettes NEVER evicts or rebuilds decoded 256-entry tables!
        const uint32_t setBase = (static_cast<uint32_t>(rawLo) & (kClutPalSets - 1u)) * kClutPalWays;
        CachedClutPal *victim = &clutPalCache[setBase];
        for (uint32_t w = 0u; w < kClutPalWays; ++w) {
            CachedClutPal &slot = clutPalCache[setBase + w];
            if (slot.valid &&
                slot.rawHashLo == rawLo &&
                slot.rawHashHi == rawHi &&
                slot.texaPacked == texaPacked &&
                slot.cpsm == tex0.cpsm &&
                slot.csm == tex0.csm &&
                slot.csa == tex0.csa &&
                slot.fourBit == fourBit) {
                slot.clutVersion = clutVersion;
                slot.lruStamp    = ++clutPalClock;
                lastClutPal      = &slot;
                if (vramSlot) {
                    vramSlot->lastPalIdx  = setBase + w;
                    vramSlot->lastPalTexa = texaPacked;
                }
                return slot;
            }
            if (!slot.valid) {
                victim = &slot;
            } else if (victim->valid && slot.lruStamp < victim->lruStamp) {
                victim = &slot;
            }
        }

        MaterializePendingClut();
        if (victim->valid && victim->atlasRow < kClutAtlasRows && victim->atlasGen == clutAtlasGen) {
            if (clutRowOwnerPal[victim->atlasRow] == static_cast<uint16_t>(victim - clutPalCache.data()))
                clutRowOwnerPal[victim->atlasRow] = UINT16_MAX;
            victim->atlasRow = UINT16_MAX;
            victim->atlasGen = 0u;
        }
        uint32_t palCount = 0u;
        uint8_t  palMinA  = 0u;
        uint8_t  palOp    = 0u;
        uint8_t  palArg   = 0u;
        victim->hash64      = BuildClutPalette(tex0, texa, victim->paletteRsx, palCount, &palMinA, &palOp, &palArg);
        victim->minAlpha    = palMinA;
        victim->alphaOp     = palOp;
        victim->alphaArg    = palArg;
        victim->clutVersion = clutVersion;
        victim->rawHashLo   = rawLo;
        victim->rawHashHi   = rawHi;
        victim->texaPacked  = texaPacked;
        victim->lruStamp    = ++clutPalClock;
        victim->cpsm        = tex0.cpsm;
        victim->csm         = tex0.csm;
        victim->csa         = tex0.csa;
        victim->fourBit     = fourBit;
        victim->atlasRow    = UINT16_MAX;
        victim->atlasGen    = 0u;
        victim->valid       = true;
        lastClutPal         = victim;
        if (vramSlot) {
            vramSlot->lastPalIdx  = static_cast<uint32_t>(victim - clutPalCache.data());
            vramSlot->lastPalTexa = texaPacked;
        }
        return *victim;
    }

    // Deadlock-proof fence wait on RSX_LABEL_VTX_RING: if targetSeq has not yet been emitted
    // into the RSX FIFO (targetSeq > dev.vtx_seq), flush pending draws and emit the label first!
    void WaitForVtxSeqSafe(uint32_t targetSeq) noexcept
    {
        if (targetSeq == 0u || static_cast<int32_t>(rsx_vtx_done_seq() - targetSeq) >= 0)
            return;
        if (static_cast<int32_t>(dev.vtx_seq - targetSeq) < 0) {
            if (hasBatch || deferredCopyActive || pendingT8h.active)
                FlushAllPending();
            dev.vtx_seq = targetSeq;
            rsx_emit_label(&dev, RSX_LABEL_VTX_RING, dev.vtx_seq, 1);
        }
        ScopedExclTimer profGate(g_rsxProfGateNs);
        rsx_vtx_wait_seq(targetSeq);
    }

    // Lazily uploads a decoded CachedClutPal row into the 256x256 GDDR3 CLUT Atlas (GPU-fenced!).
    [[gnu::always_inline]] uint16_t EnsureClutInAtlas(CachedClutPal &cp) noexcept
    {
        if (__builtin_expect(cp.atlasRow < kClutAtlasRows && cp.atlasGen == clutAtlasGen, 1)) {
            clutRowUseSeq[cp.atlasRow] = dev.vtx_seq + 1u;
            return cp.atlasRow;
        }
        return UploadClutToAtlas(cp);
    }

    [[gnu::noinline]] uint16_t UploadClutToAtlas(CachedClutPal &cp) noexcept
    {
        const uint16_t palIdx = static_cast<uint16_t>(&cp - clutPalCache.data());
        const uint32_t doneSeq = rsx_vtx_done_seq();
        uint16_t chosenRow = UINT16_MAX;
        uint32_t bestLru   = UINT32_MAX;
        uint16_t oldestInFlightRow = 0u;
        uint32_t oldestInFlightSeq = UINT32_MAX;

        for (uint32_t step = 0u; step < kClutAtlasRows; ++step) {
            const uint16_t r = static_cast<uint16_t>((clutAtlasCursor + step) & (kClutAtlasRows - 1u));
            const uint16_t owner = clutRowOwnerPal[r];
            if (owner == UINT16_MAX && static_cast<int32_t>(doneSeq - clutRowUseSeq[r]) >= 0) {
                chosenRow = r;
                break;
            }
            if (static_cast<int32_t>(doneSeq - clutRowUseSeq[r]) >= 0) {
                const uint32_t lru = (owner < clutPalCache.size()) ? clutPalCache[owner].lruStamp : 0u;
                if (chosenRow == UINT16_MAX || lru < bestLru) {
                    bestLru   = lru;
                    chosenRow = r;
                }
            } else if (oldestInFlightSeq == UINT32_MAX ||
                       static_cast<int32_t>(clutRowUseSeq[r] - oldestInFlightSeq) < 0) {
                oldestInFlightSeq = clutRowUseSeq[r];
                oldestInFlightRow = r;
            }
        }
        if (__builtin_expect(chosenRow == UINT16_MAX, 0)) {
            WaitForVtxSeqSafe(oldestInFlightSeq);
            chosenRow = oldestInFlightRow;
        }

        const uint16_t oldOwner = clutRowOwnerPal[chosenRow];
        if (oldOwner < clutPalCache.size() &&
            clutPalCache[oldOwner].atlasRow == chosenRow &&
            clutPalCache[oldOwner].atlasGen == clutAtlasGen) {
            clutPalCache[oldOwner].atlasRow = UINT16_MAX;
            clutPalCache[oldOwner].atlasGen = 0u;
        }

        auto *dstRow = static_cast<uint8_t *>(clutAtlasVram) + static_cast<size_t>(chosenRow) * kClutAtlasPitch;
        copyRowToGddr3(dstRow, cp.paletteRsx, kClutAtlasPitch);
        ppuGddrWriteBarrier();
        texCacheNeedsInvalidate = true;

        cp.atlasRow                = chosenRow;
        cp.atlasGen                = clutAtlasGen;
        clutRowOwnerPal[chosenRow] = palIdx;
        clutRowHash[chosenRow]     = cp.hash64;
        clutRowUseSeq[chosenRow]   = dev.vtx_seq + 1u;
        clutAtlasCursor            = (chosenRow + 1u) & (kClutAtlasRows - 1u);
        return chosenRow;
    }

    inline bool IsL1BackingAlive(const TexCacheEntry &e) const noexcept
    {
        if (!e.valid || e.ringGen != dev.tex_ring_gen || e.l2Idx >= contentCache.size())
            return false;
        const ContentTexEntry &l2 = contentCache[e.l2Idx];
        return l2.valid && l2.gen == e.l2Gen && l2.ringGen == dev.tex_ring_gen;
    }

    inline void SyncContentTag(uint32_t idx, const ContentTexEntry &ce) noexcept
    {
        ContentTexTag &t = contentTags[idx];
        t.hashLo   = ce.key.hashLo;
        t.hashHi   = ce.key.hashHi;
        t.clutHash = ce.key.clutHash;
        t.ringGen  = ce.ringGen;
        t.texW     = ce.key.texW;
        t.psm      = static_cast<uint8_t>((ce.key.psm & 0x7Fu) | (ce.key.isB8 ? 0x80u : 0u));
        t.valid    = ce.valid ? 1u : 0u;
    }

    void EvictOldestReadyToBuddy() noexcept
    {
        TexReadySlot *oldest = nullptr;
        for (auto &rs : texReadyPool) {
            if (!rs.valid)
                continue;
            if (!oldest || rs.stamp < oldest->stamp)
                oldest = &rs;
        }
        if (!oldest)
            return;
        const uint32_t blkBytes = TexBuddyAllocator::kMinBytes << oldest->buddyOrder;
        texBuddy.readyBytes = (texBuddy.readyBytes >= blkBytes) ? (texBuddy.readyBytes - blkBytes) : 0u;
        texBuddy.Free(oldest->poolOffset, oldest->buddyOrder);
        oldest->valid = false;
    }

    void DrainTexQuarantine(uint32_t doneSeq) noexcept
    {
        const uint32_t curGen = dev.tex_ring_gen;
        while (texQuarantineHead != texQuarantineTail) {
            const TexQuarantineSlot &q = texQuarantine[texQuarantineHead & (kTexQuarantineCap - 1u)];
            if (q.ringGen != curGen) {
                ++texQuarantineHead;
                continue;
            }
            if (static_cast<int32_t>(doneSeq - q.retireSeq) < 0)
                break;
            ++texQuarantineHead;

            TexReadySlot *dst = nullptr;
            for (auto &rs : texReadyPool) {
                if (!rs.valid || rs.ringGen != curGen) {
                    if (rs.valid && rs.ringGen != curGen)
                        rs.valid = false;
                    dst = &rs;
                    break;
                }
            }
            if (!dst) {
                EvictOldestReadyToBuddy();
                for (auto &rs : texReadyPool) {
                    if (!rs.valid) {
                        dst = &rs;
                        break;
                    }
                }
            }
            if (dst) {
                dst->poolOffset = q.poolOffset;
                dst->pitch      = q.pitch;
                dst->ringGen    = q.ringGen;
                dst->stamp      = ++texReadyClock;
                dst->texW       = q.texW;
                dst->texH       = q.texH;
                dst->buddyOrder = q.buddyOrder;
                dst->bpp        = q.bpp;
                dst->valid      = true;
                texBuddy.readyBytes += (TexBuddyAllocator::kMinBytes << q.buddyOrder);
            } else {
                texBuddy.Free(q.poolOffset, q.buddyOrder);
            }
        }
    }

    void RetireContentEntry(ContentTexEntry &ce, bool freeImmediatelyIfRetired = false) noexcept
    {
        const uint32_t idx = static_cast<uint32_t>(&ce - contentCache.data());
        if (lastResolvedEntry && lastResolvedEntry->l2Idx == idx)
            lastResolvedEntry = nullptr;
        if (ce.valid && ce.ringGen == dev.tex_ring_gen && ce.cpuPtr != nullptr) {
            if (freeImmediatelyIfRetired) {
                texBuddy.Free(ce.poolOffset, ce.buddyOrder);
            } else {
                if ((texQuarantineTail - texQuarantineHead) >= kTexQuarantineCap) {
                    DrainTexQuarantine(rsx_vtx_done_seq());
                    if ((texQuarantineTail - texQuarantineHead) >= kTexQuarantineCap) {
                        const uint32_t oldestSeq =
                            texQuarantine[texQuarantineHead & (kTexQuarantineCap - 1u)].retireSeq;
                        WaitForVtxSeqSafe(oldestSeq);
                        DrainTexQuarantine(rsx_vtx_done_seq());
                    }
                }
                TexQuarantineSlot &q = texQuarantine[texQuarantineTail & (kTexQuarantineCap - 1u)];
                ++texQuarantineTail;
                q.poolOffset = ce.poolOffset;
                q.pitch      = ce.pitch;
                q.ringGen    = ce.ringGen;
                q.retireSeq  = ce.lastUseVtxSeq;
                q.texW       = ce.key.texW;
                q.texH       = ce.key.texH;
                q.buddyOrder = ce.buddyOrder;
                q.bpp        = ce.key.isB8 ? 1u : 4u;
            }
        }
        ce.valid             = false;
        ce.cpuPtr            = nullptr;
        contentTags[idx].valid = 0u;
        if (++ce.gen == 0u)
            ce.gen = 1u;
    }

    bool AllocateTexBlock(uint16_t texW, uint16_t texH, uint8_t bpp, const ContentTexEntry *skipVictim,
                          RsxTexAlloc &out, uint32_t &outPoolOffset, uint8_t &outOrder,
                          bool &outReused) noexcept
    {
        outReused = false;
        if (!dev.tex_pool || texW == 0u || texH == 0u)
            return false;

        const uint32_t pitch   = (static_cast<uint32_t>(texW) * static_cast<uint32_t>(bpp) + 63u) & ~63u;
        const uint32_t rawSize = (pitch * static_cast<uint32_t>(texH) + 127u) & ~127u;
        if (rawSize > TexBuddyAllocator::kMaxBytes || rawSize > texBuddy.totalBytes)
            return false;

        const uint32_t curGen  = dev.tex_ring_gen;
        uint32_t       doneSeq = rsx_vtx_done_seq();
        DrainTexQuarantine(doneSeq);

        auto fillOut = [&](uint32_t poolOff, uint8_t ord) noexcept {
            outPoolOffset  = poolOff;
            outOrder       = ord;
            out.cpu_ptr    = static_cast<uint8_t *>(dev.tex_pool) + poolOff;
            out.rsx_offset = dev.tex_pool_off + poolOff;
            out.pitch      = pitch;
            out.size       = rawSize;
            out.ring_gen   = dev.tex_ring_gen;
        };

        // 1) Prefer exact-(W,H,bpp) GPU-retired block from Ready Pool (zero VkImage aliasing!).
        for (auto &rs : texReadyPool) {
            if (rs.valid && rs.ringGen == curGen && rs.texW == texW && rs.texH == texH && rs.bpp == bpp) {
                const uint32_t blkBytes = TexBuddyAllocator::kMinBytes << rs.buddyOrder;
                texBuddy.readyBytes = (texBuddy.readyBytes >= blkBytes) ? (texBuddy.readyBytes - blkBytes) : 0u;
                fillOut(rs.poolOffset, rs.buddyOrder);
                rs.valid  = false;
                outReused = true;
                return true;
            }
        }

        // 2) O(1) Buddy allocator pop.
        uint32_t poolOff = 0u;
        uint8_t  ord     = 0u;
        if (texBuddy.Alloc(rawSize, poolOff, ord)) {
            fillOut(poolOff, ord);
            return true;
        }

        // 3) Return Ready Pool blocks to Buddy coalescer until allocation succeeds.
        const uint8_t wantOrd = TexBuddyAllocator::sizeToOrder(rawSize);
        for (auto &rs : texReadyPool) {
            if (!rs.valid || rs.ringGen != curGen)
                continue;
            if (rs.buddyOrder >= wantOrd) {
                const uint32_t blkBytes = TexBuddyAllocator::kMinBytes << rs.buddyOrder;
                texBuddy.readyBytes = (texBuddy.readyBytes >= blkBytes) ? (texBuddy.readyBytes - blkBytes) : 0u;
                texBuddy.Free(rs.poolOffset, rs.buddyOrder);
                rs.valid = false;
                if (texBuddy.Alloc(rawSize, poolOff, ord)) {
                    fillOut(poolOff, ord);
                    outReused = true;
                    return true;
                }
            }
        }
        for (auto &rs : texReadyPool) {
            if (!rs.valid || rs.ringGen != curGen)
                continue;
            const uint32_t blkBytes = TexBuddyAllocator::kMinBytes << rs.buddyOrder;
            texBuddy.readyBytes = (texBuddy.readyBytes >= blkBytes) ? (texBuddy.readyBytes - blkBytes) : 0u;
            texBuddy.Free(rs.poolOffset, rs.buddyOrder);
            rs.valid = false;
        }
        if (texBuddy.Alloc(rawSize, poolOff, ord)) {
            fillOut(poolOff, ord);
            outReused = true;
            return true;
        }

        // 4) Compact clock-hand L2 reclamation touching 32B contentTags[] first!
        const uint8_t wantB8Bit = (bpp == 1u) ? 0x80u : 0u;
        constexpr uint32_t kL2Count = kContentCacheSets * kContentCacheWays;
        constexpr uint32_t kL2Mask  = kL2Count - 1u;
        auto tryReclaimRetiredL2 = [&](uint32_t seq) noexcept -> bool {
            // 4a) Fast tag-filtered exact-(W,H,bpp) steal via clock hand (touches contentCache only on match!).
            ContentTexEntry *bestExact = nullptr;
            uint32_t bestExactIdx      = UINT32_MAX;
            uint32_t hand              = l2ReclaimClockHand & kL2Mask;
            for (uint32_t scanned = 0u; scanned < kL2Count; ++scanned) {
                const uint32_t idx = (hand + scanned) & kL2Mask;
                const ContentTexTag &ct = contentTags[idx];
                if (ct.valid == 0u || ct.ringGen != curGen || ct.texW != texW || (ct.psm & 0x80u) != wantB8Bit)
                    continue;
                ContentTexEntry &ce = contentCache[idx];
                if (&ce == skipVictim || !ce.valid || !ce.cpuPtr || ce.key.texH != texH)
                    continue;
                if (static_cast<int32_t>(seq - ce.lastUseVtxSeq) < 0)
                    continue;
                if (!bestExact || ce.lruStamp < bestExact->lruStamp) {
                    bestExact    = &ce;
                    bestExactIdx = idx;
                    if (scanned >= 256u)
                        break;
                }
            }
            if (bestExact) {
                l2ReclaimClockHand = (bestExactIdx + 1u) & kL2Mask;
                if (lastResolvedEntry && lastResolvedEntry->l2Idx == bestExactIdx)
                    lastResolvedEntry = nullptr;
                fillOut(bestExact->poolOffset, bestExact->buddyOrder);
                bestExact->valid                = false;
                bestExact->cpuPtr               = nullptr;
                contentTags[bestExactIdx].valid = 0u;
                if (++bestExact->gen == 0u)
                    bestExact->gen = 1u;
                outReused = true;
                return true;
            }

            // 4b) Clock-hand eviction in compact 256-tag windows (replaces O(64*2048) full scans!).
            for (uint32_t round = 0u; round < 16u; ++round) {
                ContentTexEntry *batch[32];
                uint32_t batchN = 0u;
                const uint32_t winStart = l2ReclaimClockHand & kL2Mask;
                const uint32_t winLen   = (round < 8u) ? 256u : kL2Count;
                for (uint32_t s = 0u; s < winLen; ++s) {
                    const uint32_t idx = (winStart + s) & kL2Mask;
                    const ContentTexTag &ct = contentTags[idx];
                    if (ct.valid == 0u || ct.ringGen != curGen)
                        continue;
                    ContentTexEntry &ce = contentCache[idx];
                    if (&ce == skipVictim || !ce.valid || !ce.cpuPtr)
                        continue;
                    if (static_cast<int32_t>(seq - ce.lastUseVtxSeq) < 0)
                        continue;
                    if (batchN < 32u) {
                        batch[batchN++] = &ce;
                    } else {
                        uint32_t newestPos = 0u;
                        for (uint32_t k = 1u; k < 32u; ++k) {
                            if (batch[k]->lruStamp > batch[newestPos]->lruStamp)
                                newestPos = k;
                        }
                        if (ce.lruStamp < batch[newestPos]->lruStamp)
                            batch[newestPos] = &ce;
                    }
                }
                l2ReclaimClockHand = (winStart + winLen) & kL2Mask;
                if (batchN == 0u) {
                    if (winLen == kL2Count)
                        break;
                    continue;
                }
                for (uint32_t k = 0u; k < batchN; ++k)
                    RetireContentEntry(*batch[k], /*freeImmediatelyIfRetired=*/true);
                if (texBuddy.Alloc(rawSize, poolOff, ord)) {
                    fillOut(poolOff, ord);
                    outReused = true;
                    return true;
                }
            }
            return false;
        };

        if (tryReclaimRetiredL2(doneSeq))
            return true;

        // 5) Absolute last-resort fallback: flush pending draws, retire GPU via RSX_LABEL_VTX_RING,
        //    drain all quarantine + reclaim retired L2 (keeps warm L2 entries alive without full wipe!).
        if (hasBatch || deferredCopyActive) {
            if (profFrameState == 2 && hasBatch) {
                ++profFlushGate;
                profLastSplit = "gate";
            }
            FlushAllPending();
        }
        {
            ScopedExclTimer profGate(g_rsxProfGateNs);
            dev.vtx_seq += 2u;
            rsx_emit_label(&dev, RSX_LABEL_VTX_RING, dev.vtx_seq, 1);
            rsx_wait_label(&dev, RSX_LABEL_VTX_RING, dev.vtx_seq);
        }
        doneSeq = dev.vtx_seq;
        DrainTexQuarantine(doneSeq);
        for (auto &rs : texReadyPool) {
            if (!rs.valid)
                continue;
            const uint32_t blkBytes = TexBuddyAllocator::kMinBytes << rs.buddyOrder;
            texBuddy.readyBytes = (texBuddy.readyBytes >= blkBytes) ? (texBuddy.readyBytes - blkBytes) : 0u;
            texBuddy.Free(rs.poolOffset, rs.buddyOrder);
            rs.valid = false;
        }
        if (texBuddy.Alloc(rawSize, poolOff, ord)) {
            fillOut(poolOff, ord);
            outReused = true;
            return true;
        }
        if (tryReclaimRetiredL2(doneSeq))
            return true;

        // Ultimate emergency full pool reset (should never trigger on >= 32 MiB pool).
        ++dev.tex_ring_gen;
        ++dev.tex_ring_wraps;
        ResetTexCacheAndAllocator();
        if (texBuddy.Alloc(rawSize, poolOff, ord)) {
            fillOut(poolOff, ord);
            outReused = true;
            return true;
        }
        return false;
    }

    template <uint8_t Mode>
    uint64_t ComputePageHash(uint32_t pg, uint32_t &hitCnt, uint32_t &missCnt) const noexcept
    {
        if constexpr (Mode != 0u)
            EnsureSplitChanPage(pg);
        const uint32_t *blkEpArr =
            (Mode == 0u) ? blockEpoch.data() :
            (Mode == 1u) ? blockEpochLow24.data() :
                           blockEpochHighByte.data();
        const uint32_t blkBase = pg << 5u;
        uint64_t blkHashes[32];
#ifdef __ALTIVEC__
        alignas(16) unsigned int folded[32][4];
        uint8_t  missIdx[32];
        uint32_t missN = 0u;
        for (uint32_t b = 0u; b < 32u; ++b) {
            const uint32_t blk   = blkBase + b;
            const uint32_t curEp = blkEpArr[blk];
            if (blockHashEpoch[blk] == curEp && blockHashMode[blk] == Mode) {
                blkHashes[b] = blockHash[blk];
                ++hitCnt;
            } else {
                const __vector unsigned int vFold = hashBlock256FoldVec<Mode>(vram + (blk << 8u));
                vec_st(vFold, 0, &folded[missN][0]);
                missIdx[missN++] = static_cast<uint8_t>(b);
                ++missCnt;
            }
        }
        for (uint32_t m = 0u; m < missN; ++m) {
            const uint32_t b    = missIdx[m];
            const uint32_t blk  = blkBase + b;
            const uint64_t bh   = finishFoldedU32x4(folded[m]);
            blockHash[blk]      = bh;
            blockHashEpoch[blk] = blkEpArr[blk];
            blockHashMode[blk]  = Mode;
            blkHashes[b]        = bh;
        }
#else
        for (uint32_t b = 0u; b < 32u; ++b) {
            const uint32_t blk   = blkBase + b;
            const uint32_t curEp = blkEpArr[blk];
            if (blockHashEpoch[blk] == curEp && blockHashMode[blk] == Mode) {
                blkHashes[b] = blockHash[blk];
                ++hitCnt;
            } else {
                uint64_t bh;
                if constexpr (Mode == 0u)
                    bh = hashBlock256Vec(vram + (blk << 8u));
                else
                    bh = hashBlock256SubVec<Mode>(vram + (blk << 8u));
                blockHash[blk]      = bh;
                blockHashEpoch[blk] = curEp;
                blockHashMode[blk]  = Mode;
                blkHashes[b]        = bh;
                ++missCnt;
            }
        }
#endif
        Hash128State ph{};
        for (uint32_t b = 0u; b < 32u; b += 2u)
            ph.mixWord(blkHashes[b], blkHashes[b + 1u]);
        uint64_t plo = 0ull, phi = 0ull;
        ph.finalize(plo, phi);
        return finishBlockHash128To64(plo, phi);
    }

    template <uint8_t Mode>
    void HashFullPagesGrid(uint32_t basePage, uint32_t pagesPerRow,
                           uint32_t pagesX, uint32_t pagesY,
                           Hash128State &h, PageAndBlockMask &readPages,
                           uint32_t &hitCnt, uint32_t &missCnt) const noexcept
    {
        constexpr uint32_t kBank = (Mode == 0u) ? 0u : ((Mode == 1u) ? 1u : 2u);
        const uint32_t *pgEpArr =
            (Mode == 0u) ? pageEpoch.data() :
            (Mode == 1u) ? pageEpochLow24.data() :
                           pageEpochHighByte.data();
        uint64_t *pgHashArr     = pageHash[kBank].data();
        uint32_t *pgHashEpArr   = pageHashEpoch[kBank].data();
        uint8_t  *pgHashModeArr = pageHashMode[kBank].data();

        // Domain tag keeps page-level reduction strictly disjoint from block-level hashes.
        h.mixSingle(0x5041474548415348ull ^ (static_cast<uint64_t>(Mode) << 56u));

        for (uint32_t py = 0u; py < pagesY; ++py) {
            const uint32_t rowPg = basePage + py * pagesPerRow;
            for (uint32_t px = 0u; px < pagesX; ++px) {
                const uint32_t pg = (rowPg + px) & (kGsPageCount - 1u);
                if constexpr (Mode != 0u)
                    EnsureSplitChanPage(pg);
                readPages.pages[pg >> 6u] |= (1ull << (pg & 63u));
                readPages.blocks.markPageBlocks(pg);
                const uint32_t curPgEp = pgEpArr[pg];
                uint64_t ph;
                if (pgHashEpArr[pg] == curPgEp && pgHashModeArr[pg] == Mode) {
                    ph = pgHashArr[pg];
                    hitCnt += 32u;
                } else {
                    ph = ComputePageHash<Mode>(pg, hitCnt, missCnt);
                    pgHashArr[pg]     = ph;
                    pgHashEpArr[pg]   = curPgEp;
                    pgHashModeArr[pg] = Mode;
                }
                h.mixSingle(ph);
            }
        }
    }

    // Compute a tbp0/tbw-independent 128-bit content hash directly from swizzled PS2 VRAM
    // blocks/pages in deterministic order, while recording exact page & block masks ONCE per block.
    // Full-page-aligned textures use 3-bank pageHash[3][512] (L1D resident!); partial-page block
    // textures use 32-block batched PendingBlockReadBatch (zero Cell PPU stvx->ld LHS stalls!).
    void HashTextureContentAndMarkPages(uint8_t psm, uint32_t tbp, uint32_t tbw,
                                        uint16_t texW, uint16_t texH,
                                        uint64_t &outHashLo, uint64_t &outHashHi,
                                        PageAndBlockMask &readPages) const noexcept
    {
        const uint32_t basePage = tbp >> 5u;
        const uint32_t baseBlk  = tbp & 0x1Fu;
        readPages.blocks.initBase(tbp & ~31u);

        Hash128State h{};
        uint32_t localHits   = 0u;
        uint32_t localMisses = 0u;

        switch (psm) {
        case GS_PSM_CT32: {
            if (baseBlk == 0u && texW >= 64u && texH >= 32u && (texW & 63u) == 0u && (texH & 31u) == 0u) {
                HashFullPagesGrid<0u>(basePage, tbw, texW >> 6u, texH >> 5u, h, readPages, localHits, localMisses);
            } else if (texW >= 8u && texH >= 8u && (texW & 7u) == 0u && (texH & 7u) == 0u) {
                PendingBlockReadBatch<0u> batch{};
                for (uint32_t by = 0u; by < texH; by += 8u) {
                    const uint32_t pageRow = basePage + (by >> 5u) * tbw;
                    const uint8_t *btRow   = kBlockTable32[(by >> 3u) & 3u];
                    for (uint32_t bx = 0u; bx < texW; bx += 8u) {
                        const uint32_t page    = pageRow + (bx >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(bx >> 3u) & 7u];
                        const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                  ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        markPageBit(readPages, blkAddr);
                        batch.push(blkAddr >> 8u, vram, blockEpoch.data(),
                                   blockHash.data(), blockHashEpoch.data(), blockHashMode.data(),
                                   h, localHits, localMisses);
                    }
                }
                batch.flush(blockEpoch.data(), blockHash.data(), blockHashEpoch.data(), blockHashMode.data(), h);
            } else {
                for (uint32_t y = 0u; y < texH; ++y) {
                    const uint32_t pageRow = basePage + (y >> 5u) * tbw;
                    const uint8_t *btRow   = kBlockTable32[(y >> 3u) & 3u];
                    const uint8_t *colRow  = kColumnTable32[y & 7u];
                    uint64_t acc = 0ull;
                    uint32_t cnt = 0u;
                    for (uint32_t x = 0u; x < texW; ++x) {
                        const uint32_t page    = pageRow + (x >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                        const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                            static_cast<uint32_t>(colRow[x & 7u]) * 4u) & (kGsVramSize - 4u);
                        markPageBit(readPages, a);
                        const uint32_t px = ps3::le_load_u32_aligned(vram + a);
                        if ((cnt & 1u) == 0u) {
                            acc = static_cast<uint64_t>(px);
                        } else {
                            h.mixSingle(acc | (static_cast<uint64_t>(px) << 32u));
                        }
                        ++cnt;
                    }
                    if ((cnt & 1u) != 0u)
                        h.mixSingle(acc);
                }
            }
            break;
        }
        case GS_PSM_CT24: {
            if (baseBlk == 0u && texW >= 64u && texH >= 32u && (texW & 63u) == 0u && (texH & 31u) == 0u) {
                HashFullPagesGrid<1u>(basePage, tbw, texW >> 6u, texH >> 5u, h, readPages, localHits, localMisses);
            } else if (texW >= 8u && texH >= 8u && (texW & 7u) == 0u && (texH & 7u) == 0u) {
                PendingBlockReadBatch<1u> batch{};
                for (uint32_t by = 0u; by < texH; by += 8u) {
                    const uint32_t pageRow = basePage + (by >> 5u) * tbw;
                    const uint8_t *btRow   = kBlockTable32[(by >> 3u) & 3u];
                    for (uint32_t bx = 0u; bx < texW; bx += 8u) {
                        const uint32_t page    = pageRow + (bx >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(bx >> 3u) & 7u];
                        const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                  ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        markPageBit(readPages, blkAddr);
                        EnsureSplitChanPage((blkAddr >> 13u) & (kGsPageCount - 1u));
                        batch.push(blkAddr >> 8u, vram, blockEpochLow24.data(),
                                   blockHash.data(), blockHashEpoch.data(), blockHashMode.data(),
                                   h, localHits, localMisses);
                    }
                }
                batch.flush(blockEpochLow24.data(), blockHash.data(), blockHashEpoch.data(), blockHashMode.data(), h);
            } else {
                for (uint32_t y = 0u; y < texH; ++y) {
                    const uint32_t pageRow = basePage + (y >> 5u) * tbw;
                    const uint8_t *btRow   = kBlockTable32[(y >> 3u) & 3u];
                    const uint8_t *colRow  = kColumnTable32[y & 7u];
                    uint64_t acc = 0ull;
                    uint32_t cnt = 0u;
                    for (uint32_t x = 0u; x < texW; ++x) {
                        const uint32_t page    = pageRow + (x >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                        const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                            static_cast<uint32_t>(colRow[x & 7u]) * 4u) & (kGsVramSize - 4u);
                        markPageBit(readPages, a);
                        const uint32_t px = ps3::le_load_u32_aligned(vram + a) & 0x00FFFFFFu;
                        if ((cnt & 1u) == 0u) {
                            acc = static_cast<uint64_t>(px);
                        } else {
                            h.mixSingle(acc | (static_cast<uint64_t>(px) << 32u));
                        }
                        ++cnt;
                    }
                    if ((cnt & 1u) != 0u)
                        h.mixSingle(acc);
                }
            }
            break;
        }
        case GS_PSM_CT16:
        case GS_PSM_CT16S: {
            const auto &bt = (psm == GS_PSM_CT16S) ? kBlockTable16S : kBlockTable16;
            if (baseBlk == 0u && texW >= 64u && texH >= 64u && (texW & 63u) == 0u && (texH & 63u) == 0u) {
                HashFullPagesGrid<0u>(basePage, tbw, texW >> 6u, texH >> 6u, h, readPages, localHits, localMisses);
            } else if (texW >= 16u && texH >= 8u && (texW & 15u) == 0u && (texH & 7u) == 0u) {
                PendingBlockReadBatch<0u> batch{};
                for (uint32_t by = 0u; by < texH; by += 8u) {
                    const uint32_t pageRow = basePage + (by >> 6u) * tbw;
                    const uint8_t *btRow   = bt[(by >> 3u) & 7u];
                    for (uint32_t bx = 0u; bx < texW; bx += 16u) {
                        const uint32_t page    = pageRow + (bx >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(bx >> 4u) & 3u];
                        const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                  ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        markPageBit(readPages, blkAddr);
                        batch.push(blkAddr >> 8u, vram, blockEpoch.data(),
                                   blockHash.data(), blockHashEpoch.data(), blockHashMode.data(),
                                   h, localHits, localMisses);
                    }
                }
                batch.flush(blockEpoch.data(), blockHash.data(), blockHashEpoch.data(), blockHashMode.data(), h);
            } else {
                for (uint32_t y = 0u; y < texH; ++y) {
                    const uint32_t pageRow = basePage + (y >> 6u) * tbw;
                    const uint8_t *btRow   = bt[(y >> 3u) & 7u];
                    const uint32_t colOff  = ((y >> 1u) & 3u) * 64u;
                    const uint8_t *colRow  = kColumnTable16[y & 1u];
                    uint64_t acc = 0ull;
                    uint32_t cnt = 0u;
                    for (uint32_t x = 0u; x < texW; ++x) {
                        const uint32_t page    = pageRow + (x >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(x >> 4u) & 3u];
                        const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                            colOff + static_cast<uint32_t>(colRow[x & 15u]) * 2u) &
                                           (kGsVramSize - 2u);
                        markPageBit(readPages, a);
                        acc |= static_cast<uint64_t>(ps3::le_load_u16_aligned(vram + a)) << ((cnt & 3u) * 16u);
                        if ((++cnt & 3u) == 0u) {
                            h.mixSingle(acc);
                            acc = 0ull;
                        }
                    }
                    if ((cnt & 3u) != 0u)
                        h.mixSingle(acc);
                }
            }
            break;
        }
        case GS_PSM_T8: {
            const uint32_t pagesPerRow = ((tbw >> 1u) != 0u) ? (tbw >> 1u) : 1u;
            if (baseBlk == 0u && texW >= 128u && texH >= 64u && (texW & 127u) == 0u && (texH & 63u) == 0u) {
                HashFullPagesGrid<0u>(basePage, pagesPerRow, texW >> 7u, texH >> 6u, h, readPages, localHits, localMisses);
            } else if (texW >= 16u && texH >= 16u && (texW & 15u) == 0u && (texH & 15u) == 0u) {
                PendingBlockReadBatch<0u> batch{};
                for (uint32_t by = 0u; by < texH; by += 16u) {
                    const uint32_t pageRow = basePage + (by >> 6u) * pagesPerRow;
                    const uint8_t *btRow   = kBlockTable32[(by >> 4u) & 3u];
                    for (uint32_t bx = 0u; bx < texW; bx += 16u) {
                        const uint32_t page    = pageRow + (bx >> 7u);
                        const uint32_t blockId = baseBlk + btRow[(bx >> 4u) & 7u];
                        const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                  ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        markPageBit(readPages, blkAddr);
                        batch.push(blkAddr >> 8u, vram, blockEpoch.data(),
                                   blockHash.data(), blockHashEpoch.data(), blockHashMode.data(),
                                   h, localHits, localMisses);
                    }
                }
                batch.flush(blockEpoch.data(), blockHash.data(), blockHashEpoch.data(), blockHashMode.data(), h);
            } else {
                for (uint32_t y = 0u; y < texH; ++y) {
                    uint64_t acc = 0ull;
                    uint32_t cnt = 0u;
                    for (uint32_t x = 0u; x < texW; ++x) {
                        const uint32_t a = addrPsmT8(tbp, tbw, x, y);
                        markPageBit(readPages, a);
                        acc |= static_cast<uint64_t>(vram[a]) << ((cnt & 7u) * 8u);
                        if ((++cnt & 7u) == 0u) {
                            h.mixSingle(acc);
                            acc = 0ull;
                        }
                    }
                    if ((cnt & 7u) != 0u)
                        h.mixSingle(acc);
                }
            }
            break;
        }
        case GS_PSM_T4: {
            const uint32_t pagesPerRow = ((tbw >> 1u) != 0u) ? (tbw >> 1u) : 1u;
            if (baseBlk == 0u && texW >= 128u && texH >= 128u && (texW & 127u) == 0u && (texH & 127u) == 0u) {
                HashFullPagesGrid<0u>(basePage, pagesPerRow, texW >> 7u, texH >> 7u, h, readPages, localHits, localMisses);
            } else if (texW >= 32u && texH >= 16u && (texW & 31u) == 0u && (texH & 15u) == 0u) {
                PendingBlockReadBatch<0u> batch{};
                for (uint32_t by = 0u; by < texH; by += 16u) {
                    const uint32_t pageRow = basePage + (by >> 7u) * pagesPerRow;
                    const uint8_t *btRow   = kBlockTable16[(by >> 4u) & 7u];
                    for (uint32_t bx = 0u; bx < texW; bx += 32u) {
                        const uint32_t page    = pageRow + (bx >> 7u);
                        const uint32_t blockId = baseBlk + btRow[(bx >> 5u) & 3u];
                        const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                  ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        markPageBit(readPages, blkAddr);
                        batch.push(blkAddr >> 8u, vram, blockEpoch.data(),
                                   blockHash.data(), blockHashEpoch.data(), blockHashMode.data(),
                                   h, localHits, localMisses);
                    }
                }
                batch.flush(blockEpoch.data(), blockHash.data(), blockHashEpoch.data(), blockHashMode.data(), h);
            } else {
                for (uint32_t y = 0u; y < texH; ++y) {
                    uint64_t acc = 0ull;
                    uint32_t cnt = 0u;
                    for (uint32_t x = 0u; x < texW; ++x) {
                        const uint32_t nib = addrPsmT4Nibble(tbp, tbw, x, y);
                        const uint32_t ba  = nib >> 1u;
                        markPageBit(readPages, ba);
                        const uint32_t idx = (static_cast<uint32_t>(vram[ba]) >> ((nib & 1u) * 4u)) & 0x0Fu;
                        acc |= static_cast<uint64_t>(idx) << ((cnt & 15u) * 4u);
                        if ((++cnt & 15u) == 0u) {
                            h.mixSingle(acc);
                            acc = 0ull;
                        }
                    }
                    if ((cnt & 15u) != 0u)
                        h.mixSingle(acc);
                }
            }
            break;
        }
        case GS_PSM_T8H: {
            if (baseBlk == 0u && texW >= 64u && texH >= 32u && (texW & 63u) == 0u && (texH & 31u) == 0u) {
                HashFullPagesGrid<2u>(basePage, tbw, texW >> 6u, texH >> 5u, h, readPages, localHits, localMisses);
            } else if (texW >= 8u && texH >= 8u && (texW & 7u) == 0u && (texH & 7u) == 0u) {
                PendingBlockReadBatch<2u> batch{};
                for (uint32_t by = 0u; by < texH; by += 8u) {
                    const uint32_t pageRow = basePage + (by >> 5u) * tbw;
                    const uint8_t *btRow   = kBlockTable32[(by >> 3u) & 3u];
                    for (uint32_t bx = 0u; bx < texW; bx += 8u) {
                        const uint32_t page    = pageRow + (bx >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(bx >> 3u) & 7u];
                        const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                  ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        markPageBit(readPages, blkAddr);
                        EnsureSplitChanPage((blkAddr >> 13u) & (kGsPageCount - 1u));
                        batch.push(blkAddr >> 8u, vram, blockEpochHighByte.data(),
                                   blockHash.data(), blockHashEpoch.data(), blockHashMode.data(),
                                   h, localHits, localMisses);
                    }
                }
                batch.flush(blockEpochHighByte.data(), blockHash.data(), blockHashEpoch.data(), blockHashMode.data(), h);
            } else {
                for (uint32_t y = 0u; y < texH; ++y) {
                    const uint32_t pageRow = basePage + (y >> 5u) * tbw;
                    const uint8_t *btRow   = kBlockTable32[(y >> 3u) & 3u];
                    const uint8_t *colRow  = kColumnTable32[y & 7u];
                    uint64_t acc = 0ull;
                    uint32_t cnt = 0u;
                    for (uint32_t x = 0u; x < texW; ++x) {
                        const uint32_t page    = pageRow + (x >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                        const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                            static_cast<uint32_t>(colRow[x & 7u]) * 4u) & (kGsVramSize - 4u);
                        markPageBit(readPages, a);
                        acc |= static_cast<uint64_t>(vram[a + 3u]) << ((cnt & 7u) * 8u);
                        if ((++cnt & 7u) == 0u) {
                            h.mixSingle(acc);
                            acc = 0ull;
                        }
                    }
                    if ((cnt & 7u) != 0u)
                        h.mixSingle(acc);
                }
            }
            break;
        }
        case GS_PSM_T4HL:
        case GS_PSM_T4HH: {
            const uint32_t shift = (psm == GS_PSM_T4HH) ? 4u : 0u;
            if (baseBlk == 0u && texW >= 64u && texH >= 32u && (texW & 63u) == 0u && (texH & 31u) == 0u) {
                if (psm == GS_PSM_T4HH)
                    HashFullPagesGrid<4u>(basePage, tbw, texW >> 6u, texH >> 5u, h, readPages, localHits, localMisses);
                else
                    HashFullPagesGrid<3u>(basePage, tbw, texW >> 6u, texH >> 5u, h, readPages, localHits, localMisses);
            } else if (texW >= 8u && texH >= 8u && (texW & 7u) == 0u && (texH & 7u) == 0u) {
                auto runSub = [&]<uint8_t Mode>() noexcept {
                    PendingBlockReadBatch<Mode> batch{};
                    for (uint32_t by = 0u; by < texH; by += 8u) {
                        const uint32_t pageRow = basePage + (by >> 5u) * tbw;
                        const uint8_t *btRow   = kBlockTable32[(by >> 3u) & 3u];
                        for (uint32_t bx = 0u; bx < texW; bx += 8u) {
                            const uint32_t page    = pageRow + (bx >> 6u);
                            const uint32_t blockId = baseBlk + btRow[(bx >> 3u) & 7u];
                            const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                      ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                            markPageBit(readPages, blkAddr);
                            EnsureSplitChanPage((blkAddr >> 13u) & (kGsPageCount - 1u));
                            batch.push(blkAddr >> 8u, vram, blockEpochHighByte.data(),
                                       blockHash.data(), blockHashEpoch.data(), blockHashMode.data(),
                                       h, localHits, localMisses);
                        }
                    }
                    batch.flush(blockEpochHighByte.data(), blockHash.data(), blockHashEpoch.data(), blockHashMode.data(), h);
                };
                if (psm == GS_PSM_T4HH)
                    runSub.template operator()<4u>();
                else
                    runSub.template operator()<3u>();
            } else {
                for (uint32_t y = 0u; y < texH; ++y) {
                    const uint32_t pageRow = basePage + (y >> 5u) * tbw;
                    const uint8_t *btRow   = kBlockTable32[(y >> 3u) & 3u];
                    const uint8_t *colRow  = kColumnTable32[y & 7u];
                    uint64_t acc = 0ull;
                    uint32_t cnt = 0u;
                    for (uint32_t x = 0u; x < texW; ++x) {
                        const uint32_t page    = pageRow + (x >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                        const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                            static_cast<uint32_t>(colRow[x & 7u]) * 4u) & (kGsVramSize - 4u);
                        markPageBit(readPages, a);
                        const uint32_t idx = (static_cast<uint32_t>(vram[a + 3u]) >> shift) & 0x0Fu;
                        acc |= static_cast<uint64_t>(idx) << ((cnt & 15u) * 4u);
                        if ((++cnt & 15u) == 0u) {
                            h.mixSingle(acc);
                            acc = 0ull;
                        }
                    }
                    if ((cnt & 15u) != 0u)
                        h.mixSingle(acc);
                }
            }
            break;
        }
        case GS_PSM_Z32:
        case GS_PSM_Z24: {
            if (baseBlk == 0u && texW >= 64u && texH >= 32u && (texW & 63u) == 0u && (texH & 31u) == 0u) {
                if (psm == GS_PSM_Z24)
                    HashFullPagesGrid<1u>(basePage, tbw, texW >> 6u, texH >> 5u, h, readPages, localHits, localMisses);
                else
                    HashFullPagesGrid<0u>(basePage, tbw, texW >> 6u, texH >> 5u, h, readPages, localHits, localMisses);
            } else if (texW >= 8u && texH >= 8u && (texW & 7u) == 0u && (texH & 7u) == 0u) {
                auto runZ = [&]<uint8_t Mode>(const uint32_t *epArr) noexcept {
                    PendingBlockReadBatch<Mode> batch{};
                    for (uint32_t by = 0u; by < texH; by += 8u) {
                        const uint32_t pageRow = basePage + (by >> 5u) * tbw;
                        const uint8_t *btRow   = kBlockTableZ32[(by >> 3u) & 3u];
                        for (uint32_t bx = 0u; bx < texW; bx += 8u) {
                            const uint32_t page    = pageRow + (bx >> 6u);
                            const uint32_t blockId = baseBlk + btRow[(bx >> 3u) & 7u];
                            const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                      ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                            markPageBit(readPages, blkAddr);
                            if constexpr (Mode != 0u)
                                EnsureSplitChanPage((blkAddr >> 13u) & (kGsPageCount - 1u));
                            batch.push(blkAddr >> 8u, vram, epArr,
                                       blockHash.data(), blockHashEpoch.data(), blockHashMode.data(),
                                       h, localHits, localMisses);
                        }
                    }
                    batch.flush(epArr, blockHash.data(), blockHashEpoch.data(), blockHashMode.data(), h);
                };
                if (psm == GS_PSM_Z24)
                    runZ.template operator()<1u>(blockEpochLow24.data());
                else
                    runZ.template operator()<0u>(blockEpoch.data());
            } else {
                const uint32_t mask = (psm == GS_PSM_Z24) ? 0x00FFFFFFu : 0xFFFFFFFFu;
                for (uint32_t y = 0u; y < texH; ++y) {
                    const uint32_t pageRow = basePage + (y >> 5u) * tbw;
                    const uint8_t *btRow   = kBlockTableZ32[(y >> 3u) & 3u];
                    const uint8_t *colRow  = kColumnTable32[y & 7u];
                    uint64_t acc = 0ull;
                    uint32_t cnt = 0u;
                    for (uint32_t x = 0u; x < texW; ++x) {
                        const uint32_t page    = pageRow + (x >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                        const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                            static_cast<uint32_t>(colRow[x & 7u]) * 4u) & (kGsVramSize - 4u);
                        markPageBit(readPages, a);
                        const uint32_t px = ps3::le_load_u32_aligned(vram + a) & mask;
                        if ((cnt & 1u) == 0u)
                            acc = static_cast<uint64_t>(px);
                        else
                            h.mixSingle(acc | (static_cast<uint64_t>(px) << 32u));
                        ++cnt;
                    }
                    if ((cnt & 1u) != 0u)
                        h.mixSingle(acc);
                }
            }
            break;
        }
        case GS_PSM_Z16:
        case GS_PSM_Z16S: {
            const auto &bt = (psm == GS_PSM_Z16S) ? kBlockTableZ16S : kBlockTableZ16;
            if (baseBlk == 0u && texW >= 64u && texH >= 64u && (texW & 63u) == 0u && (texH & 63u) == 0u) {
                HashFullPagesGrid<0u>(basePage, tbw, texW >> 6u, texH >> 6u, h, readPages, localHits, localMisses);
            } else if (texW >= 16u && texH >= 8u && (texW & 15u) == 0u && (texH & 7u) == 0u) {
                PendingBlockReadBatch<0u> batch{};
                for (uint32_t by = 0u; by < texH; by += 8u) {
                    const uint32_t pageRow = basePage + (by >> 6u) * tbw;
                    const uint8_t *btRow   = bt[(by >> 3u) & 7u];
                    for (uint32_t bx = 0u; bx < texW; bx += 16u) {
                        const uint32_t page    = pageRow + (bx >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(bx >> 4u) & 3u];
                        const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                  ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        markPageBit(readPages, blkAddr);
                        batch.push(blkAddr >> 8u, vram, blockEpoch.data(),
                                   blockHash.data(), blockHashEpoch.data(), blockHashMode.data(),
                                   h, localHits, localMisses);
                    }
                }
                batch.flush(blockEpoch.data(), blockHash.data(), blockHashEpoch.data(), blockHashMode.data(), h);
            } else {
                for (uint32_t y = 0u; y < texH; ++y) {
                    const uint32_t pageRow = basePage + (y >> 6u) * tbw;
                    const uint8_t *btRow   = bt[(y >> 3u) & 7u];
                    const uint32_t colOff  = ((y >> 1u) & 3u) * 64u;
                    const uint8_t *colRow  = kColumnTable16[y & 1u];
                    uint64_t acc = 0ull;
                    uint32_t cnt = 0u;
                    for (uint32_t x = 0u; x < texW; ++x) {
                        const uint32_t page    = pageRow + (x >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(x >> 4u) & 3u];
                        const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                            colOff + static_cast<uint32_t>(colRow[x & 15u]) * 2u) &
                                           (kGsVramSize - 2u);
                        markPageBit(readPages, a);
                        acc |= static_cast<uint64_t>(ps3::le_load_u16_aligned(vram + a)) << ((cnt & 3u) * 16u);
                        if ((++cnt & 3u) == 0u) {
                            h.mixSingle(acc);
                            acc = 0ull;
                        }
                    }
                    if ((cnt & 3u) != 0u)
                        h.mixSingle(acc);
                }
            }
            break;
        }
        default: {
            for (uint32_t y = 0u; y < texH; ++y) {
                uint64_t acc = 0ull;
                uint32_t cnt = 0u;
                for (uint32_t x = 0u; x < texW; ++x) {
                    const uint32_t val = ReadVramUnlocked(psm, tbp, tbw, x, y);
                    if ((cnt & 1u) == 0u) {
                        acc = static_cast<uint64_t>(val);
                    } else {
                        h.mixSingle(acc | (static_cast<uint64_t>(val) << 32u));
                    }
                    ++cnt;
                }
                if ((cnt & 1u) != 0u)
                    h.mixSingle(acc);
            }
            for (uint32_t w = 0u; w < kGsPageWords; ++w)
                readPages.pages[w] = ~0ull;
            readPages.blocks.overflow = true;
            break;
        }
        }

        if (profFrameState == 2) {
            const_cast<Impl *>(this)->profTexBlkHit  += localHits;
            const_cast<Impl *>(this)->profTexBlkMiss += localMisses;
        }
        h.finalize(outHashLo, outHashHi);
    }

    // Populate pageHash[kBank][pg] from freshly swizzled blockHash[] (zero VRAM reads!)
    // and directly seed 512-entry vramHashCache when upload matches exact texture geometry.
    template <uint8_t Mode>
    void PopulateUploadedPageHashes(const PageAndBlockMask &touched, uint32_t newEpoch) noexcept
    {
        constexpr uint32_t kBank = (Mode == 0u) ? 0u : ((Mode == 1u) ? 1u : 2u);
        uint64_t *pgHashArr     = pageHash[kBank].data();
        uint32_t *pgHashEpArr   = pageHashEpoch[kBank].data();
        uint8_t  *pgHashModeArr = pageHashMode[kBank].data();
        const uint32_t *pgEpArr =
            (Mode == 0u) ? pageEpoch.data() :
            (Mode == 1u) ? pageEpochLow24.data() :
                           pageEpochHighByte.data();

        for (uint32_t w = 0u; w < kGsPageWords; ++w) {
            uint64_t m = touched.pages[w];
            while (m != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                const uint32_t pg  = (w << 6u) + bit;
                m &= (m - 1ull);
                if constexpr (Mode != 0u)
                    EnsureSplitChanPage(pg);
                if (pgEpArr[pg] != newEpoch)
                    continue;
                const uint32_t blkBase = pg << 5u;
                bool allFresh = true;
                for (uint32_t b = 0u; b < 32u; ++b) {
                    const uint32_t blk = blkBase + b;
                    if (blockHashEpoch[blk] != newEpoch || blockHashMode[blk] != Mode) {
                        allFresh = false;
                        break;
                    }
                }
                if (!allFresh)
                    continue;
                Hash128State ph{};
                for (uint32_t b = 0u; b < 32u; b += 2u)
                    ph.mixWord(blockHash[blkBase + b], blockHash[blkBase + b + 1u]);
                uint64_t plo = 0ull, phi = 0ull;
                ph.finalize(plo, phi);
                pgHashArr[pg]     = finishBlockHash128To64(plo, phi);
                pgHashEpArr[pg]   = newEpoch;
                pgHashModeArr[pg] = Mode;
            }
        }
    }

    bool PropagateUploadToVramHashCache(uint8_t dpsm, uint32_t dbp, uint32_t dbw,
                                        uint16_t rrw, uint16_t rrh, uint32_t newEpoch,
                                        uint64_t *outHashLo = nullptr,
                                        uint64_t *outHashHi = nullptr) noexcept
    {
        if (rrw == 0u || rrh == 0u || rrw > 1024u || rrh > 1024u)
            return false;
        if (!isPowerOfTwo(rrw) || !isPowerOfTwo(rrh))
            return false;
        if (dpsm == GS_PSM_CT32 &&
            (static_cast<uint32_t>(rrw) * static_cast<uint32_t>(rrh)) >= 262144u) {
            // Skip pre-hashing streaming full-color FMV frames so ResolveTexture bypasses hashing cleanly.
            return false;
        }
        const VramHashKey vhKey{dbp, static_cast<uint16_t>(dbw), rrw, rrh, dpsm, 0u};
        const uint32_t vhMix = (dbp * 2654435761u) ^
                               (static_cast<uint32_t>(rrw) * 40503u) ^
                               (static_cast<uint32_t>(rrh) * 12289u) ^
                               (static_cast<uint32_t>(dpsm) * 251u) ^
                               (dbw * 65521u);
        const uint32_t vhBase = (((vhMix >> 16u) ^ vhMix) & (kVramHashSets - 1u)) * kVramHashWays;
        VramHashEntry *vhVictim = &vramHashCache[vhBase];
        bool sameKey = false;
        for (uint32_t w = 0u; w < kVramHashWays; ++w) {
            VramHashEntry &e = vramHashCache[vhBase + w];
            if (e.valid && e.key == vhKey) {
                vhVictim = &e;
                sameKey  = true;
                break;
            }
            if (!e.valid) {
                vhVictim = &e;
            } else if (vhVictim->valid && e.lruStamp < vhVictim->lruStamp) {
                vhVictim = &e;
            }
        }
        // Pure L1D reduction directly into vhVictim->readPages (ZERO stack copy, ZERO VRAM re-reads!).
        uint64_t hashLo = 0ull, hashHi = 0ull;
        vhVictim->readPages.clear();
        HashTextureContentAndMarkPages(dpsm, dbp, dbw, rrw, rrh, hashLo, hashHi, vhVictim->readPages);
        if (!sameKey)
            vhVictim->key = vhKey;
        vhVictim->hashLo                = hashLo;
        vhVictim->hashHi                = hashHi;
        vhVictim->hashedEpoch           = newEpoch;
        vhVictim->cpuCheckedUploadEpoch = cpuUploadEpoch;
        vhVictim->lruStamp              = ++vramHashClock;
        if (!sameKey)
            vhVictim->streamMissStreak = 0u;
        vhVictim->valid                 = true;
        if (outHashLo)
            *outHashLo = hashLo;
        if (outHashHi)
            *outHashHi = hashHi;
        return true;
    }

    void SeedVramHashCacheEntry(uint8_t psm, uint32_t tbp, uint16_t tbw,
                                uint16_t texW, uint16_t texH,
                                uint64_t hashLo, uint64_t hashHi,
                                const PageAndBlockMask &readPages,
                                uint32_t newEpoch,
                                uint32_t hintL2Idx = UINT32_MAX,
                                uint32_t hintL2Gen = 0u) noexcept
    {
        const VramHashKey vhKey{tbp, tbw, texW, texH, psm, 0u};
        const uint32_t vhMix = (tbp * 2654435761u) ^
                               (static_cast<uint32_t>(texW) * 40503u) ^
                               (static_cast<uint32_t>(texH) * 12289u) ^
                               (static_cast<uint32_t>(psm) * 251u) ^
                               (static_cast<uint32_t>(tbw) * 65521u);
        const uint32_t vhBase = (((vhMix >> 16u) ^ vhMix) & (kVramHashSets - 1u)) * kVramHashWays;
        VramHashEntry *vhVictim = &vramHashCache[vhBase];
        bool sameKey = false;
        for (uint32_t w = 0u; w < kVramHashWays; ++w) {
            VramHashEntry &e = vramHashCache[vhBase + w];
            if (e.valid && e.key == vhKey) {
                vhVictim = &e;
                sameKey  = true;
                break;
            }
            if (!e.valid) {
                vhVictim = &e;
            } else if (vhVictim->valid && e.lruStamp < vhVictim->lruStamp) {
                vhVictim = &e;
            }
        }
        if (!sameKey)
            vhVictim->key = vhKey;
        vhVictim->hashLo                = hashLo;
        vhVictim->hashHi                = hashHi;
        // Read page/block footprint is a pure deterministic function of (psm, tbp, tbw, texW, texH);
        // skip the 328-byte copy whenever sameKey already holds the exact mask!
        if (!sameKey ||
            vhVictim->readPages.blocks.baseBlock != readPages.blocks.baseBlock ||
            vhVictim->readPages.blocks.wordMask  != readPages.blocks.wordMask)
        {
            vhVictim->readPages = readPages;
        }
        vhVictim->hashedEpoch           = newEpoch;
        vhVictim->cpuCheckedUploadEpoch = cpuUploadEpoch;
        vhVictim->lruStamp              = ++vramHashClock;
        vhVictim->cachedL2Idx           = hintL2Idx;
        vhVictim->cachedL2Gen           = hintL2Gen;
        vhVictim->fromSrcTexSeed        = true;
        if (!sameKey)
            vhVictim->streamMissStreak = 0u;
        vhVictim->valid                 = true;
    }

    // Pass 56: Pre-seed/refresh L1 texCache directly when SrcTexHashCache hits ANY live
    // L2 texture (including paletted T8/T4 with l2.key.clutHash & texaPacked!), eliminating
    // ~95% of redundant L1->vramHash->L2 probes (~180-200/frame in 2P split-screen)!
    void SeedL1TexCacheFromSrcTex(const SrcTexHashSlot &sc, uint32_t newEpoch) noexcept
    {
        if (sc.cachedL2Idx >= contentCache.size() || sc.consumedTbw == 0u)
            return;
        ContentTexEntry &l2 = contentCache[sc.cachedL2Idx];
        const uint32_t curRingGen = dev.tex_ring_gen;
        if (__builtin_expect(!l2.valid || l2.gen != sc.cachedL2Gen || l2.ringGen != curRingGen ||
                             l2.key.texW != sc.consumedTexW || l2.key.texH != sc.consumedTexH ||
                             l2.key.psm != sc.consumedPsm, 0))
        {
            return;
        }
        const uint64_t l2ClutHash   = l2.key.clutHash;
        const uint32_t l2TexaPacked = l2.key.texaPacked;
        const uint8_t  keyIsB8      = l2.key.isB8;
        const uint8_t  tagPsm       = static_cast<uint8_t>((sc.consumedPsm & 0x7Fu) | (keyIsB8 ? 0x80u : 0u));
        const uint32_t clutMix      = static_cast<uint32_t>(l2ClutHash ^ (l2ClutHash >> 32u));
        const uint32_t setHash      = (sc.dbp * 2654435761u) ^
                                      (clutMix * 2246822519u) ^
                                      (static_cast<uint32_t>(sc.consumedTexW) * 40503u) ^
                                      (static_cast<uint32_t>(sc.consumedTexH) * 12289u) ^
                                      (static_cast<uint32_t>(tagPsm)          * 251u) ^
                                      (static_cast<uint32_t>(sc.consumedTbw)  * 65521u);
        const uint32_t setIdx    = ((setHash >> 16u) ^ setHash) & (kTexCacheSets - 1u);
        const uint32_t setOffset = setIdx * kTexCacheWays;
        TexCacheTag   *tagBase   = &texCacheTags[setOffset];
        TexCacheEntry *setBase   = &texCache[setOffset];

        uint32_t victimWay    = 0u;
        bool     sameKey      = false;
        bool     haveEmptyWay = false;
        for (uint32_t w = 0u; w < kTexCacheWays; ++w) {
            const TexCacheTag &t = tagBase[w];
            if (t.valid == 0u) {
                if (!haveEmptyWay) {
                    victimWay    = w;
                    haveEmptyWay = true;
                }
                continue;
            }
            if (t.tbp0 == sc.dbp && t.tbw == sc.consumedTbw &&
                t.texW == sc.consumedTexW && t.texH == sc.consumedTexH &&
                t.psm == tagPsm && t.clutHash == l2ClutHash && t.texaPacked == l2TexaPacked)
            {
                victimWay = w;
                sameKey   = true;
                break;
            }
        }
        if (!sameKey && !haveEmptyWay) {
            uint32_t bestLru = UINT32_MAX;
            for (uint32_t w = 0u; w < kTexCacheWays; ++w) {
                const TexCacheEntry &e = setBase[w];
                if (!IsL1BackingAlive(e)) {
                    victimWay = w;
                    break;
                }
                if (e.lruStamp < bestLru) {
                    bestLru   = e.lruStamp;
                    victimWay = w;
                }
            }
        }
        TexCacheEntry &e = setBase[victimWay];
        if (lastResolvedEntry == &e)
            lastResolvedEntry = nullptr;
        const uint32_t stamp = ++texLruClock;
        l2.lruStamp      = stamp;
        l2.lastUseVtxSeq = dev.vtx_seq + 2u;

        // The compact tag was compared in full above. A live binding to the
        // same L2 generation needs only its usage and freshness stamps.
        e.decodedEpoch          = newEpoch;
        e.cpuCheckedUploadEpoch = cpuUploadEpoch;
        e.lruStamp              = stamp;
        if (sameKey && e.valid && e.l2Idx == sc.cachedL2Idx && e.l2Gen == l2.gen &&
            e.ringGen == curRingGen &&
            e.blkMask.baseBlock == sc.consumedReadPages.blocks.baseBlock &&
            e.blkMask.wordMask == sc.consumedReadPages.blocks.wordMask)
            return;

        e.key.tbp0              = sc.dbp;
        e.key.tbw               = sc.consumedTbw;
        e.key.texW              = sc.consumedTexW;
        e.key.texH              = sc.consumedTexH;
        e.key.psm               = sc.consumedPsm;
        e.key.isB8              = keyIsB8;
        e.key.texaPacked        = l2TexaPacked;
        e.key.clutHash          = l2ClutHash;
        e.l2Idx                 = sc.cachedL2Idx;
        e.l2Gen                 = l2.gen;
        e.rsxOffset             = l2.rsxOffset;
        e.pitch                 = l2.pitch;
        e.ringGen               = curRingGen;
        if (!sameKey ||
            e.blkMask.baseBlock != sc.consumedReadPages.blocks.baseBlock ||
            e.blkMask.wordMask  != sc.consumedReadPages.blocks.wordMask)
        {
            std::memcpy(e.pageMask, sc.consumedReadPages.pages, sizeof(e.pageMask));
            e.blkMask = sc.consumedReadPages.blocks;
        }
        e.allOpaqueAlpha        = l2.allOpaqueAlpha;
        e.valid                 = true;

        TexCacheTag &t = tagBase[victimWay];
        t.clutHash   = l2ClutHash;
        t.tbp0       = sc.dbp;
        t.texaPacked = l2TexaPacked;
        t.l2Idx      = sc.cachedL2Idx;
        t.ringGen    = curRingGen;
        t.tbw        = sc.consumedTbw;
        t.texW       = sc.consumedTexW;
        t.texH       = sc.consumedTexH;
        t.psm        = tagPsm;
        t.valid      = 1u;
    }

    bool HasL2ContentHash(uint64_t hashLo, uint64_t hashHi, uint16_t texW, uint8_t psm,
                          uint32_t *ioHintIdx = nullptr, uint32_t *ioHintGen = nullptr) const noexcept
    {
        const uint32_t curRingGen = dev.tex_ring_gen;
        const uint8_t psmClean    = psm & 0x7Fu;
        if (ioHintIdx && ioHintGen && *ioHintIdx < contentCache.size()) {
            const uint32_t hi = *ioHintIdx;
            // The generation is in the owning entry. Read its key here too,
            // reserving the parallel tag array for the associative scan.
            const ContentTexEntry &e = contentCache[hi];
            if (__builtin_expect(e.valid && e.ringGen == curRingGen && e.gen == *ioHintGen &&
                                 e.key.hashLo == hashLo && e.key.hashHi == hashHi &&
                                 e.key.texW == texW && (e.key.psm & 0x7Fu) == psmClean, 1))
            {
                return true;
            }
        }
        const uint32_t l2SetBase  = (static_cast<uint32_t>(hashLo) & (kContentCacheSets - 1u)) * kContentCacheWays;
        const ContentTexTag *base = &contentTags[l2SetBase];
        for (uint32_t w = 0u; w < kContentCacheWays; ++w) {
            const ContentTexTag &ct = base[w];
            if (ct.valid != 0u && ct.ringGen == curRingGen &&
                ct.hashLo == hashLo && ct.hashHi == hashHi &&
                ct.texW == texW && (ct.psm & 0x7Fu) == psmClean) {
                if (ioHintIdx && ioHintGen) {
                    const uint32_t idx = l2SetBase + w;
                    *ioHintIdx = idx;
                    *ioHintGen = contentCache[idx].gen;
                }
                return true;
            }
        }
        return false;
    }

    bool AllReadBlocksAtEpoch(const BlockMask &bm, uint32_t targetEpoch) const noexcept
    {
        if (!bm.isExact())
            return false;
        const uint32_t base = static_cast<uint32_t>(bm.baseBlock);
        uint32_t wm = bm.wordMask;
        while (wm != 0u) {
            const uint32_t w = static_cast<uint32_t>(__builtin_ctz(wm));
            uint64_t m = bm.bits[w];
            while (m != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                const uint32_t blk = (base + (w << 6u) + bit) & (kGsBlockCount - 1u);
                if (blockEpoch[blk] != targetEpoch)
                    return false;
                m &= (m - 1ull);
            }
            wm &= (wm - 1u);
        }
        return true;
    }

    // -------------------------------------------------------------------------
    // Two-Level Texture Cache Lookup & Decode -> Linear GDDR3
    //   - Direct Linear FMV Bypass (streaming CT32 -> 0 unswizzle, 0 hash, 0 alloc!)
    //   - Native RSX B8 (1 B/texel) + 256x256 GDDR3 CLUT Atlas for T8/T8H/T4
    //   - A8R8G8B8 (4 B/texel) for CT32/CT24/CT16/T4HL/T4HH & bilinear+REGION_REPEAT
    //   L1: 512x8 VRAM address cache -> points to L2 via (l2Idx, l2Gen)
    //   L2: 256x8 content-hashed GDDR3 cache -> owns GDDR3 buddy slots!
    // -------------------------------------------------------------------------
    const TexCacheEntry *ResolveTexture(const GSDrawState &state, uint16_t texW, uint16_t texH,
                                        bool wantB8 = false, uint16_t *outClutRow = nullptr,
                                        bool *outAllOpaque = nullptr)
    {
        ScopedExclTimer profRes(g_rsxProfResNs);

        const bool profResOn = (profFrameState == 2);
        const uint64_t tRes0 = profResOn ? ps3::vsync::fastTicks() : 0ull;

        const GSTex0Reg &tex0 = state.context.tex0;
        const uint32_t tbp = tex0.tbp0;
        const uint32_t tbw = (tex0.tbw != 0u) ? static_cast<uint32_t>(tex0.tbw) : 1u;

        // 0) Direct Linear FMV Bypass O(1) hit: bind active double-buffered GDDR3 slot directly!
        if (__builtin_expect(fmvSlot.active && !fmvSlot.vramMaterialized, 0)) {
            if (tex0.psm == GS_PSM_CT32 && tbp == fmvSlot.dbp && tbw == fmvSlot.dbw &&
                texW <= kFmvBufW && texH <= kFmvBufH &&
                MaxPageEpoch(fmvSlot.pageMask) == fmvSlot.writeEpoch) {
                fmvSlot.boundSinceWrite = true;
                fmvSlot.bufUseSeq[fmvSlot.activeBuf] = dev.vtx_seq + 1u;
                fmvSlot.texEntry.rsxOffset = fmvSlot.gddrOff[fmvSlot.activeBuf];
                fmvSlot.texEntry.pitch     = kFmvBufPitch;
                fmvSlot.texEntry.ringGen   = dev.tex_ring_gen;
                fmvSlot.texEntry.valid     = true;
                if (outAllOpaque)
                    *outAllOpaque = false;
                ++stats.texCacheHits;
                if (profResOn) {
                    profResFastNs += ps3::vsync::fastTicks() - tRes0;
                    ++profResFastCnt;
                }
                return &fmvSlot.texEntry;
            }
            // Different texture sampling pages overlapping unmaterialized FMV -> materialize safely!
            uint64_t checkPages[kGsPageWords]{};
            BuildRegionPageMask(tbp >> 5u, tbw, tex0.psm, texH, kGsPageCount, checkPages);
            if (pageMasksOverlap(checkPages, fmvSlot.pageMask))
                MaterializeFmvSlotToVram(true);
        }

        const bool indexed = isEightBitIndexed(tex0.psm) || isFourBitIndexed(tex0.psm);
        const bool useB8   = wantB8 && enableB8Pal && clutAtlasVram != nullptr &&
                             (tex0.psm == GS_PSM_T8 || tex0.psm == GS_PSM_T8H || tex0.psm == GS_PSM_T4);
        const bool usesTexa = (!indexed && tex0.psm != GS_PSM_CT32) ||
                              (indexed && tex0.cpsm != GS_PSM_CT32);
        const uint32_t texaPacked = usesTexa
            ? (static_cast<uint32_t>(state.texa.ta0) |
               (static_cast<uint32_t>(state.texa.ta1) << 8u) |
               (state.texa.aem ? (1u << 16u) : 0u))
            : 0u;

        // In B8 mode, resolve CLUT Atlas row independently so texture L1/L2 is 100% CLUT-independent!
        bool b8AllOpaque = false;
        if (useB8) {
            CachedClutPal &cp = GetOrBuildClutPalette(tex0, state.texa, texaPacked);
            const uint16_t row = EnsureClutInAtlas(cp);
            b8AllOpaque = (cp.minAlpha >= 0x80u);
            if (outClutRow)
                *outClutRow = row;
        } else if (outClutRow) {
            *outClutRow = 0u;
        }

        // O(1) fast path for consecutive triangles/strips in the same material.
        // In B8 mode, survives CLUT / CSA / TEXA changes on the exact same index texture!
        if (lastResolvedEntry &&
            lastResolvedRingGen == dev.tex_ring_gen &&
            lastResolvedTbp0 == tbp &&
            lastResolvedTbw == tex0.tbw &&
            lastResolvedPsm == tex0.psm &&
            lastResolvedIsB8 == (useB8 ? 1u : 0u) &&
            lastResolvedTexW == texW &&
            lastResolvedTexH == texH &&
            (useB8 || (lastResolvedTexa == texaPacked &&
                       (!indexed || (lastResolvedClutVer == clutVersion &&
                                     lastResolvedCpsm == tex0.cpsm &&
                                     lastResolvedCsm == tex0.csm &&
                                     lastResolvedCsa == tex0.csa)))) &&
            IsL1BackingAlive(*lastResolvedEntry) &&
            (lastResolvedCpuEpoch == cpuUploadEpoch || PagesFreshForTexture(*lastResolvedEntry))) {
            lastResolvedCpuEpoch = cpuUploadEpoch;
            contentCache[lastResolvedEntry->l2Idx].lastUseVtxSeq = dev.vtx_seq + 2u;
            if (outAllOpaque)
                *outAllOpaque = useB8 ? b8AllOpaque : lastResolvedEntry->allOpaqueAlpha;
            ++stats.texCacheHits;
            if (profResOn) {
                profResFastNs += ps3::vsync::fastTicks() - tRes0;
                ++profResFastCnt;
            }
            return lastResolvedEntry;
        }

        const uint64_t tClut0 = profResOn ? ps3::vsync::fastTicks() : 0ull;
        const uint32_t *paletteRsx = nullptr;
        uint64_t clutHash = 0ull;
        bool palAllOpaque = false;
        if (indexed && !useB8) {
            const CachedClutPal &cp = GetOrBuildClutPalette(tex0, state.texa, texaPacked);
            paletteRsx   = cp.paletteRsx;
            clutHash     = cp.hash64;
            palAllOpaque = (cp.minAlpha >= 0x80u);
        }
        const uint64_t tL10 = profResOn ? ps3::vsync::fastTicks() : 0ull;
        if (profResOn) {
            profResClutNs += tL10 - tClut0;
            ++profResClutCnt;
        }

        const uint32_t keyTexa = (!indexed && tex0.psm != GS_PSM_CT32) ? texaPacked : 0u;
        const uint8_t  keyIsB8 = useB8 ? 1u : 0u;
        const uint8_t  tagPsm  = static_cast<uint8_t>((tex0.psm & 0x7Fu) | (useB8 ? 0x80u : 0u));

        TexCacheKey key{};
        key.tbp0       = tbp;
        key.tbw        = tex0.tbw;
        key.texW       = texW;
        key.texH       = texH;
        key.psm        = tex0.psm;
        key.isB8       = keyIsB8;
        key.texaPacked = keyTexa;
        key.clutHash   = clutHash;

        // Hash L1 set index INCLUDING clutHash across 512 sets (4,096 entries) so multi-CLUT
        // A8R8G8B8 textures never thrash (in B8 mode clutHash == 0 -> all palettes share 1 entry!).
        const uint32_t clutMix = static_cast<uint32_t>(key.clutHash ^ (key.clutHash >> 32u));
        const uint32_t setHash = (key.tbp0 * 2654435761u) ^
                                 (clutMix  * 2246822519u) ^
                                 (static_cast<uint32_t>(key.texW) * 40503u) ^
                                 (static_cast<uint32_t>(key.texH) * 12289u) ^
                                 (static_cast<uint32_t>(tagPsm)   * 251u) ^
                                 (static_cast<uint32_t>(key.tbw)  * 65521u);
        const uint32_t setIdx      = ((setHash >> 16u) ^ setHash) & (kTexCacheSets - 1u);
        const uint32_t setOffset   = setIdx * kTexCacheWays;
        TexCacheTag   *tagBase     = &texCacheTags[setOffset];
        TexCacheEntry *setBase     = &texCache[setOffset];
        const uint32_t curRingGen  = dev.tex_ring_gen;

        auto syncTag = [&](uint32_t wayIdx, const TexCacheEntry &e) noexcept {
            TexCacheTag &t = tagBase[wayIdx];
            t.clutHash   = e.key.clutHash;
            t.tbp0       = e.key.tbp0;
            t.texaPacked = e.key.texaPacked;
            t.l2Idx      = e.l2Idx;
            t.ringGen    = e.ringGen;
            t.tbw        = e.key.tbw;
            t.texW       = e.key.texW;
            t.texH       = e.key.texH;
            t.psm        = static_cast<uint8_t>((e.key.psm & 0x7Fu) | (e.key.isB8 ? 0x80u : 0u));
            t.valid      = e.valid ? 1u : 0u;
        };

        auto rememberLast = [&](TexCacheEntry *e) noexcept {
            lastResolvedEntry    = e;
            lastResolvedClutVer  = clutVersion;
            lastResolvedCpuEpoch = cpuUploadEpoch;
            lastResolvedRingGen  = curRingGen;
            lastResolvedTbp0     = tbp;
            lastResolvedTexW     = texW;
            lastResolvedTexH     = texH;
            lastResolvedTbw      = tex0.tbw;
            lastResolvedPsm      = tex0.psm;
            lastResolvedIsB8     = keyIsB8;
            lastResolvedCpsm     = tex0.cpsm;
            lastResolvedCsm      = tex0.csm;
            lastResolvedCsa      = tex0.csa;
            lastResolvedTexa     = texaPacked;
        };

        // 1) Scan compact 32-byte L1 tags (all 8 ways fit in 2 Cell PPU cache lines!).
        //    CRITICAL: On L1 stale or eviction, NEVER retire the L2 GDDR3 allocation!
        uint32_t victimWay             = 0u;
        int32_t  staleSameKeyWay       = -1;
        uint32_t staleSameKeyPrevL2Idx = UINT32_MAX;
        uint32_t staleSameKeyPrevL2Gen = 0u;
        bool     haveEmptyWay          = false;
        for (uint32_t w = 0u; w < kTexCacheWays; ++w) {
            TexCacheTag &tag = tagBase[w];
            if (tag.valid == 0u) {
                if (!haveEmptyWay) {
                    victimWay    = w;
                    haveEmptyWay = true;
                }
                continue;
            }
            if (tag.ringGen == curRingGen &&
                tag.tbp0 == key.tbp0 &&
                tag.clutHash == key.clutHash &&
                tag.texW == key.texW &&
                tag.texH == key.texH &&
                tag.psm == tagPsm &&
                tag.tbw == key.tbw &&
                tag.texaPacked == key.texaPacked) {
                TexCacheEntry &e = setBase[w];
                if (IsL1BackingAlive(e)) {
                    if (e.cpuCheckedUploadEpoch == cpuUploadEpoch || PagesFreshForTexture(e)) {
                        ContentTexEntry &l2 = contentCache[e.l2Idx];
                        const uint32_t stamp = ++texLruClock;
                        e.lruStamp       = stamp;
                        l2.lruStamp      = stamp;
                        l2.lastUseVtxSeq = dev.vtx_seq + 2u;
                        ++stats.texCacheHits;
                        rememberLast(&e);
                        if (outAllOpaque)
                            *outAllOpaque = useB8 ? b8AllOpaque : e.allOpaqueAlpha;
                        if (profResOn) {
                            profResL1Ns += ps3::vsync::fastTicks() - tL10;
                            ++profResL1Cnt;
                        }
                        return &e;
                    }
                    if (lastResolvedEntry == &e)
                        lastResolvedEntry = nullptr;
                    staleSameKeyPrevL2Idx = e.l2Idx;
                    staleSameKeyPrevL2Gen = e.l2Gen;
                    e.valid   = false;
                    e.l2Idx   = UINT32_MAX;
                    tag.valid = 0u;
                    tag.l2Idx = UINT32_MAX;
                    staleSameKeyWay = static_cast<int32_t>(w);
                    continue;
                }
                if (lastResolvedEntry == &e)
                    lastResolvedEntry = nullptr;
                e.valid   = false;
                e.l2Idx   = UINT32_MAX;
                tag.valid = 0u;
                tag.l2Idx = UINT32_MAX;
                if (!haveEmptyWay) {
                    victimWay    = w;
                    haveEmptyWay = true;
                }
            }
        }
        if (staleSameKeyWay >= 0) {
            victimWay = static_cast<uint32_t>(staleSameKeyWay);
        } else if (!haveEmptyWay) {
            // Find dead or oldest LRU way across the 8 entries.
            uint32_t bestLru = UINT32_MAX;
            for (uint32_t w = 0u; w < kTexCacheWays; ++w) {
                TexCacheEntry &e = setBase[w];
                if (!IsL1BackingAlive(e)) {
                    if (lastResolvedEntry == &e)
                        lastResolvedEntry = nullptr;
                    e.valid        = false;
                    e.l2Idx        = UINT32_MAX;
                    tagBase[w].valid = 0u;
                    tagBase[w].l2Idx = UINT32_MAX;
                    victimWay      = w;
                    haveEmptyWay   = true;
                    break;
                }
                if (e.lruStamp < bestLru) {
                    bestLru   = e.lruStamp;
                    victimWay = w;
                }
            }
        }
        TexCacheEntry *victim  = &setBase[victimWay];
        const bool wasStaleSameKey = (staleSameKeyWay >= 0);
        const bool wasWayEvict     = (!wasStaleSameKey && !haveEmptyWay && victim->valid);
        if (wasWayEvict) {
            if (lastResolvedEntry == victim)
                lastResolvedEntry = nullptr;
            victim->valid          = false;
            victim->l2Idx          = UINT32_MAX;
            tagBase[victimWay].valid = 0u;
            tagBase[victimWay].l2Idx = UINT32_MAX;
        }
        const bool logBlkOv = (profBlkOvLogs < 12u && stats.presents >= 1600u && isProfDrawEnabled());
        const uint64_t tHash0 = (profResOn || logBlkOv) ? ps3::vsync::fastTicks() : 0ull;
        if (profResOn)
            profResL1Ns += tHash0 - tL10;

        // 2) L1 MISS -> Probe 1024-entry CLUT-independent base-VRAM hash cache first!
        //    Eliminates duplicate VRAM hashing across multi-CLUT textures AND hits pre-seeded uploads!
        //    Pass 18: Work directly in-place on vhEntry->readPages (eliminates 328B stack zero+copy!).
        uint64_t hashLo = 0ull, hashHi = 0ull;
        VramHashEntry *vhEntry          = nullptr;
        bool           skippedStreamHash = false;
        {
            const VramHashKey vhKey{tbp, static_cast<uint16_t>(tbw), texW, texH, tex0.psm, 0u};
            const uint32_t vhMix = (tbp * 2654435761u) ^
                                   (static_cast<uint32_t>(texW) * 40503u) ^
                                   (static_cast<uint32_t>(texH) * 12289u) ^
                                   (static_cast<uint32_t>(tex0.psm) * 251u) ^
                                   (tbw * 65521u);
            const uint32_t vhBase = (((vhMix >> 16u) ^ vhMix) & (kVramHashSets - 1u)) * kVramHashWays;
            VramHashEntry *vhHit    = nullptr;
            VramHashEntry *vhVictim = &vramHashCache[vhBase];
            for (uint32_t w = 0u; w < kVramHashWays; ++w) {
                VramHashEntry &e = vramHashCache[vhBase + w];
                if (e.valid && e.key == vhKey) {
                    if (e.hashedEpoch != 0u &&
                        (e.cpuCheckedUploadEpoch == cpuUploadEpoch ||
                         PagesFreshForMask(tex0.psm, e.readPages.pages, e.readPages.blocks,
                                           e.hashedEpoch, e.cpuCheckedUploadEpoch))) {
                        vhHit = &e;
                        break;
                    }
                    vhVictim = &e;
                    break;
                }
                if (!e.valid) {
                    vhVictim = &e;
                } else if (vhVictim->valid && e.lruStamp < vhVictim->lruStamp) {
                    vhVictim = &e;
                }
            }
            if (vhHit) {
                hashLo          = vhHit->hashLo;
                hashHi          = vhHit->hashHi;
                vhHit->lruStamp = ++vramHashClock;
                vhEntry         = vhHit;
            } else if (tex0.psm == GS_PSM_CT32 &&
                       (static_cast<uint32_t>(texW) * static_cast<uint32_t>(texH)) >= 262144u &&
                       wasStaleSameKey &&
                       vhVictim->valid &&
                       vhVictim->key == vhKey &&
                       vhVictim->streamMissStreak >= 2u) {
                // Streaming dynamic full-color texture (e.g. 640x448 FMV video frame):
                // reuse cached page/block footprint in-place and skip the 1.15 MiB content hash pass.
                hashLo                   = ++streamTexSeq;
                hashHi                   = 0x5354524D464D5631ull;
                vhVictim->hashedEpoch    = 0u;
                vhVictim->lruStamp       = ++vramHashClock;
                vhVictim->cachedL2Idx    = UINT32_MAX;
                vhVictim->cachedL2Gen    = 0u;
                vhVictim->fromSrcTexSeed = false;
                vhEntry                  = vhVictim;
                skippedStreamHash        = true;
            } else {
                const bool sameKey = (vhVictim->valid && vhVictim->key == vhKey);
                if (__builtin_expect(deferredUploadCount > 0u, 0)) {
                    uint64_t texMask[kGsPageWords];
                    ComputeTexPageMaskConservative(tex0.psm, tbp, tbw, texW, texH, texMask);
                    BlockMask texBlkMask{};
                    bool builtTexBlocks = false;
                    const uint64_t texBuckets = computePageBucketBits(texMask);
                    ForEachDeferredInBuckets(texBuckets, [&](uint32_t di) noexcept {
                        const DeferredUploadSlot &du = deferredUploads[di];
                        if (!pageMasksOverlap(texMask, du.pageMask))
                            return;
                        if (du.blkMask.isExact()) {
                            // Building the mask walks every texture block. Most
                            // bucket candidates do not even share a page.
                            if (!builtTexBlocks) {
                                BuildUploadBlockMask(tbp, tbw, tex0.psm, 0u, 0u, texW, texH, texBlkMask);
                                builtTexBlocks = true;
                            }
                            if (texBlkMask.isExact() && !blockMasksOverlap(texBlkMask, du.blkMask))
                                return;
                        }
                        if (du.dbp == tbp && du.srcSlotIdx < kSrcTexHashSize) {
                            SrcTexHashSlot &sc = srcTexHashCache[du.srcSlotIdx];
                            sc.multiUse    = true;
                            sc.hasConsumed = false;
                            InvalidateSrcTexEa(sc.srcEa, sc.byteSize, sc.dpsm, sc.dbw);
                        }
                        MaterializeDeferredSlot(di);
                    });
                }
                vhVictim->readPages.clear();
                HashTextureContentAndMarkPages(tex0.psm, tbp, tbw, texW, texH, hashLo, hashHi, vhVictim->readPages);
                vhVictim->key                   = vhKey;
                vhVictim->hashLo                = hashLo;
                vhVictim->hashHi                = hashHi;
                vhVictim->hashedEpoch           = globalEpoch;
                vhVictim->cpuCheckedUploadEpoch = cpuUploadEpoch;
                vhVictim->lruStamp              = ++vramHashClock;
                vhVictim->cachedL2Idx           = UINT32_MAX;
                vhVictim->cachedL2Gen           = 0u;
                vhVictim->fromSrcTexSeed        = false;
                if (!sameKey)
                    vhVictim->streamMissStreak = 0u;
                vhVictim->valid                 = true;
                vhEntry                         = vhVictim;
            }
        }
        const PageAndBlockMask &readPages = vhEntry->readPages;
        if (readPages.blocks.overflow && profFrameState == 2)
            ++profTexBlkOv;
        const uint64_t tL20 = (profResOn || logBlkOv) ? ps3::vsync::fastTicks() : 0ull;
        if (logBlkOv && (readPages.blocks.overflow || ps3::vsync::ticksToNs(tL20 - tHash0) >= 200000ull)) {
            ++profBlkOvLogs;
            godhand::ps3::ttyLog(
                "[PROF-SLOW-RES #%u] pres=%llu tbp0=%u(pg%u) tbw=%u psm=%u %ux%u blkOv=%u stale=%u evict=%u hashUs=%.1f",
                profBlkOvLogs, static_cast<unsigned long long>(stats.presents),
                tbp, tbp >> 5u, tbw, static_cast<unsigned>(tex0.psm),
                static_cast<unsigned>(texW), static_cast<unsigned>(texH),
                readPages.blocks.overflow ? 1u : 0u,
                wasStaleSameKey ? 1u : 0u, wasWayEvict ? 1u : 0u,
                static_cast<double>(ps3::vsync::ticksToNs(tL20 - tHash0)) * 1e-3);
        }
        if (profResOn) {
            profResHashNs += tL20 - tHash0;
            ++profResHashCnt;
        }

        ContentTexKey l2Key{};
        l2Key.hashLo     = hashLo;
        l2Key.hashHi     = hashHi;
        l2Key.clutHash   = clutHash;
        l2Key.texaPacked = keyTexa;
        l2Key.texW       = texW;
        l2Key.texH       = texH;
        l2Key.psm        = tex0.psm;
        l2Key.isB8       = keyIsB8;

        // Pass 50: O(1) direct L2 hint from pre-seeded VramHashEntry before 8-way tag scan!
        const uint32_t l2SetBase   = (static_cast<uint32_t>(hashLo) & (kContentCacheSets - 1u)) * kContentCacheWays;
        ContentTexTag *l2TagBase   = &contentTags[l2SetBase];
        uint32_t l2HitIdx          = UINT32_MAX;
        uint32_t l2EmptyIdx        = UINT32_MAX;
        if (vhEntry && vhEntry->cachedL2Idx < contentCache.size()) {
            const uint32_t hi = vhEntry->cachedL2Idx;
            const ContentTexEntry &e = contentCache[hi];
            if (__builtin_expect(e.valid && e.ringGen == curRingGen &&
                                 e.gen == vhEntry->cachedL2Gen && e.key == l2Key, 1))
            {
                l2HitIdx = hi;
            }
        }
        if (__builtin_expect(l2HitIdx == UINT32_MAX, 0)) {
            for (uint32_t w = 0u; w < kContentCacheWays; ++w) {
                const ContentTexTag &ct = l2TagBase[w];
                if (ct.valid == 0u || ct.ringGen != curRingGen) {
                    if (l2EmptyIdx == UINT32_MAX)
                        l2EmptyIdx = l2SetBase + w;
                    continue;
                }
                if (ct.hashLo == hashLo &&
                    ct.hashHi == hashHi &&
                    ct.clutHash == clutHash &&
                    ct.texW == texW &&
                    ct.psm == tagPsm) {
                    const uint32_t idx = l2SetBase + w;
                    if (contentCache[idx].key == l2Key) {
                        l2HitIdx = idx;
                        break;
                    }
                }
            }
        }

        // 2A) L2 CONTENT HIT -> bind L1 directly to resident GDDR3 buffer!
        //     ZERO CPU decode, ZERO GDDR3 write (ZERO SIGSEGV), ZERO texCacheNeedsInvalidate, ZERO gate!
        if (l2HitIdx != UINT32_MAX) {
            const bool preSeeded = (vhEntry != nullptr && vhEntry->fromSrcTexSeed);
            if (vhEntry) {
                vhEntry->streamMissStreak = 0u;
                vhEntry->cachedL2Idx      = l2HitIdx;
                vhEntry->cachedL2Gen      = contentCache[l2HitIdx].gen;
            }
            if (!preSeeded && !skippedStreamHash && !readPages.blocks.overflow && psmReadChannelMask(tex0.psm) == kChanBoth) {
                for (uint32_t ri = 0u; ri < kRecentSrcUploads; ++ri) {
                    const RecentSrcUpload &ru = recentSrcUploads[ri];
                    if (ru.dbp != tbp || ru.slotIdx >= kSrcTexHashSize)
                        continue;
                    SrcTexHashSlot &sc = srcTexHashCache[ru.slotIdx];
                    if (!sc.valid || sc.multiUse || sc.dbp != tbp)
                        continue;
                    if (sc.hasConsumed &&
                        sc.consumedPsm == tex0.psm &&
                        sc.consumedTbw == static_cast<uint16_t>(tbw) &&
                        sc.consumedTexW == texW &&
                        sc.consumedTexH == texH &&
                        sc.consumedHashLo == hashLo &&
                        sc.consumedHashHi == hashHi) {
                        break;
                    }
                    if (pageMaskCovers(sc.pageMask, readPages.pages) &&
                        AllReadBlocksAtEpoch(readPages.blocks, ru.epoch)) {
                        if (!sc.hasConsumed) {
                            sc.consumedPsm       = tex0.psm;
                            sc.consumedTbw       = static_cast<uint16_t>(tbw);
                            sc.consumedTexW      = texW;
                            sc.consumedTexH      = texH;
                            sc.consumedHashLo    = hashLo;
                            sc.consumedHashHi    = hashHi;
                            sc.consumedReadPages = readPages;
                            sc.cachedL2Idx       = l2HitIdx;
                            sc.cachedL2Gen       = contentCache[l2HitIdx].gen;
                            sc.hasConsumed       = true;
                            PublishSrcTexEa(sc);
                        } else if (sc.consumedPsm != tex0.psm ||
                                   sc.consumedTbw != static_cast<uint16_t>(tbw) ||
                                   sc.consumedTexW != texW ||
                                   sc.consumedTexH != texH) {
                            sc.multiUse    = true;
                            sc.hasConsumed = false;
                            InvalidateSrcTexEa(sc.srcEa, sc.byteSize, sc.dpsm, sc.dbw);
                        } else {
                            sc.consumedHashLo    = hashLo;
                            sc.consumedHashHi    = hashHi;
                            sc.consumedReadPages = readPages;
                            PublishSrcTexEa(sc);
                        }
                        break;
                    }
                }
            }
            ContentTexEntry &l2 = contentCache[l2HitIdx];
            const uint32_t stamp = ++texLruClock;
            l2.lruStamp      = stamp;
            l2.lastUseVtxSeq = dev.vtx_seq + 2u;

            victim->key                   = key;
            victim->l2Idx                 = l2HitIdx;
            victim->l2Gen                 = l2.gen;
            victim->rsxOffset             = l2.rsxOffset;
            victim->pitch                 = l2.pitch;
            victim->ringGen               = l2.ringGen;
            victim->decodedEpoch          = globalEpoch;
            victim->cpuCheckedUploadEpoch = cpuUploadEpoch;
            victim->lruStamp              = stamp;
            if (!wasStaleSameKey ||
                victim->blkMask.baseBlock != readPages.blocks.baseBlock ||
                victim->blkMask.wordMask  != readPages.blocks.wordMask)
            {
                std::memcpy(victim->pageMask, readPages.pages, sizeof(readPages.pages));
                victim->blkMask = readPages.blocks;
            }
            victim->allOpaqueAlpha        = l2.allOpaqueAlpha;
            victim->valid                 = true;
            syncTag(victimWay, *victim);
            if (outAllOpaque)
                *outAllOpaque = useB8 ? b8AllOpaque : l2.allOpaqueAlpha;

            ++stats.texContentHits;
            addRsxProfCounter(kRsxProfSlotTexContentHits, 1ull);
            if (profResOn) {
                ++profTexContentHits;
                if (wasStaleSameKey)
                    ++profTexChStale;
                else if (wasWayEvict)
                    ++profTexChEvict;
                else
                    ++profTexChCold;
                profResDecNs += ps3::vsync::fastTicks() - tL20;
            }
            rememberLast(victim);
            return victim;
        }

        // Pick L2 victim on miss (only touch cold contentCache lruStamp when no empty way).
        uint32_t l2VictimIdx = l2EmptyIdx;
        if (l2VictimIdx == UINT32_MAX) {
            l2VictimIdx = l2SetBase;
            uint32_t bestLru = contentCache[l2SetBase].lruStamp;
            for (uint32_t w = 1u; w < kContentCacheWays; ++w) {
                const uint32_t idx = l2SetBase + w;
                if (contentCache[idx].lruStamp < bestLru) {
                    bestLru     = contentCache[idx].lruStamp;
                    l2VictimIdx = idx;
                }
            }
        }

        // 2B) L2 MISS -> retire L2 LRU victim (if valid) and decode into a GDDR3 buddy allocation.
        return ResolveTextureDecodeMiss(state, tex0, tbp, tbw, texW, texH, indexed, useB8, b8AllOpaque,
                                        palAllOpaque, paletteRsx, key, setBase, setIdx, tagBase,
                                        victimWay, victim, wasStaleSameKey, wasWayEvict,
                                        staleSameKeyPrevL2Idx, staleSameKeyPrevL2Gen,
                                        l2Key, l2VictimIdx, vhEntry, readPages, skippedStreamHash,
                                        outAllOpaque, tL20, profResOn);
    }

    [[gnu::noinline, gnu::cold]] const TexCacheEntry *ResolveTextureDecodeMiss(
        const GSDrawState &state, const GSTex0Reg &tex0, uint32_t tbp, uint32_t tbw,
        uint16_t texW, uint16_t texH, bool indexed, bool useB8, bool b8AllOpaque,
        bool palAllOpaque, const uint32_t *paletteRsx, const TexCacheKey &key,
        TexCacheEntry *setBase, uint32_t setIdx, TexCacheTag *tagBase,
        uint32_t victimWay, TexCacheEntry *victim, bool wasStaleSameKey, bool wasWayEvict,
        uint32_t staleSameKeyPrevL2Idx, uint32_t staleSameKeyPrevL2Gen,
        const ContentTexKey &l2Key, uint32_t l2VictimIdx, VramHashEntry *vhEntry,
        const PageAndBlockMask &readPages, bool skippedStreamHash,
        bool *outAllOpaque, uint64_t tL20, bool profResOn) noexcept
    {
        const uint32_t curRingGen = dev.tex_ring_gen;
        const bool usesTexa = (!indexed && tex0.psm != GS_PSM_CT32) ||
                              (indexed && tex0.cpsm != GS_PSM_CT32);
        const uint32_t texaPacked = usesTexa
            ? (static_cast<uint32_t>(state.texa.ta0) |
               (static_cast<uint32_t>(state.texa.ta1) << 8u) |
               (state.texa.aem ? (1u << 16u) : 0u))
            : 0u;
        const uint8_t keyIsB8 = useB8 ? 1u : 0u;

        auto syncTag = [&](uint32_t wayIdx, const TexCacheEntry &e) noexcept {
            TexCacheTag &t = tagBase[wayIdx];
            t.clutHash   = e.key.clutHash;
            t.tbp0       = e.key.tbp0;
            t.texaPacked = e.key.texaPacked;
            t.l2Idx      = e.l2Idx;
            t.ringGen    = e.ringGen;
            t.tbw        = e.key.tbw;
            t.texW       = e.key.texW;
            t.texH       = e.key.texH;
            t.psm        = static_cast<uint8_t>((e.key.psm & 0x7Fu) | (e.key.isB8 ? 0x80u : 0u));
            t.valid      = e.valid ? 1u : 0u;
        };

        auto rememberLast = [&](TexCacheEntry *e) noexcept {
            lastResolvedEntry    = e;
            lastResolvedClutVer  = clutVersion;
            lastResolvedCpuEpoch = cpuUploadEpoch;
            lastResolvedRingGen  = curRingGen;
            lastResolvedTbp0     = tbp;
            lastResolvedTexW     = texW;
            lastResolvedTexH     = texH;
            lastResolvedTbw      = tex0.tbw;
            lastResolvedPsm      = tex0.psm;
            lastResolvedIsB8     = keyIsB8;
            lastResolvedCpsm     = tex0.cpsm;
            lastResolvedCsm      = tex0.csm;
            lastResolvedCsa      = tex0.csa;
            lastResolvedTexa     = texaPacked;
        };

        if (__builtin_expect(deferredUploadCount > 0u, 0))
            MaterializeDeferredOverlappingPages(readPages.pages);
        if (vhEntry && !skippedStreamHash && vhEntry->streamMissStreak < 255u)
            ++vhEntry->streamMissStreak;
        // Arm guarded Direct Linear FMV Bypass once streaming page-aligned CT32 is confirmed
        // solely consumed by ResolveTexture (frame >= 1, streamMissStreak >= 1).
        if (enableFmvBypass && tex0.psm == GS_PSM_CT32 &&
            (tbp & 31u) == 0u && tbw >= 8u && texW <= kFmvBufW && texH <= kFmvBufH &&
            (static_cast<uint32_t>(texW) * static_cast<uint32_t>(texH)) >= 65536u &&
            wasStaleSameKey && vhEntry && vhEntry->streamMissStreak >= 1u) {
            ArmLinearFmvSlot(tbp, tbw, texW, texH);
        }
        if (profFrameState == 2) {
            if (wasStaleSameKey)
                ++profTexMissStale;
            else if (wasWayEvict)
                ++profTexMissEvict;
            else
                ++profTexMissCold;

            if (profTexMissLogs < 16u) {
                uint32_t sameTbpInSet = 0u;
                for (uint32_t w = 0u; w < kTexCacheWays; ++w) {
                    if (setBase[w].valid && setBase[w].ringGen == dev.tex_ring_gen &&
                        setBase[w].key.tbp0 == key.tbp0)
                        ++sameTbpInSet;
                }
                godhand::ps3::ttyLog(
                    "[PROF-TEXM #%u] reason=%s tbp0=%u(pg%u) tbw=%u psm=%u %ux%u clut=0x%08x set=%u sameTbp=%u",
                    profTexMissLogs,
                    wasStaleSameKey ? "stalePage" : (wasWayEvict ? "wayEvict" : "cold"),
                    key.tbp0, key.tbp0 >> 5u, key.tbw, key.psm, key.texW, key.texH,
                    static_cast<uint32_t>(key.clutHash), setIdx, sameTbpInSet);
                ++profTexMissLogs;
            }
        }

        // Streaming full-color textures (e.g. 640x448 / 1024x512 Clover Studio FMV frames):
        // When PS2 VRAM at the exact same (tbp0, tbw, W, H, CT32) is overwritten with a new
        // video frame, retire the previous frame's L2 entry into the GPU-fenced quarantine FIFO
        // so AllocateTexBlock recycles the exact-(W,H) GDDR3 block once the GPU finishes drawing it.
        // Prevents one-shot FMV frames from filling 112 MiB of GDDR3 / Vulkan VkImages!
        const bool isStreamingFullColor =
            (tex0.psm == GS_PSM_CT32 &&
             (static_cast<uint32_t>(texW) * static_cast<uint32_t>(texH)) >= 262144u &&
             wasStaleSameKey);
        if (isStreamingFullColor && staleSameKeyPrevL2Idx < contentCache.size() &&
            staleSameKeyPrevL2Idx != l2VictimIdx) {
            ContentTexEntry &prevL2 = contentCache[staleSameKeyPrevL2Idx];
            if (prevL2.valid && prevL2.gen == staleSameKeyPrevL2Gen &&
                prevL2.ringGen == dev.tex_ring_gen) {
                RetireContentEntry(prevL2);
            }
        }

        ContentTexEntry &l2Victim = contentCache[l2VictimIdx];
        if (l2Victim.valid && l2Victim.ringGen == dev.tex_ring_gen) {
            RetireContentEntry(l2Victim);
        } else {
            l2Victim.valid               = false;
            l2Victim.cpuPtr              = nullptr;
            contentTags[l2VictimIdx].valid = 0u;
            if (++l2Victim.gen == 0u)
                l2Victim.gen = 1u;
        }

        // Cold-cache L2-miss burst gate (ONLY on true L2 misses so first-frame Stage 1-1 /
        // Cutscene loads never hit RPCS3 VKGSRender::on_vram_exhausted!).
        const uint8_t allocBpp = useB8 ? 1u : 4u;
        ++stats.texCacheMisses;
        ++texMissesSinceGate;
        texMissBytesSinceGate += static_cast<uint32_t>(texW) * static_cast<uint32_t>(texH) * allocBpp;
        if (texMissesSinceGate >= 48u || texMissBytesSinceGate >= (3u * 1024u * 1024u)) {
            if (hasBatch || deferredCopyActive) {
                if (profFrameState == 2 && hasBatch) {
                    ++profFlushGate;
                    profLastSplit = "gate";
                }
                FlushAllPending();
            }
            {
                ScopedExclTimer profGate(g_rsxProfGateNs);
                rsx_field_gate(&dev, 1u);
            }
            texMissesSinceGate    = 0u;
            texMissBytesSinceGate = 0u;
            drawsSinceGate        = 0u;
            drawsSinceFlush       = 0u;
        }

        RsxTexAlloc alloc{};
        uint32_t allocPoolOff = 0u;
        uint8_t  allocOrder   = 0u;
        bool     addrReused   = false;
        if (!AllocateTexBlock(texW, texH, allocBpp, &l2Victim, alloc, allocPoolOff, allocOrder, addrReused))
            return nullptr;
        if (addrReused && profFrameState == 2)
            ++profTexReuse;

        alignas(128) uint32_t rowBuf[4][1024];
        const uint32_t basePage = tbp >> 5u;
        const uint32_t baseBlk  = tbp & 0x1Fu;
        const size_t   rowBytes = static_cast<size_t>(texW) * static_cast<size_t>(allocBpp);
        auto *dstBase = static_cast<uint8_t *>(alloc.cpu_ptr);

        if (useB8) {
            // Pure AltiVec index-only B8 unswizzle (1 byte/texel, ZERO CLUT table gathers, 4x less GDDR3 traffic!).
            auto *idxRow0 = reinterpret_cast<uint8_t *>(rowBuf[0]);
            auto *idxRow1 = reinterpret_cast<uint8_t *>(rowBuf[1]);
            auto *idxRow2 = reinterpret_cast<uint8_t *>(rowBuf[2]);
            auto *idxRow3 = reinterpret_cast<uint8_t *>(rowBuf[3]);
            auto copyIdxRow = [&](uint8_t *dst, const uint8_t *src, size_t nBytes) noexcept {
                copyRowToGddr3(dst, reinterpret_cast<const uint32_t *>(src), nBytes);
            };

            if (tex0.psm == GS_PSM_T8) {
                const uint32_t pagesPerRow = ((tbw >> 1u) != 0u) ? (tbw >> 1u) : 1u;
                uint32_t y = 0u;
#ifdef __ALTIVEC__
                if ((texW & 15u) == 0u && (texH & 3u) == 0u &&
                    (reinterpret_cast<uintptr_t>(vram) & 15u) == 0u) {
                    const __vector unsigned char kPermLo64 = {
                         0, 1, 2, 3, 4, 5, 6, 7, 16,17,18,19,20,21,22,23
                    };
                    const __vector unsigned char kPermHi64 = {
                         8, 9,10,11,12,13,14,15, 24,25,26,27,28,29,30,31
                    };
                    const __vector unsigned char kT8UnpackEven = {
                         0, 4, 8,12, 16,20,24,28,  2, 6,10,14, 18,22,26,30
                    };
                    const __vector unsigned char kT8UnpackOdd = {
                        17,21,25,29,  1, 5, 9,13, 19,23,27,31,  3, 7,11,15
                    };
                    for (; y + 4u <= texH; y += 4u) {
                        const uint32_t pageRow = basePage + (y >> 6u) * pagesPerRow;
                        const uint8_t *btRow   = kBlockTable32[(y >> 4u) & 3u];
                        const uint32_t colIdx  = (y >> 2u) & 3u;
                        const uint32_t colOff  = colIdx * 64u;
                        const bool oddCol      = (colIdx & 1u) != 0u;
                        for (uint32_t x = 0u; x < texW; x += 16u) {
                            if (x + 32u <= texW) {
                                const uint32_t pfX    = x + 32u;
                                const uint32_t pfPage = pageRow + (pfX >> 7u);
                                const uint32_t pfBlk  = baseBlk + btRow[(pfX >> 4u) & 7u];
                                const uint32_t pfAddr = (((pfPage + (pfBlk >> 5u)) << 13u) +
                                                         ((pfBlk & 0x1Fu) << 8u) + colOff) & (kGsVramSize - 64u);
                                __builtin_prefetch(vram + pfAddr, 0, 0);
                            }
                            const uint32_t page    = pageRow + (x >> 7u);
                            const uint32_t blockId = baseBlk + btRow[(x >> 4u) & 7u];
                            const uint32_t addr    = (((page + (blockId >> 5u)) << 13u) +
                                                      ((blockId & 0x1Fu) << 8u) + colOff) & (kGsVramSize - 64u);
                            const uint8_t *src = vram + addr;
                            const __vector unsigned char q0 = vec_ld( 0, src);
                            const __vector unsigned char q1 = vec_ld(16, src);
                            const __vector unsigned char q2 = vec_ld(32, src);
                            const __vector unsigned char q3 = vec_ld(48, src);
                            const __vector unsigned char v0 = oddCol ? q2 : q0;
                            const __vector unsigned char v1 = oddCol ? q3 : q1;
                            const __vector unsigned char v2 = oddCol ? q0 : q2;
                            const __vector unsigned char v3 = oddCol ? q1 : q3;
                            const __vector unsigned char e02_a = vec_perm(v0, v1, kPermLo64);
                            const __vector unsigned char e02_b = vec_perm(v2, v3, kPermLo64);
                            const __vector unsigned char e13_a = vec_perm(v0, v1, kPermHi64);
                            const __vector unsigned char e13_b = vec_perm(v2, v3, kPermHi64);
                            vec_st(vec_perm(e02_a, e02_b, kT8UnpackEven), static_cast<int>(x), idxRow0);
                            vec_st(vec_perm(e13_a, e13_b, kT8UnpackEven), static_cast<int>(x), idxRow1);
                            vec_st(vec_perm(e02_a, e02_b, kT8UnpackOdd),  static_cast<int>(x), idxRow2);
                            vec_st(vec_perm(e13_a, e13_b, kT8UnpackOdd),  static_cast<int>(x), idxRow3);
                        }
                        copyIdxRow(dstBase + static_cast<size_t>(y + 0u) * alloc.pitch, idxRow0, rowBytes);
                        copyIdxRow(dstBase + static_cast<size_t>(y + 1u) * alloc.pitch, idxRow1, rowBytes);
                        copyIdxRow(dstBase + static_cast<size_t>(y + 2u) * alloc.pitch, idxRow2, rowBytes);
                        copyIdxRow(dstBase + static_cast<size_t>(y + 3u) * alloc.pitch, idxRow3, rowBytes);
                    }
                }
#endif
                for (; y < texH; ++y) {
                    const uint32_t pageRow = basePage + (y >> 6u) * pagesPerRow;
                    const uint8_t *btRow   = kBlockTable32[(y >> 4u) & 3u];
                    const uint32_t cy      = y & 15u;
                    const uint32_t b0      = kColumnTable8[cy][0];
                    const uint32_t b1      = kColumnTable8[cy][4];
                    uint32_t x = 0u;
                    for (; x + 16u <= texW; x += 16u) {
                        const uint32_t page    = pageRow + (x >> 7u);
                        const uint32_t blockId = baseBlk + btRow[(x >> 4u) & 7u];
                        const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                  ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        const uint8_t *p0 = vram + blkAddr + b0;
                        const uint8_t *p1 = vram + blkAddr + b1;
                        idxRow0[x +  0u] = p0[ 0]; idxRow0[x +  1u] = p0[ 4]; idxRow0[x +  2u] = p0[16]; idxRow0[x +  3u] = p0[20];
                        idxRow0[x +  4u] = p1[ 0]; idxRow0[x +  5u] = p1[ 4]; idxRow0[x +  6u] = p1[16]; idxRow0[x +  7u] = p1[20];
                        idxRow0[x +  8u] = p0[ 2]; idxRow0[x +  9u] = p0[ 6]; idxRow0[x + 10u] = p0[18]; idxRow0[x + 11u] = p0[22];
                        idxRow0[x + 12u] = p1[ 2]; idxRow0[x + 13u] = p1[ 6]; idxRow0[x + 14u] = p1[18]; idxRow0[x + 15u] = p1[22];
                    }
                    for (; x < texW; ++x)
                        idxRow0[x] = vram[addrPsmT8(tbp, tbw, x, y)];
                    copyIdxRow(dstBase + static_cast<size_t>(y) * alloc.pitch, idxRow0, rowBytes);
                }
            } else if (tex0.psm == GS_PSM_T8H) {
                uint32_t y = 0u;
#ifdef __ALTIVEC__
                if ((texW & 15u) == 0u && (texH & 1u) == 0u &&
                    (reinterpret_cast<uintptr_t>(vram) & 15u) == 0u) {
                    const __vector unsigned char kPermLo64 = {
                         0, 1, 2, 3, 4, 5, 6, 7, 16,17,18,19,20,21,22,23
                    };
                    const __vector unsigned char kPermHi64 = {
                         8, 9,10,11,12,13,14,15, 24,25,26,27,28,29,30,31
                    };
                    const __vector unsigned char kT8H01 = {
                         3, 7,19,23,  0, 0, 0, 0,  11,15,27,31,  0, 0, 0, 0
                    };
                    const __vector unsigned char kT8HJoin = {
                         0, 1, 2, 3, 16,17,18,19,   8, 9,10,11, 24,25,26,27
                    };
                    auto load8T8H = [&](const uint8_t *src) noexcept -> __vector unsigned char {
                        const __vector unsigned char a01 = vec_perm(vec_ld( 0, src), vec_ld(16, src), kT8H01);
                        const __vector unsigned char a23 = vec_perm(vec_ld(32, src), vec_ld(48, src), kT8H01);
                        return vec_perm(a01, a23, kT8HJoin);
                    };
                    for (; y + 2u <= texH; y += 2u) {
                        const uint32_t pageRow = basePage + (y >> 5u) * tbw;
                        const uint8_t *btRow   = kBlockTable32[(y >> 3u) & 3u];
                        const uint32_t colOff  = ((y >> 1u) & 3u) * 64u;
                        for (uint32_t x = 0u; x < texW; x += 16u) {
                            if (x + 32u <= texW) {
                                const uint32_t pfX    = x + 32u;
                                const uint32_t pfPage = pageRow + (pfX >> 6u);
                                const uint32_t pfBlk  = baseBlk + btRow[(pfX >> 3u) & 7u];
                                const uint32_t pfAddr = (((pfPage + (pfBlk >> 5u)) << 13u) + ((pfBlk & 0x1Fu) << 8u) +
                                                         colOff) & (kGsVramSize - 64u);
                                __builtin_prefetch(vram + pfAddr, 0, 0);
                            }
                            const uint32_t pL = pageRow + (x >> 6u);
                            const uint32_t bL = baseBlk + btRow[(x >> 3u) & 7u];
                            const uint32_t aL = (((pL + (bL >> 5u)) << 13u) + ((bL & 0x1Fu) << 8u) + colOff) & (kGsVramSize - 64u);
                            const uint32_t xR = x + 8u;
                            const uint32_t pR = pageRow + (xR >> 6u);
                            const uint32_t bR = baseBlk + btRow[(xR >> 3u) & 7u];
                            const uint32_t aR = (((pR + (bR >> 5u)) << 13u) + ((bR & 0x1Fu) << 8u) + colOff) & (kGsVramSize - 64u);
                            const __vector unsigned char lo = load8T8H(vram + aL);
                            const __vector unsigned char hi = load8T8H(vram + aR);
                            vec_st(vec_perm(lo, hi, kPermLo64), static_cast<int>(x), idxRow0);
                            vec_st(vec_perm(lo, hi, kPermHi64), static_cast<int>(x), idxRow1);
                        }
                        copyIdxRow(dstBase + static_cast<size_t>(y + 0u) * alloc.pitch, idxRow0, rowBytes);
                        copyIdxRow(dstBase + static_cast<size_t>(y + 1u) * alloc.pitch, idxRow1, rowBytes);
                    }
                }
#endif
                for (; y < texH; ++y) {
                    const uint32_t pageRow = basePage + (y >> 5u) * tbw;
                    const uint8_t *btRow   = kBlockTable32[(y >> 3u) & 3u];
                    const uint8_t *colRow  = kColumnTable32[y & 7u];
                    const uint32_t colBase = static_cast<uint32_t>(colRow[0]) * 4u;
                    uint32_t x = 0u;
                    for (; x + 8u <= texW; x += 8u) {
                        const uint32_t page    = pageRow + (x >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                        const uint32_t a0 = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                             colBase) & (kGsVramSize - 4u);
                        const uint8_t *src = vram + a0;
                        idxRow0[x + 0u] = src[ 3]; idxRow0[x + 1u] = src[ 7];
                        idxRow0[x + 2u] = src[19]; idxRow0[x + 3u] = src[23];
                        idxRow0[x + 4u] = src[35]; idxRow0[x + 5u] = src[39];
                        idxRow0[x + 6u] = src[51]; idxRow0[x + 7u] = src[55];
                    }
                    for (; x < texW; ++x) {
                        const uint32_t page    = pageRow + (x >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                        const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                            static_cast<uint32_t>(colRow[x & 7u]) * 4u) & (kGsVramSize - 4u);
                        idxRow0[x] = vram[a + 3u];
                    }
                    copyIdxRow(dstBase + static_cast<size_t>(y) * alloc.pitch, idxRow0, rowBytes);
                }
            } else { // GS_PSM_T4 -> B8 (index 0..15 per byte)
                const uint32_t pagesPerRow = ((tbw >> 1u) != 0u) ? (tbw >> 1u) : 1u;
                uint32_t y = 0u;
#ifdef __ALTIVEC__
                if ((texW & 31u) == 0u && (texH & 3u) == 0u &&
                    (reinterpret_cast<uintptr_t>(vram) & 15u) == 0u) {
                    const __vector unsigned char kPermLo64 = {
                         0, 1, 2, 3, 4, 5, 6, 7, 16,17,18,19,20,21,22,23
                    };
                    const __vector unsigned char kPermHi64 = {
                         8, 9,10,11,12,13,14,15, 24,25,26,27,28,29,30,31
                    };
                    const __vector unsigned char kT4Out0 = {
                         0, 4, 8,12, 16,20,24,28,  1, 5, 9,13, 17,21,25,29
                    };
                    const __vector unsigned char kT4Out1 = {
                         2, 6,10,14, 18,22,26,30,  3, 7,11,15, 19,23,27,31
                    };
                    const __vector unsigned char v0F = {
                        0x0F,0x0F,0x0F,0x0F, 0x0F,0x0F,0x0F,0x0F,
                        0x0F,0x0F,0x0F,0x0F, 0x0F,0x0F,0x0F,0x0F
                    };
                    const __vector unsigned char v4 = {
                        4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4
                    };
                    for (; y + 4u <= texH; y += 4u) {
                        const uint32_t pageRow = basePage + (y >> 7u) * pagesPerRow;
                        const uint8_t *btRow   = kBlockTable16[(y >> 4u) & 7u];
                        const uint32_t colIdx  = (y >> 2u) & 3u;
                        const uint32_t colOff  = colIdx * 64u;
                        const bool oddCol      = (colIdx & 1u) != 0u;
                        for (uint32_t x = 0u; x < texW; x += 32u) {
                            const uint32_t page    = pageRow + (x >> 7u);
                            const uint32_t blockId = baseBlk + btRow[(x >> 5u) & 3u];
                            const uint32_t addr    = (((page + (blockId >> 5u)) << 13u) +
                                                      ((blockId & 0x1Fu) << 8u) + colOff) & (kGsVramSize - 64u);
                            const uint8_t *src = vram + addr;
                            const __vector unsigned char q0 = vec_ld( 0, src);
                            const __vector unsigned char q1 = vec_ld(16, src);
                            const __vector unsigned char q2 = vec_ld(32, src);
                            const __vector unsigned char q3 = vec_ld(48, src);
                            const __vector unsigned char v0 = oddCol ? q2 : q0;
                            const __vector unsigned char v1 = oddCol ? q3 : q1;
                            const __vector unsigned char v2 = oddCol ? q0 : q2;
                            const __vector unsigned char v3 = oddCol ? q1 : q3;
                            const __vector unsigned char e02_a = vec_perm(v0, v1, kPermLo64);
                            const __vector unsigned char e02_b = vec_perm(v2, v3, kPermLo64);
                            const __vector unsigned char e13_a = vec_perm(v0, v1, kPermHi64);
                            const __vector unsigned char e13_b = vec_perm(v2, v3, kPermHi64);
                            const __vector unsigned char a0L = vec_and(e02_a, v0F);
                            const __vector unsigned char b0L = vec_and(e02_b, v0F);
                            const __vector unsigned char a0H = vec_sr(e02_a, v4);
                            const __vector unsigned char b0H = vec_sr(e02_b, v4);
                            const __vector unsigned char a1L = vec_and(e13_a, v0F);
                            const __vector unsigned char b1L = vec_and(e13_b, v0F);
                            const __vector unsigned char a1H = vec_sr(e13_a, v4);
                            const __vector unsigned char b1H = vec_sr(e13_b, v4);
                            vec_st(vec_perm(a0L, b0L, kT4Out0), static_cast<int>(x +  0u), idxRow0);
                            vec_st(vec_perm(a0L, b0L, kT4Out1), static_cast<int>(x + 16u), idxRow0);
                            vec_st(vec_perm(a1L, b1L, kT4Out0), static_cast<int>(x +  0u), idxRow1);
                            vec_st(vec_perm(a1L, b1L, kT4Out1), static_cast<int>(x + 16u), idxRow1);
                            vec_st(vec_perm(b0H, a0H, kT4Out0), static_cast<int>(x +  0u), idxRow2);
                            vec_st(vec_perm(b0H, a0H, kT4Out1), static_cast<int>(x + 16u), idxRow2);
                            vec_st(vec_perm(b1H, a1H, kT4Out0), static_cast<int>(x +  0u), idxRow3);
                            vec_st(vec_perm(b1H, a1H, kT4Out1), static_cast<int>(x + 16u), idxRow3);
                        }
                        copyIdxRow(dstBase + static_cast<size_t>(y + 0u) * alloc.pitch, idxRow0, rowBytes);
                        copyIdxRow(dstBase + static_cast<size_t>(y + 1u) * alloc.pitch, idxRow1, rowBytes);
                        copyIdxRow(dstBase + static_cast<size_t>(y + 2u) * alloc.pitch, idxRow2, rowBytes);
                        copyIdxRow(dstBase + static_cast<size_t>(y + 3u) * alloc.pitch, idxRow3, rowBytes);
                    }
                }
#endif
                for (; y < texH; ++y) {
                    for (uint32_t x = 0u; x < texW; ++x) {
                        const uint32_t nib = addrPsmT4Nibble(tbp, tbw, x, y);
                        idxRow0[x] = static_cast<uint8_t>((vram[nib >> 1u] >> ((nib & 1u) * 4u)) & 0x0Fu);
                    }
                    copyIdxRow(dstBase + static_cast<size_t>(y) * alloc.pitch, idxRow0, rowBytes);
                }
            }
        } else switch (tex0.psm) {
        case GS_PSM_CT32: {
            // 2-row block-strip AltiVec unswizzle + contiguous 128-bit vec_st to GDDR3!
            uint32_t y = 0u;
#ifdef __ALTIVEC__
            if ((texW & 7u) == 0u && (texH & 1u) == 0u &&
                (reinterpret_cast<uintptr_t>(vram) & 15u) == 0u) {
                const __vector unsigned char kPermLo64 = {
                     0, 1, 2, 3, 4, 5, 6, 7, 16,17,18,19,20,21,22,23
                };
                const __vector unsigned char kPermHi64 = {
                     8, 9,10,11,12,13,14,15, 24,25,26,27,28,29,30,31
                };
                for (; y + 2u <= texH; y += 2u) {
                    const uint32_t pageRow = basePage + (y >> 5u) * tbw;
                    const uint8_t *btRow   = kBlockTable32[(y >> 3u) & 3u];
                    const uint32_t colOff  = ((y >> 1u) & 3u) * 64u;
                    auto *out0 = reinterpret_cast<uint8_t *>(rowBuf[0]);
                    auto *out1 = reinterpret_cast<uint8_t *>(rowBuf[1]);
                    for (uint32_t x = 0u; x < texW; x += 8u) {
                        if (x + 24u <= texW) {
                            const uint32_t pfX    = x + 16u;
                            const uint32_t pfPage = pageRow + (pfX >> 6u);
                            const uint32_t pfBlk  = baseBlk + btRow[(pfX >> 3u) & 7u];
                            const uint32_t pfAddr = (((pfPage + (pfBlk >> 5u)) << 13u) + ((pfBlk & 0x1Fu) << 8u) +
                                                     colOff) & (kGsVramSize - 64u);
                            __builtin_prefetch(vram + pfAddr, 0, 0);
                        }
                        const uint32_t page    = pageRow + (x >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                        const uint32_t a0 = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                             colOff) & (kGsVramSize - 64u);
                        const uint8_t *src = vram + a0;
                        const __vector unsigned char q0 = vec_ld( 0, src);
                        const __vector unsigned char q1 = vec_ld(16, src);
                        const __vector unsigned char q2 = vec_ld(32, src);
                        const __vector unsigned char q3 = vec_ld(48, src);
                        const int xo = static_cast<int>(x * 4u);
                        vec_st(vec_perm(q0, q1, kPermLo64), xo +  0, out0);
                        vec_st(vec_perm(q2, q3, kPermLo64), xo + 16, out0);
                        vec_st(vec_perm(q0, q1, kPermHi64), xo +  0, out1);
                        vec_st(vec_perm(q2, q3, kPermHi64), xo + 16, out1);
                    }
                    copyRowToGddr3(dstBase + static_cast<size_t>(y + 0u) * alloc.pitch, rowBuf[0], rowBytes);
                    copyRowToGddr3(dstBase + static_cast<size_t>(y + 1u) * alloc.pitch, rowBuf[1], rowBytes);
                }
            }
#endif
            for (; y < texH; ++y) {
                const uint32_t pageRow = basePage + (y >> 5u) * tbw;
                const uint8_t *btRow   = kBlockTable32[(y >> 3u) & 3u];
                const uint8_t *colRow  = kColumnTable32[y & 7u];
                const uint32_t colBase = static_cast<uint32_t>(colRow[0]) * 4u;
                uint32_t x = 0u;
                for (; x + 8u <= texW; x += 8u) {
                    const uint32_t page = pageRow + (x >> 6u);
                    const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                    const uint32_t a0 = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                         colBase) & (kGsVramSize - 4u);
                    const uint8_t *src = vram + a0;
                    std::memcpy(&rowBuf[0][x + 0u], src +  0u, 8u);
                    std::memcpy(&rowBuf[0][x + 2u], src + 16u, 8u);
                    std::memcpy(&rowBuf[0][x + 4u], src + 32u, 8u);
                    std::memcpy(&rowBuf[0][x + 6u], src + 48u, 8u);
                }
                for (; x < texW; ++x) {
                    const uint32_t page = pageRow + (x >> 6u);
                    const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                    const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                        static_cast<uint32_t>(colRow[x & 7u]) * 4u) & (kGsVramSize - 4u);
                    std::memcpy(&rowBuf[0][x], vram + a, 4u);
                }
                copyRowToGddr3(dstBase + static_cast<size_t>(y) * alloc.pitch, rowBuf[0], rowBytes);
            }
            break;
        }
        case GS_PSM_CT24: {
            const uint32_t ta0Shifted = static_cast<uint32_t>(state.texa.ta0) << 24u;
            const bool     aem        = state.texa.aem;
            for (uint32_t y = 0u; y < texH; ++y) {
                const uint32_t pageRow = basePage + (y >> 5u) * tbw;
                const uint8_t *btRow   = kBlockTable32[(y >> 3u) & 3u];
                const uint8_t *colRow  = kColumnTable32[y & 7u];
                const uint32_t colBase = static_cast<uint32_t>(colRow[0]) * 4u;
                auto decodeCt24 = [&](const uint8_t *p) noexcept -> uint32_t {
                    const uint32_t rgb = ps3::le_load_u32_aligned(p) & 0x00FFFFFFu;
                    const uint32_t a   = (aem && rgb == 0u) ? 0u : ta0Shifted;
                    return rgbaLeToRsxRawBytes(rgb | a);
                };
                uint32_t x = 0u;
                for (; x + 8u <= texW; x += 8u) {
                    const uint32_t page = pageRow + (x >> 6u);
                    const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                    const uint32_t a0 = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                         colBase) & (kGsVramSize - 4u);
                    const uint8_t *src = vram + a0;
                    rowBuf[0][x + 0u] = decodeCt24(src +  0u);
                    rowBuf[0][x + 1u] = decodeCt24(src +  4u);
                    rowBuf[0][x + 2u] = decodeCt24(src + 16u);
                    rowBuf[0][x + 3u] = decodeCt24(src + 20u);
                    rowBuf[0][x + 4u] = decodeCt24(src + 32u);
                    rowBuf[0][x + 5u] = decodeCt24(src + 36u);
                    rowBuf[0][x + 6u] = decodeCt24(src + 48u);
                    rowBuf[0][x + 7u] = decodeCt24(src + 52u);
                }
                for (; x < texW; ++x) {
                    const uint32_t page = pageRow + (x >> 6u);
                    const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                    const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                        static_cast<uint32_t>(colRow[x & 7u]) * 4u) & (kGsVramSize - 4u);
                    rowBuf[0][x] = decodeCt24(vram + a);
                }
                copyRowToGddr3(dstBase + static_cast<size_t>(y) * alloc.pitch, rowBuf[0], rowBytes);
            }
            break;
        }
        case GS_PSM_CT16:
        case GS_PSM_CT16S: {
            const auto &bt = (tex0.psm == GS_PSM_CT16S) ? kBlockTable16S : kBlockTable16;
            const uint32_t ta0Shifted = static_cast<uint32_t>(state.texa.ta0) << 24u;
            const uint32_t ta1Shifted = static_cast<uint32_t>(state.texa.ta1) << 24u;
            const bool     aem        = state.texa.aem;
            auto decodeCt16 = [&](uint16_t raw16) noexcept -> uint32_t {
                const uint32_t r = ((raw16 >> 0u) & 0x1Fu) << 3u;
                const uint32_t g = ((raw16 >> 5u) & 0x1Fu) << 3u;
                const uint32_t b = ((raw16 >> 10u) & 0x1Fu) << 3u;
                const uint32_t a = (raw16 & 0x8000u)
                                       ? ta1Shifted
                                       : ((aem && (raw16 & 0x7FFFu) == 0u) ? 0u : ta0Shifted);
                return rgbaLeToRsxRawBytes(r | (g << 8u) | (b << 16u) | a);
            };
            for (uint32_t y = 0u; y < texH; ++y) {
                const uint32_t pageRow = basePage + (y >> 6u) * tbw;
                const uint8_t *btRow   = bt[(y >> 3u) & 7u];
                const uint32_t colOff  = ((y >> 1u) & 3u) * 64u;
                const uint8_t *colRow  = kColumnTable16[y & 1u];
                uint32_t x = 0u;
                for (; x + 16u <= texW; x += 16u) {
                    const uint32_t page = pageRow + (x >> 6u);
                    const uint32_t blockId = baseBlk + btRow[(x >> 4u) & 3u];
                    const uint32_t blkCol = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                             colOff) & (kGsVramSize - 64u);
                    const uint8_t *src = vram + blkCol;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint16_t raw16 = ps3::le_load_u16_aligned(src + static_cast<uint32_t>(colRow[k]) * 2u);
                        rowBuf[0][x + k] = decodeCt16(raw16);
                    }
                }
                for (; x < texW; ++x) {
                    const uint32_t page = pageRow + (x >> 6u);
                    const uint32_t blockId = baseBlk + btRow[(x >> 4u) & 3u];
                    const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                        colOff + static_cast<uint32_t>(colRow[x & 15u]) * 2u) &
                                       (kGsVramSize - 2u);
                    rowBuf[0][x] = decodeCt16(ps3::le_load_u16_aligned(vram + a));
                }
                copyRowToGddr3(dstBase + static_cast<size_t>(y) * alloc.pitch, rowBuf[0], rowBytes);
            }
            break;
        }
        case GS_PSM_T8: {
            // 4-row column-strip decode (each 64B column decoded once -> 4x fewer block lookups + vec_st bursts).
            const uint32_t pagesPerRow = ((tbw >> 1u) != 0u) ? (tbw >> 1u) : 1u;
            uint32_t y = 0u;
            if ((texW & 15u) == 0u && (texH & 3u) == 0u) {
                for (; y + 4u <= texH; y += 4u) {
                    const uint32_t pageRow = basePage + (y >> 6u) * pagesPerRow;
                    const uint8_t *btRow   = kBlockTable32[(y >> 4u) & 3u];
                    const uint32_t cy      = y & 15u;
                    const uint32_t b0_0 = kColumnTable8[cy + 0u][0], b1_0 = kColumnTable8[cy + 0u][4];
                    const uint32_t b0_1 = kColumnTable8[cy + 1u][0], b1_1 = kColumnTable8[cy + 1u][4];
                    const uint32_t b0_2 = kColumnTable8[cy + 2u][0], b1_2 = kColumnTable8[cy + 2u][4];
                    const uint32_t b0_3 = kColumnTable8[cy + 3u][0], b1_3 = kColumnTable8[cy + 3u][4];
                    auto unpackRow16 = [&](uint32_t *dstR, const uint8_t *p0, const uint8_t *p1) noexcept {
                        dstR[ 0] = paletteRsx[p0[ 0]]; dstR[ 1] = paletteRsx[p0[ 4]];
                        dstR[ 2] = paletteRsx[p0[16]]; dstR[ 3] = paletteRsx[p0[20]];
                        dstR[ 4] = paletteRsx[p1[ 0]]; dstR[ 5] = paletteRsx[p1[ 4]];
                        dstR[ 6] = paletteRsx[p1[16]]; dstR[ 7] = paletteRsx[p1[20]];
                        dstR[ 8] = paletteRsx[p0[ 2]]; dstR[ 9] = paletteRsx[p0[ 6]];
                        dstR[10] = paletteRsx[p0[18]]; dstR[11] = paletteRsx[p0[22]];
                        dstR[12] = paletteRsx[p1[ 2]]; dstR[13] = paletteRsx[p1[ 6]];
                        dstR[14] = paletteRsx[p1[18]]; dstR[15] = paletteRsx[p1[22]];
                    };
                    for (uint32_t x = 0u; x < texW; x += 16u) {
                        if (x + 32u <= texW) {
                            const uint32_t pfX    = x + 32u;
                            const uint32_t pfPage = pageRow + (pfX >> 7u);
                            const uint32_t pfBlk  = baseBlk + btRow[(pfX >> 4u) & 7u];
                            const uint32_t pfAddr = (((pfPage + (pfBlk >> 5u)) << 13u) +
                                                     ((pfBlk & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                            __builtin_prefetch(vram + pfAddr + (b0_0 & ~63u), 0, 0);
                        }
                        const uint32_t page    = pageRow + (x >> 7u);
                        const uint32_t blockId = baseBlk + btRow[(x >> 4u) & 7u];
                        const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                  ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        const uint8_t *blk = vram + blkAddr;
                        unpackRow16(&rowBuf[0][x], blk + b0_0, blk + b1_0);
                        unpackRow16(&rowBuf[1][x], blk + b0_1, blk + b1_1);
                        unpackRow16(&rowBuf[2][x], blk + b0_2, blk + b1_2);
                        unpackRow16(&rowBuf[3][x], blk + b0_3, blk + b1_3);
                    }
                    copyRowToGddr3(dstBase + static_cast<size_t>(y + 0u) * alloc.pitch, rowBuf[0], rowBytes);
                    copyRowToGddr3(dstBase + static_cast<size_t>(y + 1u) * alloc.pitch, rowBuf[1], rowBytes);
                    copyRowToGddr3(dstBase + static_cast<size_t>(y + 2u) * alloc.pitch, rowBuf[2], rowBytes);
                    copyRowToGddr3(dstBase + static_cast<size_t>(y + 3u) * alloc.pitch, rowBuf[3], rowBytes);
                }
            }
            for (; y < texH; ++y) {
                const uint32_t pageRow = basePage + (y >> 6u) * pagesPerRow;
                const uint8_t *btRow   = kBlockTable32[(y >> 4u) & 3u];
                const uint32_t cy      = y & 15u;
                const uint32_t b0      = kColumnTable8[cy][0];
                const uint32_t b1      = kColumnTable8[cy][4];
                uint32_t x = 0u;
                for (; x + 16u <= texW; x += 16u) {
                    const uint32_t page = pageRow + (x >> 7u);
                    const uint32_t blockId = baseBlk + btRow[(x >> 4u) & 7u];
                    const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                              ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                    const uint8_t *p0 = vram + blkAddr + b0;
                    const uint8_t *p1 = vram + blkAddr + b1;
                    rowBuf[0][x +  0u] = paletteRsx[p0[ 0]];
                    rowBuf[0][x +  1u] = paletteRsx[p0[ 4]];
                    rowBuf[0][x +  2u] = paletteRsx[p0[16]];
                    rowBuf[0][x +  3u] = paletteRsx[p0[20]];
                    rowBuf[0][x +  4u] = paletteRsx[p1[ 0]];
                    rowBuf[0][x +  5u] = paletteRsx[p1[ 4]];
                    rowBuf[0][x +  6u] = paletteRsx[p1[16]];
                    rowBuf[0][x +  7u] = paletteRsx[p1[20]];
                    rowBuf[0][x +  8u] = paletteRsx[p0[ 2]];
                    rowBuf[0][x +  9u] = paletteRsx[p0[ 6]];
                    rowBuf[0][x + 10u] = paletteRsx[p0[18]];
                    rowBuf[0][x + 11u] = paletteRsx[p0[22]];
                    rowBuf[0][x + 12u] = paletteRsx[p1[ 2]];
                    rowBuf[0][x + 13u] = paletteRsx[p1[ 6]];
                    rowBuf[0][x + 14u] = paletteRsx[p1[18]];
                    rowBuf[0][x + 15u] = paletteRsx[p1[22]];
                }
                for (; x < texW; ++x) {
                    const uint32_t a = addrPsmT8(tbp, tbw, x, y);
                    rowBuf[0][x] = paletteRsx[vram[a]];
                }
                copyRowToGddr3(dstBase + static_cast<size_t>(y) * alloc.pitch, rowBuf[0], rowBytes);
            }
            break;
        }
        case GS_PSM_T8H: {
            // 2-row column-strip decode (each 64B column decoded once -> 2x fewer block lookups + vec_st bursts).
            uint32_t y = 0u;
            if ((texW & 7u) == 0u && (texH & 1u) == 0u) {
                for (; y + 2u <= texH; y += 2u) {
                    const uint32_t pageRow = basePage + (y >> 5u) * tbw;
                    const uint8_t *btRow   = kBlockTable32[(y >> 3u) & 3u];
                    const uint32_t colOff  = ((y >> 1u) & 3u) * 64u;
                    for (uint32_t x = 0u; x < texW; x += 8u) {
                        if (x + 24u <= texW) {
                            const uint32_t pfX    = x + 16u;
                            const uint32_t pfPage = pageRow + (pfX >> 6u);
                            const uint32_t pfBlk  = baseBlk + btRow[(pfX >> 3u) & 7u];
                            const uint32_t pfAddr = (((pfPage + (pfBlk >> 5u)) << 13u) + ((pfBlk & 0x1Fu) << 8u) +
                                                     colOff) & (kGsVramSize - 64u);
                            __builtin_prefetch(vram + pfAddr, 0, 0);
                        }
                        const uint32_t page    = pageRow + (x >> 6u);
                        const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                        const uint32_t a0 = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                             colOff) & (kGsVramSize - 64u);
                        const uint8_t *src = vram + a0;
                        rowBuf[0][x + 0u] = paletteRsx[src[ 3]];
                        rowBuf[0][x + 1u] = paletteRsx[src[ 7]];
                        rowBuf[0][x + 2u] = paletteRsx[src[19]];
                        rowBuf[0][x + 3u] = paletteRsx[src[23]];
                        rowBuf[0][x + 4u] = paletteRsx[src[35]];
                        rowBuf[0][x + 5u] = paletteRsx[src[39]];
                        rowBuf[0][x + 6u] = paletteRsx[src[51]];
                        rowBuf[0][x + 7u] = paletteRsx[src[55]];
                        rowBuf[1][x + 0u] = paletteRsx[src[11]];
                        rowBuf[1][x + 1u] = paletteRsx[src[15]];
                        rowBuf[1][x + 2u] = paletteRsx[src[27]];
                        rowBuf[1][x + 3u] = paletteRsx[src[31]];
                        rowBuf[1][x + 4u] = paletteRsx[src[43]];
                        rowBuf[1][x + 5u] = paletteRsx[src[47]];
                        rowBuf[1][x + 6u] = paletteRsx[src[59]];
                        rowBuf[1][x + 7u] = paletteRsx[src[63]];
                    }
                    copyRowToGddr3(dstBase + static_cast<size_t>(y + 0u) * alloc.pitch, rowBuf[0], rowBytes);
                    copyRowToGddr3(dstBase + static_cast<size_t>(y + 1u) * alloc.pitch, rowBuf[1], rowBytes);
                }
            }
            for (; y < texH; ++y) {
                const uint32_t pageRow = basePage + (y >> 5u) * tbw;
                const uint8_t *btRow   = kBlockTable32[(y >> 3u) & 3u];
                const uint8_t *colRow  = kColumnTable32[y & 7u];
                const uint32_t colBase = static_cast<uint32_t>(colRow[0]) * 4u;
                uint32_t x = 0u;
                for (; x + 8u <= texW; x += 8u) {
                    const uint32_t page = pageRow + (x >> 6u);
                    const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                    const uint32_t a0 = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                         colBase) & (kGsVramSize - 4u);
                    const uint8_t *src = vram + a0;
                    rowBuf[0][x + 0u] = paletteRsx[src[ 3]];
                    rowBuf[0][x + 1u] = paletteRsx[src[ 7]];
                    rowBuf[0][x + 2u] = paletteRsx[src[19]];
                    rowBuf[0][x + 3u] = paletteRsx[src[23]];
                    rowBuf[0][x + 4u] = paletteRsx[src[35]];
                    rowBuf[0][x + 5u] = paletteRsx[src[39]];
                    rowBuf[0][x + 6u] = paletteRsx[src[51]];
                    rowBuf[0][x + 7u] = paletteRsx[src[55]];
                }
                for (; x < texW; ++x) {
                    const uint32_t page = pageRow + (x >> 6u);
                    const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                    const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                        static_cast<uint32_t>(colRow[x & 7u]) * 4u) & (kGsVramSize - 4u);
                    rowBuf[0][x] = paletteRsx[vram[a + 3u]];
                }
                copyRowToGddr3(dstBase + static_cast<size_t>(y) * alloc.pitch, rowBuf[0], rowBytes);
            }
            break;
        }
        case GS_PSM_T4: {
            // 4-row column-strip shared-byte decode: each 8B VRAM read unpacks BOTH low (y+0/1)
            // and high (y+2/3) nibbles (2x fewer VRAM loads, 4x fewer block lookups, vec_st bursts!).
            const uint32_t pagesPerRow = ((tbw >> 1u) != 0u) ? (tbw >> 1u) : 1u;
            uint32_t y = 0u;
            if ((texW & 31u) == 0u && (texH & 3u) == 0u) {
                auto unpackDual8T4 = [&](const uint8_t *src8, uint32_t *dstLo, uint32_t *dstHi,
                                         uint32_t loOff, uint32_t hiOff) noexcept {
                    uint64_t w = 0ull;
                    std::memcpy(&w, src8, 8u);
                    const uint64_t wh = w >> 4u;
#if PS3_NATIVE_BIG_ENDIAN
                    dstLo[loOff +  0u] = paletteRsx[(w  >> 56u) & 0x0Fu];
                    dstLo[loOff +  8u] = paletteRsx[(w  >> 48u) & 0x0Fu];
                    dstLo[loOff + 16u] = paletteRsx[(w  >> 40u) & 0x0Fu];
                    dstLo[loOff + 24u] = paletteRsx[(w  >> 32u) & 0x0Fu];
                    dstLo[loOff +  1u] = paletteRsx[(w  >> 24u) & 0x0Fu];
                    dstLo[loOff +  9u] = paletteRsx[(w  >> 16u) & 0x0Fu];
                    dstLo[loOff + 17u] = paletteRsx[(w  >>  8u) & 0x0Fu];
                    dstLo[loOff + 25u] = paletteRsx[ w          & 0x0Fu];
                    dstHi[hiOff +  0u] = paletteRsx[(wh >> 56u) & 0x0Fu];
                    dstHi[hiOff +  8u] = paletteRsx[(wh >> 48u) & 0x0Fu];
                    dstHi[hiOff + 16u] = paletteRsx[(wh >> 40u) & 0x0Fu];
                    dstHi[hiOff + 24u] = paletteRsx[(wh >> 32u) & 0x0Fu];
                    dstHi[hiOff +  1u] = paletteRsx[(wh >> 24u) & 0x0Fu];
                    dstHi[hiOff +  9u] = paletteRsx[(wh >> 16u) & 0x0Fu];
                    dstHi[hiOff + 17u] = paletteRsx[(wh >>  8u) & 0x0Fu];
                    dstHi[hiOff + 25u] = paletteRsx[ wh         & 0x0Fu];
#else
                    dstLo[loOff +  0u] = paletteRsx[ w          & 0x0Fu];
                    dstLo[loOff +  8u] = paletteRsx[(w  >>  8u) & 0x0Fu];
                    dstLo[loOff + 16u] = paletteRsx[(w  >> 16u) & 0x0Fu];
                    dstLo[loOff + 24u] = paletteRsx[(w  >> 24u) & 0x0Fu];
                    dstLo[loOff +  1u] = paletteRsx[(w  >> 32u) & 0x0Fu];
                    dstLo[loOff +  9u] = paletteRsx[(w  >> 40u) & 0x0Fu];
                    dstLo[loOff + 17u] = paletteRsx[(w  >> 48u) & 0x0Fu];
                    dstLo[loOff + 25u] = paletteRsx[(w  >> 56u) & 0x0Fu];
                    dstHi[hiOff +  0u] = paletteRsx[ wh         & 0x0Fu];
                    dstHi[hiOff +  8u] = paletteRsx[(wh >>  8u) & 0x0Fu];
                    dstHi[hiOff + 16u] = paletteRsx[(wh >> 16u) & 0x0Fu];
                    dstHi[hiOff + 24u] = paletteRsx[(wh >> 24u) & 0x0Fu];
                    dstHi[hiOff +  1u] = paletteRsx[(wh >> 32u) & 0x0Fu];
                    dstHi[hiOff +  9u] = paletteRsx[(wh >> 40u) & 0x0Fu];
                    dstHi[hiOff + 17u] = paletteRsx[(wh >> 48u) & 0x0Fu];
                    dstHi[hiOff + 25u] = paletteRsx[(wh >> 56u) & 0x0Fu];
#endif
                };
                for (; y + 4u <= texH; y += 4u) {
                    const uint32_t pageRow = basePage + (y >> 7u) * pagesPerRow;
                    const uint8_t *btRow   = kBlockTable16[(y >> 4u) & 7u];
                    const uint32_t cy      = y & 15u;
                    const uint32_t b0_0    = static_cast<uint32_t>(kColumnTable4[cy + 0u][0]) >> 1u;
                    const uint32_t b1_0    = static_cast<uint32_t>(kColumnTable4[cy + 0u][4]) >> 1u;
                    const uint32_t b0_1    = static_cast<uint32_t>(kColumnTable4[cy + 1u][0]) >> 1u;
                    const uint32_t b1_1    = static_cast<uint32_t>(kColumnTable4[cy + 1u][4]) >> 1u;
                    for (uint32_t x = 0u; x < texW; x += 32u) {
                        const uint32_t page    = pageRow + (x >> 7u);
                        const uint32_t blockId = baseBlk + btRow[(x >> 5u) & 3u];
                        const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                  ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        const uint8_t *blk = vram + blkAddr;
                        unpackDual8T4(blk + b0_0 +  0u, rowBuf[0], rowBuf[2], x + 0u, x + 4u);
                        unpackDual8T4(blk + b0_0 + 16u, rowBuf[0], rowBuf[2], x + 2u, x + 6u);
                        unpackDual8T4(blk + b1_0 +  0u, rowBuf[0], rowBuf[2], x + 4u, x + 0u);
                        unpackDual8T4(blk + b1_0 + 16u, rowBuf[0], rowBuf[2], x + 6u, x + 2u);
                        unpackDual8T4(blk + b0_1 +  0u, rowBuf[1], rowBuf[3], x + 0u, x + 4u);
                        unpackDual8T4(blk + b0_1 + 16u, rowBuf[1], rowBuf[3], x + 2u, x + 6u);
                        unpackDual8T4(blk + b1_1 +  0u, rowBuf[1], rowBuf[3], x + 4u, x + 0u);
                        unpackDual8T4(blk + b1_1 + 16u, rowBuf[1], rowBuf[3], x + 6u, x + 2u);
                    }
                    copyRowToGddr3(dstBase + static_cast<size_t>(y + 0u) * alloc.pitch, rowBuf[0], rowBytes);
                    copyRowToGddr3(dstBase + static_cast<size_t>(y + 1u) * alloc.pitch, rowBuf[1], rowBytes);
                    copyRowToGddr3(dstBase + static_cast<size_t>(y + 2u) * alloc.pitch, rowBuf[2], rowBytes);
                    copyRowToGddr3(dstBase + static_cast<size_t>(y + 3u) * alloc.pitch, rowBuf[3], rowBytes);
                }
            }
            for (; y < texH; ++y) {
                const uint32_t pageRow = basePage + (y >> 7u) * pagesPerRow;
                const uint8_t *btRow   = kBlockTable16[(y >> 4u) & 7u];
                const uint32_t cy      = y & 15u;
                const uint32_t shift   = ((y & 2u) != 0u) ? 4u : 0u;
                const uint32_t b0      = static_cast<uint32_t>(kColumnTable4[cy][0]) >> 1u;
                const uint32_t b1      = static_cast<uint32_t>(kColumnTable4[cy][4]) >> 1u;
                auto unpack8T4 = [&](const uint8_t *src8, uint32_t dstOff) noexcept {
                    uint64_t w = 0ull;
                    std::memcpy(&w, src8, 8u);
                    w >>= shift;
#if PS3_NATIVE_BIG_ENDIAN
                    rowBuf[0][dstOff +  0u] = paletteRsx[(w >> 56u) & 0x0Fu];
                    rowBuf[0][dstOff +  8u] = paletteRsx[(w >> 48u) & 0x0Fu];
                    rowBuf[0][dstOff + 16u] = paletteRsx[(w >> 40u) & 0x0Fu];
                    rowBuf[0][dstOff + 24u] = paletteRsx[(w >> 32u) & 0x0Fu];
                    rowBuf[0][dstOff +  1u] = paletteRsx[(w >> 24u) & 0x0Fu];
                    rowBuf[0][dstOff +  9u] = paletteRsx[(w >> 16u) & 0x0Fu];
                    rowBuf[0][dstOff + 17u] = paletteRsx[(w >>  8u) & 0x0Fu];
                    rowBuf[0][dstOff + 25u] = paletteRsx[ w         & 0x0Fu];
#else
                    rowBuf[0][dstOff +  0u] = paletteRsx[ w         & 0x0Fu];
                    rowBuf[0][dstOff +  8u] = paletteRsx[(w >>  8u) & 0x0Fu];
                    rowBuf[0][dstOff + 16u] = paletteRsx[(w >> 16u) & 0x0Fu];
                    rowBuf[0][dstOff + 24u] = paletteRsx[(w >> 24u) & 0x0Fu];
                    rowBuf[0][dstOff +  1u] = paletteRsx[(w >> 32u) & 0x0Fu];
                    rowBuf[0][dstOff +  9u] = paletteRsx[(w >> 40u) & 0x0Fu];
                    rowBuf[0][dstOff + 17u] = paletteRsx[(w >> 48u) & 0x0Fu];
                    rowBuf[0][dstOff + 25u] = paletteRsx[(w >> 56u) & 0x0Fu];
#endif
                };
                uint32_t x = 0u;
                for (; x + 32u <= texW; x += 32u) {
                    const uint32_t page = pageRow + (x >> 7u);
                    const uint32_t blockId = baseBlk + btRow[(x >> 5u) & 3u];
                    const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                              ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                    const uint8_t *blk = vram + blkAddr;
                    unpack8T4(blk + b0 +  0u, x + 0u);
                    unpack8T4(blk + b0 + 16u, x + 2u);
                    unpack8T4(blk + b1 +  0u, x + 4u);
                    unpack8T4(blk + b1 + 16u, x + 6u);
                }
                for (; x < texW; ++x) {
                    const uint32_t nib = addrPsmT4Nibble(tbp, tbw, x, y);
                    const uint32_t byteAddr = nib >> 1u;
                    const uint32_t idx = (static_cast<uint32_t>(vram[byteAddr]) >> ((nib & 1u) * 4u)) & 0x0Fu;
                    rowBuf[0][x] = paletteRsx[idx];
                }
                copyRowToGddr3(dstBase + static_cast<size_t>(y) * alloc.pitch, rowBuf[0], rowBytes);
            }
            break;
        }
        case GS_PSM_T4HL:
        case GS_PSM_T4HH: {
            const uint32_t shift = (tex0.psm == GS_PSM_T4HH) ? 4u : 0u;
            for (uint32_t y = 0u; y < texH; ++y) {
                const uint32_t pageRow = basePage + (y >> 5u) * tbw;
                const uint8_t *btRow   = kBlockTable32[(y >> 3u) & 3u];
                const uint8_t *colRow  = kColumnTable32[y & 7u];
                const uint32_t colBase = static_cast<uint32_t>(colRow[0]) * 4u;
                uint32_t x = 0u;
                for (; x + 8u <= texW; x += 8u) {
                    const uint32_t page = pageRow + (x >> 6u);
                    const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                    const uint32_t a0 = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                         colBase) & (kGsVramSize - 4u);
                    const uint8_t *src = vram + a0;
                    rowBuf[0][x + 0u] = paletteRsx[(src[ 3] >> shift) & 0x0Fu];
                    rowBuf[0][x + 1u] = paletteRsx[(src[ 7] >> shift) & 0x0Fu];
                    rowBuf[0][x + 2u] = paletteRsx[(src[19] >> shift) & 0x0Fu];
                    rowBuf[0][x + 3u] = paletteRsx[(src[23] >> shift) & 0x0Fu];
                    rowBuf[0][x + 4u] = paletteRsx[(src[35] >> shift) & 0x0Fu];
                    rowBuf[0][x + 5u] = paletteRsx[(src[39] >> shift) & 0x0Fu];
                    rowBuf[0][x + 6u] = paletteRsx[(src[51] >> shift) & 0x0Fu];
                    rowBuf[0][x + 7u] = paletteRsx[(src[55] >> shift) & 0x0Fu];
                }
                for (; x < texW; ++x) {
                    const uint32_t page = pageRow + (x >> 6u);
                    const uint32_t blockId = baseBlk + btRow[(x >> 3u) & 7u];
                    const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                        static_cast<uint32_t>(colRow[x & 7u]) * 4u) & (kGsVramSize - 4u);
                    const uint32_t idx = (static_cast<uint32_t>(vram[a + 3u]) >> shift) & 0x0Fu;
                    rowBuf[0][x] = paletteRsx[idx];
                }
                copyRowToGddr3(dstBase + static_cast<size_t>(y) * alloc.pitch, rowBuf[0], rowBytes);
            }
            break;
        }
        default: {
            // Fallback for Z-as-texture or unrecognized format: read via ReadVramUnlocked.
            for (uint32_t y = 0u; y < texH; ++y) {
                for (uint32_t x = 0u; x < texW; ++x) {
                    const uint32_t val = ReadVramUnlocked(tex0.psm, tbp, tbw, x, y);
                    rowBuf[0][x] = rgbaLeToRsxRawBytes(applyTexaLe(state.texa, tex0.psm, val));
                }
                copyRowToGddr3(dstBase + static_cast<size_t>(y) * alloc.pitch, rowBuf[0], rowBytes);
            }
            break;
        }
        }

        // Flush Cell PPU write-combining buffers to GDDR3 and invalidate RSX Texture L2
        // on EVERY newly decoded texture so real PS3 NV40 silicon never samples stale cache lines.
        ppuGddrWriteBarrier();
        texCacheNeedsInvalidate = true;

        const uint32_t stamp = ++texLruClock;
        l2Victim.key           = l2Key;
        l2Victim.cpuPtr        = alloc.cpu_ptr;
        l2Victim.rsxOffset     = alloc.rsx_offset;
        l2Victim.poolOffset    = allocPoolOff;
        l2Victim.pitch         = alloc.pitch;
        l2Victim.ringGen       = alloc.ring_gen;
        l2Victim.buddyOrder    = allocOrder;
        if (++l2Victim.gen == 0u)
            l2Victim.gen = 1u;
        const bool decodedAllOpaque =
            (indexed && !useB8)
                ? palAllOpaque
                : (!indexed && tex0.psm == GS_PSM_CT24 && !state.texa.aem && state.texa.ta0 >= 0x80u);
        l2Victim.lruStamp       = stamp;
        l2Victim.lastUseVtxSeq  = dev.vtx_seq + 2u;
        l2Victim.allOpaqueAlpha = decodedAllOpaque;
        l2Victim.valid          = true;
        SyncContentTag(l2VictimIdx, l2Victim);

        victim->key                   = key;
        victim->l2Idx                 = l2VictimIdx;
        victim->l2Gen                 = l2Victim.gen;
        victim->rsxOffset             = alloc.rsx_offset;
        victim->pitch                 = alloc.pitch;
        victim->ringGen               = alloc.ring_gen;
        victim->decodedEpoch          = globalEpoch;
        victim->cpuCheckedUploadEpoch = cpuUploadEpoch;
        victim->lruStamp              = stamp;
        std::memcpy(victim->pageMask, readPages.pages, sizeof(readPages.pages));
        victim->blkMask               = readPages.blocks;
        victim->allOpaqueAlpha        = decodedAllOpaque;
        victim->valid                 = true;
        syncTag(victimWay, *victim);
        if (outAllOpaque)
            *outAllOpaque = useB8 ? b8AllOpaque : decodedAllOpaque;
        if (profResOn)
            profResDecNs += ps3::vsync::fastTicks() - tL20;
        rememberLast(victim);
        return victim;
    }

    // -------------------------------------------------------------------------
    // Flush queued vertices to RSX FIFO
    // -------------------------------------------------------------------------
    inline u32 *EmitDepthStateFifo(u32 *cmd, bool zte, uint32_t ztst, bool zwrite) const noexcept
    {
        const uint32_t effZtst = zte ? ztst : 1u; // ZTE=0 behaves as ALWAYS
        // RSX Errata #7: Depth write with ZTE=0 REQUIRES depth test enabled with GCM_ALWAYS!
        return rsx_fifo_set_depth_state(cmd, zte ? 1u : 0u, zwrite ? 1u : 0u, mapZtstToGcm(effZtst));
    }

    inline u32 *EmitBlendStateFifo(u32 *cmd, const RsxBlendConfig &bc) const noexcept
    {
        if (!bc.enabled)
            return rsx_fifo_set_blend_enable(cmd, GCM_FALSE);
        cmd = rsx_fifo_set_blend_enable(cmd, GCM_TRUE);
        cmd = rsx_fifo_set_blend_equation(cmd, bc.eqRgb, bc.eqAlpha);
        cmd = rsx_fifo_set_blend_func(cmd, bc.srcRgb, bc.dstRgb, bc.srcAlpha, bc.dstAlpha);
        if (bc.usesBlendCol)
            cmd = rsx_fifo_set_blend_color(cmd, bc.blendColor, 0u);
        return cmd;
    }

    void ApplyDepthState(bool zte, uint32_t ztst, bool zwrite)
    {
        gcmContextData *ctx = dev.ctx;
        rsxkit_reserve_inline(ctx, 8u);
        ctx->current = EmitDepthStateFifo(ctx->current, zte, ztst, zwrite);
    }

    void ApplyBlendState(const RsxBlendConfig &bc)
    {
        gcmContextData *ctx = dev.ctx;
        rsxkit_reserve_inline(ctx, 16u);
        ctx->current = EmitBlendStateFifo(ctx->current, bc);
    }

    static inline bool IsIdentityScreenUvBatch(const RsxGsVertex *verts, uint32_t count,
                                               uint32_t rtW, uint32_t rtH) noexcept
    {
        if (count == 0u || count > 512u || rtW == 0u || rtH == 0u)
            return false;
        const float fw = static_cast<float>(rtW);
        const float fh = static_cast<float>(rtH);
        for (uint32_t i = 0u; i < count; ++i) {
            const RsxGsVertex &v = verts[i];
            if (v.q != 1.0f)
                return false;
            const float dx = v.u * fw - v.x;
            const float dy = v.v * fh - v.y;
            if (dx < -1.25f || dx > 1.25f || dy < -1.25f || dy > 1.25f)
                return false;
        }
        return true;
    }

    uint32_t EnsureComposedT8hLutSlot(uint64_t clutHash, const uint8_t fAlpha[256]) noexcept
    {
        for (uint32_t i = 0u; i < kT8hLutSlots; ++i) {
            T8hLutSlot &s = t8hLutSlots[i];
            if (s.valid && s.clutHash == clutHash) {
                s.lastUseSeq = dev.vtx_seq + 1u;
                s.lruStamp   = ++t8hLutClock;
                return t8hLutRingOff + i * kT8hLutBytes;
            }
        }
        const uint32_t doneSeq = rsx_vtx_done_seq();
        uint32_t chosen = UINT32_MAX;
        uint32_t bestLru = UINT32_MAX;
        uint32_t oldestSlot = 0u;
        uint32_t oldestSeq  = UINT32_MAX;
        for (uint32_t i = 0u; i < kT8hLutSlots; ++i) {
            const T8hLutSlot &s = t8hLutSlots[i];
            if (!s.valid) {
                chosen = i;
                break;
            }
            if (static_cast<int32_t>(doneSeq - s.lastUseSeq) >= 0) {
                if (chosen == UINT32_MAX || s.lruStamp < bestLru) {
                    bestLru = s.lruStamp;
                    chosen  = i;
                }
            } else if (oldestSeq == UINT32_MAX || static_cast<int32_t>(s.lastUseSeq - oldestSeq) < 0) {
                oldestSeq  = s.lastUseSeq;
                oldestSlot = i;
            }
        }
        if (chosen == UINT32_MAX) {
            if (static_cast<int32_t>(dev.vtx_seq - oldestSeq) < 0) {
                dev.vtx_seq = oldestSeq;
                rsx_emit_label(&dev, RSX_LABEL_VTX_RING, dev.vtx_seq, 1);
            }
            ScopedExclTimer profGate(g_rsxProfGateNs);
            rsx_vtx_wait_seq(oldestSeq);
            chosen = oldestSlot;
        }

        alignas(16) uint32_t rowBuf[256];
        uint8_t cur[256];
        for (uint32_t i = 0u; i < 256u; ++i)
            cur[i] = static_cast<uint8_t>(i);
        auto *dstBase = static_cast<uint8_t *>(t8hLutRingVram) + static_cast<size_t>(chosen) * kT8hLutBytes;
        for (uint32_t r = 0u; r < 8u; ++r) {
            for (uint32_t i = 0u; i < 256u; ++i)
                rowBuf[i] = static_cast<uint32_t>(cur[i]) << 24u; // A channel for identity remap
            copyRowToGddr3(dstBase + static_cast<size_t>(r) * kT8hLutPitch, rowBuf, kT8hLutPitch);
            if (r < 7u) {
                for (uint32_t i = 0u; i < 256u; ++i)
                    cur[i] = fAlpha[cur[i]];
            }
        }
        ppuGddrWriteBarrier();

        T8hLutSlot &slot = t8hLutSlots[chosen];
        slot.clutHash   = clutHash;
        slot.lastUseSeq = dev.vtx_seq + 1u;
        slot.lruStamp   = ++t8hLutClock;
        slot.valid      = true;
        return t8hLutRingOff + chosen * kT8hLutBytes;
    }

    void ResolvePendingT8hCompose() noexcept
    {
        if (!pendingT8h.active)
            return;
        pendingT8h.active = false;
        const uint32_t passes = pendingT8h.passCount;
        if (passes == 0u || !dev.ctx || !t8hComposeFp || !t8hLutRingVram)
            return;

        ColorTarget *dstRt = FindColorTarget(pendingT8h.dstFbp);
        DepthTarget *dstZt = FindDepthTarget(pendingT8h.dstZbp);
        if (!dstRt || !dstZt || !scratchRtPtr)
            return;

        const uint32_t lutOff = EnsureComposedT8hLutSlot(pendingT8h.clutHash, pendingT8h.fAlpha);

        gcmContextData *ctx = dev.ctx;
        rsx_bind_color_depth_target(&dev,
                                    dstRt->rsxOffset, dstRt->pitch,
                                    dstZt->rsxOffset, dstZt->pitch,
                                    dstRt->width, dstRt->height);
        rsxkit_reserve(ctx, 32u);
        rsxSetWaitForIdle(ctx);
        rsxInvalidateTextureCache(ctx, GCM_INVALIDATE_TEXTURE);
        texCacheNeedsInvalidate = false;

        rsx_blit_t8h_compose_to_current_target(&dev,
                                               scratchRtOff, dstRt->pitch,
                                               dstRt->width, dstRt->height,
                                               lutOff, kT8hLutPitch,
                                               t8hComposeFp, t8hComposeFpOff);
        ++stats.drawCalls;
        ++drawsSinceFlush;
        ++drawsSinceGate;

        dstRt->hasGpuContent   = true;
        dstRt->gpuWriteEpoch   = ++globalEpoch;
        dstRt->needsTexBarrier = true;
        dstRt->lastUseStamp    = ++rtUseClock;

        rtTargetBound      = true;
        boundDstFbp        = dstRt->fbp;
        boundDstZbp        = dstZt->zbp;
        boundRtW           = dstRt->width;
        boundRtH           = dstRt->height;
        hwAlphaTestEnabled = false;
        hwAlphaTestDirty   = false;
        mainVpBound        = false;
        boundFpId          = -1;
        vtxSliceBound      = false;
        scissorDirty       = true;
        blendDirty         = true;
        depthDirty         = true;
        colorMaskDirty     = true;
        tex0ImgDirty       = true;
        tex0FiltDirty      = true;
        tex0WrapDirty      = true;
        tex1Bound          = false;
        vpConstsDirty      = true;
        boundTexOffset     = UINT32_MAX;
        boundTexFormat     = 0u;
        boundClutRow       = UINT16_MAX;

        static uint32_t s_t8hCompLog = 0u;
        if (passes >= 2u && s_t8hCompLog < 8u) {
            ++s_t8hCompLog;
            godhand::ps3::ttyLog(
                "[RSX-T8H-COMPOSE #%u] fbp=%u passes=%u (saved %u copies & %u WaitForIdle!)",
                s_t8hCompLog, dstRt->fbp, passes, passes - 1u, (passes - 1u) * 2u);
        }
    }

    void FlushBatch()
    {
        if (!hasBatch || batchVertCount == 0u || !batchBasePtr) {
            hasBatch = false;
            batchVertCount = 0u;
            selfRttActive = false;
            return;
        }
        ScopedExclTimer profFl(g_rsxProfFlNs);
        if (!EnsureRsxInit()) {
            hasBatch = false;
            batchVertCount = 0u;
            selfRttActive = false;
            return;
        }

        ColorTarget *dstRt = FindColorTarget(batchKey.dstFbp);
        DepthTarget *dstZt = FindDepthTarget(batchKey.dstZbp);
        if (!dstRt || !dstZt) {
            if (pendingT8h.active)
                ResolvePendingT8hCompose();
            hasBatch = false;
            batchVertCount = 0u;
            selfRttActive = false;
            return;
        }

        gcmContextData *ctx = dev.ctx;
        const bool isSelfRtt = (batchKey.textured && batchKey.texIsRtt && batchKey.texFbp == batchKey.dstFbp);
        if (isSelfRtt && !EnsureScratchRt()) {
            if (pendingT8h.active)
                ResolvePendingT8hCompose();
            hasBatch = false;
            batchVertCount = 0u;
            selfRttActive = false;
            return;
        }

        // Vertices were emitted directly into dev.vtx_mem[batchSliceIdx] (or dev.spu_vtx_mem)
        // at batchStartVert. Commit dev.vtx_slice_used BEFORE any isSelfRtt/compose blit quad allocation
        // (skipping for SPE 0's virtual slice kSpuRsxVtxSliceId).
        const uint32_t vtxCount = batchVertCount;
        const uint32_t vtxBytes = vtxCount * static_cast<uint32_t>(sizeof(RsxGsVertex));
        if (batchSliceIdx < RSX_VTX_RING_SLICES)
            dev.vtx_slice_used += vtxBytes;

        // Pass 26: 100% bit-exact 2D-LUT multi-pass self-RTT T8H alpha composer!
        // Collapses repeated depth-tested T8H LUT passes (God Hand's 6 DoF Z-slices on fbp=320)
        // into 1 initial blit + K fast Early-Z additive counter quads + 1 single 2D-LUT resolve.
        const bool isSelfT8hComposeCand =
            isSelfRtt &&
            batchKey.texIsB8 &&
            (t8hComposeFp != nullptr) &&
            (t8hLutRingVram != nullptr) &&
            (clutAtlasVram != nullptr) &&
            (batchSliceIdx < RSX_VTX_RING_SLICES) &&
            (batchKey.colorMask == GCM_COLOR_MASK_A) &&
            !batchKey.abe &&
            (!batchKey.ate || batchKey.atst == 1u) &&
            (batchKey.zte != 0u) &&
            !batchKey.zwrite &&
            !batchKey.linearFilt &&
            (batchKey.vp.fogParams[3] == 0.0f) &&
            (batchKey.vp.repOff[2] == 0.0f && batchKey.vp.repOff[3] == 0.0f) &&
            (batchKey.vp.shadeMul[0] == 0.0f && batchKey.vp.shadeMul[1] == 0.0f &&
             batchKey.vp.shadeMul[2] == 1.0f && batchKey.vp.shadeMul[3] == 1.0f) &&
            (batchKey.vp.shadeAdd[0] == 0.0f && batchKey.vp.shadeAdd[1] == 0.0f &&
             batchKey.vp.shadeAdd[2] == 1.0f) &&
            (batchKey.texW == dstRt->width && batchKey.texH == dstRt->height) &&
            IsIdentityScreenUvBatch(batchBasePtr, vtxCount, dstRt->width, dstRt->height);

        if (__builtin_expect(pendingT8h.active, 0)) {
            const bool canExtend =
                isSelfT8hComposeCand &&
                pendingT8h.dstFbp == batchKey.dstFbp &&
                pendingT8h.dstZbp == batchKey.dstZbp &&
                pendingT8h.clutRow == batchKey.clutRow &&
                pendingT8h.clutHash == clutRowHash[batchKey.clutRow] &&
                pendingT8h.passCount < 7u;
            if (!canExtend)
                ResolvePendingT8hCompose();
        }

        if (__builtin_expect(isSelfT8hComposeCand, 0)) {
            if (!pendingT8h.active) {
                rsx_bind_color_depth_target(&dev,
                                            scratchRtOff, dstRt->pitch,
                                            dstZt->rsxOffset, dstZt->pitch,
                                            dstRt->width, dstRt->height);
                rsxkit_reserve(ctx, 32u);
                rsxSetWaitForIdle(ctx);
                rsxInvalidateTextureCache(ctx, GCM_INVALIDATE_TEXTURE);
                texCacheNeedsInvalidate = false;

                // Single blit: dstRt.A -> scratchRt.R AND zero scratchRt.A (counter K=0)!
                const uint32_t capRemap = GCM_TEXTURE_REMAP_MODE(
                    GCM_TEXTURE_REMAP_ORDER_XYXY,
                    GCM_TEXTURE_REMAP_COLOR_A, GCM_TEXTURE_REMAP_COLOR_A,
                    GCM_TEXTURE_REMAP_COLOR_G, GCM_TEXTURE_REMAP_COLOR_B,
                    GCM_TEXTURE_REMAP_TYPE_ZERO,  // out.A = 0
                    GCM_TEXTURE_REMAP_TYPE_REMAP, // out.R = src.A
                    GCM_TEXTURE_REMAP_TYPE_ZERO,  // out.G = 0
                    GCM_TEXTURE_REMAP_TYPE_ZERO); // out.B = 0
                rsx_blit_texture_to_current_target_ex(&dev,
                                                      dstRt->rsxOffset, dstRt->pitch,
                                                      dstRt->width, dstRt->height, capRemap,
                                                      0.0f, 0.0f, 1.0f, 1.0f, 0, 0);
                dstRt->needsTexBarrier = false;
                scratchRtSourceFbp     = UINT32_MAX;
                scratchRtSourceEpoch   = 0u;
                ++stats.rttBarriers;
                g_rsxProfSelfSnaps.fetch_add(1ull, std::memory_order_relaxed);
                if (profFrameState == 2)
                    ++profSelfSnaps;

                pendingT8h.active        = true;
                pendingT8h.dstFbp        = batchKey.dstFbp;
                pendingT8h.dstZbp        = batchKey.dstZbp;
                pendingT8h.clutRow       = batchKey.clutRow;
                pendingT8h.clutHash      = clutRowHash[batchKey.clutRow];
                pendingT8h.passCount     = 0u;
                pendingT8h.boundSliceIdx = UINT32_MAX;
                pendingT8h.boundSliceSeq = UINT32_MAX;
                pendingT8h.scDirty       = true;
                pendingT8h.depthDirty    = true;
                const uint16_t palOwner = clutRowOwnerPal[batchKey.clutRow];
                const uint32_t *pal = (palOwner < clutPalCache.size())
                    ? clutPalCache[palOwner].paletteRsx
                    : reinterpret_cast<const uint32_t *>(
                          static_cast<const uint8_t *>(clutAtlasVram) +
                          static_cast<size_t>(batchKey.clutRow) * kClutAtlasPitch);
                for (uint32_t ci = 0u; ci < 256u; ++ci)
                    pendingT8h.fAlpha[ci] = static_cast<uint8_t>(pal[ci] & 0xFFu);

                // Configure scratchRt + dstZt for fast Early-Z additive +32 alpha counting.
                rsxkit_reserve(ctx, 192u);
                rsxLoadVertexProgram(ctx, mainVp, mainVpUcode);
                rsxLoadFragmentProgramLocation(ctx, untexFastFp, untexFastFpOff, GCM_LOCATION_RSX);
                rsxSetColorMask(ctx, GCM_COLOR_MASK_A);
                rsxSetBlendEnable(ctx, GCM_TRUE);
                rsxSetBlendEquation(ctx, GCM_FUNC_ADD, GCM_FUNC_ADD);
                rsxSetBlendFunc(ctx, GCM_ONE, GCM_ONE, GCM_ONE, GCM_ONE);
                rsxSetAlphaTestEnable(ctx, GCM_FALSE);
                rsx_load_vp_consts(ctx, mainVpConst0, 9u, &batchKey.vp.vpScaleOff[0]);

                InvalidateRsxStateCache();
            }

            // Stamp exact +32 (0x20) step alpha onto this pass's quad vertices.
            for (uint32_t vi = 0u; vi < vtxCount; ++vi)
                batchBasePtr[vi].a = 32u;

            rsxkit_reserve(ctx, 96u);
            if (pendingT8h.boundSliceIdx != batchSliceIdx || pendingT8h.boundSliceSeq != dev.vtx_seq) {
                const uint32_t sliceIoBase = dev.vtx_io_offset + batchSliceIdx * dev.vtx_slice_size;
                constexpr u8 kStride = static_cast<u8>(sizeof(RsxGsVertex));
                rsxBindVertexArrayAttrib(ctx, GCM_VERTEX_ATTRIB_POS,    0, sliceIoBase + static_cast<uint32_t>(offsetof(RsxGsVertex, x)),   kStride, 4, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_CELL);
                rsxBindVertexArrayAttrib(ctx, GCM_VERTEX_ATTRIB_COLOR0, 0, sliceIoBase + static_cast<uint32_t>(offsetof(RsxGsVertex, r)),   kStride, 4, GCM_VERTEX_DATA_TYPE_U8,  GCM_LOCATION_CELL);
                rsxBindVertexArrayAttrib(ctx, GCM_VERTEX_ATTRIB_COLOR1, 0, sliceIoBase + static_cast<uint32_t>(offsetof(RsxGsVertex, fog)), kStride, 4, GCM_VERTEX_DATA_TYPE_U8,  GCM_LOCATION_CELL);
                rsxBindVertexArrayAttrib(ctx, GCM_VERTEX_ATTRIB_TEX0,   0, sliceIoBase + static_cast<uint32_t>(offsetof(RsxGsVertex, u)),   kStride, 2, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_CELL);
                rsx_invalidate_vertex_cache_full(ctx);
                pendingT8h.boundSliceIdx = batchSliceIdx;
                pendingT8h.boundSliceSeq = dev.vtx_seq;
            }
            if (pendingT8h.scDirty ||
                pendingT8h.scX != batchKey.scX || pendingT8h.scY != batchKey.scY ||
                pendingT8h.scW != batchKey.scW || pendingT8h.scH != batchKey.scH) {
                rsxSetScissor(ctx, batchKey.scX, batchKey.scY, batchKey.scW, batchKey.scH);
                pendingT8h.scX     = batchKey.scX;
                pendingT8h.scY     = batchKey.scY;
                pendingT8h.scW     = batchKey.scW;
                pendingT8h.scH     = batchKey.scH;
                pendingT8h.scDirty = false;
            }
            if (pendingT8h.depthDirty || pendingT8h.ztst != batchKey.ztst) {
                ApplyDepthState(true, batchKey.ztst, false);
                pendingT8h.ztst       = batchKey.ztst;
                pendingT8h.depthDirty = false;
            }

            rsx_draw_arrays_fast(ctx, GCM_TYPE_TRIANGLES, batchStartVert, vtxCount);
            ++pendingT8h.passCount;
            ++stats.drawCalls;
            ++drawsSinceFlush;
            ++drawsSinceGate;

            hasBatch                = false;
            batchVertsInsideScissor = false;
            batchHasLowVtxAlpha     = false;
            selfRttActive           = false;
            batchVertCount          = 0u;
            batchBasePtr            = nullptr;
            batchCapVerts           = 0u;
            return;
        }

        uint32_t bindTexOffset = batchKey.texOffset;
        uint32_t bindTexPitch  = batchKey.texPitch;
        uint16_t bindTexW      = batchKey.texW;
        uint16_t bindTexH      = batchKey.texH;

        // Break self-RTT cyclic feedback (texFbp == dstFbp).
        if (isSelfRtt) {
            if (batchKey.texIsB8 && clutAtlasVram) {
                static uint32_t s_t8hBatchLog = 0u;
                if (s_t8hBatchLog < 12u) {
                    ++s_t8hBatchLog;
                    const uint32_t *pal = reinterpret_cast<const uint32_t *>(
                        static_cast<const uint8_t *>(clutAtlasVram) +
                        static_cast<size_t>(batchKey.clutRow) * kClutAtlasPitch);
                    auto aOf = [&](uint32_t idx) noexcept -> unsigned {
                        return static_cast<unsigned>(pal[idx] & 0xFFu);
                    };
                    const unsigned a0 = aOf(0u);
                    int badAddIdx = -1;
                    unsigned badAddVal = 0u;
                    for (uint32_t ci = 0u; ci < 256u; ++ci) {
                        const unsigned av = aOf(ci);
                        const unsigned exp = (ci + a0 <= 255u) ? (ci + a0) : 255u;
                        if (av != exp) {
                            badAddIdx = static_cast<int>(ci);
                            badAddVal = av;
                            break;
                        }
                    }
                    godhand::ps3::ttyLog(
                        "[RSX-T8H-BATCH #%u] fbp=%u z0=%.6f row=%u sc(%u,%u,%u,%u) cm=0x%x a[0,16,32,64,128,224,255]=%02x,%02x,%02x,%02x,%02x,%02x,%02x badAdd=(%d:0x%02x)",
                        s_t8hBatchLog, batchKey.dstFbp, batchBasePtr[0].z,
                        static_cast<unsigned>(batchKey.clutRow),
                        batchKey.scX, batchKey.scY, batchKey.scW, batchKey.scH,
                        batchKey.colorMask,
                        aOf(0), aOf(16), aOf(32), aOf(64), aOf(128), aOf(224), aOf(255),
                        badAddIdx, badAddVal);
                }
            }
            const uint32_t needCopyH =
                (batchKey.texIsB8 && batchKey.scY == 0u && batchKey.scH > 0u && batchKey.scH < dstRt->height)
                    ? batchKey.scH
                    : dstRt->height;
            const bool needSnapshot =
                dstRt->needsTexBarrier ||
                scratchRtSourceFbp != dstRt->fbp ||
                scratchRtSourceEpoch != dstRt->gpuWriteEpoch ||
                scratchRtWidth != dstRt->width ||
                scratchRtHeight < needCopyH ||
                scratchRtPitch != dstRt->pitch;
            if (needSnapshot) {
                rsx_bind_color_depth_target(&dev,
                                            scratchRtOff, dstRt->pitch,
                                            dstZt->rsxOffset, dstZt->pitch,
                                            dstRt->width, needCopyH);
                rsxkit_reserve(ctx, 32u);
                rsxSetWaitForIdle(ctx);
                rsxInvalidateTextureCache(ctx, GCM_INVALIDATE_TEXTURE);
                texCacheNeedsInvalidate = false;

                const uint32_t copyRemap = GCM_TEXTURE_REMAP_MODE(
                    GCM_TEXTURE_REMAP_ORDER_XYXY,
                    GCM_TEXTURE_REMAP_COLOR_A, GCM_TEXTURE_REMAP_COLOR_R,
                    GCM_TEXTURE_REMAP_COLOR_G, GCM_TEXTURE_REMAP_COLOR_B,
                    GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP,
                    GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP);
                const float copyV1 = static_cast<float>(needCopyH) / static_cast<float>(dstRt->height);
                rsx_blit_texture_to_current_target_ex(&dev,
                                                      dstRt->rsxOffset, dstRt->pitch,
                                                      dstRt->width, dstRt->height, copyRemap,
                                                      0.0f, 0.0f, 1.0f, copyV1, 0, 0);

                dstRt->needsTexBarrier = false;
                scratchRtSourceFbp     = dstRt->fbp;
                scratchRtSourceEpoch   = dstRt->gpuWriteEpoch;
                scratchRtWidth         = dstRt->width;
                scratchRtHeight        = needCopyH;
                scratchRtPitch         = dstRt->pitch;
                ++stats.rttBarriers;
                g_rsxProfSelfSnaps.fetch_add(1ull, std::memory_order_relaxed);
                if (profFrameState == 2)
                    ++profSelfSnaps;

                rsx_bind_color_depth_target(&dev,
                                            dstRt->rsxOffset, dstRt->pitch,
                                            dstZt->rsxOffset, dstZt->pitch,
                                            dstRt->width, dstRt->height);
                rtTargetBound      = true;
                boundDstFbp        = batchKey.dstFbp;
                boundDstZbp        = batchKey.dstZbp;
                boundRtW           = dstRt->width;
                boundRtH           = dstRt->height;
                hwAlphaTestEnabled = false;
                hwAlphaTestDirty   = false;

                // Ensure RSX Texture L2 sees the freshly blitted scratchRt on real PS3 hardware.
                rsxkit_reserve(ctx, 32u);
                rsxSetWaitForIdle(ctx);
                rsxInvalidateTextureCache(ctx, GCM_INVALIDATE_TEXTURE);

                // Mark exact state clobbered by rsx_blit_texture_to_current_target_ex + target bind.
                mainVpBound    = false;
                boundFpId      = -1;
                vtxSliceBound  = false;
                scissorDirty   = true;
                blendDirty     = true;
                depthDirty     = true;
                colorMaskDirty = true;
                tex0ImgDirty   = true;
                tex0FiltDirty  = true;
                tex0WrapDirty  = true;
                tex1Bound      = false;
                vpConstsDirty  = true;
                boundTexOffset = UINT32_MAX;
                boundTexFormat = 0u;
                boundClutRow   = UINT16_MAX;
            }
            // CRITICAL: NEVER bind dstRt->rsxOffset as Texture 0 while dstRt is Surface A!
            bindTexOffset = scratchRtOff;
            bindTexPitch  = dstRt->pitch;
            bindTexW      = static_cast<uint16_t>(dstRt->width);
            bindTexH      = static_cast<uint16_t>(dstRt->height);
        }

        if (!rtTargetBound) {
            rsx_bind_color_depth_target(&dev,
                                        dstRt->rsxOffset, dstRt->pitch,
                                        dstZt->rsxOffset, dstZt->pitch,
                                        dstRt->width, dstRt->height);
            rtTargetBound      = true;
            boundDstFbp        = batchKey.dstFbp;
            boundDstZbp        = batchKey.dstZbp;
            boundRtW           = dstRt->width;
            boundRtH           = dstRt->height;
            scissorDirty       = true;
            hwAlphaTestEnabled = false;
            hwAlphaTestDirty   = false;
        } else if (boundDstFbp != batchKey.dstFbp || boundDstZbp != batchKey.dstZbp) {
            const uint32_t sameDims = (boundRtW == dstRt->width && boundRtH == dstRt->height) ? 1u : 0u;
            rsx_set_ps2_surface_fast(&dev,
                                     dstRt->rsxOffset, dstRt->pitch,
                                     dstZt->rsxOffset, dstZt->pitch,
                                     dstRt->width, dstRt->height,
                                     sameDims);
            boundDstFbp  = batchKey.dstFbp;
            boundDstZbp  = batchKey.dstZbp;
            boundRtW     = dstRt->width;
            boundRtH     = dstRt->height;
            scissorDirty = true;
        }

        // Reserve plenty of FIFO space ONCE before issuing the entire draw group
        // (including draw array chunks for up to 32766 verts = 128 chunks + state words).
        const u32 drawChunks = (vtxCount + 255u) >> 8u;
        rsxkit_reserve_inline(ctx, 512u + ((drawChunks <= 2047u) ? (drawChunks + 8u) : 0u));

        if (!mainVpBound) {
            rsxLoadVertexProgram(ctx, mainVp, mainVpUcode);
            mainVpBound = true;
        }

        const bool noAlphaReject =
            !batchKey.ate || batchKey.atst == 1u ||
            (batchKey.atst == 5u && batchKey.aref == 0u) ||
            (batchKey.atst == 3u && batchKey.aref == 255u) ||
            (batchKey.texAllOpaque && !batchHasLowVtxAlpha &&
             ((batchKey.atst == 6u && batchKey.aref <= 0x7Fu) ||
              (batchKey.atst == 5u && batchKey.aref <= 0x80u)));
        const bool noUvRegionOps =
            (batchKey.vp.texClamp[0] < -1.0e4f && batchKey.vp.texClamp[1] < -1.0e4f &&
             batchKey.vp.texClamp[2] >  1.0e4f && batchKey.vp.texClamp[3] >  1.0e4f &&
             batchKey.vp.repOff[2] == 0.0f && batchKey.vp.repOff[3] == 0.0f);
        // Move AFAIL=KEEP alpha-tested draws (including all 38+ dust/smoke/particle GREATER-0 draws
        // and unscaled alpha cutouts) from KIL-based gs_tex.fpo (560B) to fast Early-Z gs_tex_fast.fpo (272B)
        // paired with native NV40 hardware alpha test!
        const bool canHwAlphaTest =
            !noAlphaReject &&
            batchKey.ate &&
            (batchKey.afail == 0u) &&
            !batchKey.texIsB8 &&
            (!batchKey.textured || noUvRegionOps) &&
            ((batchKey.atst == 6u && batchKey.aref == 0u) ||
             (batchKey.atst == 7u && batchKey.aref == 0u) ||
             (batchKey.vp.shadeAdd[2] == 1.0f));
        const int wantFp = !batchKey.textured ? ((noAlphaReject || canHwAlphaTest) ? 4 : 0)
                         : !batchKey.texIsB8  ? (((noAlphaReject || canHwAlphaTest) && noUvRegionOps) ? 5 : 1)
                         : (batchKey.linearFilt ? 3 : 2);
        if (boundFpId != wantFp) {
            if (wantFp == 0)
                rsxLoadFragmentProgramLocation(ctx, untexFp, untexFpOff, GCM_LOCATION_RSX);
            else if (wantFp == 1)
                rsxLoadFragmentProgramLocation(ctx, texFp, texFpOff, GCM_LOCATION_RSX);
            else if (wantFp == 2)
                rsxLoadFragmentProgramLocation(ctx, texPalNearFp, texPalNearFpOff, GCM_LOCATION_RSX);
            else if (wantFp == 3)
                rsxLoadFragmentProgramLocation(ctx, texPalLinFp, texPalLinFpOff, GCM_LOCATION_RSX);
            else if (wantFp == 4)
                rsxLoadFragmentProgramLocation(ctx, untexFastFp, untexFastFpOff, GCM_LOCATION_RSX);
            else
                rsxLoadFragmentProgramLocation(ctx, texFastFp, texFastFpOff, GCM_LOCATION_RSX);
            boundFpId = wantFp;
        }

        // Direct in-register FIFO pointer emission for all remaining per-draw state + draw call:
        // eliminates 10-20 out-of-line librsx.a calls (each with a 144-192B stack frame) per draw!
        u32 *cmd = ctx->current;

        if (canHwAlphaTest) {
            static constexpr u32 kGsToRsxAtst[8] = {
                GCM_NEVER, GCM_ALWAYS, GCM_LESS, GCM_LEQUAL,
                GCM_EQUAL, GCM_GEQUAL, GCM_GREATER, GCM_NOTEQUAL
            };
            const u32 wantFunc = kGsToRsxAtst[batchKey.atst & 7u];
            const u32 wantRef  = batchKey.aref;
            if (hwAlphaTestDirty || !hwAlphaTestEnabled) {
                cmd = rsx_fifo_set_alpha_test_enable(cmd, GCM_TRUE);
                hwAlphaTestEnabled = true;
            }
            if (hwAlphaTestDirty || hwAlphaFunc != wantFunc || hwAlphaRef != wantRef) {
                cmd = rsx_fifo_set_alpha_func(cmd, wantFunc, wantRef);
                hwAlphaFunc = wantFunc;
                hwAlphaRef  = wantRef;
            }
            hwAlphaTestDirty = false;
        } else if (hwAlphaTestDirty || hwAlphaTestEnabled) {
            cmd = rsx_fifo_set_alpha_test_enable(cmd, GCM_FALSE);
            hwAlphaTestEnabled = false;
            hwAlphaTestDirty   = false;
        }

        if (batchKey.textured && batchKey.texIsRtt && !isSelfRtt) {
            ColorTarget *srcRt = FindColorTarget(batchKey.texFbp);
            if (srcRt && srcRt->needsTexBarrier) {
                cmd = rsx_fifo_wait_for_idle(cmd);
                cmd = rsx_fifo_invalidate_tex_cache(cmd, GCM_INVALIDATE_TEXTURE);
                srcRt->needsTexBarrier  = false;
                texCacheNeedsInvalidate = false;
                ++stats.rttBarriers;
                g_rsxProfNonSelfBars.fetch_add(1ull, std::memory_order_relaxed);
                if (profFrameState == 2)
                    ++profNonSelfBars;
            }
        }
        if (texCacheNeedsInvalidate) {
            cmd = rsx_fifo_invalidate_tex_cache(cmd, GCM_INVALIDATE_TEXTURE);
            texCacheNeedsInvalidate = false;
        }

        // Bind texture unit 0 (and unit 1 CLUT Atlas row for native B8 / GPU-RTT T8H paletted textures)
        // with independent image / filter / wrap dirty checks.
        if (batchKey.textured) {
            const u32 wantFormat = (batchKey.texIsB8 && !batchKey.texIsRtt)
                ? (GCM_TEXTURE_FORMAT_B8 | GCM_TEXTURE_FORMAT_LIN | GCM_TEXTURE_FORMAT_NRM)
                : (GCM_TEXTURE_FORMAT_A8R8G8B8 | GCM_TEXTURE_FORMAT_LIN | GCM_TEXTURE_FORMAT_NRM);
            u32 wantRemap = 0u;
            if (batchKey.texIsB8 && !batchKey.texIsRtt) {
                // NV40/RSX B8 single-channel byte lives in input component B -> broadcast B to RGBA.
                wantRemap = GCM_TEXTURE_REMAP_MODE(
                    GCM_TEXTURE_REMAP_ORDER_XYXY,
                    GCM_TEXTURE_REMAP_COLOR_B, GCM_TEXTURE_REMAP_COLOR_B,
                    GCM_TEXTURE_REMAP_COLOR_B, GCM_TEXTURE_REMAP_COLOR_B,
                    GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP,
                    GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP);
            } else if (batchKey.texIsRtt && batchKey.texIsB8) {
                // GPU ColorTarget / scratchRt sampled as PS2 T8H (high byte = A in big-endian A8R8G8B8):
                // broadcast A to RGBA so gs_tex_pal_near.fcg reads .x = ColorTarget.A as 8-bit CLUT index!
                wantRemap = GCM_TEXTURE_REMAP_MODE(
                    GCM_TEXTURE_REMAP_ORDER_XYXY,
                    GCM_TEXTURE_REMAP_COLOR_A, GCM_TEXTURE_REMAP_COLOR_A,
                    GCM_TEXTURE_REMAP_COLOR_A, GCM_TEXTURE_REMAP_COLOR_A,
                    GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP,
                    GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP);
            } else if (batchKey.texIsRtt) {
                // GPU ColorTarget / scratchRt stored as big-endian A8R8G8B8: identity remap.
                const u32 aType = batchKey.rttOpaqueA
                                      ? GCM_TEXTURE_REMAP_TYPE_ONE
                                      : GCM_TEXTURE_REMAP_TYPE_REMAP;
                wantRemap = GCM_TEXTURE_REMAP_MODE(
                    GCM_TEXTURE_REMAP_ORDER_XYXY,
                    GCM_TEXTURE_REMAP_COLOR_A, GCM_TEXTURE_REMAP_COLOR_R,
                    GCM_TEXTURE_REMAP_COLOR_G, GCM_TEXTURE_REMAP_COLOR_B,
                    aType, GCM_TEXTURE_REMAP_TYPE_REMAP,
                    GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP);
            } else {
                // Zero-copy PS2 PSMCT32 [R,G,B,A] byte layout hardware remap:
                // byte 0 (R)->A, byte 1 (G)->R, byte 2 (B)->G, byte 3 (A)->B.
                wantRemap = GCM_TEXTURE_REMAP_MODE(
                    GCM_TEXTURE_REMAP_ORDER_XYXY,
                    GCM_TEXTURE_REMAP_COLOR_B, GCM_TEXTURE_REMAP_COLOR_A,
                    GCM_TEXTURE_REMAP_COLOR_R, GCM_TEXTURE_REMAP_COLOR_G,
                    GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP,
                    GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP);
            }

            if (tex0ImgDirty ||
                boundTexOffset != bindTexOffset ||
                boundTexPitch  != bindTexPitch ||
                boundTexW      != bindTexW ||
                boundTexH      != bindTexH ||
                boundTexRemap  != wantRemap ||
                boundTexFormat != wantFormat) {
                cmd = rsx_fifo_load_texture_2d(cmd, 0u, bindTexOffset, bindTexPitch,
                                               bindTexW, bindTexH,
                                               static_cast<u8>(wantFormat), wantRemap);
                if (tex0ImgDirty)
                    cmd = rsx_fifo_tex_control_default(cmd, 0u);

                boundTexOffset = bindTexOffset;
                boundTexPitch  = bindTexPitch;
                boundTexW      = bindTexW;
                boundTexH      = bindTexH;
                boundTexRemap  = wantRemap;
                boundTexFormat = wantFormat;
                tex0ImgDirty   = false;
            }

            // CRITICAL: NEVER enable GPU linear filtering on B8 palette index textures!
            // gs_tex_pal_lin.fcg performs exact 4-tap manual bilinear interpolation post-CLUT.
            const u8 wantFilt = (batchKey.linearFilt && !batchKey.texIsB8)
                                    ? GCM_TEXTURE_LINEAR
                                    : GCM_TEXTURE_NEAREST;
            if (tex0FiltDirty || boundTexFilt != wantFilt) {
                cmd = rsx_fifo_tex_filter_default(cmd, 0u, wantFilt);
                boundTexFilt  = wantFilt;
                tex0FiltDirty = false;
            }

            const bool canRepS = !batchKey.texIsRtt && isPowerOfTwo(bindTexW);
            const bool canRepT = !batchKey.texIsRtt && isPowerOfTwo(bindTexH);
            const u8 wantWrapS = (batchKey.wrapS == 0u && canRepS) ? GCM_TEXTURE_REPEAT : GCM_TEXTURE_CLAMP_TO_EDGE;
            const u8 wantWrapT = (batchKey.wrapT == 0u && canRepT) ? GCM_TEXTURE_REPEAT : GCM_TEXTURE_CLAMP_TO_EDGE;
            if (tex0WrapDirty || boundTexWrapS != wantWrapS || boundTexWrapT != wantWrapT) {
                cmd = rsx_fifo_tex_wrap_default(cmd, 0u, wantWrapS, wantWrapT);
                boundTexWrapS = wantWrapS;
                boundTexWrapT = wantWrapT;
                tex0WrapDirty = false;
            }

            if (batchKey.texIsB8) {
                const uint16_t row = batchKey.clutRow;
                clutRowUseSeq[row] = dev.vtx_seq + 1u;
                if (!tex1Bound || boundClutRow != row) {
                    const u32 clutRemap = GCM_TEXTURE_REMAP_MODE(
                        GCM_TEXTURE_REMAP_ORDER_XYXY,
                        GCM_TEXTURE_REMAP_COLOR_B, GCM_TEXTURE_REMAP_COLOR_A,
                        GCM_TEXTURE_REMAP_COLOR_R, GCM_TEXTURE_REMAP_COLOR_G,
                        GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP,
                        GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP);
                    cmd = rsx_fifo_load_texture_2d(
                        cmd, 1u,
                        clutAtlasOff + static_cast<uint32_t>(row) * kClutAtlasPitch,
                        kClutAtlasPitch, 256u, 1u,
                        static_cast<u8>(GCM_TEXTURE_FORMAT_A8R8G8B8 | GCM_TEXTURE_FORMAT_LIN | GCM_TEXTURE_FORMAT_NRM),
                        clutRemap);
                    if (!tex1Bound) {
                        cmd = rsx_fifo_tex_control_default(cmd, 1u);
                        cmd = rsx_fifo_tex_filter_default(cmd, 1u, GCM_TEXTURE_NEAREST);
                        cmd = rsx_fifo_tex_wrap_default(cmd, 1u, GCM_TEXTURE_CLAMP_TO_EDGE, GCM_TEXTURE_CLAMP_TO_EDGE);
                        tex1Bound = true;
                    }
                    boundClutRow = row;
                }
            } else if (__builtin_expect(fmvSlot.active && !fmvSlot.vramMaterialized &&
                                        !batchKey.texIsRtt &&
                                        bindTexOffset == fmvSlot.gddrOff[fmvSlot.activeBuf], 0)) {
                fmvSlot.bufUseSeq[fmvSlot.activeBuf] = dev.vtx_seq + 1u;
            }
        }

        // Clamped scissor (skip redundant writes).
        if (scissorDirty ||
            lastRsxKey.scX != batchKey.scX || lastRsxKey.scY != batchKey.scY ||
            lastRsxKey.scW != batchKey.scW || lastRsxKey.scH != batchKey.scH) {
            cmd = rsx_fifo_set_scissor(cmd, batchKey.scX, batchKey.scY, batchKey.scW, batchKey.scH);
            scissorDirty = false;
        }

        // Bind VTXBUF_ADDRESS ONCE per vertex-ring slice base (emitting ONE vertex-cache +
        // pre-T&L vertex-file invalidation on slice bind/wrap), then issue monotonic `first`
        // indices via rsx_fifo_draw_arrays_fast (ZERO per-draw VTXBUF_ADDRESS / 0x1710 / 0x1714!).
        const bool     isSpuSlice  = (batchSliceIdx == kSpuRsxVtxSliceId);
        const uint32_t sliceIoBase = isSpuSlice
                                         ? dev.spu_vtx_io_offset
                                         : (dev.vtx_io_offset + batchSliceIdx * dev.vtx_slice_size);
        const uint32_t curSliceSeq = isSpuSlice ? spuVtxWrapGen : dev.vtx_seq;
        if (__builtin_expect(!vtxSliceBound, 0)) {
            ctx->current = cmd;
            constexpr u8 kStride = static_cast<u8>(sizeof(RsxGsVertex));
            rsxBindVertexArrayAttrib(ctx, GCM_VERTEX_ATTRIB_POS,    0, sliceIoBase + static_cast<uint32_t>(offsetof(RsxGsVertex, x)),   kStride, 4, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_CELL);
            rsxBindVertexArrayAttrib(ctx, GCM_VERTEX_ATTRIB_COLOR0, 0, sliceIoBase + static_cast<uint32_t>(offsetof(RsxGsVertex, r)),   kStride, 4, GCM_VERTEX_DATA_TYPE_U8,  GCM_LOCATION_CELL);
            rsxBindVertexArrayAttrib(ctx, GCM_VERTEX_ATTRIB_COLOR1, 0, sliceIoBase + static_cast<uint32_t>(offsetof(RsxGsVertex, fog)), kStride, 4, GCM_VERTEX_DATA_TYPE_U8,  GCM_LOCATION_CELL);
            rsxBindVertexArrayAttrib(ctx, GCM_VERTEX_ATTRIB_TEX0,   0, sliceIoBase + static_cast<uint32_t>(offsetof(RsxGsVertex, u)),   kStride, 2, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_CELL);
            cmd = rsx_fifo_invalidate_vertex_cache_full(ctx->current);
            vtxSliceBound    = true;
            boundVtxSliceIdx = batchSliceIdx;
            boundVtxSliceSeq = curSliceSeq;
        } else if (boundVtxSliceIdx != batchSliceIdx || boundVtxSliceSeq != curSliceSeq) {
            constexpr u32 kLocCell = 0x80000000u; // GCM_LOCATION_CELL << 31
            cmd[0] = (1u << 18u) | 0x1680u;       // NV40TCL_VTXBUF_ADDRESS(0 = POS)
            cmd[1] = kLocCell | (sliceIoBase + static_cast<uint32_t>(offsetof(RsxGsVertex, x)));
            cmd[2] = (2u << 18u) | 0x168Cu;       // NV40TCL_VTXBUF_ADDRESS(3 = COLOR0, 4 = COLOR1)
            cmd[3] = kLocCell | (sliceIoBase + static_cast<uint32_t>(offsetof(RsxGsVertex, r)));
            cmd[4] = kLocCell | (sliceIoBase + static_cast<uint32_t>(offsetof(RsxGsVertex, fog)));
            cmd[5] = (1u << 18u) | 0x16A0u;       // NV40TCL_VTXBUF_ADDRESS(8 = TEX0)
            cmd[6] = kLocCell | (sliceIoBase + static_cast<uint32_t>(offsetof(RsxGsVertex, u)));
            cmd = rsx_fifo_invalidate_vertex_cache_full(cmd + 7);
            boundVtxSliceIdx = batchSliceIdx;
            boundVtxSliceSeq = curSliceSeq;
        }

        const bool curOpaquePass1Bypass =
            isOpaquePass1Blend(batchKey.abe, batchKey.alphaReg, batchKey.ate, batchKey.atst, batchKey.aref);
        const bool prevOpaquePass1Bypass =
            isOpaquePass1Blend(lastRsxKey.abe, lastRsxKey.alphaReg, lastRsxKey.ate, lastRsxKey.atst, lastRsxKey.aref);
        if (blendDirty ||
            prevOpaquePass1Bypass != curOpaquePass1Bypass ||
            lastRsxKey.abe != batchKey.abe ||
            (batchKey.abe && lastRsxKey.alphaReg != batchKey.alphaReg)) {
            const RsxBlendConfig bc = curOpaquePass1Bypass
                                          ? RsxBlendConfig{}
                                          : mapGsBlend(batchKey.abe, batchKey.alphaReg);
            cmd = EmitBlendStateFifo(cmd, bc);
            blendDirty = false;
        }

        if (depthDirty ||
            lastRsxKey.zte != batchKey.zte ||
            lastRsxKey.ztst != batchKey.ztst ||
            lastRsxKey.zwrite != batchKey.zwrite) {
            cmd = EmitDepthStateFifo(cmd, batchKey.zte != 0u, batchKey.ztst, batchKey.zwrite);
            depthDirty = false;
        }

        if (colorMaskDirty || lastRsxKey.colorMask != batchKey.colorMask) {
            cmd = rsx_fifo_set_color_mask(cmd, batchKey.colorMask);
            colorMaskDirty = false;
        }

        // Pass 1: upload ONLY the changed contiguous slice of u_c[0..8] via a 9-bit vpDirtyMask.
        const float *curVp  = &batchKey.vp.vpScaleOff[0];
        float       *prevVp = &lastUploadedVp.vpScaleOff[0];
        if (vpConstsDirty) {
            cmd = rsx_fifo_load_vp_consts(cmd, mainVpConst0, 9u, curVp);
            lastUploadedVp = batchKey.vp;
            vpConstsDirty  = false;
        } else {
            const auto *c64 = reinterpret_cast<const uint64_t *>(curVp);
            auto       *p64 = reinterpret_cast<uint64_t *>(prevVp);
            uint32_t vpDirtyMask = 0u;
            for (uint32_t ci = 0u; ci < 9u; ++ci) {
                if (((c64[ci * 2u] ^ p64[ci * 2u]) | (c64[ci * 2u + 1u] ^ p64[ci * 2u + 1u])) != 0ull)
                    vpDirtyMask |= (1u << ci);
            }
            if (vpDirtyMask != 0u) {
                const uint32_t firstDirty = static_cast<uint32_t>(__builtin_ctz(vpDirtyMask));
                const uint32_t lastDirty  = 31u - static_cast<uint32_t>(__builtin_clz(vpDirtyMask));
                const uint32_t cnt        = (lastDirty - firstDirty) + 1u;
                cmd = rsx_fifo_load_vp_consts(cmd, mainVpConst0 + firstDirty, cnt, curVp + firstDirty * 4u);
                for (uint32_t ci = firstDirty; ci <= lastDirty; ++ci) {
                    p64[ci * 2u]      = c64[ci * 2u];
                    p64[ci * 2u + 1u] = c64[ci * 2u + 1u];
                }
            }
        }
        if (__builtin_expect(batchKey.t8hSelfAlphaOp != 0u, 0)) {
            if (batchKey.t8hSelfAlphaOp == 2u) {
                cmd = rsx_fifo_set_blend_enable(cmd, GCM_FALSE);
                cmd = rsx_fifo_set_logic_op_enable(cmd, GCM_TRUE);
                cmd = rsx_fifo_set_logic_op(cmd, GCM_OR);
                blendDirty = true;
            } else if (batchKey.t8hSelfAlphaOp == 3u) {
                cmd = rsx_fifo_set_blend_enable(cmd, GCM_TRUE);
                cmd = rsx_fifo_set_blend_equation(cmd, GCM_FUNC_ADD, GCM_FUNC_ADD);
                cmd = rsx_fifo_set_blend_func(cmd, GCM_ONE, GCM_ONE, GCM_ONE, GCM_ONE);
                blendDirty = true;
            } else if (batchKey.t8hSelfAlphaOp == 4u) {
                cmd = rsx_fifo_set_blend_enable(cmd, GCM_FALSE);
                cmd = rsx_fifo_set_logic_op_enable(cmd, GCM_TRUE);
                cmd = rsx_fifo_set_logic_op(cmd, GCM_AND);
                blendDirty = true;
            }
        }
        if (__builtin_expect(drawChunks <= 2047u, 1)) {
            cmd = rsx_fifo_draw_arrays_fast(cmd, GCM_TYPE_TRIANGLES, batchStartVert, vtxCount);
        } else {
            ctx->current = cmd;
            rsx_draw_arrays_fast(ctx, GCM_TYPE_TRIANGLES, batchStartVert, vtxCount);
            cmd = ctx->current;
        }
        if (__builtin_expect(batchKey.t8hSelfAlphaOp == 2u || batchKey.t8hSelfAlphaOp == 4u, 0))
            cmd = rsx_fifo_set_logic_op_enable(cmd, GCM_FALSE);
        ctx->current = cmd;
        ++stats.drawCalls;
        ++drawsSinceFlush;
        ++drawsSinceGate;

        if (profFrameState == 2) {
            const uint8_t bA = static_cast<uint8_t>((profCurMeta.rawAlpha >> 0u) & 3u);
            const uint8_t bB = static_cast<uint8_t>((profCurMeta.rawAlpha >> 2u) & 3u);
            const uint8_t bC = static_cast<uint8_t>((profCurMeta.rawAlpha >> 4u) & 3u);
            const uint8_t bD = static_cast<uint8_t>((profCurMeta.rawAlpha >> 6u) & 3u);
            const uint8_t bFix = static_cast<uint8_t>((profCurMeta.rawAlpha >> 32u) & 0xFFu);
            if (profCurMeta.date) ++profDateDraws;
            if (profCurMeta.fba) ++profFbaDraws;
            if (profCurMeta.pabe) ++profPabeDraws;
            if (batchKey.abe && bC == 1u) ++profAdDraws;
            if (batchKey.abe && profCurMeta.colclamp == 0u) ++profWrapClamp;
            if (batchKey.abe && bA != bB &&
                !((bA==0&&bB==1&&bD==1)||(bA==0&&bB==2&&bD==1)||(bA==0&&bB==2&&bD==2)||
                  (bA==2&&bB==0&&bD==1)||(bA==1&&bB==0&&bD==0)||(bA==1&&bB==2&&bD==2)||
                  (bA==1&&bB==2&&bD==0)||(bA==2&&bB==1&&bD==0)||(bA==0&&bB==1&&bD==2)||
                  (bA==1&&bB==0&&bD==2)))
                ++profUnmappedBlend;
            const bool interesting =
                (profPhase >= 1 && profDrawIdx < 600u) ||
                batchKey.texIsRtt || profCurMeta.date || profCurMeta.fba || profCurMeta.pabe ||
                (batchKey.abe && bC == 1u);
            if (interesting && profRttLogs < 520u) {
                ++profRttLogs;
                float x0 = batchBasePtr[0].x, x1 = x0, y0 = batchBasePtr[0].y, y1 = y0;
                float u0 = batchBasePtr[0].u, u1 = u0, v0 = batchBasePtr[0].v, v1 = v0;
                uint32_t rMin = batchBasePtr[0].r, rMax = rMin;
                uint32_t gMin = batchBasePtr[0].g, gMax = gMin;
                uint32_t blMin = batchBasePtr[0].b, blMax = blMin;
                uint32_t aMin = batchBasePtr[0].a, aMax = aMin;
                for (uint32_t i = 1u; i < vtxCount; ++i) {
                    if (batchBasePtr[i].x < x0) x0 = batchBasePtr[i].x;
                    if (batchBasePtr[i].x > x1) x1 = batchBasePtr[i].x;
                    if (batchBasePtr[i].y < y0) y0 = batchBasePtr[i].y;
                    if (batchBasePtr[i].y > y1) y1 = batchBasePtr[i].y;
                    if (batchBasePtr[i].u < u0) u0 = batchBasePtr[i].u;
                    if (batchBasePtr[i].u > u1) u1 = batchBasePtr[i].u;
                    if (batchBasePtr[i].v < v0) v0 = batchBasePtr[i].v;
                    if (batchBasePtr[i].v > v1) v1 = batchBasePtr[i].v;
                    if (batchBasePtr[i].r < rMin) rMin = batchBasePtr[i].r;
                    if (batchBasePtr[i].r > rMax) rMax = batchBasePtr[i].r;
                    if (batchBasePtr[i].g < gMin) gMin = batchBasePtr[i].g;
                    if (batchBasePtr[i].g > gMax) gMax = batchBasePtr[i].g;
                    if (batchBasePtr[i].b < blMin) blMin = batchBasePtr[i].b;
                    if (batchBasePtr[i].b > blMax) blMax = batchBasePtr[i].b;
                    if (batchBasePtr[i].a < aMin) aMin = batchBasePtr[i].a;
                    if (batchBasePtr[i].a > aMax) aMax = batchBasePtr[i].a;
                }
                godhand::ps3::ttyLog(
                    "[D#%03u p%d] dst=%u(p%u,m%x) z=%u(te%u,f%u,w%u) tex(t%u,rtt%u:%u,p%u,opA%u,fx%u,tc%u,ta%02x/%u,f%u,w%u/%u,cl%llx) "
                    "bl(e%u %u,%u,%u,%u,x%02x) ts(a%u:%u/%02x/f%u d%u:%u) fba=%u pabe=%u cc=%u fge=%u "
                    "v=%u pr=%u sc(%u,%u,%u,%u) xy(%.0f..%.0f,%.0f..%.0f) uv(%.2f..%.2f,%.2f..%.2f) c(%u..%u,%u..%u,%u..%u,%u..%u)",
                    profDrawIdx, profPhase,
                    batchKey.dstFbp, profCurMeta.dstPsm, profCurMeta.fbmsk,
                    batchKey.dstZbp, batchKey.zte, batchKey.ztst, batchKey.zwrite ? 1u : 0u,
                    batchKey.textured ? 1u : 0u, batchKey.texIsRtt ? 1u : 0u, batchKey.texFbp,
                    batchKey.texPsm, batchKey.rttOpaqueA ? 1u : 0u,
                    profCurMeta.tfx, profCurMeta.tcc, profCurMeta.ta0, profCurMeta.aem,
                    batchKey.linearFilt ? 1u : 0u, batchKey.wrapS, batchKey.wrapT,
                    static_cast<unsigned long long>(profCurMeta.rawClamp),
                    batchKey.abe ? 1u : 0u, bA, bB, bC, bD, bFix,
                    batchKey.ate ? 1u : 0u, batchKey.atst, batchKey.aref, batchKey.afail,
                    profCurMeta.date, profCurMeta.datm,
                    profCurMeta.fba, profCurMeta.pabe, profCurMeta.colclamp, profCurMeta.fge,
                    vtxCount, profCurMeta.primType,
                    batchKey.scX, batchKey.scY, batchKey.scW, batchKey.scH,
                    x0, x1, y0, y1, u0, u1, v0, v1,
                    rMin, rMax, gMin, gMax, blMin, blMax, aMin, aMax);
            }
            ++profDrawIdx;
        }

        // Pass 2 (optional): exact PS2 AFAIL handling (FB_ONLY / ZB_ONLY / RGB_ONLY).
        // Skip Pass 2 completely when 100% of batch fragments are guaranteed to pass Pass 1 (c.a >= 128)!
        bool ranPass2 = false;
        const bool skipProvablyOpaquePass2 =
            batchKey.texAllOpaque && !batchHasLowVtxAlpha &&
            ((batchKey.atst == 6u && batchKey.aref == 0x7Fu) ||
             (batchKey.atst == 5u && batchKey.aref == 0x80u));
        if (batchKey.ate && batchKey.afail != 0u && batchKey.atst != 1u && !skipProvablyOpaquePass2) {
            ranPass2 = true;
            float pass2Alpha[4];
            encodeAlphaTestParams(true, invertAtst(batchKey.atst), batchKey.aref, pass2Alpha);

            uint32_t p2ColorMask = batchKey.colorMask;
            bool p2ZWrite = batchKey.zwrite;
            if (batchKey.afail == 1u) {        // FB_ONLY
                p2ZWrite = false;
            } else if (batchKey.afail == 2u) { // ZB_ONLY
                p2ColorMask = 0u;
            } else if (batchKey.afail == 3u) { // RGB_ONLY
                p2ColorMask &= ~static_cast<uint32_t>(GCM_COLOR_MASK_A);
                p2ZWrite = false;
            }

            rsxkit_reserve_inline(ctx, 96u);
            u32 *p2cmd = ctx->current;
            p2cmd = rsx_fifo_set_color_mask(p2cmd, p2ColorMask);
            p2cmd = EmitDepthStateFifo(p2cmd, batchKey.zte != 0u, batchKey.ztst, p2ZWrite);
            if (curOpaquePass1Bypass && batchKey.afail != 2u) {
                // Pass 1 disabled blend with alphaScale=1.0 for opaque pixels (>=128).
                // Pass 2 handles the <=127 semi-transparent pixels -> enable real blend + alphaScale=255/128!
                const RsxBlendConfig p2Bc = mapGsBlend(batchKey.abe, batchKey.alphaReg);
                p2cmd = EmitBlendStateFifo(p2cmd, p2Bc);
                float pass2Consts[8];
                pass2Consts[0] = batchKey.vp.shadeAdd[0];
                pass2Consts[1] = batchKey.vp.shadeAdd[1];
                pass2Consts[2] = p2Bc.alphaScale;
                pass2Consts[3] = batchKey.vp.shadeAdd[3];
                pass2Consts[4] = pass2Alpha[0];
                pass2Consts[5] = pass2Alpha[1];
                pass2Consts[6] = pass2Alpha[2];
                pass2Consts[7] = pass2Alpha[3];
                p2cmd = rsx_fifo_load_vp_consts(p2cmd, mainVpConst0 + 2u, 2u, pass2Consts);
                lastUploadedVp.shadeAdd[2] = p2Bc.alphaScale;
                std::memcpy(lastUploadedVp.alphaTest, pass2Alpha, sizeof(pass2Alpha));
            } else {
                p2cmd = rsx_fifo_load_vp_consts(p2cmd, mainVpConst0 + 3u, 1u, pass2Alpha);
                std::memcpy(lastUploadedVp.alphaTest, pass2Alpha, sizeof(pass2Alpha));
            }
            ctx->current = p2cmd;
            // Pass 2 redraws the same vertex indices with modified VP constant u_c[2..3], so flush NV40 post-T&L cache.
            rsx_draw_arrays_no_inval(ctx, GCM_TYPE_TRIANGLES, batchStartVert, vtxCount);
            ++stats.drawCalls;
            ++drawsSinceFlush;
            ++drawsSinceGate;
            if (profFrameState == 2)
                ++profPass2;
        }

        // Periodic FIFO flush + chunked Vulkan queue gate on giant 3D frames so
        // RPCS3/Intel Vulkan always retires & frees staging/BO memory cleanly
        // outside vk::is_uninterruptible() (prevents VKGSRender::on_vram_exhausted!).
        if (drawsSinceGate >= 1024u) {
            {
                ScopedExclTimer profGate(g_rsxProfGateNs);
                rsx_field_gate(&dev, 1u);
            }
            drawsSinceGate  = 0u;
            drawsSinceFlush = 0u;
        } else if (drawsSinceFlush >= 256u) {
            rsxFlushBuffer(ctx);
            drawsSinceFlush = 0u;
        }

        dstRt->hasGpuContent   = true;
        dstRt->gpuWriteEpoch   = ++globalEpoch;
        dstRt->needsTexBarrier = true;
        dstRt->lastUseStamp    = ++rtUseClock;

        // Track opaque non-self RTT->RTT snapshot copies (e.g. RT_112 -> RT_480 in Event.rel &
        // dust/shockwave refraction waves) so overlapping translucent ripples reuse ONE crisp snapshot
        // per opaque-scene generation instead of firing 14-20 full WaitForIdle copies per frame!
        if (batchKey.textured && batchKey.texIsRtt && !isSelfRtt &&
            !batchKey.abe && !batchKey.ate && !batchKey.zwrite &&
            vtxCount <= kMaxCopyVerts) {
            lastRttCopyValid         = true;
            lastRttCopyUsedByRefract = false;
            lastRttCopyKey           = batchKey;
            lastRttCopyVertCount     = vtxCount;
            std::memcpy(lastRttCopyVerts, batchBasePtr, static_cast<size_t>(vtxCount) * sizeof(RsxGsVertex));
            refractRectCount         = 0u;
        } else if (lastRttCopyValid) {
            const bool isRefractParticle =
                (batchKey.dstFbp == lastRttCopyKey.texFbp) &&
                batchKey.texIsRtt && (batchKey.texFbp == lastRttCopyKey.dstFbp);
            if (isRefractParticle) {
                lastRttCopyUsedByRefract = true;
            } else if (batchKey.dstFbp == lastRttCopyKey.dstFbp ||
                       (batchKey.dstFbp == lastRttCopyKey.texFbp &&
                        (!batchKey.abe || (lastRttCopyKey.dstFbp != 480u && batchKey.zwrite)))) {
                // Pass 67: For combat refraction snapshots (RT_112 -> RT_480), keep lastRttCopyValid
                // sticky across translucent ESP particles (even those with zwrite=true) so OT Z-bucket
                // interleaving never re-triggers 6-10 redundant 8-strip copies + WaitForIdle stalls!
                // Filter_main (FBP=320) keeps strict invalidation untouched.
                lastRttCopyValid         = false;
                lastRttCopyUsedByRefract = false;
                refractRectCount         = 0u;
            }
        }

        lastRsxKey = batchKey;
        if (ranPass2) {
            colorMaskDirty = true;
            depthDirty     = true;
            if (curOpaquePass1Bypass && batchKey.afail != 2u)
                blendDirty = true;
        }
        hasBatch                = false;
        batchVertsInsideScissor = false;
        batchHasLowVtxAlpha     = false;
        selfRttActive           = false;
        batchVertCount          = 0u;
        batchBasePtr            = nullptr;
        batchCapVerts           = 0u;
    }

    [[gnu::noinline]] void FlushAllPending()
    {
        if (hasBatch)
            FlushBatch();
        if (pendingT8h.active)
            ResolvePendingT8hCompose();
        if (deferredCopyActive) {
            const uint32_t copyCnt = deferredCopyVertCount;
            deferredCopyActive     = false;
            deferredCopyVertCount  = 0u;
            if (copyCnt > 0u && copyCnt <= kMaxBatchVerts && EnsureRsxInit() && BeginBatchInVtxRing(copyCnt)) {
                batchKey                = deferredCopyKey;
                batchVertCount          = copyCnt;
                std::memcpy(batchBasePtr, deferredCopyVerts, static_cast<size_t>(copyCnt) * sizeof(RsxGsVertex));
                hasBatch                = true;
                batchVertsInsideScissor = false;
                selfRttActive           = false;
                FlushBatch();
            }
        }
    }

    // Cold helper called only when a direct strip overflows batchCapVerts.
    [[gnu::noinline, gnu::cold]] void FlushBatchAndReopenForDirect(bool tme)
    {
        const DrawBatchKey savedKey  = batchKey;
        const bool         savedLowA = batchHasLowVtxAlpha;
        if (profFrameState == 2) {
            ++profSplitVtx;
            profLastSplit = "vtx";
        }
        FlushBatch();
        if (BeginBatchInVtxRing(6u)) {
            hasBatch            = true;
            batchKey            = savedKey;
            batchHasLowVtxAlpha = savedLowA;
            if (tme) {
                if (lastResolvedEntry && IsL1BackingAlive(*lastResolvedEntry))
                    contentCache[lastResolvedEntry->l2Idx].lastUseVtxSeq = dev.vtx_seq + 2u;
                if (savedKey.texIsB8 && savedKey.clutRow < kClutAtlasRows)
                    clutRowUseSeq[savedKey.clutRow] = dev.vtx_seq + 1u;
            }
        }
    }

#ifdef __ALTIVEC__
    template <bool Textured>
    [[gnu::noinline]] uint32_t EmitDirectSpritesVec(
        const Vu1DirectVert *verts,
        uint32_t startIdx,
        uint32_t vertCount,
        const CachedSubmitState &cs) noexcept
    {
        const __vector float vScale0  = vec_ld(0, cs.vecSprScale0);
        const __vector float vBias0   = vec_ld(0, cs.vecSprBias0);
        const __vector float vUvScale = vec_ld(0, cs.vecStScale);
        const __vector float vZero    = {0.0f, 0.0f, 0.0f, 0.0f};
        const __vector float vOne     = {1.0f, 1.0f, 1.0f, 1.0f};
        const __vector unsigned int  kMaskLane0  = {0xFFFFFFFFu, 0u, 0u, 0u};
        const __vector unsigned int  kMaskLane1  = {0u, 0xFFFFFFFFu, 0u, 0u};
        const __vector unsigned int  kMaskLane3  = {0u, 0u, 0u, 0xFFFFFFFFu};
        const __vector unsigned int  kMaskL23W   = {0u, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu};
        const __vector unsigned char kMaskLane0B = (__vector unsigned char)kMaskLane0;
        const __vector unsigned char kMaskLane1B = (__vector unsigned char)kMaskLane1;
        const __vector unsigned char kMaskL23B   = (__vector unsigned char)kMaskL23W;
        const __vector unsigned char kMaskColFog = {
            0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00,
            0xFF,0xFF,0xFF,0xFF, 0xFF,0x00,0x00,0x00
        };

        uint32_t emitted = 0u;
        for (uint32_t i = startIdx; i < vertCount; i += 2u) {
            if (verts[i].adc != 0u)
                continue;
            if (__builtin_expect(batchVertCount + 6u > batchCapVerts, 0)) {
                FlushBatchAndReopenForDirect(Textured);
                if (__builtin_expect(!hasBatch || !batchBasePtr, 0))
                    break;
            }
            const uint8_t *p0 = reinterpret_cast<const uint8_t *>(&verts[i - 1u]);
            const uint8_t *p1 = reinterpret_cast<const uint8_t *>(&verts[i]);
            const __vector float in0_0 = vec_ld(0, reinterpret_cast<const float *>(p0));
            const __vector float in1_0 = vec_ld(0, reinterpret_cast<const float *>(p1));
            const __vector unsigned char in1_1 = vec_ld(16, p1);

            const __vector float a0    = vec_madd(in0_0, vScale0, vBias0);
            const __vector float a1    = vec_madd(in1_0, vScale0, vBias0);
            const __vector float zc    = vec_min(vec_max(a1, vZero), vOne);
            const __vector float z1One = vec_sel(zc, vOne, kMaskLane3);
            const __vector float br0   = vec_sel(a1, z1One, kMaskL23W);
            const __vector float tl0   = vec_sel(a0, br0,   kMaskL23W);
            const __vector float tr0   = vec_sel(tl0, br0,  kMaskLane0);
            const __vector float bl0   = vec_sel(tl0, br0,  kMaskLane1);

            const __vector unsigned char colFog1 = vec_and(in1_1, kMaskColFog);
            __vector unsigned char tl1, tr1, bl1, br1;
            if constexpr (Textured) {
                const __vector unsigned char in0_1 = vec_ld(16, p0);
                const __vector unsigned char uv0 =
                    (__vector unsigned char)vec_madd((__vector float)in0_1, vUvScale, vZero);
                const __vector unsigned char uv1 =
                    (__vector unsigned char)vec_madd((__vector float)in1_1, vUvScale, vZero);
                tl1 = vec_sel(uv0, colFog1, kMaskL23B);
                br1 = vec_sel(uv1, colFog1, kMaskL23B);
                tr1 = vec_sel(tl1, br1,     kMaskLane0B);
                bl1 = vec_sel(tl1, br1,     kMaskLane1B);
            } else {
                (void)vUvScale; (void)kMaskLane0B; (void)kMaskLane1B; (void)kMaskL23B;
                tl1 = tr1 = bl1 = br1 = colFog1;
            }

            uint8_t *dp = reinterpret_cast<uint8_t *>(batchBasePtr + batchVertCount);
            vec_st((__vector unsigned char)tl0,   0, dp);
            vec_st(tl1,                          16, dp);
            vec_st((__vector unsigned char)tr0,  32, dp);
            vec_st(tr1,                          48, dp);
            vec_st((__vector unsigned char)bl0,  64, dp);
            vec_st(bl1,                          80, dp);
            vec_st((__vector unsigned char)tr0,  96, dp);
            vec_st(tr1,                         112, dp);
            vec_st((__vector unsigned char)br0, 128, dp);
            vec_st(br1,                         144, dp);
            vec_st((__vector unsigned char)bl0, 160, dp);
            vec_st(bl1,                         176, dp);

            batchVertCount += 6u;
            batchVertsInsideScissor = false;
            ++emitted;
            ++stats.primitivesSubmitted;
            stats.trianglesEmitted += 2u;
        }
        return emitted;
    }
#endif

#ifdef __ALTIVEC__
    template <int TexMode>
    [[gnu::always_inline]] static inline void convertDirectVertVec(
        const Vu1DirectVert *v,
        __vector float vScale0,
        __vector float vBias0,
        __vector float vStScale,
        __vector float vZero,
        __vector float vOne,
        __vector float vEps,
        __vector unsigned int kSignBit,
        __vector unsigned int kMaskLane2,
        __vector unsigned int kMaskLane3,
        __vector unsigned char kMaskUntex,
        __vector unsigned char kMaskUnit,
        __vector unsigned char kMaskL23,
        __vector float &out0,
        __vector unsigned char &out1) noexcept
    {
        const uint8_t *vp = reinterpret_cast<const uint8_t *>(v);
        const __vector float in0 = vec_ld(0, reinterpret_cast<const float *>(vp));
        const __vector unsigned char in1 = vec_ld(16, vp);

        const __vector float t  = vec_madd(in0, vScale0, vBias0);
        const __vector float zc = vec_min(vec_max(t, vZero), vOne);
        __vector float p0       = vec_sel(t, zc, kMaskLane2);

        if constexpr (TexMode == 0) {
            (void)vStScale; (void)vEps; (void)kSignBit; (void)kMaskUnit; (void)kMaskL23;
            p0   = vec_sel(p0, vOne, kMaskLane3);
            out1 = vec_and(in1, kMaskUntex);
        } else {
            const __vector float abs0 =
                (__vector float)vec_andc((__vector unsigned int)in0, kSignBit);
            const __vector unsigned int gtEps =
                (__vector unsigned int)vec_cmpgt(abs0, vEps);
            const __vector unsigned int qFix = vec_andc(kMaskLane3, gtEps);
            p0 = vec_sel(p0, vOne, qFix);
            if constexpr (TexMode == 1) {
                (void)vStScale; (void)kMaskUntex; (void)kMaskL23;
                out1 = vec_and(in1, kMaskUnit);
            } else {
                (void)kMaskUnit;
                const __vector unsigned char stScaled =
                    (__vector unsigned char)vec_madd((__vector float)in1, vStScale, vZero);
                const __vector unsigned char colFog = vec_and(in1, kMaskUntex);
                out1 = vec_sel(stScaled, colFog, kMaskL23);
            }
        }
        out0 = p0;
    }

    template <bool Iip>
    [[gnu::always_inline]] static inline void storeTriVec(
        RsxGsVertex *dst,
        __vector float v0_0, __vector unsigned char v0_1,
        __vector float v1_0, __vector unsigned char v1_1,
        __vector float v2_0, __vector unsigned char v2_1,
        __vector unsigned char kMaskRgba) noexcept
    {
        uint8_t *dp = reinterpret_cast<uint8_t *>(dst);
        if constexpr (Iip) {
            (void)kMaskRgba;
            vec_st((__vector unsigned char)v0_0,  0, dp);
            vec_st(v0_1,                         16, dp);
            vec_st((__vector unsigned char)v1_0, 32, dp);
            vec_st(v1_1,                         48, dp);
            vec_st((__vector unsigned char)v2_0, 64, dp);
            vec_st(v2_1,                         80, dp);
        } else {
            const __vector unsigned char o0_1 = vec_sel(v0_1, v2_1, kMaskRgba);
            const __vector unsigned char o1_1 = vec_sel(v1_1, v2_1, kMaskRgba);
            vec_st((__vector unsigned char)v0_0,  0, dp);
            vec_st(o0_1,                         16, dp);
            vec_st((__vector unsigned char)v1_0, 32, dp);
            vec_st(o1_1,                         48, dp);
            vec_st((__vector unsigned char)v2_0, 64, dp);
            vec_st(v2_1,                         80, dp);
        }
    }

    template <int TexMode, bool Iip>
    [[gnu::noinline]] uint32_t EmitDirectTriStripVec(
        const Vu1DirectVert *verts,
        uint32_t startIdx,
        uint32_t vertCount,
        const CachedSubmitState &cs) noexcept
    {
        const __vector float vScale0  = vec_ld(0, cs.vecScale0);
        const __vector float vBias0   = vec_ld(0, cs.vecBias0);
        const __vector float vStScale = vec_ld(0, cs.vecStScale);
        const __vector float vZero    = {0.0f, 0.0f, 0.0f, 0.0f};
        const __vector float vOne     = {1.0f, 1.0f, 1.0f, 1.0f};
        const __vector float vEps     = {1.0e-8f, 1.0e-8f, 1.0e-8f, 1.0e-8f};
        const __vector unsigned int kSignBit   = {0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};
        const __vector unsigned int kMaskLane2 = {0u, 0u, 0xFFFFFFFFu, 0u};
        const __vector unsigned int kMaskLane3 = {0u, 0u, 0u, 0xFFFFFFFFu};
        const __vector unsigned char kMaskUntex = {
            0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00,
            0xFF,0xFF,0xFF,0xFF, 0xFF,0x00,0x00,0x00
        };
        const __vector unsigned char kMaskUnit = {
            0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,
            0xFF,0xFF,0xFF,0xFF, 0xFF,0x00,0x00,0x00
        };
        const __vector unsigned char kMaskL23 = {
            0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00,
            0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF
        };
        const __vector unsigned char kMaskRgba = {
            0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00,
            0xFF,0xFF,0xFF,0xFF, 0x00,0x00,0x00,0x00
        };

        __vector float prev0_0, prev1_0;
        __vector unsigned char prev0_1, prev1_1;
        convertDirectVertVec<TexMode>(&verts[startIdx - 2u], vScale0, vBias0, vStScale,
                                      vZero, vOne, vEps, kSignBit, kMaskLane2, kMaskLane3,
                                      kMaskUntex, kMaskUnit, kMaskL23, prev0_0, prev0_1);
        convertDirectVertVec<TexMode>(&verts[startIdx - 1u], vScale0, vBias0, vStScale,
                                      vZero, vOne, vEps, kSignBit, kMaskLane2, kMaskLane3,
                                      kMaskUntex, kMaskUnit, kMaskL23, prev1_0, prev1_1);

        uint32_t batchCount = batchVertCount;
        uint32_t emitted    = 0u;
        uint32_t i          = startIdx;
        while (i < vertCount) {
            uint32_t roomTris = (batchCapVerts - batchCount) / 3u;
            if (__builtin_expect(roomTris == 0u, 0)) {
                batchVertCount          = batchCount;
                batchVertsInsideScissor = false;
                FlushBatchAndReopenForDirect(TexMode != 0);
                if (!hasBatch || !batchBasePtr)
                    break;
                batchCount = 0u;
                roomTris   = batchCapVerts / 3u;
            }
            const uint32_t rem      = vertCount - i;
            const uint32_t chunkEnd = (rem <= roomTris) ? vertCount : (i + roomTris);
            RsxGsVertex *dst        = batchBasePtr + batchCount;
            uint32_t chunkTris      = 0u;

            for (; i < chunkEnd; ++i) {
                __builtin_prefetch(&verts[i + 8u], 0, 0);
                __builtin_prefetch(&verts[i + 16u], 0, 0);
                __vector float cur_0;
                __vector unsigned char cur_1;
                convertDirectVertVec<TexMode>(&verts[i], vScale0, vBias0, vStScale,
                                              vZero, vOne, vEps, kSignBit, kMaskLane2, kMaskLane3,
                                              kMaskUntex, kMaskUnit, kMaskL23, cur_0, cur_1);
                if (verts[i].adc == 0u) {
                    __builtin_prefetch(dst + 12, 1, 0);
                    storeTriVec<Iip>(dst, prev0_0, prev0_1, prev1_0, prev1_1, cur_0, cur_1, kMaskRgba);
                    dst += 3;
                    ++chunkTris;
                }
                prev0_0 = prev1_0;
                prev0_1 = prev1_1;
                prev1_0 = cur_0;
                prev1_1 = cur_1;
            }
            batchCount += chunkTris * 3u;
            emitted    += chunkTris;
        }
        batchVertCount = batchCount;
        if (emitted > 0u) {
            batchVertsInsideScissor   = false;
            stats.primitivesSubmitted += emitted;
            stats.trianglesEmitted    += emitted;
        }
        return emitted;
    }

    template <int TexMode, bool Iip>
    [[gnu::noinline]] uint32_t EmitDirectTriFanVec(
        const Vu1DirectVert *verts,
        uint32_t startIdx,
        uint32_t vertCount,
        const CachedSubmitState &cs) noexcept
    {
        const __vector float vScale0  = vec_ld(0, cs.vecScale0);
        const __vector float vBias0   = vec_ld(0, cs.vecBias0);
        const __vector float vStScale = vec_ld(0, cs.vecStScale);
        const __vector float vZero    = {0.0f, 0.0f, 0.0f, 0.0f};
        const __vector float vOne     = {1.0f, 1.0f, 1.0f, 1.0f};
        const __vector float vEps     = {1.0e-8f, 1.0e-8f, 1.0e-8f, 1.0e-8f};
        const __vector unsigned int kSignBit   = {0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};
        const __vector unsigned int kMaskLane2 = {0u, 0u, 0xFFFFFFFFu, 0u};
        const __vector unsigned int kMaskLane3 = {0u, 0u, 0u, 0xFFFFFFFFu};
        const __vector unsigned char kMaskUntex = {
            0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00,
            0xFF,0xFF,0xFF,0xFF, 0xFF,0x00,0x00,0x00
        };
        const __vector unsigned char kMaskUnit = {
            0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,
            0xFF,0xFF,0xFF,0xFF, 0xFF,0x00,0x00,0x00
        };
        const __vector unsigned char kMaskL23 = {
            0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00,
            0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF
        };
        const __vector unsigned char kMaskRgba = {
            0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00,
            0xFF,0xFF,0xFF,0xFF, 0x00,0x00,0x00,0x00
        };

        __vector float v0_0, prev1_0;
        __vector unsigned char v0_1, prev1_1;
        convertDirectVertVec<TexMode>(&verts[0], vScale0, vBias0, vStScale,
                                      vZero, vOne, vEps, kSignBit, kMaskLane2, kMaskLane3,
                                      kMaskUntex, kMaskUnit, kMaskL23, v0_0, v0_1);
        convertDirectVertVec<TexMode>(&verts[startIdx - 1u], vScale0, vBias0, vStScale,
                                      vZero, vOne, vEps, kSignBit, kMaskLane2, kMaskLane3,
                                      kMaskUntex, kMaskUnit, kMaskL23, prev1_0, prev1_1);

        uint32_t batchCount = batchVertCount;
        uint32_t emitted    = 0u;
        uint32_t i          = startIdx;
        while (i < vertCount) {
            uint32_t roomTris = (batchCapVerts - batchCount) / 3u;
            if (__builtin_expect(roomTris == 0u, 0)) {
                batchVertCount          = batchCount;
                batchVertsInsideScissor = false;
                FlushBatchAndReopenForDirect(TexMode != 0);
                if (!hasBatch || !batchBasePtr)
                    break;
                batchCount = 0u;
                roomTris   = batchCapVerts / 3u;
            }
            const uint32_t rem      = vertCount - i;
            const uint32_t chunkEnd = (rem <= roomTris) ? vertCount : (i + roomTris);
            RsxGsVertex *dst        = batchBasePtr + batchCount;
            uint32_t chunkTris      = 0u;

            for (; i < chunkEnd; ++i) {
                __builtin_prefetch(&verts[i + 8u], 0, 0);
                __builtin_prefetch(&verts[i + 16u], 0, 0);
                __vector float cur_0;
                __vector unsigned char cur_1;
                convertDirectVertVec<TexMode>(&verts[i], vScale0, vBias0, vStScale,
                                              vZero, vOne, vEps, kSignBit, kMaskLane2, kMaskLane3,
                                              kMaskUntex, kMaskUnit, kMaskL23, cur_0, cur_1);
                if (verts[i].adc == 0u) {
                    __builtin_prefetch(dst + 12, 1, 0);
                    storeTriVec<Iip>(dst, v0_0, v0_1, prev1_0, prev1_1, cur_0, cur_1, kMaskRgba);
                    dst += 3;
                    ++chunkTris;
                }
                prev1_0 = cur_0;
                prev1_1 = cur_1;
            }
            batchCount += chunkTris * 3u;
            emitted    += chunkTris;
        }
        batchVertCount = batchCount;
        if (emitted > 0u) {
            batchVertsInsideScissor   = false;
            stats.primitivesSubmitted += emitted;
            stats.trianglesEmitted    += emitted;
        }
        return emitted;
    }

    template <int TexMode, bool Iip>
    [[gnu::noinline]] uint32_t EmitDirectTrianglesVec(
        const Vu1DirectVert *verts,
        uint32_t startIdx,
        uint32_t vertCount,
        const CachedSubmitState &cs) noexcept
    {
        const __vector float vScale0  = vec_ld(0, cs.vecScale0);
        const __vector float vBias0   = vec_ld(0, cs.vecBias0);
        const __vector float vStScale = vec_ld(0, cs.vecStScale);
        const __vector float vZero    = {0.0f, 0.0f, 0.0f, 0.0f};
        const __vector float vOne     = {1.0f, 1.0f, 1.0f, 1.0f};
        const __vector float vEps     = {1.0e-8f, 1.0e-8f, 1.0e-8f, 1.0e-8f};
        const __vector unsigned int kSignBit   = {0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};
        const __vector unsigned int kMaskLane2 = {0u, 0u, 0xFFFFFFFFu, 0u};
        const __vector unsigned int kMaskLane3 = {0u, 0u, 0u, 0xFFFFFFFFu};
        const __vector unsigned char kMaskUntex = {
            0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00,
            0xFF,0xFF,0xFF,0xFF, 0xFF,0x00,0x00,0x00
        };
        const __vector unsigned char kMaskUnit = {
            0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,
            0xFF,0xFF,0xFF,0xFF, 0xFF,0x00,0x00,0x00
        };
        const __vector unsigned char kMaskL23 = {
            0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00,
            0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF
        };
        const __vector unsigned char kMaskRgba = {
            0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00,
            0xFF,0xFF,0xFF,0xFF, 0x00,0x00,0x00,0x00
        };

        uint32_t batchCount = batchVertCount;
        uint32_t emitted    = 0u;
        uint32_t i          = startIdx;
        while (i < vertCount) {
            uint32_t roomTris = (batchCapVerts - batchCount) / 3u;
            if (__builtin_expect(roomTris == 0u, 0)) {
                batchVertCount          = batchCount;
                batchVertsInsideScissor = false;
                FlushBatchAndReopenForDirect(TexMode != 0);
                if (!hasBatch || !batchBasePtr)
                    break;
                batchCount = 0u;
                roomTris   = batchCapVerts / 3u;
            }
            const uint32_t maxVerts = roomTris * 3u;
            const uint32_t rem      = vertCount - i;
            const uint32_t chunkEnd = (rem <= maxVerts) ? vertCount : (i + maxVerts);
            RsxGsVertex *dst        = batchBasePtr + batchCount;
            uint32_t chunkTris      = 0u;

            for (; i < chunkEnd; i += 3u) {
                __builtin_prefetch(&verts[i + 8u], 0, 0);
                __builtin_prefetch(&verts[i + 16u], 0, 0);
                if (verts[i].adc != 0u)
                    continue;
                __builtin_prefetch(dst + 12, 1, 0);
                __vector float a0, b0, c0;
                __vector unsigned char a1, b1, c1;
                convertDirectVertVec<TexMode>(&verts[i - 2u], vScale0, vBias0, vStScale,
                                              vZero, vOne, vEps, kSignBit, kMaskLane2, kMaskLane3,
                                              kMaskUntex, kMaskUnit, kMaskL23, a0, a1);
                convertDirectVertVec<TexMode>(&verts[i - 1u], vScale0, vBias0, vStScale,
                                              vZero, vOne, vEps, kSignBit, kMaskLane2, kMaskLane3,
                                              kMaskUntex, kMaskUnit, kMaskL23, b0, b1);
                convertDirectVertVec<TexMode>(&verts[i], vScale0, vBias0, vStScale,
                                              vZero, vOne, vEps, kSignBit, kMaskLane2, kMaskLane3,
                                              kMaskUntex, kMaskUnit, kMaskL23, c0, c1);
                storeTriVec<Iip>(dst, a0, a1, b0, b1, c0, c1, kMaskRgba);
                dst += 3;
                ++chunkTris;
            }
            batchCount += chunkTris * 3u;
            emitted    += chunkTris;
        }
        batchVertCount = batchCount;
        if (emitted > 0u) {
            batchVertsInsideScissor   = false;
            stats.primitivesSubmitted += emitted;
            stats.trianglesEmitted    += emitted;
        }
        return emitted;
    }
#endif

    uint32_t SwizzleUpload(const uint8_t *data, uint32_t sizeBytes, bool doInlineHash,
                           bool wholeUpload, bool isColorRtUpload, PageAndBlockMask &touched);

    [[gnu::noinline]] void PerformLocalToLocalTransfer()
    {
        if (!vram)
            return;
        if (fmvSlot.active && !fmvSlot.vramMaterialized)
            MaterializeFmvSlotToVram(true);
        const uint32_t rrw = transfer.trxreg.rrw;
        const uint32_t rrh = transfer.trxreg.rrh;
        const uint32_t total = rrw * rrh;
        if (total == 0u) {
            transferState.direction = 3u;
            return;
        }
        const uint32_t sbw = std::max<uint32_t>(transfer.bitbltbuf.sbw, 1u);
        const uint32_t dbw = std::max<uint32_t>(transfer.bitbltbuf.dbw, 1u);
        if (__builtin_expect(deferredUploadCount > 0u, 0)) {
            uint64_t l2lMask[kGsPageWords]{};
            uint64_t dstMask[kGsPageWords]{};
            const uint32_t srcPad = ((transfer.bitbltbuf.sbp & 0x1Fu) != 0u) ? 64u : 0u;
            const uint32_t dstPad = ((transfer.bitbltbuf.dbp & 0x1Fu) != 0u) ? 64u : 0u;
            BuildRegionPageMask(transfer.bitbltbuf.sbp >> 5u, sbw, transfer.bitbltbuf.spsm,
                                transfer.trxpos.ssay + rrh + srcPad, kGsPageCount, l2lMask);
            BuildRegionPageMask(transfer.bitbltbuf.dbp >> 5u, dbw, transfer.bitbltbuf.dpsm,
                                transfer.trxpos.dsay + rrh + dstPad, kGsPageCount, dstMask);
            for (uint32_t w = 0u; w < kGsPageWords; ++w)
                l2lMask[w] |= dstMask[w];
            MaterializeDeferredOverlappingPages(l2lMask);
        }

        uint64_t touched[kGsPageWords]{};
        const bool flipX = (transfer.trxpos.dir & 0x2u) != 0u;
        const bool flipY = (transfer.trxpos.dir & 0x1u) != 0u;
        for (uint32_t row = 0u; row < rrh; ++row) {
            const uint32_t y = flipY ? (rrh - row - 1u) : row;
            const uint32_t sy = y + transfer.trxpos.ssay;
            const uint32_t dy = y + transfer.trxpos.dsay;
            for (uint32_t col = 0u; col < rrw; ++col) {
                const uint32_t x = flipX ? (rrw - col - 1u) : col;
                const uint32_t val = ReadVramUnlocked(transfer.bitbltbuf.spsm,
                                                      transfer.bitbltbuf.sbp,
                                                      sbw,
                                                      x + transfer.trxpos.ssax,
                                                      sy);
                const uint32_t a = WriteVramRaw(transfer.bitbltbuf.dpsm,
                                                transfer.bitbltbuf.dbp,
                                                dbw,
                                                x + transfer.trxpos.dsax,
                                                dy,
                                                val);
                markPageBit(touched, a);
            }
        }

        CommitDirtyPages(touched, isColorPsm(transfer.bitbltbuf.dpsm), nullptr,
                         psmWriteChannelMask(transfer.bitbltbuf.dpsm));
        transferState.copiedPixels = total;
        transferState.direction = 3u;
    }

    [[gnu::noinline]] void PerformLocalToHostTransfer()
    {
        localToHostBuffer.clear();
        localToHostReadPos = 0u;
        if (!vram)
            return;
        if (fmvSlot.active && !fmvSlot.vramMaterialized)
            MaterializeFmvSlotToVram(true);
        if (__builtin_expect(deferredUploadCount > 0u, 0))
            MaterializeAllDeferredUploads();

        const uint32_t rrw = transfer.trxreg.rrw;
        const uint32_t rrh = transfer.trxreg.rrh;
        const uint32_t sbw = std::max<uint32_t>(transfer.bitbltbuf.sbw, 1u);
        const uint8_t spsm = transfer.bitbltbuf.spsm;
        const uint32_t bpp = psmTransferBpp(spsm);
        const uint32_t total = rrw * rrh;
        localToHostBuffer.reserve((static_cast<size_t>(total) * bpp + 7u) / 8u);

        for (uint32_t pixel = 0u; pixel < total; ++pixel) {
            const uint32_t x = pixel % rrw;
            const uint32_t y = pixel / rrw;
            const uint32_t val = ReadVramUnlocked(spsm, transfer.bitbltbuf.sbp, sbw,
                                                  x + transfer.trxpos.ssax,
                                                  y + transfer.trxpos.ssay);
            switch (bpp) {
            case 32u:
                localToHostBuffer.push_back(static_cast<uint8_t>(val));
                localToHostBuffer.push_back(static_cast<uint8_t>(val >> 8u));
                localToHostBuffer.push_back(static_cast<uint8_t>(val >> 16u));
                localToHostBuffer.push_back(static_cast<uint8_t>(val >> 24u));
                break;
            case 24u:
                localToHostBuffer.push_back(static_cast<uint8_t>(val));
                localToHostBuffer.push_back(static_cast<uint8_t>(val >> 8u));
                localToHostBuffer.push_back(static_cast<uint8_t>(val >> 16u));
                break;
            case 16u:
                localToHostBuffer.push_back(static_cast<uint8_t>(val));
                localToHostBuffer.push_back(static_cast<uint8_t>(val >> 8u));
                break;
            case 8u:
                localToHostBuffer.push_back(static_cast<uint8_t>(val));
                break;
            case 4u: {
                if ((pixel & 1u) != 0u)
                    break;
                uint32_t next = 0u;
                if (pixel + 1u < total) {
                    const uint32_t np = pixel + 1u;
                    next = ReadVramUnlocked(spsm, transfer.bitbltbuf.sbp, sbw,
                                            (np % rrw) + transfer.trxpos.ssax,
                                            (np / rrw) + transfer.trxpos.ssay);
                }
                localToHostBuffer.push_back(static_cast<uint8_t>((val & 0x0Fu) | ((next & 0x0Fu) << 4u)));
                break;
            }
            default:
                break;
            }
        }

        transferState.copiedPixels = total;
        transferState.localToHostPendingBytes = localToHostBuffer.size();
    }
};

// =============================================================================
// GSRsxBackend public methods
// =============================================================================

GSRsxBackend::GSRsxBackend(const RsxBackendConfig &cfg)
    : m_cfg(cfg), m_impl(std::make_unique<Impl>())
{
    m_impl->cfg                = cfg;
    s_activeRsxBackend         = this;
    s_activeRsxMutex           = &m_impl->mutex;
    s_activeRsxImpl            = m_impl.get();
    s_activeRsxEndScopeFn      = [](void *implPtr) noexcept {
        auto *im = static_cast<Impl *>(implPtr);
        if (__builtin_expect(im->deferredUploadCount > 0u, 0))
            im->MaterializeNonRdramDeferredUploads();
    };
    g_gsDirectVu1StripCallback = &DirectVu1StripCallback;
    g_gsDirectRsxTrisCallback  = &DirectRsxTrisCallback;
}

GSRsxBackend::~GSRsxBackend()
{
    if (s_activeRsxBackend == this) {
        g_gsPacketScopeCallback    = nullptr;
        g_gsDirectVu1StripCallback = nullptr;
        g_gsDirectRsxTrisCallback  = nullptr;
        s_activeRsxBackend         = nullptr;
        s_activeRsxMutex           = nullptr;
        s_activeRsxImpl            = nullptr;
        s_activeRsxEndScopeFn      = nullptr;
        if (t_lockedRsxBackend == this) {
            t_lockedRsxBackend = nullptr;
            t_lockedRsxDepth   = 0u;
        }
    }
}

void GSRsxBackend::Initialize(uint8_t *vram, uint32_t vramSize)
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    s_activeRsxBackend         = this;
    s_activeRsxMutex           = &m_impl->mutex;
    s_activeRsxImpl            = m_impl.get();
    s_activeRsxEndScopeFn      = [](void *implPtr) noexcept {
        auto *im = static_cast<Impl *>(implPtr);
        if (__builtin_expect(im->deferredUploadCount > 0u, 0))
            im->MaterializeNonRdramDeferredUploads();
    };
    g_gsPacketScopeCallback    = &PacketScopeCallback;
    g_gsDirectVu1StripCallback = &DirectVu1StripCallback;
    g_gsDirectRsxTrisCallback  = &DirectRsxTrisCallback;

    if (vram && vramSize >= kGsVramSize) {
        m_impl->ownedVram.clear();
        m_impl->vram     = vram;
        m_impl->vramSize = vramSize;
    } else {
        m_impl->ownedVram.assign(kGsVramSize, 0u);
        m_impl->vram     = m_impl->ownedVram.data();
        m_impl->vramSize = kGsVramSize;
    }
    m_impl->ResetSoftwareState();
    if (m_impl->rsxReady.load(std::memory_order_acquire)) {
        rsx_finish(&m_impl->dev);
        m_impl->ResetGpuTargets();
    }
    m_impl->EnsureRsxInit();
}

void GSRsxBackend::Reset()
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    m_impl->FlushAllPending();
    if (m_impl->rsxReady.load(std::memory_order_acquire)) {
        rsx_finish(&m_impl->dev);
        m_impl->ResetGpuTargets();
    }
    m_impl->ResetSoftwareState();
}

void GSRsxBackend::LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut)
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    if (!m_impl->vram || (!isFourBitIndexed(tex0.psm) && !isEightBitIndexed(tex0.psm)))
        return;

    switch (tex0.cld) {
    case 0u:
    case 6u:
    case 7u:
        return;
    case 1u:
        break;
    case 2u:
        m_impl->clutCbp[0] = tex0.cbp;
        break;
    case 3u:
        m_impl->clutCbp[1] = tex0.cbp;
        break;
    case 4u:
        if (m_impl->clutCbp[0] == tex0.cbp)
            return;
        m_impl->clutCbp[0] = tex0.cbp;
        break;
    case 5u:
        if (m_impl->clutCbp[1] == tex0.cbp)
            return;
        m_impl->clutCbp[1] = tex0.cbp;
        break;
    default:
        return;
    }

    const bool fourBit      = isFourBitIndexed(tex0.psm);
    const bool sixteenBit   = (tex0.cpsm == GS_PSM_CT16 || tex0.cpsm == GS_PSM_CT16S);
    const bool thirtyTwoBit = (tex0.cpsm == GS_PSM_CT32 || tex0.cpsm == GS_PSM_CT24);
    if (!sixteenBit && !thirtyTwoBit)
        return;

    // O(1) fast-skip when reloading the exact same CLUT from unmodified VRAM blocks.
    // Safe above MaterializeDeferredBlockRange because every deferred upload bumps BOTH
    // cpuUploadEpoch and blockEpoch[blk], and linear FMV bypass is checked explicitly.
    if ((!m_impl->fmvSlot.active || m_impl->fmvSlot.vramMaterialized) &&
        m_impl->lastClutLoadValid &&
        m_impl->lastClutCbp == tex0.cbp &&
        m_impl->lastClutCpsm == tex0.cpsm &&
        m_impl->lastClutCsm == tex0.csm &&
        m_impl->lastClutCsa == tex0.csa &&
        m_impl->lastClutFourBit == fourBit &&
        (tex0.csm == 0u || (m_impl->lastClutCbw == texclut.cbw &&
                            m_impl->lastClutCou == texclut.cou &&
                            m_impl->lastClutCov == texclut.cov))) {
        if (m_impl->lastClutLoadCpuEpoch == m_impl->cpuUploadEpoch)
            return;
        if (m_impl->lastClutBlockCount > 0u) {
            bool blocksFresh = true;
            for (uint32_t bi = 0u; bi < m_impl->lastClutBlockCount; ++bi) {
                if (m_impl->blockEpoch[m_impl->lastClutBlocks[bi]] > m_impl->lastClutLoadGlobalEpoch) {
                    blocksFresh = false;
                    break;
                }
            }
            if (blocksFresh) {
                m_impl->lastClutLoadCpuEpoch = m_impl->cpuUploadEpoch;
                return;
            }
        }
    }

    if (__builtin_expect(m_impl->FmvPageOverlap(tex0.cbp >> 5u), 0))
        m_impl->MaterializeFmvSlotToVram(true);

    ++m_impl->stats.clutLoads;

    const uint32_t entryCount      = fourBit ? 16u : 256u;
    const uint32_t csaMask         = sixteenBit ? 0x1Fu : 0x0Fu;
    const uint32_t destinationBase = (static_cast<uint32_t>(tex0.csa) & csaMask) << 4u;
    const bool loadCsm1Suffix      = (tex0.csm == 0u && thirtyTwoBit && !fourBit);
    const uint32_t firstEntry      = loadCsm1Suffix ? destinationBase : 0u;

    // 256-entry CSM1 VRAM->CLUT unswizzle cache: skips 256-pixel swizzled VRAM gathers
    // AND skips MaterializeDeferredBlockRange on fresh hits (every deferred upload bumps
    // cpuUploadEpoch and blockEpoch[blk], so fresh blocks cannot have unmaterialized writes!).
    Impl::ClutVramSlot *vramSlot   = nullptr;
    uint32_t            vramSlotId = UINT32_MAX;
    if (tex0.csm == 0u) {
        const uint32_t h = (tex0.cbp * 2654435761u) ^
                           (static_cast<uint32_t>(tex0.cpsm) * 251u) ^
                           (static_cast<uint32_t>(tex0.csa) * 40503u) ^
                           (fourBit ? 0x5A5A5A5Au : 0u);
        const uint32_t setBase = ((h >> 16u) ^ h) & (kClutVramSets - 1u);
        const uint32_t baseIdx = setBase * kClutVramWays;
        uint32_t victimIdx = baseIdx;
        for (uint32_t w = 0u; w < kClutVramWays; ++w) {
            const uint32_t idx = baseIdx + w;
            Impl::ClutVramSlot &s = m_impl->clutVramCache[idx];
            if (s.valid &&
                s.cbp == tex0.cbp &&
                s.cpsm == tex0.cpsm &&
                s.csa == tex0.csa &&
                s.fourBit == fourBit) {
                bool fresh = (s.lastCheckedCpuEpoch == m_impl->cpuUploadEpoch);
                if (!fresh && s.blockCount > 0u) {
                    fresh = true;
                    for (uint32_t bi = 0u; bi < s.blockCount; ++bi) {
                        if (m_impl->blockEpoch[s.blocks[bi]] > s.loadEpoch) {
                            fresh = false;
                            break;
                        }
                    }
                    if (fresh)
                        s.lastCheckedCpuEpoch = m_impl->cpuUploadEpoch;
                }
                if (fresh) {
                    s.lruStamp = ++m_impl->clutVramClock;
                    // Lazy LoadClut(): defer 1 KiB clut[] memcpy when GetOrBuildClutPalette
                    // can resolve directly via vramSlot->lastPalIdx / rawHashLo/Hi!
                    // Materialize any prior pending slot only if this load doesn't overwrite
                    // the exact same slice (or the full 512-entry CLUT).
                    if (m_impl->pendingClutVramIdx >= 0 &&
                        m_impl->pendingClutVramIdx != static_cast<int32_t>(idx)) {
                        const Impl::ClutVramSlot &prev =
                            m_impl->clutVramCache[static_cast<uint32_t>(m_impl->pendingClutVramIdx)];
                        const bool fullOverwrite = (!s.fourBit && !s.sixteenBit && s.dstBase == 0u);
                        const bool sameSlice = (prev.sixteenBit == s.sixteenBit &&
                                                prev.loadCsm1Suffix == s.loadCsm1Suffix &&
                                                prev.dstBase == s.dstBase &&
                                                prev.firstEntry == s.firstEntry &&
                                                prev.entryCount == s.entryCount);
                        if (!fullOverwrite && !sameSlice)
                            m_impl->MaterializePendingClut();
                    }
                    m_impl->pendingClutVramIdx = static_cast<int32_t>(idx);
                    if (m_impl->activeClutVramIdx != static_cast<int32_t>(idx))
                        ++m_impl->clutVersion;
                    m_impl->activeClutVramIdx = static_cast<int32_t>(idx);
                    if (s.hasRawHash) {
                        m_impl->fastClutHashValid   = true;
                        m_impl->fastClutHashVer     = m_impl->clutVersion;
                        m_impl->fastClutCpsm        = tex0.cpsm;
                        m_impl->fastClutCsm         = 0u;
                        m_impl->fastClutCsa         = tex0.csa;
                        m_impl->fastClutFourBit     = fourBit;
                        m_impl->fastClutRawLo       = s.rawHashLo;
                        m_impl->fastClutRawHi       = s.rawHashHi;
                        m_impl->fastClutVramSlotIdx = idx;
                    } else {
                        m_impl->fastClutHashValid   = false;
                        m_impl->fastClutVramSlotIdx = UINT32_MAX;
                    }
                    m_impl->lastClutLoadValid       = true;
                    m_impl->lastClutLoadCpuEpoch    = m_impl->cpuUploadEpoch;
                    m_impl->lastClutLoadGlobalEpoch = s.loadEpoch;
                    m_impl->lastClutCbp             = tex0.cbp;
                    m_impl->lastClutCpsm            = tex0.cpsm;
                    m_impl->lastClutCsm             = 0u;
                    m_impl->lastClutCsa             = tex0.csa;
                    m_impl->lastClutFourBit         = fourBit;
                    m_impl->lastClutBlockCount      = std::min<uint8_t>(s.blockCount, 4u);
                    for (uint8_t b = 0u; b < m_impl->lastClutBlockCount; ++b)
                        m_impl->lastClutBlocks[b] = s.blocks[b];
                    return;
                }
                victimIdx = idx;
                break;
            }
            if (!s.valid) {
                victimIdx = idx;
            } else if (m_impl->clutVramCache[victimIdx].valid &&
                       s.lruStamp < m_impl->clutVramCache[victimIdx].lruStamp) {
                victimIdx = idx;
            }
        }
        vramSlot   = &m_impl->clutVramCache[victimIdx];
        vramSlotId = victimIdx;
    }

    if (__builtin_expect(m_impl->deferredUploadCount > 0u, 0)) {
        if (tex0.csm == 0u) {
            const uint32_t nBlk = fourBit ? 1u : (sixteenBit ? 2u : 4u);
            m_impl->MaterializeDeferredBlockRange(tex0.cbp, nBlk);
        } else {
            const uint32_t pg0 = tex0.cbp >> 5u;
            const uint32_t pg1 = (tex0.cbp + 3u) >> 5u;
            m_impl->MaterializeDeferredPage(pg0);
            if (pg1 != pg0)
                m_impl->MaterializeDeferredPage(pg1);
        }
    }

    // Materialize any deferred CLUT before modifying clut[] or overwriting vramSlot!
    m_impl->MaterializePendingClut();

    uint16_t touchedClutBlocks[8]{};
    uint8_t  touchedClutBlockCount = 0u;
    auto recordClutBlock = [&](uint32_t byteAddr) noexcept {
        const uint16_t blk = static_cast<uint16_t>((byteAddr >> 8u) & (kGsBlockCount - 1u));
        for (uint8_t i = 0u; i < touchedClutBlockCount; ++i) {
            if (touchedClutBlocks[i] == blk)
                return;
        }
        if (touchedClutBlockCount < 8u)
            touchedClutBlocks[touchedClutBlockCount++] = blk;
    };

    bool anyDiff = false;
#if defined(__ALTIVEC__) && PS3_NATIVE_BIG_ENDIAN
    // Each aligned CSM1 group of 16 CT32 entries is one 64-byte GS column.
    // Undo its 64-bit row interleave, then split little-endian RGBA words
    // into the two big-endian halfword planes used by the GS CLUT.
    if (tex0.csm == 0u && tex0.cpsm == GS_PSM_CT32 && vramSlot &&
        (reinterpret_cast<uintptr_t>(m_impl->vram) & 15u) == 0u) {
        const __vector unsigned char row0 = {0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23};
        const __vector unsigned char row1 = {8,9,10,11,12,13,14,15,24,25,26,27,28,29,30,31};
        const __vector unsigned char low  = {1,0,5,4,9,8,13,12,17,16,21,20,25,24,29,28};
        const __vector unsigned char high = {3,2,7,6,11,10,15,14,19,18,23,22,27,26,31,30};
        __vector unsigned short changed = vec_splat_u16(0);
        for (uint32_t entry = firstEntry; entry < entryCount; entry += 16u) {
            const uint32_t srcIdx = swizzleClutIndexCSM1(entry);
            const uint32_t block = tex0.cbp + kBlockTable32[srcIdx >> 7u][(srcIdx >> 3u) & 1u];
            const uint32_t addr = ((block << 8u) & (kGsVramSize - 1u)) | ((srcIdx & 0x60u) << 1u);
            recordClutBlock(addr);
            const uint8_t *src = m_impl->vram + addr;
            const auto a = vec_ld(0, src);
            const auto b = vec_ld(16, src);
            const auto c = vec_ld(32, src);
            const auto d = vec_ld(48, src);
            uint16_t *dst = m_impl->clut.data() + (loadCsm1Suffix ? entry : destinationBase);
            for (uint32_t r = 0u; r < 2u; ++r) {
                const auto row = r == 0u ? row0 : row1;
                const auto left = vec_perm(a, b, row);
                const auto right = vec_perm(c, d, row);
                const auto lo = (__vector unsigned short)vec_perm(left, right, low);
                const auto hi = (__vector unsigned short)vec_perm(left, right, high);
                const int off = static_cast<int>(r * 16u);
                changed = vec_or(changed, vec_xor(lo, vec_ld(off, dst)));
                changed = vec_or(changed, vec_xor(hi, vec_ld(off, dst + 256u)));
                vec_st(lo, off, dst);
                vec_st(hi, off, dst + 256u);
                vec_st(lo, off, vramSlot->rawLo + entry);
                vec_st(hi, off, vramSlot->rawHi + entry);
            }
        }
        anyDiff = vec_any_ne(changed, vec_splat_u16(0));
    } else
#endif
    if (tex0.csm == 0u && tex0.cpsm == GS_PSM_CT32) {
        const uint32_t basePage = tex0.cbp >> 5u;
        const uint32_t baseBlk  = tex0.cbp & 0x1Fu;
        const uint8_t * const vram = m_impl->vram;
        uint16_t * const clut = m_impl->clut.data();
        for (uint32_t entry = firstEntry; entry < entryCount; ++entry) {
            const uint32_t srcIdx  = swizzleClutIndexCSM1(entry);
            const uint32_t srcX    = srcIdx & 0x0Fu;
            const uint32_t srcY    = srcIdx >> 4u;
            const uint32_t blockId = baseBlk + kBlockTable32[srcY >> 3u][srcX >> 3u];
            const uint32_t a = (((basePage + (blockId >> 5u)) << 13u) +
                                ((blockId & 0x1Fu) << 8u) +
                                static_cast<uint32_t>(kColumnTable32[srcY & 7u][srcX & 7u]) * 4u) &
                               (kGsVramSize - 4u);
            if ((entry & 15u) == 0u)
                recordClutBlock(a);
            const uint32_t raw = ps3::le_load_u32_aligned(vram + a);
            const uint32_t dst = (loadCsm1Suffix ? entry : (destinationBase + entry)) & 0x0FFu;
            const uint16_t lo  = static_cast<uint16_t>(raw & 0xFFFFu);
            const uint16_t hi  = static_cast<uint16_t>(raw >> 16u);
            if (vramSlot) {
                vramSlot->rawLo[entry] = lo;
                vramSlot->rawHi[entry] = hi;
            }
            if (clut[dst] != lo || clut[dst + 256u] != hi) {
                clut[dst]        = lo;
                clut[dst + 256u] = hi;
                anyDiff = true;
            }
        }
    } else if (tex0.csm == 0u && tex0.cpsm == GS_PSM_CT16) {
        const uint32_t basePage = tex0.cbp >> 5u;
        const uint32_t baseBlk  = tex0.cbp & 0x1Fu;
        const uint8_t * const vram = m_impl->vram;
        uint16_t * const clut = m_impl->clut.data();
        for (uint32_t entry = 0u; entry < entryCount; ++entry) {
            const uint32_t srcIdx  = swizzleClutIndexCSM1(entry);
            const uint32_t srcX    = srcIdx & 0x0Fu;
            const uint32_t srcY    = srcIdx >> 4u;
            const uint32_t blockId = baseBlk + kBlockTable16[srcY >> 3u][0u];
            const uint32_t colOff  = ((srcY >> 1u) & 3u) * 64u;
            const uint32_t a = (((basePage + (blockId >> 5u)) << 13u) +
                                ((blockId & 0x1Fu) << 8u) +
                                colOff +
                                static_cast<uint32_t>(kColumnTable16[srcY & 1u][srcX]) * 2u) &
                               (kGsVramSize - 2u);
            if ((entry & 15u) == 0u)
                recordClutBlock(a);
            const uint16_t v   = ps3::le_load_u16_aligned(vram + a);
            const uint32_t dst = (destinationBase + entry) & 0x1FFu;
            if (vramSlot)
                vramSlot->rawLo[entry] = v;
            if (clut[dst] != v) {
                clut[dst] = v;
                anyDiff = true;
            }
        }
    } else {
        for (uint32_t entry = firstEntry; entry < entryCount; ++entry) {
            uint32_t srcX = 0u, srcY = 0u, srcW = 1u;
            if (tex0.csm == 0u) {
                const uint32_t srcIdx = swizzleClutIndexCSM1(entry);
                srcX = srcIdx & 0x0Fu;
                srcY = srcIdx >> 4u;
            } else {
                srcW = (texclut.cbw != 0u) ? static_cast<uint32_t>(texclut.cbw) : 1u;
                srcX = (static_cast<uint32_t>(texclut.cou) << 4u) + entry;
                srcY = static_cast<uint32_t>(texclut.cov);
            }

            const uint32_t raw = m_impl->ReadVramUnlocked(tex0.cpsm, tex0.cbp, srcW, srcX, srcY);
            const uint32_t dst = (loadCsm1Suffix ? entry : destinationBase + entry) & (sixteenBit ? 0x1FFu : 0x0FFu);
            if (sixteenBit) {
                const uint16_t v = static_cast<uint16_t>(raw);
                if (vramSlot)
                    vramSlot->rawLo[entry] = v;
                if (m_impl->clut[dst] != v) {
                    m_impl->clut[dst] = v;
                    anyDiff = true;
                }
            } else {
                const uint16_t lo = static_cast<uint16_t>(raw & 0xFFFFu);
                const uint16_t hi = static_cast<uint16_t>(raw >> 16u);
                if (vramSlot) {
                    vramSlot->rawLo[entry] = lo;
                    vramSlot->rawHi[entry] = hi;
                }
                if (m_impl->clut[dst] != lo || m_impl->clut[dst + 256u] != hi) {
                    m_impl->clut[dst]        = lo;
                    m_impl->clut[dst + 256u] = hi;
                    anyDiff = true;
                }
            }
        }
        if (tex0.csm == 0u) {
            const uint8_t nBlk = fourBit ? 1u : (sixteenBit ? 2u : 4u);
            for (uint8_t b = 0u; b < nBlk; ++b)
                touchedClutBlocks[touchedClutBlockCount++] =
                    static_cast<uint16_t>((tex0.cbp + b) & (kGsBlockCount - 1u));
        }
    }

    if (anyDiff)
        ++m_impl->clutVersion;

    if (vramSlot && touchedClutBlockCount > 0u) {
        vramSlot->valid               = true;
        vramSlot->fourBit             = fourBit;
        vramSlot->sixteenBit          = sixteenBit;
        vramSlot->loadCsm1Suffix      = loadCsm1Suffix;
        vramSlot->cpsm                = tex0.cpsm;
        vramSlot->csa                 = tex0.csa;
        vramSlot->cbp                 = tex0.cbp;
        vramSlot->blockCount          = touchedClutBlockCount;
        for (uint8_t b = 0u; b < touchedClutBlockCount; ++b)
            vramSlot->blocks[b] = touchedClutBlocks[b];
        vramSlot->loadEpoch           = m_impl->globalEpoch;
        vramSlot->lastCheckedCpuEpoch = m_impl->cpuUploadEpoch;
        vramSlot->lruStamp            = ++m_impl->clutVramClock;
        vramSlot->firstEntry          = firstEntry;
        vramSlot->entryCount          = entryCount;
        vramSlot->dstBase             = destinationBase;
        vramSlot->lastPalIdx          = UINT32_MAX;
        vramSlot->lastPalTexa         = 0u;
        // Precompute exact ComputeRawClutHash for ALL CSM1 loads (including 8-bit with csa > 0:
        // 16-bit writes all 256 wrapped entries, 32-bit loadCsm1Suffix writes [clutBase..255],
        // matching ComputeRawClutHash's exact slice!).
        vramSlot->hasRawHash = true;
        m_impl->ComputeRawClutHash(tex0, fourBit, vramSlot->rawHashLo, vramSlot->rawHashHi);
        m_impl->fastClutHashValid   = true;
        m_impl->fastClutHashVer     = m_impl->clutVersion;
        m_impl->fastClutCpsm        = tex0.cpsm;
        m_impl->fastClutCsm         = 0u;
        m_impl->fastClutCsa         = tex0.csa;
        m_impl->fastClutFourBit     = fourBit;
        m_impl->fastClutRawLo       = vramSlot->rawHashLo;
        m_impl->fastClutRawHi       = vramSlot->rawHashHi;
        m_impl->fastClutVramSlotIdx = vramSlotId;
        m_impl->activeClutVramIdx = static_cast<int32_t>(vramSlotId);
    } else {
        m_impl->activeClutVramIdx   = -1;
        m_impl->fastClutHashValid   = false;
        m_impl->fastClutVramSlotIdx = UINT32_MAX;
    }

    m_impl->lastClutLoadValid       = true;
    m_impl->lastClutLoadCpuEpoch    = m_impl->cpuUploadEpoch;
    m_impl->lastClutLoadGlobalEpoch = m_impl->globalEpoch;
    m_impl->lastClutCbp             = tex0.cbp;
    m_impl->lastClutCpsm            = tex0.cpsm;
    m_impl->lastClutCsm             = tex0.csm;
    m_impl->lastClutCsa             = tex0.csa;
    m_impl->lastClutFourBit         = fourBit;
    m_impl->lastClutCbw             = texclut.cbw;
    m_impl->lastClutCou             = texclut.cou;
    m_impl->lastClutCov             = texclut.cov;
    if (tex0.csm == 0u && touchedClutBlockCount > 0u) {
        m_impl->lastClutBlockCount = std::min<uint8_t>(touchedClutBlockCount, 4u);
        for (uint8_t b = 0u; b < m_impl->lastClutBlockCount; ++b)
            m_impl->lastClutBlocks[b] = touchedClutBlocks[b];
    } else {
        m_impl->lastClutBlockCount = 0u;
    }
}

void GSRsxBackend::BeginTransfer(const GSTransferCommand &command)
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    // Host->Local uploads into XDR vram that do NOT overlap any active GPU ColorTarget
    // cannot affect queued GDDR3 draws or already-decoded GDDR3 textures: skip FlushAllPending!
    const bool needFlush = (command.direction != 0u) ||
                           ((m_impl->hasBatch || m_impl->deferredCopyActive || m_impl->pendingT8h.active) &&
                            m_impl->DoesTransferOverlapAnyColorTarget(command));
    if (needFlush) {
        if (m_impl->profFrameState == 2 && m_impl->hasBatch) {
            ++m_impl->profFlushXfer;
            m_impl->profLastSplit = "xfer";
        }
        m_impl->FlushAllPending();
        m_impl->lastRttCopyValid = false;
        m_impl->lastRttCopyUsedByRefract = false;
        m_impl->refractRectCount = 0u;
    }
    m_impl->transfer = command;
    m_impl->transferState.x = command.trxpos.dsax;
    m_impl->transferState.y = command.trxpos.dsay;
    m_impl->transferState.totalPixels =
        static_cast<uint32_t>(command.trxreg.rrw) * static_cast<uint32_t>(command.trxreg.rrh);
    m_impl->transferState.copiedPixels = 0u;
    m_impl->transferState.direction = command.direction;
    m_impl->transferState.localToHostPendingBytes = 0u;

    if (command.direction == 2u)
        m_impl->PerformLocalToLocalTransfer();
    else if (command.direction == 1u)
        m_impl->PerformLocalToHostTransfer();
}

void GSRsxBackend::UploadImage(const uint8_t *data, uint32_t sizeBytes)
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    ScopedExclTimer profUp(g_rsxProfUpNs);
    if (!data || sizeBytes == 0u || !m_impl->vram || m_impl->transferState.direction != 0u)
        return;
    const uint32_t rrw = m_impl->transfer.trxreg.rrw;
    const uint32_t rrh = m_impl->transfer.trxreg.rrh;
    if (rrw == 0u || rrh == 0u || m_impl->transferState.totalPixels == 0u)
        return;

    ++m_impl->stats.uploadCalls;

    const uint32_t dbp  = m_impl->transfer.bitbltbuf.dbp;
    const uint32_t dbw  = std::max<uint32_t>(m_impl->transfer.bitbltbuf.dbw, 1u);
    const uint8_t  dpsm = m_impl->transfer.bitbltbuf.dpsm;
    const uint32_t dsax = m_impl->transfer.trxpos.dsax;
    const uint32_t dsay = m_impl->transfer.trxpos.dsay;
    // Only full/large page-aligned color-format uploads (FMV, 2D screens, full-height RT strips)
    // can populate a ColorTarget from CPU VRAM. Small/unaligned or paletted (T4/T8) texture uploads
    // (including 128x32 dynamic CT32 textures at scratch pages) must NEVER trigger bogus full-screen
    // SyncCpuVramToColorTarget() blits!
    const uint64_t uploadPixels = static_cast<uint64_t>(rrw) * static_cast<uint64_t>(rrh);
    const bool isColorRtUpload = isColorPsm(dpsm) && ((dbp & 31u) == 0u) &&
                                 (uploadPixels >= 16384ull || rrw >= 256u || rrh >= 256u) &&
                                 (dbw >= 4u || uploadPixels >= 65536ull ||
                                  (dbw == 1u && m_impl->HasFbw1ColorTarget()));

    // Direct Linear FMV Bypass: when streaming page-aligned CT32 (dbp, dbw) is armed,
    // stream linear RGBA rows straight into the active double-buffered GDDR3 buffer (AltiVec WC
    // burst) + cached XDR mirror (NEVER read back from GDDR3!), skipping swizzle/hash/dedup!
    if (__builtin_expect(m_impl->fmvSlot.active, 0)) {
        auto &fs = m_impl->fmvSlot;
        const uint32_t curX0 = m_impl->transferState.x;
        const uint32_t curY0 = m_impl->transferState.y;
        const uint32_t rowBytes = rrw * 4u;
        const bool canLinearFmv =
            m_impl->enableFmvBypass &&
            dpsm == GS_PSM_CT32 &&
            dbp == fs.dbp &&
            dbw == fs.dbw &&
            (dsax & 7u) == 0u && (dsay & 7u) == 0u &&
            (rrw & 7u) == 0u && (rrh & 7u) == 0u &&
            curX0 == dsax &&
            (dsax + rrw) <= Impl::kFmvBufW &&
            (dsay + rrh) <= Impl::kFmvBufH &&
            rowBytes > 0u &&
            (sizeBytes % rowBytes) == 0u &&
            fs.gddrBuf[0] != nullptr && fs.gddrBuf[1] != nullptr &&
            fs.xdrMirror.size() == Impl::kFmvBufBytes;

        if (canLinearFmv) {
            const uint32_t remRows   = (m_impl->transferState.totalPixels - m_impl->transferState.copiedPixels) / rrw;
            const uint32_t chunkRows = std::min<uint32_t>(sizeBytes / rowBytes, remRows);
            if (chunkRows > 0u && (curY0 + chunkRows) <= Impl::kFmvBufH) {
                // Starting a new frame after GPU sampled the active buffer -> flip double buffer
                // for full-frame origin uploads, or fence in-place for partial sub-rect updates!
                if (fs.boundSinceWrite && curY0 == dsay) {
                    if (dsax == 0u && dsay == 0u)
                        fs.activeBuf ^= 1u;
                    m_impl->WaitForVtxSeqSafe(fs.bufUseSeq[fs.activeBuf]);
                    fs.boundSinceWrite = false;
                }

                auto *gddrBase = static_cast<uint8_t *>(fs.gddrBuf[fs.activeBuf]);
                uint8_t *xdrBase = fs.xdrMirror.data();
                for (uint32_t ry = 0u; ry < chunkRows; ++ry) {
                    const size_t dstOff = static_cast<size_t>(curY0 + ry) * Impl::kFmvBufPitch +
                                          static_cast<size_t>(dsax) * 4u;
                    const uint8_t *srcRow = data + static_cast<size_t>(ry) * rowBytes;
                    std::memcpy(xdrBase + dstOff, srcRow, rowBytes);
                    copyRowToGddr3(gddrBase + dstOff, reinterpret_cast<const uint32_t *>(srcRow), rowBytes);
                }
                ppuGddrWriteBarrier();
                m_impl->texCacheNeedsInvalidate = true;

                const uint16_t endW = static_cast<uint16_t>(dsax + rrw);
                const uint16_t endH = static_cast<uint16_t>(curY0 + chunkRows);
                if (endW > fs.maxW) fs.maxW = endW;
                if (endH > fs.maxH) fs.maxH = endH;
                m_impl->BuildRegionPageMask(fs.dbp >> 5u, fs.dbw, GS_PSM_CT32, fs.maxH, kGsPageCount, fs.pageMask);
                fs.vramMaterialized = false;

                m_impl->transferState.copiedPixels += chunkRows * rrw;
                if (m_impl->transferState.copiedPixels >= m_impl->transferState.totalPixels) {
                    m_impl->transferState.direction   = 3u;
                    m_impl->transferState.totalPixels = 0u;
                } else {
                    m_impl->transferState.x = dsax;
                    m_impl->transferState.y = curY0 + chunkRows;
                }
                fs.writeEpoch = m_impl->CommitDirtyPages(fs.pageMask, isColorRtUpload, nullptr, kChanBoth);
                return;
            }
        }

        // Non-FMV upload overlapping an unmaterialized FMV buffer -> materialize cleanly first!
        if (!fs.vramMaterialized) {
            uint64_t upPages[kGsPageWords]{};
            m_impl->BuildRegionPageMask(dbp >> 5u, dbw, dpsm, dsay + rrh, kGsPageCount, upPages);
            if (Impl::pageMasksOverlap(upPages, fs.pageMask))
                m_impl->MaterializeFmvSlotToVram(true);
        }
    }

    // ARUS Pillar 1: Content-hash upload dedup with fast 2-word key mix, epoch check BEFORE
    // hashing, zero-double-read on colliding/streaming misses, and 2-tier AltiVec strided validation!
    const uint32_t bpp = psmTransferBpp(dpsm);
    const uint32_t fullBytes = (m_impl->transferState.totalPixels * bpp + 7u) / 8u;
    const bool isChunked = (m_impl->transferState.copiedPixels != 0u) || (sizeBytes < fullBytes);
    if (isChunked)
        addRsxProfCounter(kRsxProfSlotUpChunked, 1ull);
    const bool wholeUpload = m_impl->cfg.enableUploadDedup &&
                             !isChunked &&
                             (fullBytes > 0u);

    UploadDedupKey dkey{};
    uint64_t uploadHashLo   = 0ull;
    uint64_t uploadHashHi   = 0ull;
    uint64_t uploadSig      = 0ull;
    const uint64_t curSrcEa = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(data));
    uint32_t dslotIdx       = 0u;
    uint8_t  nextMiss              = 0u;
    bool     haveFullHash          = false;
    bool     needDeferredDedupHash = false;
    if (wholeUpload) {
        // The same four locations feed the prefetch and the signature. GCC
        // emits mulhwu for /3u. Queue the XDR loads before mixing the key.
        const uint32_t maxOff = fullBytes - 8u;
        const uint32_t third = maxOff / 3u;
        if (fullBytes >= 64u) {
            __builtin_prefetch(data, 0, 0);
            __builtin_prefetch(data + (third & ~7u), 0, 0);
            __builtin_prefetch(data + ((third * 2u) & ~7u), 0, 0);
            __builtin_prefetch(data + maxOff, 0, 0);
        }
        dkey.dbp  = dbp;
        dkey.dsax = static_cast<uint16_t>(dsax);
        dkey.dsay = static_cast<uint16_t>(dsay);
        dkey.rrw  = static_cast<uint16_t>(rrw);
        dkey.rrh  = static_cast<uint16_t>(rrh);
        dkey.dbw  = static_cast<uint8_t>(dbw);
        dkey.dpsm = dpsm;
        const uint64_t dk0 = (static_cast<uint64_t>(dkey.dbp) << 32u) |
                             (static_cast<uint64_t>(dkey.dsax) << 16u) |
                             static_cast<uint64_t>(dkey.dsay);
        const uint64_t dk1 = (static_cast<uint64_t>(dkey.rrw) << 48u) |
                             (static_cast<uint64_t>(dkey.rrh) << 32u) |
                             (static_cast<uint64_t>(dkey.dbw) << 8u) |
                             static_cast<uint64_t>(dkey.dpsm);
        uint64_t dh = (dk0 * 0x9E3779B97F4A7C15ull) ^ (dk1 * 0xBF58476D1CE4E5B9ull);
        dh ^= dh >> 32u;
        const uint32_t setBase = (static_cast<uint32_t>(dh ^ (dh >> 16u)) & (kUploadDedupSets - 1u)) * kUploadDedupWays;

        uint32_t matchIdx  = UINT32_MAX;
        uint32_t victimIdx = setBase;
        for (uint32_t w = 0u; w < kUploadDedupWays; ++w) {
            const uint32_t idx = setBase + w;
            const UploadDedupTag &t = m_impl->uploadDedupTags[idx];
            if (t.byteSize == fullBytes && t.key == dkey) {
                matchIdx = idx;
                break;
            }
            if (t.byteSize == 0u) {
                victimIdx = idx;
            } else if (m_impl->uploadDedupTags[victimIdx].byteSize != 0u &&
                       t.useStamp < m_impl->uploadDedupTags[victimIdx].useStamp) {
                victimIdx = idx;
            }
        }
        dslotIdx = (matchIdx != UINT32_MAX) ? matchIdx : victimIdx;
        uploadSig = computeSampleSig(data, fullBytes, third);

        auto finishDedupHit = [&](UploadDedupSlot &slot) noexcept {
            slot.missStreak = 0u;
            if (isColorRtUpload && m_impl->HasGpuTargetOverlapSince(slot.pageMask, slot.epochAtUpload)) {
                slot.epochAtUpload = m_impl->CommitDirtyPages(slot.pageMask, true, &slot.blkMask,
                                                              psmWriteChannelMask(dpsm));
                if (m_impl->profCpuSyncLogs < 12u) {
                    Impl::PageUploadMeta pm{dbp, static_cast<uint16_t>(dsax), static_cast<uint16_t>(dsay),
                                            static_cast<uint16_t>(rrw), static_cast<uint16_t>(rrh),
                                            static_cast<uint8_t>(dbw), dpsm, 1u, 0u};
                    for (uint32_t w = 0u; w < kGsPageWords; ++w) {
                        uint64_t m = slot.pageMask[w];
                        while (m != 0ull) {
                            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                            m_impl->pageUploadMeta[(w << 6u) + bit] = pm;
                            m &= (m - 1ull);
                        }
                    }
                }
            }
            ++m_impl->stats.uploadDedupHits;
            addRsxProfCounter(kRsxProfSlotUpDedupHits, 1ull);
            m_impl->stats.uploadDedupBytesSaved += fullBytes;
            m_impl->transferState.copiedPixels = m_impl->transferState.totalPixels;
            m_impl->transferState.direction = 3u;
            m_impl->transferState.totalPixels = 0u;
        };

        if (matchIdx != UINT32_MAX) {
            UploadDedupTag &dtag = m_impl->uploadDedupTags[matchIdx];
            const uint32_t stamp = ++m_impl->uploadDedupClock;
            dtag.useStamp = stamp;
            if (dtag.sampleSig == uploadSig) {
                UploadDedupSlot &slot = m_impl->uploadDedup[matchIdx];
                // O(1) global-epoch short-circuit before scanning page/block masks.
                const bool pagesUnchanged =
                    slot.hasFullHash &&
                    (slot.checkedGlobalEpoch == m_impl->globalEpoch ||
                     m_impl->BlocksOrPagesMatchEpoch(slot.pageMask, slot.blkMask, slot.epochAtUpload));
                if (pagesUnchanged) {
                    slot.checkedGlobalEpoch = m_impl->globalEpoch;
                    // Tier-2 fast static validation: after 2 exact hits at identical (srcEa, fullBytes,
                    // sampleSig) for >= 1 KiB buffers, validate 4/8 strided qwords via aligned AltiVec
                    // and re-verify exact 128-bit hash every 1024th hit (or immediately on any mismatch).
                    // Pass 55: for triple-verified static EE RDRAM buffers, sample full strideSig every
                    // 8th hit (matching SrcTexHashCache) to save ~500 cold XDR cache misses/frame!
                    if (fullBytes >= 1024u &&
                        slot.exactHitStreak >= 2u &&
                        slot.srcEa == curSrcEa &&
                        slot.fastHitCount < 1023u) {
                        const bool skipDedupStride =
                            slot.exactHitStreak >= 3u &&
                            ((slot.fastHitCount & 7u) != 0u) &&
                            isPtrInEeRdram(data);
                        bool strideOk = skipDedupStride;
                        if (!skipDedupStride) {
                            uint64_t sLo = 0ull, sHi = 0ull;
                            computeStrideSigFast(data, fullBytes, sLo, sHi);
                            strideOk = (sLo == slot.strideSigLo && sHi == slot.strideSigHi);
                        }
                        if (__builtin_expect(strideOk, 1)) {
                            ++slot.fastHitCount;
                            finishDedupHit(slot);
                            return;
                        }
                        slot.exactHitStreak = 0u;
                        slot.fastHitCount   = 0u;
                    }

                    hashBytes128(data, fullBytes, uploadHashLo, uploadHashHi);
                    haveFullHash = true;
                    if (slot.hashLo == uploadHashLo && slot.hashHi == uploadHashHi) {
                        if (slot.srcEa == curSrcEa) {
                            if (slot.exactHitStreak < 255u)
                                ++slot.exactHitStreak;
                        } else {
                            slot.srcEa          = curSrcEa;
                            slot.exactHitStreak = 1u;
                        }
                        slot.fastHitCount = 0u;
                        if (fullBytes >= 1024u && slot.exactHitStreak == 2u)
                            computeStrideSigFast(data, fullBytes, slot.strideSigLo, slot.strideSigHi);
                        finishDedupHit(slot);
                        return;
                    }
                    nextMiss = static_cast<uint8_t>(std::min<uint32_t>(255u, slot.missStreak + 1u));
                } else {
                    // Defer full 128-bit hash until after SrcTexHashCache fast-hit check so static
                    // deferred uploads never waste an XDR full-buffer read!
                    if (!slot.hasFullHash || slot.missStreak == 0u)
                        needDeferredDedupHash = true;
                    nextMiss = 0u;
                }
            } else {
                // Different sampleSig -> colliding/streaming slot: DO NOT double-read XDR with hashBytes128!
                UploadDedupSlot &slot = m_impl->uploadDedup[matchIdx];
                nextMiss = static_cast<uint8_t>(std::min<uint32_t>(255u, slot.missStreak + 1u));
            }
        } else {
            // Cold first insert: defer <= 4 KiB hash until after SrcTexHashCache fast-hit check
            // (SrcTexHashCache invalidates uploadDedup[dslotIdx], so hashing here wasted XDR reads!).
            nextMiss = 0u;
            if (fullBytes <= 4096u)
                needDeferredDedupHash = true;
        }
    }

    // Pass 24: Consumed-format-aware SrcTexHashCache v2 + chain-scoped deferred swizzle.
    // Learns ResolveTexture's exact (consumedPsm, tbw, texW, texH, hashLo, hashHi, readPages)
    // on Frame 1, double-verifies full 128-bit source bytes on Frames 2-3, then skips BOTH
    // CPU VRAM swizzling (up) and block hashing (res) for L2-resident static texture swaps!
    const bool canUseSrcTexCache =
        wholeUpload &&
        dsax == 0u && dsay == 0u &&
        !isColorRtUpload &&
        !(rrw <= 16u && rrh <= 16u) &&
        fullBytes >= 512u && fullBytes <= 262144u &&
        (dpsm == GS_PSM_T8 || dpsm == GS_PSM_T4 || dpsm == GS_PSM_CT32);
    uint32_t srcTexSlotIdx = UINT32_MAX;
    bool     srcSlotMatched = false;
    bool     haveStrideSig  = false;
    uint64_t srcStrideLo    = 0ull;
    uint64_t srcStrideHi    = 0ull;
    if (canUseSrcTexCache) {
        // Key on (uploadSig, dbp, fullBytes, dpsm, dbw) instead of curSrcEa so BOTH static RDRAM
        // VIF1 DIRECT uploads AND GifPath3 heap-copied uploads hit SrcTexHashCache!
        uint64_t sh = (uploadSig * 0x9E3779B97F4A7C15ull) ^
                      (static_cast<uint64_t>(dbp) << 32u) ^
                      (static_cast<uint64_t>(fullBytes) * 0xBF58476D1CE4E5B9ull) ^
                      (static_cast<uint64_t>(dpsm) << 8u) ^
                      static_cast<uint64_t>(dbw);
        sh ^= sh >> 32u;
        const uint32_t srcSetBase =
            (static_cast<uint32_t>(sh ^ (sh >> 16u)) & (kSrcTexHashSets - 1u)) * kSrcTexHashWays;
        uint32_t victimIdx = srcSetBase;
        for (uint32_t w = 0u; w < kSrcTexHashWays; ++w) {
            const uint32_t idx = srcSetBase + w;
            const SrcTexHashTag &st = m_impl->srcTexHashTags[idx];
            if (st.valid && st.sampleSig == uploadSig && st.byteSize == fullBytes &&
                st.dbp == dbp && st.dbw == static_cast<uint8_t>(dbw) && st.dpsm == dpsm &&
                st.rrw == static_cast<uint16_t>(rrw) && st.rrh == static_cast<uint16_t>(rrh)) {
                srcTexSlotIdx  = idx;
                srcSlotMatched = true;
                break;
            }
            if (!st.valid) {
                victimIdx = idx;
            } else if (m_impl->srcTexHashTags[victimIdx].valid &&
                       st.useStamp < m_impl->srcTexHashTags[victimIdx].useStamp) {
                victimIdx = idx;
            }
        }
        if (!srcSlotMatched) {
            srcTexSlotIdx = victimIdx;
            // Collision-proof cross-dbp reuse for static page-aligned EE RDRAM textures:
            // requires exact srcEa + dims + sampleSig + strideSig + full 128-bit srcHash match!
            if (t_lockedRsxDepth > 0u && (dbp & 31u) == 0u && curSrcEa != 0ull && isPtrInEeRdram(data)) {
                const uint32_t eaBase = Impl::srcTexEaSetBase(curSrcEa, fullBytes, dpsm, static_cast<uint8_t>(dbw));
                for (uint32_t w = 0u; w < kSrcTexEaWays; ++w) {
                    const uint32_t eaIdx = eaBase + w;
                    const SrcTexEaTag &et = m_impl->srcTexEaTags[eaIdx];
                    if (!et.valid || et.srcEa != curSrcEa || et.sampleSig != uploadSig ||
                        et.byteSize != fullBytes || et.dpsm != dpsm ||
                        et.dbw != static_cast<uint8_t>(dbw) ||
                        et.rrw != static_cast<uint16_t>(rrw) ||
                        et.rrh != static_cast<uint16_t>(rrh))
                        continue;
                    SrcTexEaSlot &ea = m_impl->srcTexEaCache[eaIdx];
                    if (!haveStrideSig) {
                        computeStrideSigFast(data, fullBytes, srcStrideLo, srcStrideHi);
                        haveStrideSig = true;
                    }
                    if (ea.strideSigLo != srcStrideLo || ea.strideSigHi != srcStrideHi)
                        continue;
                    if (!m_impl->HasL2ContentHash(ea.consumedHashLo, ea.consumedHashHi,
                                                  ea.consumedTexW, ea.consumedPsm,
                                                  &ea.cachedL2Idx, &ea.cachedL2Gen))
                        break;
                    // Pass 50: SrcTexEaSlot is ONLY published after exactStreak >= 3 full 128-bit
                    // hash confirmations at immutable EE RDRAM srcEa, and (sampleSig, strideSigLo/Hi)
                    // already matched 13 qwords (208 B) across the buffer. Allow up to 127 fast
                    // cross-dbp promotions before re-running full 128-bit hashBytes128 (eliminates
                    // camera-pan 64 KiB XDR hash spikes in split-screen!).
                    bool eaVerified = (ea.fastPromoteCount < 127u);
                    if (!eaVerified) {
                        if (!haveFullHash) {
                            hashBytes128(data, fullBytes, uploadHashLo, uploadHashHi);
                            haveFullHash = true;
                        }
                        if (uploadHashLo == ea.srcHashLo && uploadHashHi == ea.srcHashHi) {
                            ea.fastPromoteCount = 0u;
                            eaVerified = true;
                        }
                    } else {
                        ++ea.fastPromoteCount;
                    }
                    if (eaVerified) {
                        const uint32_t deltaPages = ((dbp >> 5u) - (ea.baseDbp >> 5u)) & (kGsPageCount - 1u);
                        const uint32_t deltaBlks  = deltaPages << 5u;
                        SrcTexHashSlot &sc = m_impl->srcTexHashCache[srcTexSlotIdx];
                        sc.srcEa          = curSrcEa;
                        sc.sampleSig      = uploadSig;
                        sc.strideSigLo    = srcStrideLo;
                        sc.strideSigHi    = srcStrideHi;
                        sc.srcHashLo      = ea.srcHashLo;
                        sc.srcHashHi      = ea.srcHashHi;
                        sc.consumedHashLo = ea.consumedHashLo;
                        sc.consumedHashHi = ea.consumedHashHi;
                        sc.dbp            = dbp;
                        sc.byteSize       = fullBytes;
                        sc.useStamp       = ++m_impl->srcTexHashClock;
                        sc.cachedL2Idx    = ea.cachedL2Idx;
                        sc.cachedL2Gen    = ea.cachedL2Gen;
                        sc.rrw            = ea.rrw;
                        sc.rrh            = ea.rrh;
                        sc.consumedTbw    = ea.consumedTbw;
                        sc.consumedTexW   = ea.consumedTexW;
                        sc.consumedTexH   = ea.consumedTexH;
                        sc.fastHitCount   = 0u;
                        sc.dbw            = ea.dbw;
                        sc.dpsm           = ea.dpsm;
                        sc.consumedPsm    = ea.consumedPsm;
                        sc.exactStreak    = 3u;
                        sc.hasSrcHash     = true;
                        sc.hasConsumed    = true;
                        sc.multiUse       = false;
                        sc.valid          = true;
                        rotatePageMask(ea.pageMask, deltaPages, sc.pageMask);
                        sc.bucketBits = Impl::computePageBucketBits(sc.pageMask);
                        sc.blkMask = ea.blkMask;
                        sc.blkMask.baseBlock = static_cast<uint16_t>(
                            (static_cast<uint32_t>(ea.blkMask.baseBlock) + deltaBlks) & (kGsBlockCount - 1u));
                        rotatePageMask(ea.consumedReadPages.pages, deltaPages, sc.consumedReadPages.pages);
                        sc.consumedReadPages.blocks = ea.consumedReadPages.blocks;
                        sc.consumedReadPages.blocks.baseBlock = static_cast<uint16_t>(
                            (static_cast<uint32_t>(ea.consumedReadPages.blocks.baseBlock) + deltaBlks) & (kGsBlockCount - 1u));
                        ea.useStamp    = ++m_impl->srcTexEaClock;
                        m_impl->srcTexEaTags[eaIdx].useStamp = ea.useStamp;
                        {
                            SrcTexHashTag &ht = m_impl->srcTexHashTags[srcTexSlotIdx];
                            ht.sampleSig = sc.sampleSig;
                            ht.dbp       = sc.dbp;
                            ht.byteSize  = sc.byteSize;
                            ht.useStamp  = sc.useStamp;
                            ht.rrw       = sc.rrw;
                            ht.rrh       = sc.rrh;
                            ht.dbw       = sc.dbw;
                            ht.dpsm      = sc.dpsm;
                            ht.valid     = 1u;
                        }
                        srcSlotMatched = true;
                    } else {
                        ea.valid = false;
                        m_impl->srcTexEaTags[eaIdx].valid = 0u;
                    }
                    break;
                }
            }
        }

        if (srcSlotMatched && t_lockedRsxDepth > 0u) {
            SrcTexHashSlot &sc = m_impl->srcTexHashCache[srcTexSlotIdx];
            if (sc.hasConsumed && !sc.multiUse && sc.exactStreak >= 2u && sc.sampleSig == uploadSig) {
                const bool     sameSrcEa = (sc.srcEa == curSrcEa);
                const uint16_t fastCap   = sameSrcEa ? 1023u : 511u;
                // Pass 50: For triple-verified static EE RDRAM textures at identical srcEa whose
                // 4-point sampleSig just matched, sample full 128-bit strideSig every 8th hit
                // (saves ~2,600 cold XDR cache line stalls/frame while non-RDRAM/moved-EA checks every hit!).
                const bool skipStrideCheck =
                    sameSrcEa && sc.exactStreak >= 3u && sc.fastHitCount < fastCap &&
                    ((sc.fastHitCount & 7u) != 0u) && isPtrInEeRdram(data);
                if (skipStrideCheck) {
                    srcStrideLo   = sc.strideSigLo;
                    srcStrideHi   = sc.strideSigHi;
                    haveStrideSig = true;
                } else if (!haveStrideSig) {
                    computeStrideSigFast(data, fullBytes, srcStrideLo, srcStrideHi);
                    haveStrideSig = true;
                }
                if (srcStrideLo == sc.strideSigLo && srcStrideHi == sc.strideSigHi) {
                    bool verifiedStatic      = (sc.exactStreak >= 3u && sc.fastHitCount < fastCap);
                    if (!verifiedStatic && sc.hasSrcHash) {
                        if (!haveFullHash) {
                            hashBytes128(data, fullBytes, uploadHashLo, uploadHashHi);
                            haveFullHash = true;
                        }
                        if (uploadHashLo == sc.srcHashLo && uploadHashHi == sc.srcHashHi) {
                            sc.exactStreak  = 3u;
                            sc.fastHitCount = 0u;
                            verifiedStatic  = true;
                            m_impl->PublishSrcTexEa(sc);
                        } else {
                            m_impl->InvalidateSrcTexEa(sc.srcEa, sc.byteSize, sc.dpsm, sc.dbw);
                            sc.exactStreak = 0u;
                            sc.hasSrcHash  = false;
                            sc.hasConsumed = false;
                        }
                    }
                    if (verifiedStatic &&
                        m_impl->HasL2ContentHash(sc.consumedHashLo, sc.consumedHashHi,
                                                 sc.consumedTexW, sc.consumedPsm,
                                                 &sc.cachedL2Idx, &sc.cachedL2Gen)) {
                        // Single fused O(1)-bucketed pass: find reusable deferred slot AND subtract/discard
                        // overlapping slots in one L1D-hot traversal!
                        uint32_t reuseDu = UINT32_MAX;
                        if (m_impl->deferredUploadCount > 0u) {
                            m_impl->DiscardOrMaterializeDeferredForUpload(
                                dbp, dbw, dpsm, static_cast<uint16_t>(rrw), static_cast<uint16_t>(rrh),
                                dsax, dsay, true, sc.pageMask, sc.bucketBits, &sc.blkMask,
                                &reuseDu, data, uploadSig, srcStrideLo, srcStrideHi);
                        }
                        // Pass 50: Exact-resident deferred no-op skip! If the untrimmed deferred slot
                        // already covers all blocks of this upload and no upload or GPU RT modified
                        // those blocks since writeEpoch, skip CommitDirtyPages + SeedVramHashCacheEntry
                        // and keep L1 texCache warm (zero blockEpoch thrash & zero L2 +tCH churn!).
                        if (reuseDu != UINT32_MAX) {
                            DeferredUploadSlot &du = m_impl->deferredUploads[reuseDu];
                            if (!du.blkMaskTrimmed && du.writeEpoch != 0u &&
                                (du.checkedGlobalEpoch == m_impl->globalEpoch ||
                                 m_impl->BlocksOrPagesMatchEpoch(sc.pageMask, sc.blkMask, du.writeEpoch)) &&
                                !m_impl->HasGpuTargetOverlapSince(sc.pageMask, du.writeEpoch))
                            {
                                du.srcSlotIdx         = srcTexSlotIdx;
                                du.orderStamp         = ++m_impl->deferredUploadClock;
                                du.checkedGlobalEpoch = m_impl->globalEpoch;
                                ++sc.fastHitCount;
                                sc.useStamp = ++m_impl->srcTexHashClock;
                                m_impl->srcTexHashTags[srcTexSlotIdx].useStamp = sc.useStamp;
                                addRsxProfCounter(kRsxProfSlotSrcTexHits, 1ull);
                                m_impl->transferState.copiedPixels = m_impl->transferState.totalPixels;
                                m_impl->transferState.direction    = 3u;
                                m_impl->transferState.totalPixels  = 0u;
                                return;
                            }
                        }
                        const uint32_t newEpoch = m_impl->CommitDirtyPages(
                            sc.pageMask, false, &sc.blkMask, kChanBoth);
                        m_impl->SeedVramHashCacheEntry(
                            sc.consumedPsm, sc.dbp, sc.consumedTbw,
                            sc.consumedTexW, sc.consumedTexH,
                            sc.consumedHashLo, sc.consumedHashHi,
                            sc.consumedReadPages, newEpoch,
                            sc.cachedL2Idx, sc.cachedL2Gen);
                        m_impl->SeedL1TexCacheFromSrcTex(sc, newEpoch);
                        if (reuseDu != UINT32_MAX) {
                            DeferredUploadSlot &du = m_impl->deferredUploads[reuseDu];
                            du.srcSlotIdx         = srcTexSlotIdx;
                            du.orderStamp         = ++m_impl->deferredUploadClock;
                            du.writeEpoch         = newEpoch;
                            du.checkedGlobalEpoch = newEpoch;
                            if (du.blkMaskTrimmed) {
                                std::memcpy(du.pageMask, sc.pageMask, sizeof(sc.pageMask));
                                du.blkMask        = sc.blkMask;
                                du.blkMaskTrimmed = false;
                                m_impl->UpdateDeferredSlotBuckets(reuseDu, sc.bucketBits);
                            }
                        } else {
                            uint32_t freeDu = UINT32_MAX;
                            for (uint32_t w = 0u; w < kDeferredMaskWords; ++w) {
                                const uint64_t inv = ~m_impl->deferredActiveMask[w];
                                if (inv != 0ull) {
                                    freeDu = (w << 6u) + static_cast<uint32_t>(__builtin_ctzll(inv));
                                    break;
                                }
                            }
                            if (freeDu == UINT32_MAX) {
                                uint32_t oldestDu = 0u;
                                uint32_t oldestStamp = UINT32_MAX;
                                m_impl->ForEachActiveDeferred([&](uint32_t di) noexcept {
                                    if (m_impl->deferredUploads[di].orderStamp < oldestStamp) {
                                        oldestStamp = m_impl->deferredUploads[di].orderStamp;
                                        oldestDu    = di;
                                    }
                                });
                                m_impl->MaterializeDeferredSlot(oldestDu);
                                freeDu = oldestDu;
                            }
                            DeferredUploadSlot &du = m_impl->deferredUploads[freeDu];
                            if (!isPtrInEeRdram(data) && fullBytes <= 65536u &&
                                m_impl->deferredOwnedBytes + fullBytes <= kMaxDeferredOwnedBytes) {
                                du.ownedCopy.assign(data, data + fullBytes);
                                du.data        = du.ownedCopy.data();
                                du.isOwnedCopy = true;
                                m_impl->deferredOwnedBytes += fullBytes;
                            } else {
                                du.data        = data;
                                du.isOwnedCopy = false;
                            }
                            du.sizeBytes          = fullBytes;
                            du.dbp                = dbp;
                            du.dbw                = dbw;
                            du.srcSlotIdx         = srcTexSlotIdx;
                            du.rrw                = static_cast<uint16_t>(rrw);
                            du.rrh                = static_cast<uint16_t>(rrh);
                            du.dpsm               = dpsm;
                            du.orderStamp         = ++m_impl->deferredUploadClock;
                            du.writeEpoch         = newEpoch;
                            du.checkedGlobalEpoch = newEpoch;
                            du.sampleSig          = uploadSig;
                            du.strideSigLo        = srcStrideLo;
                            du.strideSigHi        = srcStrideHi;
                            std::memcpy(du.pageMask, sc.pageMask, sizeof(sc.pageMask));
                            du.blkMask        = sc.blkMask;
                            du.blkMaskTrimmed = false;
                            m_impl->MarkDeferredSlotActive(freeDu, sc.bucketBits);
                        }
                        if (m_impl->uploadDedupTags[dslotIdx].byteSize != 0u &&
                            m_impl->uploadDedupTags[dslotIdx].key == dkey) {
                            m_impl->uploadDedupTags[dslotIdx].byteSize = 0u;
                        }
                        ++sc.fastHitCount;
                        sc.useStamp = ++m_impl->srcTexHashClock;
                        m_impl->srcTexHashTags[srcTexSlotIdx].useStamp = sc.useStamp;
                        addRsxProfCounter(kRsxProfSlotSrcTexHits, 1ull);
                        m_impl->transferState.copiedPixels = m_impl->transferState.totalPixels;
                        m_impl->transferState.direction    = 3u;
                        m_impl->transferState.totalPixels  = 0u;
                        return;
                    }
                }
            }
        }
    }

    if (needDeferredDedupHash && !haveFullHash) {
        hashBytes128(data, fullBytes, uploadHashLo, uploadHashHi);
        haveFullHash = true;
    }

    if (__builtin_expect(m_impl->deferredUploadCount > 0u, 0)) {
        uint64_t upPages[kGsPageWords]{};
        m_impl->BuildRegionPageMask(dbp >> 5u, dbw, dpsm, dsay + rrh, kGsPageCount, upPages);
        if ((dbp & 31u) != 0u) {
            // Sub-page block offset can spill by 1 page past BuildRegionPageMask(dbp >> 5).
            uint64_t carry = 0ull;
            for (uint32_t w = 0u; w < kGsPageWords; ++w) {
                const uint64_t cur = upPages[w];
                upPages[w] = cur | (cur << 1u) | carry;
                carry = cur >> 63u;
            }
            upPages[0] |= carry;
        }
        m_impl->DiscardOrMaterializeDeferredForUpload(
            dbp, dbw, dpsm, static_cast<uint16_t>(rrw), static_cast<uint16_t>(rrh),
            dsax, dsay, wholeUpload, upPages, Impl::computePageBucketBits(upPages));
    }

    // Skip inline BlockHash256Acc + PopulateUploadedPageHashes + PropagateUploadToVramHashCache
    // for CLUT-sized uploads (<=16x16 or <=1 KiB), streaming CT32/FMV, and chunked transfers!
    const bool doInlineHash =
        !isChunked &&
        !(rrw <= 16u && rrh <= 16u) &&
        (fullBytes > 1024u) &&
        !(dpsm == GS_PSM_CT32 && (nextMiss >= 2u || uploadPixels >= 262144ull));

    // Default-initialize so only pages and the block header are cleared.
    // Aggregate value initialization also clears the 256 B of lazy words.
    PageAndBlockMask touched;
    const uint32_t newEpoch = m_impl->SwizzleUpload(data, sizeBytes, doInlineHash, wholeUpload,
                                                    isColorRtUpload, touched);
    if (wholeUpload && m_impl->transferState.direction == 3u) {
        UploadDedupSlot &slot = m_impl->uploadDedup[dslotIdx];
        const uint32_t stamp  = ++m_impl->uploadDedupClock;
        slot.hashLo         = uploadHashLo;
        slot.hashHi         = uploadHashHi;
        slot.srcEa          = curSrcEa;
        slot.epochAtUpload      = newEpoch;
        slot.checkedGlobalEpoch = newEpoch;
        std::memcpy(slot.pageMask, touched.pages, sizeof(touched.pages));
        slot.blkMask        = touched.blocks;
        slot.missStreak     = nextMiss;
        slot.exactHitStreak = 0u;
        slot.fastHitCount   = 0u;
        slot.hasFullHash    = haveFullHash;
        UploadDedupTag &dtag = m_impl->uploadDedupTags[dslotIdx];
        dtag.sampleSig = uploadSig;
        dtag.key       = dkey;
        dtag.byteSize  = fullBytes;
        dtag.useStamp  = stamp;
    }
    if (canUseSrcTexCache && srcTexSlotIdx < kSrcTexHashSize &&
        !touched.blocks.overflow && m_impl->transferState.direction == 3u) {
        if (!haveStrideSig)
            computeStrideSigFast(data, fullBytes, srcStrideLo, srcStrideHi);
        SrcTexHashSlot &sc = m_impl->srcTexHashCache[srcTexSlotIdx];
        std::memcpy(sc.pageMask, touched.pages, sizeof(touched.pages));
        sc.blkMask    = touched.blocks;
        sc.bucketBits = Impl::computePageBucketBits(touched.pages);
        if (srcSlotMatched && sc.sampleSig == uploadSig &&
            sc.strideSigLo == srcStrideLo && sc.strideSigHi == srcStrideHi) {
            if (!sc.hasSrcHash) {
                if (!haveFullHash) {
                    hashBytes128(data, fullBytes, uploadHashLo, uploadHashHi);
                    haveFullHash = true;
                }
                sc.srcHashLo   = uploadHashLo;
                sc.srcHashHi   = uploadHashHi;
                sc.hasSrcHash  = true;
                sc.exactStreak = 2u;
                sc.fastHitCount = 0u;
            } else if (sc.exactStreak < 3u) {
                if (!haveFullHash) {
                    hashBytes128(data, fullBytes, uploadHashLo, uploadHashHi);
                    haveFullHash = true;
                }
                if (uploadHashLo == sc.srcHashLo && uploadHashHi == sc.srcHashHi) {
                    sc.exactStreak  = 3u;
                    sc.fastHitCount = 0u;
                    m_impl->PublishSrcTexEa(sc);
                } else {
                    m_impl->InvalidateSrcTexEa(sc.srcEa, sc.byteSize, sc.dpsm, sc.dbw);
                    sc.srcHashLo    = uploadHashLo;
                    sc.srcHashHi    = uploadHashHi;
                    sc.exactStreak  = 1u;
                    sc.hasConsumed  = false;
                    sc.multiUse     = false;
                    sc.fastHitCount = 0u;
                }
            }
        } else {
            sc.srcEa        = curSrcEa;
            sc.sampleSig    = uploadSig;
            sc.strideSigLo  = srcStrideLo;
            sc.strideSigHi  = srcStrideHi;
            sc.srcHashLo    = uploadHashLo;
            sc.srcHashHi    = uploadHashHi;
            sc.hasSrcHash   = haveFullHash;
            sc.dbp          = dbp;
            sc.byteSize     = fullBytes;
            sc.rrw          = static_cast<uint16_t>(rrw);
            sc.rrh          = static_cast<uint16_t>(rrh);
            sc.dbw          = static_cast<uint8_t>(dbw);
            sc.dpsm         = dpsm;
            sc.exactStreak  = 1u;
            sc.fastHitCount = 0u;
            sc.hasConsumed  = false;
            sc.multiUse     = false;
            sc.valid        = true;
        }
        sc.useStamp = ++m_impl->srcTexHashClock;
        {
            SrcTexHashTag &ht = m_impl->srcTexHashTags[srcTexSlotIdx];
            ht.sampleSig = sc.sampleSig;
            ht.dbp       = sc.dbp;
            ht.byteSize  = sc.byteSize;
            ht.useStamp  = sc.useStamp;
            ht.rrw       = sc.rrw;
            ht.rrh       = sc.rrh;
            ht.dbw       = sc.dbw;
            ht.dpsm      = sc.dpsm;
            ht.valid     = sc.valid ? 1u : 0u;
        }
        Impl::RecentSrcUpload &ru =
            m_impl->recentSrcUploads[m_impl->recentSrcUploadCursor++ & (kRecentSrcUploads - 1u)];
        ru.dbp     = dbp;
        ru.slotIdx = srcTexSlotIdx;
        ru.epoch   = newEpoch;
    }
}

// Keep the swizzlers, block hash scratch and per-format spill slots off
// UploadImage's two cache-hit paths. The caller holds the backend lock.
[[gnu::noinline]] uint32_t GSRsxBackend::Impl::SwizzleUpload(
    const uint8_t *data, uint32_t sizeBytes, bool doInlineHash, bool wholeUpload,
    bool isColorRtUpload, PageAndBlockMask &touched)
{
    const uint32_t rrw  = transfer.trxreg.rrw;
    const uint32_t rrh  = transfer.trxreg.rrh;
    const uint32_t dbp  = transfer.bitbltbuf.dbp;
    const uint32_t dbw  = std::max<uint32_t>(transfer.bitbltbuf.dbw, 1u);
    const uint8_t  dpsm = transfer.bitbltbuf.dpsm;
    const uint32_t dsax = transfer.trxpos.dsax;
    const uint32_t dsay = transfer.trxpos.dsay;
    uint32_t offset = 0u;
    uint32_t curX   = transferState.x;
    uint32_t curY   = transferState.y;
    uint32_t copied = transferState.copiedPixels;
    const uint32_t total = transferState.totalPixels;
    const uint32_t endX  = dsax + rrw;
    uint8_t * const dstVram = vram;
#ifdef __ALTIVEC__
    const bool     vramAligned16 = (reinterpret_cast<uintptr_t>(dstVram) & 15u) == 0u;
    const uint32_t nextEpoch     = globalEpoch + 1u;
#endif
    if (curX == 0u && curY == 0u)
        touched.blocks.initBase(dbp & ~31u);

    auto stepXY = [&]() noexcept {
        ++copied;
        if (++curX >= endX) {
            curX = dsax;
            ++curY;
        }
    };

    bool    didBlockMajor = false;
    uint8_t blkHashMode   = 0u;

    switch (dpsm) {
    case GS_PSM_CT32:
    case GS_PSM_Z32: {
        const auto &bt = (dpsm == GS_PSM_Z32) ? kBlockTableZ32 : kBlockTable32;
        const uint32_t basePage = dbp >> 5u;
        const uint32_t baseBlk  = dbp & 0x1Fu;
        uint32_t pageRow        = basePage + (curY >> 5u) * dbw;
        const uint8_t *btRow    = bt[(curY >> 3u) & 3u];
        const uint8_t *colRow   = kColumnTable32[curY & 7u];
        uint32_t colBase        = static_cast<uint32_t>(colRow[0]) * 4u;
        auto refreshRow = [&]() noexcept {
            pageRow = basePage + (curY >> 5u) * dbw;
            btRow   = bt[(curY >> 3u) & 3u];
            colRow  = kColumnTable32[curY & 7u];
            colBase = static_cast<uint32_t>(colRow[0]) * 4u;
        };
#ifdef __ALTIVEC__
        if (vramAligned16 && curX == dsax &&
            (dsax & 7u) == 0u && (curY & 7u) == 0u && (rrw & 7u) == 0u &&
            offset + rrw * 32u <= sizeBytes && copied + rrw * 8u <= total)
        {
            const uint32_t rowStride   = rrw * 4u;
            const uint32_t stripBytes  = rowStride * 8u;
            const uint32_t stripPixels = rrw * 8u;
            const uint8_t *srcStrip0   = data + offset;
            const bool aligned16Src    = (reinterpret_cast<uintptr_t>(srcStrip0) & 15u) == 0u;
            const __vector unsigned char perm = vec_lvsl(0, srcStrip0);
            PendingBlockHashBatch hashBatch{};
            auto runStrips = [&]<bool AlignedSrc, bool DoHash>() noexcept {
                while (offset + stripBytes <= sizeBytes && copied + stripPixels <= total) {
                    const uint32_t pRow      = basePage + (curY >> 5u) * dbw;
                    const uint8_t *bRow      = bt[(curY >> 3u) & 3u];
                    const uint8_t *stripBase = data + offset;
                    for (uint32_t lx = 0u; lx < rrw; lx += 8u) {
                        const uint32_t bx      = dsax + lx;
                        const uint32_t page    = pRow + (bx >> 6u);
                        const uint32_t blockId = baseBlk + bRow[(bx >> 3u) & 7u];
                        const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                  ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        markPageBit(touched, blkAddr);
                        const __vector unsigned int vFold =
                            swizzleBlockCT32Vec<AlignedSrc, DoHash>(stripBase + lx * 4u, rowStride,
                                                                    dstVram + blkAddr, perm);
                        if constexpr (DoHash) {
                            hashBatch.push(blkAddr >> 8u, vFold,
                                           blockHash.data(), blockHashEpoch.data(),
                                           blockHashMode.data(), nextEpoch);
                        }
                    }
                    offset += stripBytes;
                    copied += stripPixels;
                    curY   += 8u;
                }
            };
            if (doInlineHash) {
                if (aligned16Src) runStrips.template operator()<true, true>();
                else              runStrips.template operator()<false, true>();
                hashBatch.flush(blockHash.data(), blockHashEpoch.data(),
                                blockHashMode.data(), nextEpoch);
                didBlockMajor = true;
            } else {
                if (aligned16Src) runStrips.template operator()<true, false>();
                else              runStrips.template operator()<false, false>();
            }
            refreshRow();
        }
#endif
        while (offset + 4u <= sizeBytes && copied < total) {
            if ((curX & 7u) == 0u && curX + 8u <= endX &&
                offset + 32u <= sizeBytes && copied + 8u <= total) {
                const uint32_t page    = pageRow + (curX >> 6u);
                const uint32_t blockId = baseBlk + btRow[(curX >> 3u) & 7u];
                const uint32_t a0 = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                     colBase) & (kGsVramSize - 4u);
                markPageBit(touched, a0);
                if (didBlockMajor)
                    blockHashEpoch[a0 >> 8u] = UINT32_MAX;
                uint64_t q0 = 0ull, q1 = 0ull, q2 = 0ull, q3 = 0ull;
                std::memcpy(&q0, data + offset +  0u, 8u);
                std::memcpy(&q1, data + offset +  8u, 8u);
                std::memcpy(&q2, data + offset + 16u, 8u);
                std::memcpy(&q3, data + offset + 24u, 8u);
                uint8_t *dst = dstVram + a0;
                std::memcpy(dst +  0u, &q0, 8u);
                std::memcpy(dst + 16u, &q1, 8u);
                std::memcpy(dst + 32u, &q2, 8u);
                std::memcpy(dst + 48u, &q3, 8u);
                offset += 32u;
                copied += 8u;
                curX   += 8u;
                if (curX >= endX) {
                    curX = dsax;
                    ++curY;
                    refreshRow();
                }
            } else {
                const uint32_t page    = pageRow + (curX >> 6u);
                const uint32_t blockId = baseBlk + btRow[(curX >> 3u) & 7u];
                const uint32_t a = (((page + (blockId >> 5u)) << 13u) + ((blockId & 0x1Fu) << 8u) +
                                    static_cast<uint32_t>(colRow[curX & 7u]) * 4u) & (kGsVramSize - 4u);
                std::memcpy(dstVram + a, data + offset, 4u);
                markPageBit(touched, a);
                if (didBlockMajor)
                    blockHashEpoch[a >> 8u] = UINT32_MAX;
                offset += 4u;
                ++copied;
                if (++curX >= endX) {
                    curX = dsax;
                    ++curY;
                    refreshRow();
                }
            }
        }
        break;
    }
    case GS_PSM_CT24:
    case GS_PSM_Z24: {
#ifdef __ALTIVEC__
        if (vramAligned16 && curX == dsax &&
            (dsax & 7u) == 0u && (curY & 7u) == 0u && (rrw & 7u) == 0u &&
            offset + rrw * 24u <= sizeBytes && copied + rrw * 8u <= total)
        {
            const auto &bt           = (dpsm == GS_PSM_Z24) ? kBlockTableZ32 : kBlockTable32;
            const uint32_t basePage  = dbp >> 5u;
            const uint32_t baseBlk   = dbp & 0x1Fu;
            const uint32_t rowStride = rrw * 3u;
            const uint32_t stripBytes  = rowStride * 8u;
            const uint32_t stripPixels = rrw * 8u;
            PendingBlockHashBatch<1u> hashBatch{};
            auto runStrips24 = [&]<bool DoHash>() noexcept {
                while (offset + stripBytes <= sizeBytes && copied + stripPixels <= total) {
                    const uint32_t pRow      = basePage + (curY >> 5u) * dbw;
                    const uint8_t *bRow      = bt[(curY >> 3u) & 3u];
                    const uint8_t *stripBase = data + offset;
                    for (uint32_t lx = 0u; lx < rrw; lx += 8u) {
                        const uint32_t bx      = dsax + lx;
                        const uint32_t page    = pRow + (bx >> 6u);
                        const uint32_t blockId = baseBlk + bRow[(bx >> 3u) & 7u];
                        const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                  ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        markPageBit(touched, blkAddr);
                        const __vector unsigned int vFold =
                            swizzleBlockCT24Vec<DoHash>(stripBase + lx * 3u, rowStride, dstVram + blkAddr);
                        if constexpr (DoHash) {
                            hashBatch.push(blkAddr >> 8u, vFold,
                                           blockHash.data(), blockHashEpoch.data(),
                                           blockHashMode.data(), nextEpoch);
                        }
                    }
                    offset += stripBytes;
                    copied += stripPixels;
                    curY   += 8u;
                }
            };
            if (doInlineHash) {
                runStrips24.template operator()<true>();
                hashBatch.flush(blockHash.data(), blockHashEpoch.data(),
                                blockHashMode.data(), nextEpoch);
                didBlockMajor = true;
                blkHashMode   = 1u;
            } else {
                runStrips24.template operator()<false>();
            }
        }
#endif
        while (offset + 3u <= sizeBytes && copied < total) {
            const uint32_t val = static_cast<uint32_t>(data[offset]) |
                                 (static_cast<uint32_t>(data[offset + 1u]) << 8u) |
                                 (static_cast<uint32_t>(data[offset + 2u]) << 16u);
            const uint32_t a = WriteVramRaw(dpsm, dbp, dbw, curX, curY, val);
            markPageBit(touched, a);
            if (didBlockMajor)
                blockHashEpoch[a >> 8u] = UINT32_MAX;
            offset += 3u;
            stepXY();
        }
        break;
    }
    case GS_PSM_CT16:
    case GS_PSM_CT16S:
    case GS_PSM_Z16:
    case GS_PSM_Z16S: {
#ifdef __ALTIVEC__
        if (vramAligned16 && curX == dsax &&
            (dsax & 15u) == 0u && (curY & 7u) == 0u && (rrw & 15u) == 0u &&
            offset + rrw * 16u <= sizeBytes && copied + rrw * 8u <= total)
        {
            const auto &bt =
                (dpsm == GS_PSM_CT16)  ? kBlockTable16  :
                (dpsm == GS_PSM_CT16S) ? kBlockTable16S :
                (dpsm == GS_PSM_Z16)   ? kBlockTableZ16 :
                                         kBlockTableZ16S;
            const uint32_t basePage    = dbp >> 5u;
            const uint32_t baseBlk     = dbp & 0x1Fu;
            const uint32_t rowStride   = rrw * 2u;
            const uint32_t stripBytes  = rowStride * 8u;
            const uint32_t stripPixels = rrw * 8u;
            const uint8_t *srcStrip0   = data + offset;
            const bool aligned16Src    = (reinterpret_cast<uintptr_t>(srcStrip0) & 15u) == 0u;
            const __vector unsigned char perm = vec_lvsl(0, srcStrip0);
            PendingBlockHashBatch<0u> hashBatch{};
            auto runStrips16 = [&]<bool AlignedSrc, bool DoHash>() noexcept {
                while (offset + stripBytes <= sizeBytes && copied + stripPixels <= total) {
                    const uint32_t pRow      = basePage + (curY >> 6u) * dbw;
                    const uint8_t *bRow      = bt[(curY >> 3u) & 7u];
                    const uint8_t *stripBase = data + offset;
                    for (uint32_t lx = 0u; lx < rrw; lx += 16u) {
                        const uint32_t bx      = dsax + lx;
                        const uint32_t page    = pRow + (bx >> 6u);
                        const uint32_t blockId = baseBlk + bRow[(bx >> 4u) & 3u];
                        const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                  ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        markPageBit(touched, blkAddr);
                        const __vector unsigned int vFold =
                            swizzleBlockCT16Vec<AlignedSrc, DoHash>(stripBase + lx * 2u, rowStride,
                                                                    dstVram + blkAddr, perm);
                        if constexpr (DoHash) {
                            hashBatch.push(blkAddr >> 8u, vFold,
                                           blockHash.data(), blockHashEpoch.data(),
                                           blockHashMode.data(), nextEpoch);
                        }
                    }
                    offset += stripBytes;
                    copied += stripPixels;
                    curY   += 8u;
                }
            };
            if (doInlineHash) {
                if (aligned16Src) runStrips16.template operator()<true, true>();
                else              runStrips16.template operator()<false, true>();
                hashBatch.flush(blockHash.data(), blockHashEpoch.data(),
                                blockHashMode.data(), nextEpoch);
                didBlockMajor = true;
                blkHashMode   = 0u;
            } else {
                if (aligned16Src) runStrips16.template operator()<true, false>();
                else              runStrips16.template operator()<false, false>();
            }
        }
#endif
        while (offset + 2u <= sizeBytes && copied < total) {
            const uint16_t val = ps3::le_load_u16(data + offset);
            const uint32_t a = WriteVramRaw(dpsm, dbp, dbw, curX, curY, val);
            markPageBit(touched, a);
            if (didBlockMajor)
                blockHashEpoch[a >> 8u] = UINT32_MAX;
            offset += 2u;
            stepXY();
        }
        break;
    }
    case GS_PSM_T8: {
        const uint32_t pagesPerRow = ((dbw >> 1u) != 0u) ? (dbw >> 1u) : 1u;
        const uint32_t basePage    = dbp >> 5u;
        const uint32_t baseBlk     = dbp & 0x1Fu;
        uint32_t pageRow           = basePage + (curY >> 6u) * pagesPerRow;
        const uint8_t *btRow       = kBlockTable32[(curY >> 4u) & 3u];
        const uint8_t *colRow      = kColumnTable8[curY & 15u];
        uint32_t b0                = colRow[0];
        uint32_t b1                = colRow[4];
        auto refreshRow = [&]() noexcept {
            pageRow = basePage + (curY >> 6u) * pagesPerRow;
            btRow   = kBlockTable32[(curY >> 4u) & 3u];
            colRow  = kColumnTable8[curY & 15u];
            b0      = colRow[0];
            b1      = colRow[4];
        };
#ifdef __ALTIVEC__
        if (vramAligned16 && curX == dsax &&
            (dsax & 15u) == 0u && (curY & 15u) == 0u && (rrw & 15u) == 0u &&
            offset + rrw * 16u <= sizeBytes && copied + rrw * 16u <= total)
        {
            const uint32_t rowStride   = rrw;
            const uint32_t stripBytes  = rowStride * 16u;
            const uint32_t stripPixels = rrw * 16u;
            const uint8_t *srcStrip0   = data + offset;
            const bool aligned16Src    = (reinterpret_cast<uintptr_t>(srcStrip0) & 15u) == 0u;
            const __vector unsigned char perm = vec_lvsl(0, srcStrip0);
            PendingBlockHashBatch hashBatch{};
            auto runStrips = [&]<bool AlignedSrc, bool DoHash>() noexcept {
                while (offset + stripBytes <= sizeBytes && copied + stripPixels <= total) {
                    const uint32_t pRow      = basePage + (curY >> 6u) * pagesPerRow;
                    const uint8_t *bRow      = kBlockTable32[(curY >> 4u) & 3u];
                    const uint8_t *stripBase = data + offset;
                    for (uint32_t lx = 0u; lx < rrw; lx += 16u) {
                        const uint32_t bx      = dsax + lx;
                        const uint32_t page    = pRow + (bx >> 7u);
                        const uint32_t blockId = baseBlk + bRow[(bx >> 4u) & 7u];
                        const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                  ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        markPageBit(touched, blkAddr);
                        const __vector unsigned int vFold =
                            swizzleBlockT8Vec<AlignedSrc, DoHash>(stripBase + lx, rowStride,
                                                                  dstVram + blkAddr, perm);
                        if constexpr (DoHash) {
                            hashBatch.push(blkAddr >> 8u, vFold,
                                           blockHash.data(), blockHashEpoch.data(),
                                           blockHashMode.data(), nextEpoch);
                        }
                    }
                    offset += stripBytes;
                    copied += stripPixels;
                    curY   += 16u;
                }
            };
            if (doInlineHash) {
                if (aligned16Src) runStrips.template operator()<true, true>();
                else              runStrips.template operator()<false, true>();
                hashBatch.flush(blockHash.data(), blockHashEpoch.data(),
                                blockHashMode.data(), nextEpoch);
                didBlockMajor = true;
            } else {
                if (aligned16Src) runStrips.template operator()<true, false>();
                else              runStrips.template operator()<false, false>();
            }
            refreshRow();
        }
#endif
        while (offset < sizeBytes && copied < total) {
            if ((curX & 15u) == 0u && curX + 16u <= endX &&
                offset + 16u <= sizeBytes && copied + 16u <= total) {
                const uint32_t page    = pageRow + (curX >> 7u);
                const uint32_t blockId = baseBlk + btRow[(curX >> 4u) & 7u];
                const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                          ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                markPageBit(touched, blkAddr);
                if (didBlockMajor)
                    blockHashEpoch[blkAddr >> 8u] = UINT32_MAX;
                uint8_t *p0 = dstVram + blkAddr + b0;
                uint8_t *p1 = dstVram + blkAddr + b1;
                const uint8_t *src = data + offset;
                p0[ 0] = src[ 0]; p0[ 4] = src[ 1]; p0[16] = src[ 2]; p0[20] = src[ 3];
                p1[ 0] = src[ 4]; p1[ 4] = src[ 5]; p1[16] = src[ 6]; p1[20] = src[ 7];
                p0[ 2] = src[ 8]; p0[ 6] = src[ 9]; p0[18] = src[10]; p0[22] = src[11];
                p1[ 2] = src[12]; p1[ 6] = src[13]; p1[18] = src[14]; p1[22] = src[15];
                offset += 16u;
                copied += 16u;
                curX   += 16u;
                if (curX >= endX) {
                    curX = dsax;
                    ++curY;
                    refreshRow();
                }
            } else {
                const uint32_t page    = pageRow + (curX >> 7u);
                const uint32_t blockId = baseBlk + btRow[(curX >> 4u) & 7u];
                const uint32_t a = (((page + (blockId >> 5u)) << 13u) +
                                    ((blockId & 0x1Fu) << 8u) +
                                    static_cast<uint32_t>(colRow[curX & 15u])) & (kGsVramSize - 1u);
                dstVram[a] = data[offset++];
                markPageBit(touched, a);
                if (didBlockMajor)
                    blockHashEpoch[a >> 8u] = UINT32_MAX;
                ++copied;
                if (++curX >= endX) {
                    curX = dsax;
                    ++curY;
                    refreshRow();
                }
            }
        }
        break;
    }
    case GS_PSM_T8H: {
#ifdef __ALTIVEC__
        if (vramAligned16 && curX == dsax &&
            (dsax & 7u) == 0u && (curY & 7u) == 0u && (rrw & 7u) == 0u &&
            offset + rrw * 8u <= sizeBytes && copied + rrw * 8u <= total)
        {
            const uint32_t basePage    = dbp >> 5u;
            const uint32_t baseBlk     = dbp & 0x1Fu;
            const uint32_t rowStride   = rrw;
            const uint32_t stripBytes  = rowStride * 8u;
            const uint32_t stripPixels = rrw * 8u;
            PendingBlockHashBatch<2u> hashBatch{};
            auto runStripsT8H = [&]<bool DoHash>() noexcept {
                while (offset + stripBytes <= sizeBytes && copied + stripPixels <= total) {
                    const uint32_t pRow      = basePage + (curY >> 5u) * dbw;
                    const uint8_t *bRow      = kBlockTable32[(curY >> 3u) & 3u];
                    const uint8_t *stripBase = data + offset;
                    for (uint32_t lx = 0u; lx < rrw; lx += 8u) {
                        const uint32_t bx      = dsax + lx;
                        const uint32_t page    = pRow + (bx >> 6u);
                        const uint32_t blockId = baseBlk + bRow[(bx >> 3u) & 7u];
                        const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                  ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        markPageBit(touched, blkAddr);
                        const __vector unsigned int vFold =
                            swizzleBlockT8HVec<DoHash>(stripBase + lx, rowStride, dstVram + blkAddr);
                        if constexpr (DoHash) {
                            hashBatch.push(blkAddr >> 8u, vFold,
                                           blockHash.data(), blockHashEpoch.data(),
                                           blockHashMode.data(), nextEpoch);
                        }
                    }
                    offset += stripBytes;
                    copied += stripPixels;
                    curY   += 8u;
                }
            };
            if (doInlineHash) {
                runStripsT8H.template operator()<true>();
                hashBatch.flush(blockHash.data(), blockHashEpoch.data(),
                                blockHashMode.data(), nextEpoch);
                didBlockMajor = true;
                blkHashMode   = 2u;
            } else {
                runStripsT8H.template operator()<false>();
            }
        }
#endif
        while (offset < sizeBytes && copied < total) {
            const uint32_t a = addr32Like(dbp, dbw, curX, curY, kBlockTable32);
            dstVram[a + 3u] = data[offset++];
            markPageBit(touched, a);
            if (didBlockMajor)
                blockHashEpoch[a >> 8u] = UINT32_MAX;
            stepXY();
        }
        break;
    }
    case GS_PSM_T4: {
        const uint32_t pagesPerRow = ((dbw >> 1u) != 0u) ? (dbw >> 1u) : 1u;
        const uint32_t basePage    = dbp >> 5u;
        const uint32_t baseBlk     = dbp & 0x1Fu;
        uint32_t pageRow           = basePage + (curY >> 7u) * pagesPerRow;
        const uint8_t *btRow       = kBlockTable16[(curY >> 4u) & 7u];
        uint32_t shift             = ((curY & 2u) != 0u) ? 4u : 0u;
        uint8_t  keepMask          = static_cast<uint8_t>(~(0x0Fu << shift));
        const uint16_t *colRow     = kColumnTable4[curY & 15u];
        uint32_t b0                = static_cast<uint32_t>(colRow[0]) >> 1u;
        uint32_t b1                = static_cast<uint32_t>(colRow[4]) >> 1u;
        auto refreshRow = [&]() noexcept {
            pageRow  = basePage + (curY >> 7u) * pagesPerRow;
            btRow    = kBlockTable16[(curY >> 4u) & 7u];
            shift    = ((curY & 2u) != 0u) ? 4u : 0u;
            keepMask = static_cast<uint8_t>(~(0x0Fu << shift));
            colRow   = kColumnTable4[curY & 15u];
            b0       = static_cast<uint32_t>(colRow[0]) >> 1u;
            b1       = static_cast<uint32_t>(colRow[4]) >> 1u;
        };
#ifdef __ALTIVEC__
        if (vramAligned16 && curX == dsax &&
            (dsax & 31u) == 0u && (curY & 15u) == 0u && (rrw & 31u) == 0u &&
            offset + (rrw >> 1u) * 16u <= sizeBytes && copied + rrw * 16u <= total)
        {
            const uint32_t rowStride   = rrw >> 1u;
            const uint32_t stripBytes  = rowStride * 16u;
            const uint32_t stripPixels = rrw * 16u;
            const uint8_t *srcStrip0   = data + offset;
            const bool aligned16Src    = (reinterpret_cast<uintptr_t>(srcStrip0) & 15u) == 0u;
            const __vector unsigned char perm = vec_lvsl(0, srcStrip0);
            PendingBlockHashBatch hashBatch{};
            auto runStrips = [&]<bool AlignedSrc, bool DoHash>() noexcept {
                while (offset + stripBytes <= sizeBytes && copied + stripPixels <= total) {
                    const uint32_t pRow      = basePage + (curY >> 7u) * pagesPerRow;
                    const uint8_t *bRow      = kBlockTable16[(curY >> 4u) & 7u];
                    const uint8_t *stripBase = data + offset;
                    for (uint32_t lx = 0u; lx < rrw; lx += 32u) {
                        const uint32_t bx      = dsax + lx;
                        const uint32_t page    = pRow + (bx >> 7u);
                        const uint32_t blockId = baseBlk + bRow[(bx >> 5u) & 3u];
                        const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                                  ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                        markPageBit(touched, blkAddr);
                        const __vector unsigned int vFold =
                            swizzleBlockT4Vec<AlignedSrc, DoHash>(stripBase + (lx >> 1u), rowStride,
                                                                  dstVram + blkAddr, perm);
                        if constexpr (DoHash) {
                            hashBatch.push(blkAddr >> 8u, vFold,
                                           blockHash.data(), blockHashEpoch.data(),
                                           blockHashMode.data(), nextEpoch);
                        }
                    }
                    offset += stripBytes;
                    copied += stripPixels;
                    curY   += 16u;
                }
            };
            if (doInlineHash) {
                if (aligned16Src) runStrips.template operator()<true, true>();
                else              runStrips.template operator()<false, true>();
                hashBatch.flush(blockHash.data(), blockHashEpoch.data(),
                                blockHashMode.data(), nextEpoch);
                didBlockMajor = true;
            } else {
                if (aligned16Src) runStrips.template operator()<true, false>();
                else              runStrips.template operator()<false, false>();
            }
            refreshRow();
        }
#endif
        auto writeOneT4 = [&](uint8_t nibVal) noexcept {
            const uint32_t page    = pageRow + (curX >> 7u);
            const uint32_t blockId = baseBlk + btRow[(curX >> 5u) & 3u];
            const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                      ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
            const uint32_t ba      = blkAddr + (static_cast<uint32_t>(colRow[curX & 31u]) >> 1u);
            dstVram[ba] = static_cast<uint8_t>((dstVram[ba] & keepMask) | ((nibVal & 0x0Fu) << shift));
            markPageBit(touched, ba);
            if (didBlockMajor)
                blockHashEpoch[ba >> 8u] = UINT32_MAX;
            ++copied;
            if (++curX >= endX) {
                curX = dsax;
                ++curY;
                refreshRow();
            }
        };
        while (offset < sizeBytes && copied < total) {
            if ((curX & 31u) == 0u && curX + 32u <= endX &&
                offset + 16u <= sizeBytes && copied + 32u <= total) {
                const uint32_t page    = pageRow + (curX >> 7u);
                const uint32_t blockId = baseBlk + btRow[(curX >> 5u) & 3u];
                const uint32_t blkAddr = (((page + (blockId >> 5u)) << 13u) +
                                          ((blockId & 0x1Fu) << 8u)) & (kGsVramSize - 256u);
                markPageBit(touched, blkAddr);
                if (didBlockMajor)
                    blockHashEpoch[blkAddr >> 8u] = UINT32_MAX;
                uint8_t *blk = dstVram + blkAddr;
                const uint8_t *src = data + offset;
                auto write8T4 = [&](uint8_t *dst8, uint8_t s0, uint8_t s1, uint8_t s2, uint8_t s3) noexcept {
                    dst8[0] = static_cast<uint8_t>((dst8[0] & keepMask) | ((s0 & 0x0Fu) << shift));
                    dst8[1] = static_cast<uint8_t>((dst8[1] & keepMask) | ((s1 & 0x0Fu) << shift));
                    dst8[2] = static_cast<uint8_t>((dst8[2] & keepMask) | ((s2 & 0x0Fu) << shift));
                    dst8[3] = static_cast<uint8_t>((dst8[3] & keepMask) | ((s3 & 0x0Fu) << shift));
                    dst8[4] = static_cast<uint8_t>((dst8[4] & keepMask) | ((s0 >> 4u) << shift));
                    dst8[5] = static_cast<uint8_t>((dst8[5] & keepMask) | ((s1 >> 4u) << shift));
                    dst8[6] = static_cast<uint8_t>((dst8[6] & keepMask) | ((s2 >> 4u) << shift));
                    dst8[7] = static_cast<uint8_t>((dst8[7] & keepMask) | ((s3 >> 4u) << shift));
                };
                write8T4(blk + b0 +  0u, src[ 0], src[ 4], src[ 8], src[12]);
                write8T4(blk + b0 + 16u, src[ 1], src[ 5], src[ 9], src[13]);
                write8T4(blk + b1 +  0u, src[ 2], src[ 6], src[10], src[14]);
                write8T4(blk + b1 + 16u, src[ 3], src[ 7], src[11], src[15]);
                offset += 16u;
                copied += 32u;
                curX   += 32u;
                if (curX >= endX) {
                    curX = dsax;
                    ++curY;
                    refreshRow();
                }
            } else {
                const uint8_t packed = data[offset++];
                writeOneT4(packed & 0x0Fu);
                if (copied < total)
                    writeOneT4(packed >> 4u);
            }
        }
        break;
    }
    case GS_PSM_T4HL:
    case GS_PSM_T4HH: {
        while (offset < sizeBytes && copied < total) {
            const uint8_t packed = data[offset++];
            const uint32_t a0 = WriteVramRaw(dpsm, dbp, dbw, curX, curY, packed & 0x0Fu);
            markPageBit(touched, a0);
            stepXY();
            if (copied < total) {
                const uint32_t a1 = WriteVramRaw(dpsm, dbp, dbw, curX, curY, (packed >> 4u) & 0x0Fu);
                markPageBit(touched, a1);
                stepXY();
            }
        }
        break;
    }
    default:
        break;
    }

    transferState.copiedPixels = copied;
    if (copied >= total) {
        transferState.direction = 3u;
        transferState.totalPixels = 0u;
    } else {
        transferState.x = curX;
        transferState.y = curY;
    }

    if (touched.blocks.overflow)
        addRsxProfCounter(kRsxProfSlotUpBlkOv, 1ull);
    const uint32_t newEpoch = CommitDirtyPages(touched.pages, isColorRtUpload, &touched.blocks,
                                                psmWriteChannelMask(dpsm));
    if (didBlockMajor && !touched.blocks.overflow) {
        if (blkHashMode == 0u)
            PopulateUploadedPageHashes<0u>(touched, newEpoch);
        else if (blkHashMode == 1u)
            PopulateUploadedPageHashes<1u>(touched, newEpoch);
        else
            PopulateUploadedPageHashes<2u>(touched, newEpoch);
        if (wholeUpload && dsax == 0u && dsay == 0u && transferState.direction == 3u) {
            (void)PropagateUploadToVramHashCache(
                dpsm, dbp, dbw, static_cast<uint16_t>(rrw), static_cast<uint16_t>(rrh), newEpoch);
        }
    }
    if (profCpuSyncLogs < 12u) {
        Impl::PageUploadMeta pm{dbp, static_cast<uint16_t>(dsax), static_cast<uint16_t>(dsay),
                                static_cast<uint16_t>(rrw), static_cast<uint16_t>(rrh),
                                static_cast<uint8_t>(dbw), dpsm, 0u, 0u};
        for (uint32_t w = 0u; w < kGsPageWords; ++w) {
            uint64_t m = touched.pages[w];
            while (m != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                pageUploadMeta[(w << 6u) + bit] = pm;
                m &= (m - 1ull);
            }
        }
    }
    return newEpoch;
}

void GSRsxBackend::Submit(const GSPrimitiveBatch &batch)
{
    const bool alreadyLocked = (t_lockedRsxBackend == this);
    ConditionalLock lk(m_impl->mutex, alreadyLocked);
    ScopedExclTimer profSub(g_rsxProfSubNs);
    if (batch.vertexCount == 0u)
        return;
    SubmitUnlocked(batch, alreadyLocked, g_gsDrawStateVersion);
}

void GSRsxBackend::SubmitUnlocked(const GSPrimitiveBatch &batch, bool alreadyLocked, uint32_t drawVer)
{
    Impl &im = *m_impl;

    // Ultra-fast per-primitive path when draw state, CPU uploads, CLUT, and tex ring are unchanged.
    if (alreadyLocked &&
        im.cachedSubmit.valid &&
        im.cachedSubmit.drawStateVer == drawVer &&
        im.cachedSubmit.cpuUploadEpoch == im.cpuUploadEpoch &&
        im.cachedSubmit.clutVersion == im.clutVersion &&
        im.cachedSubmit.texRingGen == im.dev.tex_ring_gen)
    {
        const CachedSubmitState &cs = im.cachedSubmit;
        if (cs.skipDraw) {
            ++im.stats.primitivesSubmitted;
            if (cs.scissorSkip)
                ++im.stats.scissorSkips;
            return;
        }
        if (im.hasBatch && im.batchBasePtr && !cs.isSelfRtt &&
            !cs.isSpuDirect && im.batchSliceIdx < RSX_VTX_RING_SLICES) {
            const uint8_t ptype = cs.primType;
            if ((ptype == GS_PRIM_TRIANGLE || ptype == GS_PRIM_TRISTRIP || ptype == GS_PRIM_TRIFAN) &&
                batch.vertexCount >= 3u &&
                im.batchVertCount + 3u <= im.batchCapVerts)
            {
                ++im.stats.primitivesSubmitted;
                RsxGsVertex *dst = im.batchBasePtr + im.batchVertCount;
                const GSVertex &v0 = batch.vertices[0];
                const GSVertex &v1 = batch.vertices[1];
                const GSVertex &v2 = batch.vertices[2];
                const GSVertex &c0 = cs.iip ? v0 : v2;
                const GSVertex &c1 = cs.iip ? v1 : v2;
                const float ofx = cs.ofx;
                const float ofy = cs.ofy;
                const float invMaxZ = cs.invMaxZ;

                auto emitFast = [&](RsxGsVertex &o, const GSVertex &v, const GSVertex &colSrc) noexcept {
                    o.x = v.x - ofx;
                    o.y = v.y - ofy;
                    o.z = normalizeDepthFast(static_cast<float>(v.z), invMaxZ);
                    if (cs.tme) {
                        if (cs.fst) {
                            o.u = static_cast<float>(v.u) * cs.uvScaleU;
                            o.v = static_cast<float>(v.v) * cs.uvScaleV;
                            o.q = 1.0f;
                        } else {
                            o.u = v.s * cs.stScaleU;
                            o.v = v.t * cs.stScaleV;
                            o.q = (std::fabs(v.q) > 1.0e-8f) ? v.q : 1.0f;
                        }
                    } else {
                        o.u = 0.0f;
                        o.v = 0.0f;
                        o.q = 1.0f;
                    }
                    o.r   = colSrc.r;
                    o.g   = colSrc.g;
                    o.b   = colSrc.b;
                    o.a   = colSrc.a;
                    o.fog = v.fog;
                    o.p0 = o.p1 = o.p2 = 0u;
                };
                emitFast(dst[0], v0, c0);
                emitFast(dst[1], v1, c1);
                emitFast(dst[2], v2, v2);
                if (((c0.a & c1.a & v2.a) & 0x80u) == 0u)
                    im.batchHasLowVtxAlpha = true;
                im.batchVertCount += 3u;
                im.batchVertsInsideScissor = false;
                ++im.stats.trianglesEmitted;
                return;
            }
            if (ptype == GS_PRIM_SPRITE &&
                batch.vertexCount >= 2u &&
                im.batchVertCount + 6u <= im.batchCapVerts)
            {
                ++im.stats.primitivesSubmitted;
                RsxGsVertex *dst = im.batchBasePtr + im.batchVertCount;
                const GSVertex &v0 = batch.vertices[0];
                const GSVertex &v1 = batch.vertices[1];
                const float x0 = v0.x - cs.ofx, y0 = v0.y - cs.ofy;
                const float x1 = v1.x - cs.ofx, y1 = v1.y - cs.ofy;
                const float z1 = normalizeDepthFast(static_cast<float>(v1.z), cs.invMaxZ);
                float u0 = 0.0f, tv0 = 0.0f, u1 = 0.0f, tv1 = 0.0f;
                if (cs.tme) {
                    if (cs.fst) {
                        u0  = static_cast<float>(v0.u) * cs.uvScaleU;
                        tv0 = static_cast<float>(v0.v) * cs.uvScaleV;
                        u1  = static_cast<float>(v1.u) * cs.uvScaleU;
                        tv1 = static_cast<float>(v1.v) * cs.uvScaleV;
                    } else {
                        const float q0 = (std::fabs(v0.q) > 1.0e-8f) ? v0.q : 1.0f;
                        const float q1 = (std::fabs(v1.q) > 1.0e-8f) ? v1.q : 1.0f;
                        u0  = (v0.s / q0) * cs.stScaleU;
                        tv0 = (v0.t / q0) * cs.stScaleV;
                        u1  = (v1.s / q1) * cs.stScaleU;
                        tv1 = (v1.t / q1) * cs.stScaleV;
                    }
                }
                const RsxGsVertex tl{ x0, y0, z1, 1.0f, u0, tv0, v1.r, v1.g, v1.b, v1.a, v1.fog, 0, 0, 0 };
                const RsxGsVertex tr{ x1, y0, z1, 1.0f, u1, tv0, v1.r, v1.g, v1.b, v1.a, v1.fog, 0, 0, 0 };
                const RsxGsVertex bl{ x0, y1, z1, 1.0f, u0, tv1, v1.r, v1.g, v1.b, v1.a, v1.fog, 0, 0, 0 };
                const RsxGsVertex br{ x1, y1, z1, 1.0f, u1, tv1, v1.r, v1.g, v1.b, v1.a, v1.fog, 0, 0, 0 };
                dst[0] = tl; dst[1] = tr; dst[2] = bl;
                dst[3] = tr; dst[4] = br; dst[5] = bl;
                if (v1.a < 0x80u)
                    im.batchHasLowVtxAlpha = true;
                im.batchVertCount += 6u;
                im.batchVertsInsideScissor = false;
                im.stats.trianglesEmitted += 2u;
                return;
            }
        }
    }

    if (!im.EnsureRsxInit())
        return;

    ++im.stats.primitivesSubmitted;

    const GSDrawState &state = batch.state;
    const GSContext   &ctx   = state.context;

    const uint32_t dstFbp = ctx.frame.fbp & 0x1FFu;
    const uint32_t dstFbw = std::max<uint32_t>(ctx.frame.fbw, 1u);
    const uint32_t dstZbp = ctx.zbuf.zbp & 0x1FFu;

    // Detect repeated opaque RTT->RTT copy (e.g. dst=480 <- tfbp=112 between Event.rel
    // heat-haze and dust/shockwave refraction particles) so we reuse ONE crisp snapshot
    // per opaque-scene generation across all overlapping translucent refraction waves!
    const bool openRefractBatch =
        im.lastRttCopyValid && im.hasBatch &&
        (im.batchKey.dstFbp == im.lastRttCopyKey.texFbp) &&
        im.batchKey.texIsRtt && (im.batchKey.texFbp == im.lastRttCopyKey.dstFbp);
    const bool refractWaveActive =
        im.lastRttCopyValid &&
        (openRefractBatch || im.lastRttCopyUsedByRefract || im.lastRttCopyKey.dstFbp == 480u);
    const bool candidateDeferredCopy =
        refractWaveActive &&
        (dstFbp == im.lastRttCopyKey.dstFbp) &&
        (dstZbp == im.lastRttCopyKey.dstZbp) &&
        state.prim.tme && !state.prim.abe &&
        ((ctx.tex0.tbp0 & 31u) == 0u) &&
        (((ctx.tex0.tbp0 >> 5u) & 0x1FFu) == im.lastRttCopyKey.texFbp);
    const bool candidateNextParticle =
        im.lastRttCopyValid && im.deferredCopyActive &&
        (dstFbp == im.lastRttCopyKey.texFbp) &&
        state.prim.tme && state.prim.abe &&
        (ctx.zbuf.zmask || im.lastRttCopyKey.dstFbp == 480u) &&
        ((ctx.tex0.tbp0 & 31u) == 0u) &&
        (((ctx.tex0.tbp0 >> 5u) & 0x1FFu) == im.lastRttCopyKey.dstFbp);

    if (im.deferredCopyActive && !candidateDeferredCopy && !candidateNextParticle) {
        if (im.profFrameState == 2 && im.hasBatch) {
            ++im.profSplitDst;
            im.profLastSplit = "refract";
        }
        im.FlushAllPending();
    }

    // Flush any queued batch before target switching or entering a self-target RTT pass.
    // Consecutive non-overlapping self-RTT strips on the same target are coalesced below!
    if (im.hasBatch && !candidateDeferredCopy) {
        const bool targetSwitch =
            (im.batchKey.dstFbp != dstFbp) || (im.batchKey.dstZbp != dstZbp);
        const bool samplingPendingTarget =
            state.prim.tme && ((ctx.tex0.tbp0 & 31u) == 0u) &&
            (((ctx.tex0.tbp0 >> 5u) & 0x1FFu) == im.batchKey.dstFbp);
        const bool enteringSelfRtt =
            samplingPendingTarget &&
            !(im.batchKey.texIsRtt && im.batchKey.texFbp == im.batchKey.dstFbp);
        if (targetSwitch || enteringSelfRtt) {
            if (im.profFrameState == 2) {
                if (targetSwitch) {
                    ++im.profSplitDst;
                    im.profLastSplit = "dst";
                } else {
                    ++im.profSplitTex;
                    im.profLastSplit = "selfRtt";
                }
            }
            im.FlushAllPending();
        }
    }

    ColorTarget *dstRt = im.GetOrCreateColorTarget(dstFbp, dstFbw, ctx.frame.psm);
    DepthTarget *dstZt = dstRt ? im.GetOrCreateDepthTarget(dstZbp, dstRt->width) : nullptr;
    if (!dstRt || !dstZt)
        return;

    const uint32_t rtW = dstRt->width;
    const uint32_t rtH = dstRt->height;

    // RSX Errata #6: Strictly clamp SCISSOR to [0, rtW] x [0, rtH] and skip if empty!
    const uint32_t rawX0 = ctx.scissor.x0;
    const uint32_t rawY0 = ctx.scissor.y0;
    const uint32_t rawX1 = static_cast<uint32_t>(ctx.scissor.x1) + 1u;
    const uint32_t rawY1 = static_cast<uint32_t>(ctx.scissor.y1) + 1u;
    const uint32_t scX0  = std::min<uint32_t>(rawX0, rtW);
    const uint32_t scY0  = std::min<uint32_t>(rawY0, rtH);
    const uint32_t scX1  = std::min<uint32_t>(rawX1, rtW);
    const uint32_t scY1  = std::min<uint32_t>(rawY1, rtH);
    if (scX0 >= scX1 || scY0 >= scY1) {
        ++im.stats.scissorSkips;
        CachedSubmitState &cs = im.cachedSubmit;
        cs.valid          = true;
        cs.skipDraw       = true;
        cs.scissorSkip    = true;
        cs.isSelfRtt      = false;
        cs.drawStateVer   = drawVer;
        cs.cpuUploadEpoch = im.cpuUploadEpoch;
        cs.clutVersion    = im.clutVersion;
        cs.texRingGen     = im.dev.tex_ring_gen;
        return;
    }

    im.ObserveTargetHeight(*dstRt, rawY1);

    // Build DrawBatchKey & VP constants.
    DrawBatchKey key{};
    key.dstFbp     = dstFbp;
    key.dstZbp     = dstZbp;
    key.rtW        = static_cast<uint16_t>(rtW);
    key.rtH        = static_cast<uint16_t>(rtH);
    key.textured   = state.prim.tme;
    key.linearFilt = key.textured ? state.linearFilter : false;
    key.abe        = state.prim.abe;

    const uint64_t testReg = ctx.test;
    key.ate    = (testReg & 0x1ull) != 0ull;
    key.atst   = static_cast<uint8_t>((testReg >> 1u) & 0x7u);
    key.aref   = static_cast<uint8_t>((testReg >> 4u) & 0xFFu);
    key.afail  = static_cast<uint8_t>((testReg >> 12u) & 0x3u);
    key.zte    = static_cast<uint8_t>((testReg >> 16u) & 0x1u);
    key.ztst   = static_cast<uint8_t>((testReg >> 17u) & 0x3u);
    key.zwrite = !ctx.zbuf.zmask;
    key.scX    = static_cast<uint16_t>(scX0);
    key.scY    = static_cast<uint16_t>(scY0);
    key.scW    = static_cast<uint16_t>(scX1 - scX0);
    key.scH    = static_cast<uint16_t>(scY1 - scY0);
    key.colorMask = mapColorMask(ctx.frame.fbmsk, ctx.frame.psm);
    key.alphaReg  = ctx.alpha;

    // Canonicalize don't-care hardware state before building DrawBatchKey & VP constants
    // to eliminate spurious batch splits!
    if (!key.ate || key.atst == 1u ||
        (key.atst == 5u && key.aref == 0u) ||
        (key.atst == 3u && key.aref == 255u)) {
        key.ate   = false;
        key.atst  = 1u;
        key.aref  = 0u;
        key.afail = 0u;
    } else if (key.atst == 0u) {
        key.aref  = 0u;
    }
    if (!key.abe) {
        key.alphaReg = 0ull;
    } else {
        const uint8_t blendC = static_cast<uint8_t>((key.alphaReg >> 4u) & 3u);
        key.alphaReg = (blendC >= 2u)
                           ? (key.alphaReg & 0x000000FF000000FFull)
                           : (key.alphaReg & 0xFFull);
    }
    if (key.zte == 0u)
        key.ztst = 1u;

    // Early out if alpha test ALWAYS fails and AFAIL=KEEP.
    if (key.ate && key.atst == 0u && key.afail == 0u) {
        CachedSubmitState &cs = im.cachedSubmit;
        cs.valid          = true;
        cs.skipDraw       = true;
        cs.scissorSkip    = false;
        cs.isSelfRtt      = false;
        cs.drawStateVer   = drawVer;
        cs.cpuUploadEpoch = im.cpuUploadEpoch;
        cs.clutVersion    = im.clutVersion;
        cs.texRingGen     = im.dev.tex_ring_gen;
        return;
    }

    // CPU->GPU upload coherency: if CPU uploaded directly into dstRt's VRAM pages
    // (e.g. IPU FMV frame or 2D logo before HUD/subtitle/fade draws), blit it into dstRt first!
    if (im.IsTargetCpuFresher(*dstRt)) {
        if (im.profFrameState == 2 && im.hasBatch) {
            ++im.profSplitOther;
            im.profLastSplit = "cpuSync";
        }
        im.FlushAllPending();
        im.SyncCpuVramToColorTarget(*dstRt, *dstZt);
    }

    uint16_t texW = 1u;
    uint16_t texH = 1u;
    float uvNormW  = 1.0f;
    float uvNormH  = 1.0f;
    float stScaleU = 1.0f;
    float stScaleV = 1.0f;
    const ColorTarget *srcRtPtr = nullptr;
    bool texAlphaOpaque = false;

    if (key.textured) {
        const uint32_t wFromReg = 1u << std::min<uint8_t>(ctx.tex0.tw, 10u);
        const uint32_t hFromReg = 1u << std::min<uint8_t>(ctx.tex0.th, 10u);
        texW = static_cast<uint16_t>(std::clamp<uint32_t>(
            state.textureWidth > 0u ? state.textureWidth : wFromReg, 1u, 1024u));
        texH = static_cast<uint16_t>(std::clamp<uint32_t>(
            state.textureHeight > 0u ? state.textureHeight : hFromReg, 1u, 1024u));

        const uint64_t clampReg0 = ctx.clamp;
        const uint8_t  wms0      = static_cast<uint8_t>(clampReg0 & 0x3u);
        const uint8_t  wmt0      = static_cast<uint8_t>((clampReg0 >> 2u) & 0x3u);

        // Render-To-Texture (RTT) aliasing check BEFORE CPU VRAM ResolveTexture!
        // Supports both color RTTs (CT32/CT24/CT16) AND GPU-to-GPU T8H paletted RTTs (DoF Z-slices & LUT).
        bool rttHit = false;
        const bool isT8hRttCand =
            (ctx.tex0.psm == GS_PSM_T8H) && (im.clutAtlasVram != nullptr) &&
            !(key.linearFilt && (wms0 == 3u || wmt0 == 3u));
        if ((ctx.tex0.tbp0 & 31u) == 0u && (isColorPsm(ctx.tex0.psm) || isT8hRttCand)) {
            const uint32_t texFbp = (ctx.tex0.tbp0 >> 5u) & 0x1FFu;
            if (ColorTarget *srcRt = im.FindColorTarget(texFbp)) {
                if (srcRt->hasGpuContent && !im.IsTargetCpuFresher(*srcRt)) {
                    rttHit         = true;
                    srcRtPtr       = srcRt;
                    ++im.stats.rttHits;
                    key.texIsRtt   = true;
                    key.texFbp     = texFbp;
                    key.texPsm     = ctx.tex0.psm;
                    key.texOffset  = srcRt->rsxOffset;
                    key.texPitch   = srcRt->pitch;
                    key.texW       = static_cast<uint16_t>(srcRt->width);
                    key.texH       = static_cast<uint16_t>(srcRt->height);
                    if (ctx.tex0.psm == GS_PSM_T8H) {
                        const uint32_t clutTexa = (ctx.tex0.cpsm != GS_PSM_CT32)
                            ? (static_cast<uint32_t>(state.texa.ta0) |
                               (static_cast<uint32_t>(state.texa.ta1) << 8u) |
                               (state.texa.aem ? (1u << 16u) : 0u))
                            : 0u;
                        auto &cp = im.GetOrBuildClutPalette(ctx.tex0, state.texa, clutTexa);
                        const bool canAlgebraicSelfT8h =
                            (texFbp == key.dstFbp) &&
                            (key.colorMask == GCM_COLOR_MASK_A) &&
                            !key.abe &&
                            (!key.ate || key.atst == 1u) &&
                            ((ctx.tex0.tfx & 3u) == 1u) &&
                            (ctx.tex0.tcc != 0u) &&
                            !state.prim.fge;
                        if (canAlgebraicSelfT8h && cp.alphaOp != 0u) {
                            key.textured        = false;
                            key.texIsRtt        = false;
                            key.texIsB8         = false;
                            key.texFbp          = 0u;
                            key.texOffset       = 0u;
                            key.texPitch        = 0u;
                            key.texW            = 0u;
                            key.texH            = 0u;
                            key.clutRow         = 0u;
                            key.rttOpaqueA      = false;
                            key.t8hSelfAlphaOp  = cp.alphaOp;
                            key.t8hSelfAlphaArg = cp.alphaArg;
                            texAlphaOpaque      = true;
                            static uint32_t s_t8hFastLog = 0u;
                            if (s_t8hFastLog < 8u) {
                                ++s_t8hFastLog;
                                godhand::ps3::ttyLog("[RSX-T8H-FAST #%u] fbp=%u op=%u arg=0x%02x (ZERO selfSnap!)",
                                                     s_t8hFastLog, texFbp,
                                                     static_cast<unsigned>(cp.alphaOp),
                                                     static_cast<unsigned>(cp.alphaArg));
                            }
                        } else {
                            key.texIsB8    = true;
                            key.clutRow    = im.EnsureClutInAtlas(cp);
                            key.rttOpaqueA = false;
                            texAlphaOpaque = (cp.minAlpha >= 0x80u);
                        }
                    } else {
                        key.texIsB8    = false;
                        key.clutRow    = 0u;
                        key.rttOpaqueA = (ctx.tex0.psm == GS_PSM_CT24 || srcRt->psm == GS_PSM_CT24);
                        texAlphaOpaque = key.rttOpaqueA && !state.texa.aem && state.texa.ta0 >= 0x80u;
                    }
                    uvNormW        = static_cast<float>(srcRt->width);
                    uvNormH        = static_cast<float>(srcRt->height);
                    stScaleU       = static_cast<float>(texW) / uvNormW;
                    stScaleV       = static_cast<float>(texH) / uvNormH;
                }
            }
        }

        if (!rttHit) {
            const bool wantB8 = im.enableB8Pal && (im.clutAtlasVram != nullptr) &&
                                (ctx.tex0.psm == GS_PSM_T8 ||
                                 ctx.tex0.psm == GS_PSM_T8H ||
                                 ctx.tex0.psm == GS_PSM_T4) &&
                                !(key.linearFilt && (wms0 == 3u || wmt0 == 3u));
            uint16_t clutRow = 0u;
            const TexCacheEntry *tex = im.ResolveTexture(state, texW, texH, wantB8, &clutRow, &texAlphaOpaque);
            if (!tex)
                return;
            key.texIsRtt   = false;
            key.texIsB8    = wantB8;
            key.clutRow    = wantB8 ? clutRow : 0u;
            key.texFbp     = 0u;
            key.texPsm     = ctx.tex0.psm;
            key.texOffset  = tex->rsxOffset;
            key.texPitch   = tex->pitch;
            key.texW       = texW;
            key.texH       = texH;
            key.rttOpaqueA = false;
            uvNormW        = static_cast<float>(texW);
            uvNormH        = static_cast<float>(texH);
            stScaleU       = 1.0f;
            stScaleV       = 1.0f;
        }
    }
    key.texAllOpaque = (!key.textured || ctx.tex0.tcc == 0u) ? true : texAlphaOpaque;

    // VP Constant c[0]: screen-space -> NDC for the CURRENT bound color target dimensions.
    const float invW = 2.0f / static_cast<float>(rtW);
    const float invH = 2.0f / static_cast<float>(rtH);
    key.vp.vpScaleOff[0] =  invW;
    key.vp.vpScaleOff[1] = -invH;
    key.vp.vpScaleOff[2] = -1.0f + im.cfg.halfPixelOffsetX * invW;
    key.vp.vpScaleOff[3] =  1.0f - im.cfg.halfPixelOffsetY * invH;

    // VP Constants c[1..2]: ZZogl 2-MAD ps2CalcShade (collapses all 8 TFX x TCC modes).
    // For untextured draws, untexFp ignores oC0 (shadeMul) and oC1 (shadeAdd.xy),
    // using ONLY shadeAdd.z (alphaScale) -> canonicalize unused lanes!
    const RsxBlendConfig bc = mapGsBlend(key.abe, key.alphaReg);
    const float effAlphaScale =
        isOpaquePass1Blend(key.abe, key.alphaReg, key.ate, key.atst, key.aref) ? 1.0f : bc.alphaScale;
    if (key.textured) {
        constexpr float kMod2 = 255.0f / 128.0f;
        const uint8_t tfx = ctx.tex0.tfx & 3u;
        const bool    tcc = (ctx.tex0.tcc != 0u);
        float mulRgb = 0.0f, mulA = 0.0f, biasRgb = 0.0f, biasA = 0.0f;
        float addRgb = 0.0f, addA = 0.0f;
        switch (tfx) {
        case 0: // MODULATE
            mulRgb = kMod2;
            mulA   = tcc ? kMod2 : 0.0f;
            addA   = tcc ? 0.0f  : 1.0f;
            break;
        case 1: // DECAL
            biasRgb = 1.0f;
            biasA   = tcc ? 1.0f : 0.0f;
            addA    = tcc ? 0.0f : 1.0f;
            break;
        case 2: // HIGHLIGHT
            mulRgb = kMod2;
            biasA  = tcc ? 1.0f : 0.0f;
            addRgb = 1.0f;
            addA   = 1.0f;
            break;
        case 3: // HIGHLIGHT2
        default:
            mulRgb = kMod2;
            biasA  = tcc ? 1.0f : 0.0f;
            addRgb = 1.0f;
            addA   = tcc ? 0.0f : 1.0f;
            break;
        }
        if (key.rttOpaqueA) {
            // PSMCT24 RTT supplies t.a == 1.0 via REMAP_TYPE_ONE; apply exact PS2 TEXA.TA0 in VP!
            const float ta0Scale = static_cast<float>(state.texa.ta0) * (1.0f / 255.0f);
            mulA  *= ta0Scale;
            biasA *= ta0Scale;
        }
        key.vp.shadeMul[0] = mulRgb;
        key.vp.shadeMul[1] = mulA;
        key.vp.shadeMul[2] = biasRgb;
        key.vp.shadeMul[3] = biasA;
        key.vp.shadeAdd[0] = addRgb;
        key.vp.shadeAdd[1] = addA;
        key.vp.shadeAdd[2] = effAlphaScale;
        key.vp.shadeAdd[3] = 1.0f;
    } else {
        key.vp.shadeMul[0] = 1.0f;
        key.vp.shadeMul[1] = 1.0f;
        key.vp.shadeMul[2] = 1.0f;
        key.vp.shadeMul[3] = 1.0f;
        key.vp.shadeAdd[0] = 0.0f;
        key.vp.shadeAdd[1] = 0.0f;
        key.vp.shadeAdd[2] = effAlphaScale;
        key.vp.shadeAdd[3] = 1.0f;
    }
    key.vp.vtxXform[0] = 0.0f;
    key.vp.vtxXform[1] = 0.0f;
    key.vp.vtxXform[2] = 1.0f;
    key.vp.vtxXform[3] = 1.0f;

    // VP Constant c[3]: branchless pre-blend clip() alpha test.
    encodeAlphaTestParams(key.ate, key.atst, key.aref, key.vp.alphaTest);

    // VP Constants c[4], c[6], c[7]: UV wrap / REGION_CLAMP / REGION_REPEAT.
    key.vp.texClamp[0] = -1.0e5f;
    key.vp.texClamp[1] = -1.0e5f;
    key.vp.texClamp[2] =  1.0e5f;
    key.vp.texClamp[3] =  1.0e5f;
    key.vp.repScale[0] = 1.0f; key.vp.repScale[1] = 1.0f;
    key.vp.repScale[2] = 1.0f; key.vp.repScale[3] = 1.0f;
    key.vp.repOff[0]   = 0.0f; key.vp.repOff[1]   = 0.0f;
    key.vp.repOff[2]   = 0.0f; key.vp.repOff[3]   = 0.0f;

    if (key.textured) {
        const uint64_t clampReg = ctx.clamp;
        const uint8_t  wms      = static_cast<uint8_t>(clampReg & 0x3u);
        const uint8_t  wmt      = static_cast<uint8_t>((clampReg >> 2u) & 0x3u);
        const uint16_t minU     = static_cast<uint16_t>((clampReg >> 4u) & 0x3FFu);
        const uint16_t maxU     = static_cast<uint16_t>((clampReg >> 14u) & 0x3FFu);
        const uint16_t minV     = static_cast<uint16_t>((clampReg >> 24u) & 0x3FFu);
        const uint16_t maxV     = static_cast<uint16_t>((clampReg >> 34u) & 0x3FFu);

        // Canonicalize effective RSX hardware wrap mode: 0 = REPEAT, 1 = CLAMP_TO_EDGE.
        key.wrapS = (wms == 0u && !key.texIsRtt && isPowerOfTwo(key.texW)) ? 0u : 1u;
        key.wrapT = (wmt == 0u && !key.texIsRtt && isPowerOfTwo(key.texH)) ? 0u : 1u;

        if (wms == 2u) { // REGION_CLAMP U
            key.vp.texClamp[0] = (static_cast<float>(minU) + 0.5f) / uvNormW;
            key.vp.texClamp[2] = (static_cast<float>(maxU) + 0.5f) / uvNormW;
        } else if (wms == 3u) { // REGION_REPEAT U: (u & minU) | maxU
            const float span = static_cast<float>(minU + 1u) / uvNormW;
            key.vp.repScale[0] = (span > 0.0f) ? (1.0f / span) : 1.0f;
            key.vp.repScale[2] = span;
            key.vp.repOff[0]   = static_cast<float>(maxU) / uvNormW;
            key.vp.repOff[2]   = 1.0f;
        } else if (key.texIsRtt && srcRtPtr) {
            // Exact PS2 GS CLAMP bounds for sub-RT textures (e.g. 256x256 DoF inside 512x512 RT_320):
            // prevents linear blur taps from bleeding into unused black border texels!
            const uint32_t clampW = std::min<uint32_t>(texW, srcRtPtr->width);
            if (clampW < srcRtPtr->width || wms == 1u) {
                key.vp.texClamp[0] = 0.5f / uvNormW;
                key.vp.texClamp[2] = (static_cast<float>(clampW) - 0.5f) / uvNormW;
            }
        }
        if (wmt == 2u) { // REGION_CLAMP V
            key.vp.texClamp[1] = (static_cast<float>(minV) + 0.5f) / uvNormH;
            key.vp.texClamp[3] = (static_cast<float>(maxV) + 0.5f) / uvNormH;
        } else if (wmt == 3u) { // REGION_REPEAT V: (v & minV) | maxV
            const float span = static_cast<float>(minV + 1u) / uvNormH;
            key.vp.repScale[1] = (span > 0.0f) ? (1.0f / span) : 1.0f;
            key.vp.repScale[3] = span;
            key.vp.repOff[1]   = static_cast<float>(maxV) / uvNormH;
            key.vp.repOff[3]   = 1.0f;
        } else if (key.texIsRtt && srcRtPtr) {
            const uint32_t effRtH = (srcRtPtr->maskHeight > 0u)
                                        ? std::min<uint32_t>(srcRtPtr->maskHeight, srcRtPtr->height)
                                        : srcRtPtr->height;
            const uint32_t clampH = std::min<uint32_t>(texH, effRtH);
            if (clampH < srcRtPtr->height || wmt == 1u) {
                key.vp.texClamp[1] = 0.5f / uvNormH;
                key.vp.texClamp[3] = (static_cast<float>(clampH) - 0.5f) / uvNormH;
            }
        }
        if (key.texIsB8 && key.linearFilt) {
            // gs_tex_pal_lin.fcg uses TEXCOORD6 (repScale) as iTexDim = (texW, texH, 1/texW, 1/texH).
            key.vp.repScale[0] = uvNormW;
            key.vp.repScale[1] = uvNormH;
            key.vp.repScale[2] = 1.0f / uvNormW;
            key.vp.repScale[3] = 1.0f / uvNormH;
        }
    } else {
        key.wrapS = 1u;
        key.wrapT = 1u;
    }

    // VP Constant c[5]: Fog color & FGE enable (zero RGB when FGE=0 to avoid false splits!).
    if (state.prim.fge) {
        key.vp.fogParams[0] = static_cast<float>(state.fogR) / 255.0f;
        key.vp.fogParams[1] = static_cast<float>(state.fogG) / 255.0f;
        key.vp.fogParams[2] = static_cast<float>(state.fogB) / 255.0f;
        key.vp.fogParams[3] = 1.0f;
    } else {
        key.vp.fogParams[0] = 0.0f;
        key.vp.fogParams[1] = 0.0f;
        key.vp.fogParams[2] = 0.0f;
        key.vp.fogParams[3] = 0.0f;
    }

    // Expand primitive vertices into 32-byte RsxGsVertex triangles.
    const float ofx      = static_cast<float>(ctx.xyoffset.ofx) / 16.0f;
    const float ofy      = static_cast<float>(ctx.xyoffset.ofy) / 16.0f;
    const float invMaxZ  = depthInvMaxZ(ctx.zbuf.psm);
    const float uvScaleU = 0.0625f / uvNormW;
    const float uvScaleV = 0.0625f / uvNormH;

    auto makeVert = [&](const GSVertex &v, const GSVertex &colSrc) -> RsxGsVertex {
        RsxGsVertex o{};
        o.x = v.x - ofx;
        o.y = v.y - ofy;
        o.z = normalizeDepthFast(static_cast<float>(v.z), invMaxZ);
        if (state.prim.tme) {
            if (state.prim.fst) {
                o.u = static_cast<float>(v.u) * uvScaleU;
                o.v = static_cast<float>(v.v) * uvScaleV;
                o.q = 1.0f;
            } else {
                o.u = v.s * stScaleU;
                o.v = v.t * stScaleV;
                o.q = (std::fabs(v.q) > 1.0e-8f) ? v.q : 1.0f;
            }
        } else {
            o.u = 0.0f;
            o.v = 0.0f;
            o.q = 1.0f;
        }
        o.r   = colSrc.r;
        o.g   = colSrc.g;
        o.b   = colSrc.b;
        o.a   = colSrc.a;
        o.fog = v.fog;
        o.p0 = o.p1 = o.p2 = 0u;
        return o;
    };

    RsxGsVertex primVerts[6]{};
    uint32_t primCount = 0u;

    switch (state.prim.type) {
    case GS_PRIM_POINT: {
        const GSVertex &v0 = batch.vertices[0];
        RsxGsVertex tl = makeVert(v0, v0);
        RsxGsVertex tr = tl; tr.x += 1.0f;
        RsxGsVertex bl = tl; bl.y += 1.0f;
        RsxGsVertex br = tl; br.x += 1.0f; br.y += 1.0f;
        primVerts[0] = tl; primVerts[1] = tr; primVerts[2] = bl;
        primVerts[3] = tr; primVerts[4] = br; primVerts[5] = bl;
        primCount = 6u;
        break;
    }
    case GS_PRIM_LINE:
    case GS_PRIM_LINESTRIP: {
        if (batch.vertexCount < 2u)
            return;
        const GSVertex &v0 = batch.vertices[0];
        const GSVertex &v1 = batch.vertices[1];
        const GSVertex &c0 = state.prim.iip ? v0 : v1;
        RsxGsVertex a = makeVert(v0, c0);
        RsxGsVertex b = makeVert(v1, v1);
        float dx = b.x - a.x;
        float dy = b.y - a.y;
        float len = std::sqrt(dx * dx + dy * dy);
        float nx = 0.0f, ny = 0.5f;
        if (len > 1.0e-4f) {
            nx = -dy * (0.5f / len);
            ny =  dx * (0.5f / len);
        }
        RsxGsVertex a0 = a; a0.x -= nx; a0.y -= ny;
        RsxGsVertex a1 = a; a1.x += nx; a1.y += ny;
        RsxGsVertex b0 = b; b0.x -= nx; b0.y -= ny;
        RsxGsVertex b1 = b; b1.x += nx; b1.y += ny;
        primVerts[0] = a0; primVerts[1] = b0; primVerts[2] = a1;
        primVerts[3] = b0; primVerts[4] = b1; primVerts[5] = a1;
        primCount = 6u;
        break;
    }
    case GS_PRIM_TRIANGLE:
    case GS_PRIM_TRISTRIP:
    case GS_PRIM_TRIFAN: {
        if (batch.vertexCount < 3u)
            return;
        const GSVertex &v0 = batch.vertices[0];
        const GSVertex &v1 = batch.vertices[1];
        const GSVertex &v2 = batch.vertices[2];
        const GSVertex &c0 = state.prim.iip ? v0 : v2;
        const GSVertex &c1 = state.prim.iip ? v1 : v2;
        primVerts[0] = makeVert(v0, c0);
        primVerts[1] = makeVert(v1, c1);
        primVerts[2] = makeVert(v2, v2);
        primCount = 3u;
        break;
    }
    case GS_PRIM_SPRITE: {
        if (batch.vertexCount < 2u)
            return;
        const GSVertex &v0 = batch.vertices[0];
        const GSVertex &v1 = batch.vertices[1];
        const float x0 = v0.x - ofx, y0 = v0.y - ofy;
        const float x1 = v1.x - ofx, y1 = v1.y - ofy;
        const float z1 = normalizeDepthFast(static_cast<float>(v1.z), invMaxZ);
        float u0 = 0.0f, tv0 = 0.0f, u1 = 0.0f, tv1 = 0.0f;
        if (state.prim.tme) {
            if (state.prim.fst) {
                u0  = static_cast<float>(v0.u) * uvScaleU;
                tv0 = static_cast<float>(v0.v) * uvScaleV;
                u1  = static_cast<float>(v1.u) * uvScaleU;
                tv1 = static_cast<float>(v1.v) * uvScaleV;
            } else {
                const float q0 = (std::fabs(v0.q) > 1.0e-8f) ? v0.q : 1.0f;
                const float q1 = (std::fabs(v1.q) > 1.0e-8f) ? v1.q : 1.0f;
                u0  = (v0.s / q0) * stScaleU;
                tv0 = (v0.t / q0) * stScaleV;
                u1  = (v1.s / q1) * stScaleU;
                tv1 = (v1.t / q1) * stScaleV;
            }
        }
        // PS2 GS spec: sprites use v1's RGBA, Z, and FOG across all 4 corners.
        RsxGsVertex tl{ x0, y0, z1, 1.0f, u0, tv0, v1.r, v1.g, v1.b, v1.a, v1.fog, 0, 0, 0 };
        RsxGsVertex tr{ x1, y0, z1, 1.0f, u1, tv0, v1.r, v1.g, v1.b, v1.a, v1.fog, 0, 0, 0 };
        RsxGsVertex bl{ x0, y1, z1, 1.0f, u0, tv1, v1.r, v1.g, v1.b, v1.a, v1.fog, 0, 0, 0 };
        RsxGsVertex br{ x1, y1, z1, 1.0f, u1, tv1, v1.r, v1.g, v1.b, v1.a, v1.fog, 0, 0, 0 };
        primVerts[0] = tl; primVerts[1] = tr; primVerts[2] = bl;
        primVerts[3] = tr; primVerts[4] = br; primVerts[5] = bl;
        primCount = 6u;
        break;
    }
    default:
        return;
    }

    if (key.t8hSelfAlphaOp != 0u) {
        for (uint32_t i = 0u; i < primCount; ++i)
            primVerts[i].a = key.t8hSelfAlphaArg;
    }

    // Compute primitive bounding box for self-RTT overlap, refraction coalescing & scissor-containment.
    const bool isSelfRtt = (key.texIsRtt && key.texFbp == key.dstFbp);
    float pMinX = primVerts[0].x, pMaxX = primVerts[0].x;
    float pMinY = primVerts[0].y, pMaxY = primVerts[0].y;
    for (uint32_t i = 1u; i < primCount; ++i) {
        if (primVerts[i].x < pMinX) pMinX = primVerts[i].x;
        if (primVerts[i].x > pMaxX) pMaxX = primVerts[i].x;
        if (primVerts[i].y < pMinY) pMinY = primVerts[i].y;
        if (primVerts[i].y > pMaxY) pMaxY = primVerts[i].y;
    }

    // Deferred exact disjoint-particle refraction-copy handling:
    // 1) If this draw is accumulating an identical opaque copy into lastRttCopyKey.dstFbp
    //    while a refraction batch on lastRttCopyKey.texFbp is open, hold it without flushing!
    if (candidateDeferredCopy) {
        if (key == im.lastRttCopyKey &&
            im.deferredCopyVertCount + primCount <= im.lastRttCopyVertCount &&
            std::memcmp(&im.lastRttCopyVerts[im.deferredCopyVertCount],
                        primVerts, static_cast<size_t>(primCount) * sizeof(RsxGsVertex)) == 0) {
            if (!im.deferredCopyActive) {
                im.deferredCopyActive    = true;
                im.deferredCopyKey       = key;
                im.deferredCopyVertCount = 0u;
            }
            for (uint32_t i = 0u; i < primCount; ++i)
                im.deferredCopyVerts[im.deferredCopyVertCount + i] = primVerts[i];
            im.deferredCopyVertCount += primCount;
            im.cachedSubmit.valid     = false;
            return;
        }
        // Did not match the exact repeated copy -> flush pending batch & copy cleanly now!
        if (im.profFrameState == 2 && im.hasBatch) {
            ++im.profSplitDst;
            im.profLastSplit = "refract";
        }
        im.FlushAllPending();
        im.lastRttCopyValid = false;
        im.lastRttCopyUsedByRefract = false;
        im.refractRectCount = 0u;
    }

    // 2) If a next translucent refraction particle arrives while an identical repeat copy
    //    (e.g. RT_112 -> RT_480) is deferred and no opaque geometry has modified RT_112,
    //    unconditionally cancel the redundant copy so overlapping ripples share ONE crisp snapshot!
    bool startedNewRefractParticle = false;
    if (im.deferredCopyActive) {
        const bool canSkipCopy =
            candidateNextParticle &&
            (im.deferredCopyVertCount == im.lastRttCopyVertCount);
        if (canSkipCopy) {
            im.deferredCopyActive       = false;
            im.deferredCopyVertCount    = 0u;
            im.lastRttCopyUsedByRefract = true;
            startedNewRefractParticle   = true;
            if (im.profFrameState == 2)
                ++im.profCopySkipped;
        } else {
            if (im.profFrameState == 2 && im.hasBatch) {
                ++im.profSplitDst;
                im.profLastSplit = "refract";
            }
            im.FlushAllPending();
        }
    }

    const bool primInsideScissor =
        (pMinX >= static_cast<float>(key.scX) - 0.01f) &&
        (pMaxX <= static_cast<float>(key.scX + key.scW) + 0.01f) &&
        (pMinY >= static_cast<float>(key.scY) - 0.01f) &&
        (pMaxY <= static_cast<float>(key.scY + key.scH) + 0.01f);

    // Scissor-strip coalescing for PS2 GS page-cache column blits (God Hand DoF/bloom/glare/copies):
    // 1) Identical full-screen sprite submitted repeatedly with adjacent scissor columns/rows ->
    //    extend the queued batch's scissor rect in-place (collapses 8-16 draws & 8-16 self-RTT
    //    scratchRt blits into ONE single draw + ONE snapshot!).
    // 2) Geometry strictly contained inside its own scissor rect -> merge into union scissor rect.
    bool mergedScissorUnion = false;
    // A full match and a scissor-only split share the expensive VP comparison.
    const bool sameState = im.hasBatch && im.batchKey.equalExceptScissor(key);
    const bool sameKey = sameState && im.batchKey.sameScissor(key);
    if (sameState && !sameKey) {
        if (state.prim.type == GS_PRIM_SPRITE &&
            primCount == 6u &&
            im.batchVertCount == 6u &&
            im.batchBasePtr != nullptr &&
            std::memcmp(im.batchBasePtr, primVerts, 6u * sizeof(RsxGsVertex)) == 0) {
            bool mergedIdentical = false;
            if (key.scY == im.batchKey.scY && key.scH == im.batchKey.scH) {
                if (key.scX == static_cast<uint32_t>(im.batchKey.scX) + im.batchKey.scW) {
                    im.batchKey.scW = static_cast<uint16_t>(im.batchKey.scW + key.scW);
                    mergedIdentical = true;
                } else if (static_cast<uint32_t>(key.scX) + key.scW == im.batchKey.scX) {
                    im.batchKey.scX = key.scX;
                    im.batchKey.scW = static_cast<uint16_t>(im.batchKey.scW + key.scW);
                    mergedIdentical = true;
                }
            } else if (key.scX == im.batchKey.scX && key.scW == im.batchKey.scW) {
                if (key.scY == static_cast<uint32_t>(im.batchKey.scY) + im.batchKey.scH) {
                    im.batchKey.scH = static_cast<uint16_t>(im.batchKey.scH + key.scH);
                    mergedIdentical = true;
                } else if (static_cast<uint32_t>(key.scY) + key.scH == im.batchKey.scY) {
                    im.batchKey.scY = key.scY;
                    im.batchKey.scH = static_cast<uint16_t>(im.batchKey.scH + key.scH);
                    mergedIdentical = true;
                }
            }
            if (mergedIdentical) {
                im.batchVertsInsideScissor = false;
                if (im.profFrameState == 2)
                    ++im.profScMerged;
                return;
            }
        }
        if (im.batchVertsInsideScissor && primInsideScissor &&
            im.batchSliceIdx < RSX_VTX_RING_SLICES &&
            (im.batchVertCount + primCount <= im.batchCapVerts)) {
            const bool selfOverlap = isSelfRtt && im.selfRttActive &&
                (pMinX < im.selfRttMaxX - 0.5f) &&
                (pMaxX > im.selfRttMinX + 0.5f) &&
                (pMinY < im.selfRttMaxY - 0.5f) &&
                (pMaxY > im.selfRttMinY + 0.5f);
            if (!selfOverlap) {
                const uint16_t uX0 = std::min<uint16_t>(im.batchKey.scX, key.scX);
                const uint16_t uY0 = std::min<uint16_t>(im.batchKey.scY, key.scY);
                const uint16_t uX1 = std::max<uint16_t>(
                    static_cast<uint16_t>(im.batchKey.scX + im.batchKey.scW),
                    static_cast<uint16_t>(key.scX + key.scW));
                const uint16_t uY1 = std::max<uint16_t>(
                    static_cast<uint16_t>(im.batchKey.scY + im.batchKey.scH),
                    static_cast<uint16_t>(key.scY + key.scH));
                im.batchKey.scX = uX0;
                im.batchKey.scY = uY0;
                im.batchKey.scW = static_cast<uint16_t>(uX1 - uX0);
                im.batchKey.scH = static_cast<uint16_t>(uY1 - uY0);
                mergedScissorUnion = true;
                if (im.profFrameState == 2)
                    ++im.profScMerged;
            }
        }
    }

    bool mustFlush = false;
    if (im.hasBatch && !mergedScissorUnion) {
        if (im.batchSliceIdx >= RSX_VTX_RING_SLICES) {
            mustFlush = true;
        } else if (!sameKey) {
            mustFlush = true;
            if (im.profFrameState == 2) {
                const DrawBatchKey &a = im.batchKey;
                if (a.dstFbp != key.dstFbp || a.dstZbp != key.dstZbp) { ++im.profSplitDst; im.profLastSplit = "dst"; }
                else if (a.textured != key.textured || a.texIsRtt != key.texIsRtt ||
                         a.texIsB8 != key.texIsB8 || a.clutRow != key.clutRow ||
                         a.texFbp != key.texFbp || a.texOffset != key.texOffset ||
                         a.texW != key.texW || a.texH != key.texH ||
                         a.linearFilt != key.linearFilt || a.wrapS != key.wrapS || a.wrapT != key.wrapT) {
                    ++im.profSplitTex; im.profLastSplit = "tex";
                } else if (a.scX != key.scX || a.scY != key.scY || a.scW != key.scW || a.scH != key.scH) {
                    ++im.profSplitSc; im.profLastSplit = "sc";
                } else if (a.abe != key.abe || a.alphaReg != key.alphaReg) {
                    ++im.profSplitBlend; im.profLastSplit = "blend";
                } else if (a.zte != key.zte || a.ztst != key.ztst || a.zwrite != key.zwrite) {
                    ++im.profSplitDepth; im.profLastSplit = "depth";
                } else if (a.colorMask != key.colorMask) {
                    ++im.profSplitMask; im.profLastSplit = "cmask";
                } else if (std::memcmp(&a.vp, &key.vp, sizeof(a.vp)) != 0) {
                    ++im.profSplitVp; im.profLastSplit = "vp";
                } else {
                    ++im.profSplitOther; im.profLastSplit = "other";
                }
            }
        } else if (im.batchVertCount + primCount > im.batchCapVerts) {
            mustFlush = true;
            if (im.profFrameState == 2) { ++im.profSplitVtx; im.profLastSplit = "vtx"; }
        } else if (isSelfRtt && im.selfRttActive) {
            const bool overlaps =
                (pMinX < im.selfRttMaxX - 0.5f) &&
                (pMaxX > im.selfRttMinX + 0.5f) &&
                (pMinY < im.selfRttMaxY - 0.5f) &&
                (pMaxY > im.selfRttMinY + 0.5f);
            if (overlaps) {
                mustFlush = true;
                if (im.profFrameState == 2) { ++im.profSplitSelfOv; im.profLastSplit = "selfOv"; }
            }
        }
    }

    if (mustFlush)
        im.FlushBatch();

    if (!im.hasBatch) {
        if (!im.BeginBatchInVtxRing(primCount))
            return;
        im.batchKey                = key;
        im.hasBatch                = true;
        im.batchVertsInsideScissor = primInsideScissor;
        if (im.profFrameState == 2) {
            im.profCurMeta.dstPsm   = ctx.frame.psm;
            im.profCurMeta.primType = static_cast<uint8_t>(state.prim.type);
            im.profCurMeta.tfx      = ctx.tex0.tfx & 3u;
            im.profCurMeta.tcc      = ctx.tex0.tcc ? 1u : 0u;
            im.profCurMeta.ta0      = state.texa.ta0;
            im.profCurMeta.aem      = state.texa.aem ? 1u : 0u;
            im.profCurMeta.date     = static_cast<uint8_t>((ctx.test >> 14u) & 1u);
            im.profCurMeta.datm     = static_cast<uint8_t>((ctx.test >> 15u) & 1u);
            im.profCurMeta.fba      = static_cast<uint8_t>(ctx.fba & 1u);
            im.profCurMeta.pabe     = state.pabe ? 1u : 0u;
            im.profCurMeta.colclamp = static_cast<uint8_t>(state.colclamp & 1u);
            im.profCurMeta.fge      = state.prim.fge ? 1u : 0u;
            im.profCurMeta.fbmsk    = ctx.frame.fbmsk;
            im.profCurMeta.rawTest  = ctx.test;
            im.profCurMeta.rawAlpha = ctx.alpha;
            im.profCurMeta.rawClamp = ctx.clamp;
        }
        if (isSelfRtt) {
            im.selfRttActive = true;
            im.selfRttMinX   = pMinX;
            im.selfRttMaxX   = pMaxX;
            im.selfRttMinY   = pMinY;
            im.selfRttMaxY   = pMaxY;
        }
    } else {
        if (!primInsideScissor)
            im.batchVertsInsideScissor = false;
        if (isSelfRtt) {
            if (!im.selfRttActive) {
                im.selfRttActive = true;
                im.selfRttMinX   = pMinX;
                im.selfRttMaxX   = pMaxX;
                im.selfRttMinY   = pMinY;
                im.selfRttMaxY   = pMaxY;
            } else {
                if (pMinX < im.selfRttMinX) im.selfRttMinX = pMinX;
                if (pMaxX > im.selfRttMaxX) im.selfRttMaxX = pMaxX;
                if (pMinY < im.selfRttMinY) im.selfRttMinY = pMinY;
                if (pMaxY > im.selfRttMaxY) im.selfRttMaxY = pMaxY;
            }
        }
    }

    RsxGsVertex *dst = im.batchBasePtr + im.batchVertCount;
    for (uint32_t i = 0u; i < primCount; ++i) {
        dst[i] = primVerts[i];
        if (primVerts[i].a < 0x80u)
            im.batchHasLowVtxAlpha = true;
    }
    im.batchVertCount += primCount;
    im.stats.trianglesEmitted += (primCount / 3u);

    // Track refraction particle usage on lastRttCopyKey.texFbp
    const bool isRefractDraw =
        im.lastRttCopyValid &&
        (key.dstFbp == im.lastRttCopyKey.texFbp) &&
        key.texIsRtt && (key.texFbp == im.lastRttCopyKey.dstFbp);
    if (isRefractDraw) {
        im.lastRttCopyUsedByRefract = true;
        if (!startedNewRefractParticle) {
            if (im.refractRectCount == 0u) {
                im.refractRects[im.refractRectCount++] = {pMinX, pMinY, pMaxX, pMaxY};
            } else {
                Impl::RefractRect &cur = im.refractRects[im.refractRectCount - 1u];
                if (pMinX < cur.x0) cur.x0 = pMinX;
                if (pMaxX > cur.x1) cur.x1 = pMaxX;
                if (pMinY < cur.y0) cur.y0 = pMinY;
                if (pMaxY > cur.y1) cur.y1 = pMaxY;
            }
        }
    }

    // Populate CachedSubmitState for subsequent primitives in the same strip/packet.
    CachedSubmitState &cs = im.cachedSubmit;
    cs.valid          = true;
    cs.skipDraw       = false;
    cs.scissorSkip    = false;
    cs.isSelfRtt      = isSelfRtt || isRefractDraw;
    cs.isSpuDirect    = false;
    cs.drawStateVer   = drawVer;
    cs.cpuUploadEpoch = im.cpuUploadEpoch;
    cs.clutVersion    = im.clutVersion;
    cs.texRingGen     = im.dev.tex_ring_gen;
    cs.primType       = static_cast<uint8_t>(state.prim.type);
    cs.iip            = state.prim.iip;
    cs.tme            = state.prim.tme;
    cs.fst            = state.prim.fst;
    cs.ofx            = ofx;
    cs.ofy            = ofy;
    cs.invMaxZ        = invMaxZ;
    cs.uvScaleU       = uvScaleU;
    cs.uvScaleV       = uvScaleV;
    cs.stScaleU       = stScaleU;
    cs.stScaleV       = stScaleV;
    cs.syncVecConstants();
}

GSRsxBackend::PrepareBatchResult GSRsxBackend::PrepareBatchUnlocked(
    const GSDrawState &state, uint8_t primType, uint32_t drawVer,
    bool isSpuDirect, uint32_t spuStartVert, uint32_t spuVertCount)
{
    Impl &im = *m_impl;
    if (!im.EnsureRsxInit())
        return PrepareBatchResult::Abort;

    const GSContext &ctx = state.context;
    const uint32_t dstFbp = ctx.frame.fbp & 0x1FFu;
    const uint32_t dstFbw = std::max<uint32_t>(ctx.frame.fbw, 1u);
    const uint32_t dstZbp = ctx.zbuf.zbp & 0x1FFu;

    const bool openRefractBatch =
        im.lastRttCopyValid && im.hasBatch &&
        (im.batchKey.dstFbp == im.lastRttCopyKey.texFbp) &&
        im.batchKey.texIsRtt && (im.batchKey.texFbp == im.lastRttCopyKey.dstFbp);
    const bool refractWaveActive =
        im.lastRttCopyValid &&
        (openRefractBatch || im.lastRttCopyUsedByRefract || im.lastRttCopyKey.dstFbp == 480u);
    const bool candidateDeferredCopy =
        refractWaveActive &&
        (dstFbp == im.lastRttCopyKey.dstFbp) &&
        (dstZbp == im.lastRttCopyKey.dstZbp) &&
        state.prim.tme && !state.prim.abe &&
        ((ctx.tex0.tbp0 & 31u) == 0u) &&
        (((ctx.tex0.tbp0 >> 5u) & 0x1FFu) == im.lastRttCopyKey.texFbp);
    const bool candidateNextParticle =
        im.lastRttCopyValid && im.deferredCopyActive &&
        (dstFbp == im.lastRttCopyKey.texFbp) &&
        state.prim.tme && state.prim.abe &&
        (ctx.zbuf.zmask || im.lastRttCopyKey.dstFbp == 480u) &&
        ((ctx.tex0.tbp0 & 31u) == 0u) &&
        (((ctx.tex0.tbp0 >> 5u) & 0x1FFu) == im.lastRttCopyKey.dstFbp);
    if (__builtin_expect(candidateDeferredCopy || candidateNextParticle, 0))
        return PrepareBatchResult::Fallback;

    if (__builtin_expect(im.deferredCopyActive, 0)) {
        if (im.profFrameState == 2 && im.hasBatch) {
            ++im.profSplitDst;
            im.profLastSplit = "refract";
        }
        im.FlushAllPending();
    }

    if (im.hasBatch) {
        const bool targetSwitch =
            (im.batchKey.dstFbp != dstFbp) || (im.batchKey.dstZbp != dstZbp);
        const bool samplingPendingTarget =
            state.prim.tme && ((ctx.tex0.tbp0 & 31u) == 0u) &&
            (((ctx.tex0.tbp0 >> 5u) & 0x1FFu) == im.batchKey.dstFbp);
        const bool enteringSelfRtt =
            samplingPendingTarget &&
            !(im.batchKey.texIsRtt && im.batchKey.texFbp == im.batchKey.dstFbp);
        if (targetSwitch || enteringSelfRtt) {
            if (im.profFrameState == 2) {
                if (targetSwitch) {
                    ++im.profSplitDst;
                    im.profLastSplit = "dst";
                } else {
                    ++im.profSplitTex;
                    im.profLastSplit = "selfRtt";
                }
            }
            im.FlushAllPending();
        }
    }

    ColorTarget *dstRt = im.GetOrCreateColorTarget(dstFbp, dstFbw, ctx.frame.psm);
    DepthTarget *dstZt = dstRt ? im.GetOrCreateDepthTarget(dstZbp, dstRt->width) : nullptr;
    if (!dstRt || !dstZt)
        return PrepareBatchResult::Abort;

    const uint32_t rtW   = dstRt->width;
    const uint32_t rtH   = dstRt->height;
    const uint32_t rawX0 = ctx.scissor.x0;
    const uint32_t rawY0 = ctx.scissor.y0;
    const uint32_t rawX1 = static_cast<uint32_t>(ctx.scissor.x1) + 1u;
    const uint32_t rawY1 = static_cast<uint32_t>(ctx.scissor.y1) + 1u;
    const uint32_t scX0  = std::min<uint32_t>(rawX0, rtW);
    const uint32_t scY0  = std::min<uint32_t>(rawY0, rtH);
    const uint32_t scX1  = std::min<uint32_t>(rawX1, rtW);
    const uint32_t scY1  = std::min<uint32_t>(rawY1, rtH);
    if (__builtin_expect(scX0 >= scX1 || scY0 >= scY1, 0)) {
        CachedSubmitState &cs = im.cachedSubmit;
        cs.valid          = true;
        cs.skipDraw       = true;
        cs.scissorSkip    = true;
        cs.isSelfRtt      = false;
        cs.drawStateVer   = drawVer;
        cs.cpuUploadEpoch = im.cpuUploadEpoch;
        cs.clutVersion    = im.clutVersion;
        cs.texRingGen     = im.dev.tex_ring_gen;
        return PrepareBatchResult::SkipDraw;
    }

    im.ObserveTargetHeight(*dstRt, rawY1);

    const uint64_t testReg = ctx.test;
    const bool ate0        = (testReg & 0x1ull) != 0ull;
    const uint8_t atst0    = static_cast<uint8_t>((testReg >> 1u) & 0x7u);
    const uint8_t afail0   = static_cast<uint8_t>((testReg >> 12u) & 0x3u);
    if (__builtin_expect(ate0 && atst0 == 0u && afail0 == 0u, 0)) {
        CachedSubmitState &cs = im.cachedSubmit;
        cs.valid          = true;
        cs.skipDraw       = true;
        cs.scissorSkip    = false;
        cs.isSelfRtt      = false;
        cs.drawStateVer   = drawVer;
        cs.cpuUploadEpoch = im.cpuUploadEpoch;
        cs.clutVersion    = im.clutVersion;
        cs.texRingGen     = im.dev.tex_ring_gen;
        return PrepareBatchResult::SkipDraw;
    }

    if (__builtin_expect(im.IsTargetCpuFresher(*dstRt), 0)) {
        if (im.profFrameState == 2 && im.hasBatch) {
            ++im.profSplitOther;
            im.profLastSplit = "cpuSync";
        }
        im.FlushAllPending();
        im.SyncCpuVramToColorTarget(*dstRt, *dstZt);
    }

    const bool     textured   = state.prim.tme;
    const bool     linearFilt = textured ? state.linearFilter : false;
    bool           texIsRtt   = false;
    bool           texIsB8    = false;
    bool           rttOpaqueA = false;
    bool           texAlphaOpaque = false;
    uint32_t       texFbpVal  = 0u;
    uint32_t       texOffset  = 0u;
    uint32_t       texPitch   = 0u;
    uint16_t       clutRow    = 0u;
    uint16_t       rawTexW    = 1u;
    uint16_t       rawTexH    = 1u;
    uint16_t       keyTexW    = 1u;
    uint16_t       keyTexH    = 1u;
    uint16_t       rttClampH  = 0u;

    if (textured) {
        const uint32_t wFromReg = 1u << std::min<uint8_t>(ctx.tex0.tw, 10u);
        const uint32_t hFromReg = 1u << std::min<uint8_t>(ctx.tex0.th, 10u);
        rawTexW = static_cast<uint16_t>(std::clamp<uint32_t>(
            state.textureWidth > 0u ? state.textureWidth : wFromReg, 1u, 1024u));
        rawTexH = static_cast<uint16_t>(std::clamp<uint32_t>(
            state.textureHeight > 0u ? state.textureHeight : hFromReg, 1u, 1024u));

        const uint64_t clampReg0 = ctx.clamp;
        const uint8_t  wms0      = static_cast<uint8_t>(clampReg0 & 0x3u);
        const uint8_t  wmt0      = static_cast<uint8_t>((clampReg0 >> 2u) & 0x3u);

        bool rttHit = false;
        const bool isT8hRttCand =
            (ctx.tex0.psm == GS_PSM_T8H) && (im.clutAtlasVram != nullptr) &&
            !(linearFilt && (wms0 == 3u || wmt0 == 3u));
        if ((ctx.tex0.tbp0 & 31u) == 0u && (isColorPsm(ctx.tex0.psm) || isT8hRttCand)) {
            const uint32_t texFbp = (ctx.tex0.tbp0 >> 5u) & 0x1FFu;
            if (ColorTarget *srcRt = im.FindColorTarget(texFbp)) {
                if (srcRt->hasGpuContent && !im.IsTargetCpuFresher(*srcRt)) {
                    rttHit     = true;
                    ++im.stats.rttHits;
                    texIsRtt   = true;
                    texFbpVal  = texFbp;
                    texOffset  = srcRt->rsxOffset;
                    texPitch   = srcRt->pitch;
                    keyTexW    = static_cast<uint16_t>(srcRt->width);
                    keyTexH    = static_cast<uint16_t>(srcRt->height);
                    const uint32_t effRtH = (srcRt->maskHeight > 0u)
                                                ? std::min<uint32_t>(srcRt->maskHeight, srcRt->height)
                                                : srcRt->height;
                    rttClampH  = static_cast<uint16_t>(std::min<uint32_t>(rawTexH, effRtH));
                    if (ctx.tex0.psm == GS_PSM_T8H) {
                        const uint32_t clutTexa = (ctx.tex0.cpsm != GS_PSM_CT32)
                            ? (static_cast<uint32_t>(state.texa.ta0) |
                               (static_cast<uint32_t>(state.texa.ta1) << 8u) |
                               (state.texa.aem ? (1u << 16u) : 0u))
                            : 0u;
                        auto &cp       = im.GetOrBuildClutPalette(ctx.tex0, state.texa, clutTexa);
                        texIsB8        = true;
                        clutRow        = im.EnsureClutInAtlas(cp);
                        rttOpaqueA     = false;
                        texAlphaOpaque = (cp.minAlpha >= 0x80u);
                    } else {
                        texIsB8        = false;
                        clutRow        = 0u;
                        rttOpaqueA     = (ctx.tex0.psm == GS_PSM_CT24 || srcRt->psm == GS_PSM_CT24);
                        texAlphaOpaque = rttOpaqueA && !state.texa.aem && state.texa.ta0 >= 0x80u;
                    }
                }
            }
        }

        if (!rttHit) {
            const bool wantB8 = im.enableB8Pal && (im.clutAtlasVram != nullptr) &&
                                (ctx.tex0.psm == GS_PSM_T8 ||
                                 ctx.tex0.psm == GS_PSM_T8H ||
                                 ctx.tex0.psm == GS_PSM_T4) &&
                                !(linearFilt && (wms0 == 3u || wmt0 == 3u));
            const TexCacheEntry *tex = im.ResolveTexture(state, rawTexW, rawTexH, wantB8, &clutRow, &texAlphaOpaque);
            if (!tex)
                return PrepareBatchResult::Abort;
            texIsRtt   = false;
            texIsB8    = wantB8;
            if (!wantB8)
                clutRow = 0u;
            texFbpVal  = 0u;
            texOffset  = tex->rsxOffset;
            texPitch   = tex->pitch;
            keyTexW    = rawTexW;
            keyTexH    = rawTexH;
            rttOpaqueA = false;
        }
    }
    const bool    keyTexAllOpaque = (!textured || ctx.tex0.tcc == 0u) ? true : texAlphaOpaque;
    const uint8_t effRttTa0       = rttOpaqueA ? state.texa.ta0 : 0u;

    const bool isSelfRtt = (texIsRtt && texFbpVal == dstFbp);
    const bool isRefractDraw =
        im.lastRttCopyValid &&
        (dstFbp == im.lastRttCopyKey.texFbp) &&
        texIsRtt && (texFbpVal == im.lastRttCopyKey.dstFbp);
    if (__builtin_expect(isSelfRtt || isRefractDraw, 0))
        return PrepareBatchResult::Fallback;

    // 64-entry PrepareBatchUnlocked memoization cache: skips mapColorMask, mapGsBlend,
    // encodeAlphaTestParams, shadeMul/Add, clamp/repScale, and 6+ PPU LHS/fdivs on repeat states!
    const uint32_t fogRgb = state.prim.fge
        ? ((static_cast<uint32_t>(state.fogR) << 16u) |
           (static_cast<uint32_t>(state.fogG) << 8u) |
           static_cast<uint32_t>(state.fogB))
        : 0u;
    const uint32_t primPacked =
        (static_cast<uint32_t>(primType) & 0x7u) |
        (textured ? (1u << 3u) : 0u) |
        (state.prim.abe ? (1u << 4u) : 0u) |
        (state.prim.fge ? (1u << 5u) : 0u) |
        (state.prim.iip ? (1u << 6u) : 0u) |
        (state.prim.fst ? (1u << 7u) : 0u) |
        (linearFilt ? (1u << 8u) : 0u) |
        ((textured ? (static_cast<uint32_t>(ctx.tex0.tfx) & 3u) : 0u) << 9u) |
        ((textured && ctx.tex0.tcc != 0u) ? (1u << 11u) : 0u) |
        (texIsRtt ? (1u << 12u) : 0u) |
        (texIsB8 ? (1u << 13u) : 0u) |
        (rttOpaqueA ? (1u << 14u) : 0u) |
        (ctx.zbuf.zmask ? (1u << 15u) : 0u) |
        ((static_cast<uint32_t>(ctx.frame.psm) & 0x3Fu) << 16u) |
        ((static_cast<uint32_t>(ctx.zbuf.psm) & 0x3Fu) << 22u) |
        (keyTexAllOpaque ? (1u << 28u) : 0u) |
        (isSpuDirect ? (1u << 29u) : 0u);
    const uint64_t effAlpha = state.prim.abe ? ctx.alpha : 0ull;
    const uint64_t effClamp = textured ? ctx.clamp : 0ull;
    const uint32_t pcHash   =
        static_cast<uint32_t>(testReg ^ (testReg >> 17u) ^ effAlpha ^ (effClamp >> 4u)) ^
        (primPacked * 0x9E3779B1u) ^ (static_cast<uint32_t>(keyTexW) << 8u) ^ keyTexH ^ dstFbp ^
        (static_cast<uint32_t>(effRttTa0) << 20u) ^ rttClampH;
    Impl::PreparedKeyCacheEntry &pe = im.prepCache[(pcHash ^ (pcHash >> 6u) ^ (pcHash >> 12u)) & 63u];

    // Pass 17b: Mutate pe.key in-place (zero 240B stack DrawBatchKey memset + copy per draw!).
    DrawBatchKey &key = pe.key;
    CachedSubmitState &cs = im.cachedSubmit;
    const bool prepHit =
        pe.valid &&
        pe.primPacked   == primPacked &&
        pe.testReg      == testReg &&
        pe.alphaReg     == effAlpha &&
        pe.clampReg     == effClamp &&
        pe.dstFbp       == dstFbp &&
        pe.dstZbp       == dstZbp &&
        pe.fbmsk        == ctx.frame.fbmsk &&
        pe.fogRgb       == fogRgb &&
        pe.rtW          == static_cast<uint16_t>(rtW) &&
        pe.rtH          == static_cast<uint16_t>(rtH) &&
        pe.scX0         == static_cast<uint16_t>(scX0) &&
        pe.scY0         == static_cast<uint16_t>(scY0) &&
        pe.scX1         == static_cast<uint16_t>(scX1) &&
        pe.scY1         == static_cast<uint16_t>(scY1) &&
        pe.ofx          == ctx.xyoffset.ofx &&
        pe.ofy          == ctx.xyoffset.ofy &&
        pe.keyTexW      == keyTexW &&
        pe.keyTexH      == keyTexH &&
        pe.rttTa0       == effRttTa0 &&
        pe.texAllOpaque == keyTexAllOpaque &&
        (!texIsRtt || (pe.rawTexW == rawTexW && pe.rawTexH == rawTexH && pe.rttClampH == rttClampH));

    if (__builtin_expect(prepHit, 1)) {
        key.texFbp    = texFbpVal;
        key.texPsm    = textured ? ctx.tex0.psm : 0u;
        key.texOffset = texOffset;
        key.texPitch  = texPitch;
        key.clutRow   = clutRow;
    } else {
        key.dstFbp     = dstFbp;
        key.dstZbp     = dstZbp;
        key.rtW        = static_cast<uint16_t>(rtW);
        key.rtH        = static_cast<uint16_t>(rtH);
        key.textured   = textured;
        key.linearFilt = linearFilt;
        key.abe        = state.prim.abe;
        key.ate        = ate0;
        key.atst       = atst0;
        key.aref       = static_cast<uint8_t>((testReg >> 4u) & 0xFFu);
        key.afail      = afail0;
        key.zte        = static_cast<uint8_t>((testReg >> 16u) & 0x1u);
        key.ztst       = static_cast<uint8_t>((testReg >> 17u) & 0x3u);
        key.zwrite     = !ctx.zbuf.zmask;
        key.scX        = static_cast<uint16_t>(scX0);
        key.scY        = static_cast<uint16_t>(scY0);
        key.scW        = static_cast<uint16_t>(scX1 - scX0);
        key.scH        = static_cast<uint16_t>(scY1 - scY0);
        key.colorMask  = mapColorMask(ctx.frame.fbmsk, ctx.frame.psm);
        key.alphaReg   = effAlpha;

        if (!key.ate || key.atst == 1u ||
            (key.atst == 5u && key.aref == 0u) ||
            (key.atst == 3u && key.aref == 255u)) {
            key.ate   = false;
            key.atst  = 1u;
            key.aref  = 0u;
            key.afail = 0u;
        } else if (key.atst == 0u) {
            key.aref  = 0u;
        }
        if (key.abe) {
            const uint8_t blendC = static_cast<uint8_t>((key.alphaReg >> 4u) & 3u);
            key.alphaReg = (blendC >= 2u)
                               ? (key.alphaReg & 0x000000FF000000FFull)
                               : (key.alphaReg & 0xFFull);
        }
        if (key.zte == 0u)
            key.ztst = 1u;

        key.texIsRtt     = texIsRtt;
        key.texIsB8      = texIsB8;
        key.clutRow      = clutRow;
        key.texFbp       = texFbpVal;
        key.texPsm       = textured ? ctx.tex0.psm : 0u;
        key.texOffset    = texOffset;
        key.texPitch     = texPitch;
        key.texW         = keyTexW;
        key.texH         = keyTexH;
        key.rttOpaqueA   = rttOpaqueA;
        key.texAllOpaque = keyTexAllOpaque;

        const float uvNormW  = static_cast<float>(keyTexW);
        const float uvNormH  = static_cast<float>(keyTexH);
        const float stScaleU = texIsRtt ? (static_cast<float>(rawTexW) / uvNormW) : 1.0f;
        const float stScaleV = texIsRtt ? (static_cast<float>(rawTexH) / uvNormH) : 1.0f;

        const float invW = 2.0f / static_cast<float>(rtW);
        const float invH = 2.0f / static_cast<float>(rtH);
        key.vp.vpScaleOff[0] =  invW;
        key.vp.vpScaleOff[1] = -invH;
        key.vp.vpScaleOff[2] = -1.0f + im.cfg.halfPixelOffsetX * invW;
        key.vp.vpScaleOff[3] =  1.0f - im.cfg.halfPixelOffsetY * invH;

        const RsxBlendConfig bc = mapGsBlend(key.abe, key.alphaReg);
        const float effAlphaScale =
            isOpaquePass1Blend(key.abe, key.alphaReg, key.ate, key.atst, key.aref) ? 1.0f : bc.alphaScale;
        if (textured) {
            constexpr float kMod2 = 255.0f / 128.0f;
            const uint8_t tfx = ctx.tex0.tfx & 3u;
            const bool    tcc = (ctx.tex0.tcc != 0u);
            float mulRgb = 0.0f, mulA = 0.0f, biasRgb = 0.0f, biasA = 0.0f;
            float addRgb = 0.0f, addA = 0.0f;
            switch (tfx) {
            case 0:
                mulRgb = kMod2;
                mulA   = tcc ? kMod2 : 0.0f;
                addA   = tcc ? 0.0f  : 1.0f;
                break;
            case 1:
                biasRgb = 1.0f;
                biasA   = tcc ? 1.0f : 0.0f;
                addA    = tcc ? 0.0f : 1.0f;
                break;
            case 2:
                mulRgb = kMod2;
                biasA  = tcc ? 1.0f : 0.0f;
                addRgb = 1.0f;
                addA   = 1.0f;
                break;
            case 3:
            default:
                mulRgb = kMod2;
                biasA  = tcc ? 1.0f : 0.0f;
                addRgb = 1.0f;
                addA   = tcc ? 0.0f : 1.0f;
                break;
            }
            if (rttOpaqueA) {
                const float ta0Scale = static_cast<float>(effRttTa0) * (1.0f / 255.0f);
                mulA  *= ta0Scale;
                biasA *= ta0Scale;
            }
            key.vp.shadeMul[0] = mulRgb;
            key.vp.shadeMul[1] = mulA;
            key.vp.shadeMul[2] = biasRgb;
            key.vp.shadeMul[3] = biasA;
            key.vp.shadeAdd[0] = addRgb;
            key.vp.shadeAdd[1] = addA;
            key.vp.shadeAdd[2] = effAlphaScale;
            key.vp.shadeAdd[3] = isSpuDirect ? depthInvMaxZ(ctx.zbuf.psm) : 1.0f;
        } else {
            key.vp.shadeMul[0] = 1.0f;
            key.vp.shadeMul[1] = 1.0f;
            key.vp.shadeMul[2] = 1.0f;
            key.vp.shadeMul[3] = 1.0f;
            key.vp.shadeAdd[0] = 0.0f;
            key.vp.shadeAdd[1] = 0.0f;
            key.vp.shadeAdd[2] = effAlphaScale;
            key.vp.shadeAdd[3] = isSpuDirect ? depthInvMaxZ(ctx.zbuf.psm) : 1.0f;
        }
        if (isSpuDirect) {
            key.vp.vtxXform[0] = static_cast<float>(ctx.xyoffset.ofx) * 0.0625f;
            key.vp.vtxXform[1] = static_cast<float>(ctx.xyoffset.ofy) * 0.0625f;
            key.vp.vtxXform[2] = textured ? stScaleU : 0.0f;
            key.vp.vtxXform[3] = textured ? stScaleV : 0.0f;
        } else {
            key.vp.vtxXform[0] = 0.0f;
            key.vp.vtxXform[1] = 0.0f;
            key.vp.vtxXform[2] = 1.0f;
            key.vp.vtxXform[3] = 1.0f;
        }

        encodeAlphaTestParams(key.ate, key.atst, key.aref, key.vp.alphaTest);

        key.vp.texClamp[0] = -1.0e5f;
        key.vp.texClamp[1] = -1.0e5f;
        key.vp.texClamp[2] =  1.0e5f;
        key.vp.texClamp[3] =  1.0e5f;
        key.vp.repScale[0] = 1.0f; key.vp.repScale[1] = 1.0f;
        key.vp.repScale[2] = 1.0f; key.vp.repScale[3] = 1.0f;
        key.vp.repOff[0]   = 0.0f; key.vp.repOff[1]   = 0.0f;
        key.vp.repOff[2]   = 0.0f; key.vp.repOff[3]   = 0.0f;

        if (textured) {
            const uint8_t  wms  = static_cast<uint8_t>(effClamp & 0x3u);
            const uint8_t  wmt  = static_cast<uint8_t>((effClamp >> 2u) & 0x3u);
            const uint16_t minU = static_cast<uint16_t>((effClamp >> 4u) & 0x3FFu);
            const uint16_t maxU = static_cast<uint16_t>((effClamp >> 14u) & 0x3FFu);
            const uint16_t minV = static_cast<uint16_t>((effClamp >> 24u) & 0x3FFu);
            const uint16_t maxV = static_cast<uint16_t>((effClamp >> 34u) & 0x3FFu);

            key.wrapS = (wms == 0u && !texIsRtt && isPowerOfTwo(keyTexW)) ? 0u : 1u;
            key.wrapT = (wmt == 0u && !texIsRtt && isPowerOfTwo(keyTexH)) ? 0u : 1u;

            if (wms == 2u) {
                key.vp.texClamp[0] = (static_cast<float>(minU) + 0.5f) / uvNormW;
                key.vp.texClamp[2] = (static_cast<float>(maxU) + 0.5f) / uvNormW;
            } else if (wms == 3u) {
                const float span = static_cast<float>(minU + 1u) / uvNormW;
                key.vp.repScale[0] = (span > 0.0f) ? (1.0f / span) : 1.0f;
                key.vp.repScale[2] = span;
                key.vp.repOff[0]   = static_cast<float>(maxU) / uvNormW;
                key.vp.repOff[2]   = 1.0f;
            } else if (texIsRtt) {
                const uint32_t clampW = std::min<uint32_t>(rawTexW, keyTexW);
                if (clampW < keyTexW || wms == 1u) {
                    key.vp.texClamp[0] = 0.5f / uvNormW;
                    key.vp.texClamp[2] = (static_cast<float>(clampW) - 0.5f) / uvNormW;
                }
            }
            if (wmt == 2u) {
                key.vp.texClamp[1] = (static_cast<float>(minV) + 0.5f) / uvNormH;
                key.vp.texClamp[3] = (static_cast<float>(maxV) + 0.5f) / uvNormH;
            } else if (wmt == 3u) {
                const float span = static_cast<float>(minV + 1u) / uvNormH;
                key.vp.repScale[1] = (span > 0.0f) ? (1.0f / span) : 1.0f;
                key.vp.repScale[3] = span;
                key.vp.repOff[1]   = static_cast<float>(maxV) / uvNormH;
                key.vp.repOff[3]   = 1.0f;
            } else if (texIsRtt) {
                if (rttClampH < keyTexH || wmt == 1u) {
                    key.vp.texClamp[1] = 0.5f / uvNormH;
                    key.vp.texClamp[3] = (static_cast<float>(rttClampH) - 0.5f) / uvNormH;
                }
            }
            if (texIsB8 && linearFilt) {
                key.vp.repScale[0] = uvNormW;
                key.vp.repScale[1] = uvNormH;
                key.vp.repScale[2] = 1.0f / uvNormW;
                key.vp.repScale[3] = 1.0f / uvNormH;
            }
        } else {
            key.wrapS = 1u;
            key.wrapT = 1u;
        }

        if (state.prim.fge) {
            key.vp.fogParams[0] = static_cast<float>(state.fogR) * (1.0f / 255.0f);
            key.vp.fogParams[1] = static_cast<float>(state.fogG) * (1.0f / 255.0f);
            key.vp.fogParams[2] = static_cast<float>(state.fogB) * (1.0f / 255.0f);
            key.vp.fogParams[3] = 1.0f;
        } else {
            key.vp.fogParams[0] = 0.0f;
            key.vp.fogParams[1] = 0.0f;
            key.vp.fogParams[2] = 0.0f;
            key.vp.fogParams[3] = 0.0f;
        }

        pe.valid        = true;
        pe.dstFbp       = dstFbp;
        pe.dstZbp       = dstZbp;
        pe.fbmsk        = ctx.frame.fbmsk;
        pe.fogRgb       = fogRgb;
        pe.testReg      = testReg;
        pe.alphaReg     = effAlpha;
        pe.clampReg     = effClamp;
        pe.primPacked   = primPacked;
        pe.rtW          = static_cast<uint16_t>(rtW);
        pe.rtH          = static_cast<uint16_t>(rtH);
        pe.scX0         = static_cast<uint16_t>(scX0);
        pe.scY0         = static_cast<uint16_t>(scY0);
        pe.scX1         = static_cast<uint16_t>(scX1);
        pe.scY1         = static_cast<uint16_t>(scY1);
        pe.ofx          = ctx.xyoffset.ofx;
        pe.ofy          = ctx.xyoffset.ofy;
        pe.keyTexW      = keyTexW;
        pe.keyTexH      = keyTexH;
        pe.rawTexW      = rawTexW;
        pe.rawTexH      = rawTexH;
        pe.rttClampH    = rttClampH;
        pe.rttTa0       = effRttTa0;
        pe.texAllOpaque = keyTexAllOpaque;

        // SPE vertices use vp.vtxXform directly. The direct bit is part of
        // primPacked, so a PPU preparation can never hit this SPE entry.
        if (!isSpuDirect) {
            pe.cs.valid       = true;
            pe.cs.primType    = primType;
            pe.cs.iip         = state.prim.iip;
            pe.cs.tme         = textured;
            pe.cs.fst         = state.prim.fst;
            pe.cs.ofx         = static_cast<float>(ctx.xyoffset.ofx) * 0.0625f;
            pe.cs.ofy         = static_cast<float>(ctx.xyoffset.ofy) * 0.0625f;
            pe.cs.invMaxZ     = depthInvMaxZ(ctx.zbuf.psm);
            pe.cs.uvScaleU    = 0.0625f / uvNormW;
            pe.cs.uvScaleV    = 0.0625f / uvNormH;
            pe.cs.stScaleU    = stScaleU;
            pe.cs.stScaleV    = stScaleV;
            pe.cs.syncVecConstants();
        }
    }

    const uint32_t minBatchVerts = (primType == GS_PRIM_SPRITE) ? 6u : 3u;
    if (im.hasBatch) {
        const bool sameState = im.batchKey.equalExceptScissor(key);
        if (!sameState || !im.batchKey.sameScissor(key)) {
            // Preserve identical/contained scissor-strip coalescing for sprites (God Hand DoF/bloom).
            if (!isSpuDirect && primType == GS_PRIM_SPRITE && sameState)
                return PrepareBatchResult::Fallback;
            if (im.profFrameState == 2) {
                const DrawBatchKey &a = im.batchKey;
                if (a.dstFbp != key.dstFbp || a.dstZbp != key.dstZbp) { ++im.profSplitDst; im.profLastSplit = "dst"; }
                else if (a.textured != key.textured || a.texIsRtt != key.texIsRtt ||
                         a.texIsB8 != key.texIsB8 || a.clutRow != key.clutRow ||
                         a.texFbp != key.texFbp || a.texOffset != key.texOffset ||
                         a.texW != key.texW || a.texH != key.texH ||
                         a.linearFilt != key.linearFilt || a.wrapS != key.wrapS || a.wrapT != key.wrapT) {
                    ++im.profSplitTex; im.profLastSplit = "tex";
                } else if (a.scX != key.scX || a.scY != key.scY || a.scW != key.scW || a.scH != key.scH) {
                    ++im.profSplitSc; im.profLastSplit = "sc";
                } else if (a.abe != key.abe || a.alphaReg != key.alphaReg) {
                    ++im.profSplitBlend; im.profLastSplit = "blend";
                } else if (a.zte != key.zte || a.ztst != key.ztst || a.zwrite != key.zwrite) {
                    ++im.profSplitDepth; im.profLastSplit = "depth";
                } else if (a.colorMask != key.colorMask) {
                    ++im.profSplitMask; im.profLastSplit = "cmask";
                } else if (std::memcmp(&a.vp, &key.vp, sizeof(a.vp)) != 0) {
                    ++im.profSplitVp; im.profLastSplit = "vp";
                } else {
                    ++im.profSplitOther; im.profLastSplit = "other";
                }
            }
            im.FlushBatch();
        } else if (isSpuDirect) {
            if (im.batchSliceIdx != Impl::kSpuRsxVtxSliceId ||
                (im.batchStartVert + im.batchVertCount) != spuStartVert ||
                (im.batchVertCount + spuVertCount) > Impl::kMaxSpuBatchVerts) {
                if (im.profFrameState == 2) { ++im.profSplitVtx; im.profLastSplit = "vtx"; }
                im.FlushBatch();
            }
        } else if (im.batchSliceIdx >= RSX_VTX_RING_SLICES ||
                   im.batchVertCount + minBatchVerts > im.batchCapVerts) {
            if (im.profFrameState == 2) { ++im.profSplitVtx; im.profLastSplit = "vtx"; }
            im.FlushBatch();
        }
    }

    if (!im.hasBatch) {
        if (isSpuDirect) {
            if (!im.dev.spu_vtx_mem)
                return PrepareBatchResult::Abort;
            const uint32_t spuVtxCap = im.spuVtxCapCached;
            im.batchSliceIdx       = Impl::kSpuRsxVtxSliceId;
            im.batchStartVert      = spuStartVert;
            im.batchBasePtr        = reinterpret_cast<RsxGsVertex *>(im.dev.spu_vtx_mem) + spuStartVert;
            im.batchCapVerts       = std::min<uint32_t>(spuVtxCap - spuStartVert, Impl::kMaxSpuBatchVerts);
            im.batchVertCount      = 0u;
            im.batchHasLowVtxAlpha = false;
        } else if (!im.BeginBatchInVtxRing(minBatchVerts)) {
            return PrepareBatchResult::Abort;
        }
        im.batchKey                = key;
        im.hasBatch                = true;
        im.batchVertsInsideScissor = false;
        if (im.profFrameState == 2) {
            im.profCurMeta.dstPsm   = ctx.frame.psm;
            im.profCurMeta.primType = primType;
            im.profCurMeta.tfx      = ctx.tex0.tfx & 3u;
            im.profCurMeta.tcc      = ctx.tex0.tcc ? 1u : 0u;
            im.profCurMeta.ta0      = state.texa.ta0;
            im.profCurMeta.aem      = state.texa.aem ? 1u : 0u;
            im.profCurMeta.date     = static_cast<uint8_t>((ctx.test >> 14u) & 1u);
            im.profCurMeta.datm     = static_cast<uint8_t>((ctx.test >> 15u) & 1u);
            im.profCurMeta.fba      = static_cast<uint8_t>(ctx.fba & 1u);
            im.profCurMeta.pabe     = state.pabe ? 1u : 0u;
            im.profCurMeta.colclamp = static_cast<uint8_t>(state.colclamp & 1u);
            im.profCurMeta.fge      = state.prim.fge ? 1u : 0u;
            im.profCurMeta.fbmsk    = ctx.frame.fbmsk;
            im.profCurMeta.rawTest  = ctx.test;
            im.profCurMeta.rawAlpha = ctx.alpha;
            im.profCurMeta.rawClamp = ctx.clamp;
        }
    }

    if (isSpuDirect) {
        // Both CPU emitters reject isSpuDirect before reading conversion
        // constants. Keep only the merge, culling and resource-use state.
        cs.valid       = true;
        cs.skipDraw    = false;
        cs.scissorSkip = false;
        cs.isSelfRtt   = false;
        cs.isSpuDirect = true;
        cs.primType    = primType;
        cs.tme         = textured;
    } else {
        cs = pe.cs;
    }
    cs.drawStateVer   = drawVer;
    cs.cpuUploadEpoch = im.cpuUploadEpoch;
    cs.clutVersion    = im.clutVersion;
    cs.texRingGen     = im.dev.tex_ring_gen;
    return PrepareBatchResult::Ready;
}

bool GSRsxBackend::SubmitDirectStrip(const GSPrimitiveBatch &stateBatch,
                                     uint32_t drawStateVersion,
                                     const Vu1DirectVert *verts,
                                     uint32_t vertCount,
                                     uint8_t primType,
                                     uint32_t *outEmittedTris)
{
    if (outEmittedTris)
        *outEmittedTris = 0u;
    if (primType != GS_PRIM_TRIANGLE &&
        primType != GS_PRIM_TRISTRIP &&
        primType != GS_PRIM_TRIFAN &&
        primType != GS_PRIM_SPRITE)
        return false;
    const bool isSprite = (primType == GS_PRIM_SPRITE);
    const uint32_t minVerts = isSprite ? 2u : 3u;
    if (!verts || vertCount < minVerts)
        return true;

    // Synchronized 1-in-16 sampling protocol with gs_frontend.cpp DirectStripProfGuard:
    //   alreadyLocked && g_gsLastDirectSubmitNs == ~0ull -> non-sampled strip (0 mftb calls!)
    //   alreadyLocked && g_gsLastDirectSubmitNs == 1ull  -> 1-in-16 sampled strip (<<4 scale)
    //   otherwise                                        -> normal exact 1x timing
    const bool     alreadyLocked = (t_lockedRsxBackend == this);
    const uint64_t profHint      = g_gsLastDirectSubmitNs;
    const bool     profEnabled   = !(alreadyLocked && profHint == ~0ull);
    const uint8_t  profShift     = (alreadyLocked && profHint == 1ull) ? 6u : 0u;
    ConditionalLock lk(m_impl->mutex, alreadyLocked);
    ScopedExclTimer profSub(g_rsxProfSubNs, profEnabled ? &g_gsLastDirectSubmitNs : nullptr,
                            profShift, profEnabled);

    Impl &im = *m_impl;
    const uint32_t step = isSprite ? 2u : ((primType == GS_PRIM_TRIANGLE) ? 3u : 1u);
    const uint32_t firstPrimIdx = isSprite ? 1u : 2u;
    const bool     useFst       = stateBatch.state.prim.fst;

    auto toGsVertex = [useFst](const Vu1DirectVert &v) noexcept -> GSVertex {
        GSVertex g{};
        g.x   = v.x;
        g.y   = v.y;
        g.z   = static_cast<double>(v.z);
        g.r   = v.r;
        g.g   = v.g;
        g.b   = v.b;
        g.a   = v.a;
        g.q   = v.q;
        g.s   = v.s;
        g.t   = v.t;
        g.u   = useFst ? static_cast<uint16_t>(v.s) : 0u;
        g.v   = useFst ? static_cast<uint16_t>(v.t) : 0u;
        g.fog = v.fog;
        return g;
    };

    auto countSkipTris = [&](uint32_t fromIdx, bool scissorSkip) noexcept -> uint32_t {
        uint32_t cnt = 0u;
        for (uint32_t i = fromIdx; i < vertCount; i += step) {
            if (verts[i].adc == 0u)
                ++cnt;
        }
        im.stats.primitivesSubmitted += cnt;
        if (scissorSkip)
            im.stats.scissorSkips += cnt;
        return cnt;
    };

    auto submitRemainingUnlocked = [&](uint32_t fromIdx) -> uint32_t {
        GSPrimitiveBatch triBatch{};
        triBatch.state           = stateBatch.state;
        triBatch.state.prim.type = static_cast<GSPrimType>(primType);
        uint32_t cnt = 0u;
        if (isSprite) {
            triBatch.vertexCount = 2u;
            for (uint32_t i = fromIdx; i < vertCount; i += 2u) {
                if (verts[i].adc != 0u)
                    continue;
                triBatch.vertices[0] = toGsVertex(verts[i - 1u]);
                triBatch.vertices[1] = toGsVertex(verts[i]);
                SubmitUnlocked(triBatch, false, drawStateVersion);
                ++cnt;
            }
        } else {
            triBatch.vertexCount = 3u;
            for (uint32_t i = fromIdx; i < vertCount; i += step) {
                if (verts[i].adc != 0u)
                    continue;
                const uint32_t i0 = (primType == GS_PRIM_TRIFAN) ? 0u : (i - 2u);
                triBatch.vertices[0] = toGsVertex(verts[i0]);
                triBatch.vertices[1] = toGsVertex(verts[i - 1u]);
                triBatch.vertices[2] = toGsVertex(verts[i]);
                SubmitUnlocked(triBatch, false, drawStateVersion);
                ++cnt;
            }
        }
        return cnt;
    };

    uint32_t emitted  = 0u;
    uint32_t startIdx = firstPrimIdx;

    const bool cacheFresh =
        im.cachedSubmit.valid &&
        im.cachedSubmit.drawStateVer == drawStateVersion &&
        im.cachedSubmit.cpuUploadEpoch == im.cpuUploadEpoch &&
        im.cachedSubmit.clutVersion == im.clutVersion &&
        im.cachedSubmit.texRingGen == im.dev.tex_ring_gen;

    // 1) Already valid & skipDraw: count all non-ADC primitives without warming.
    if (__builtin_expect(cacheFresh && im.cachedSubmit.skipDraw, 0)) {
        emitted = countSkipTris(firstPrimIdx, im.cachedSubmit.scissorSkip);
        if (outEmittedTris)
            *outEmittedTris = emitted;
        return true;
    }

    // 2) Warm im.cachedSubmit & im.hasBatch via PrepareBatchUnlocked (zero GSPrimitiveBatch copy / zero scalar toGsVertex).
    const bool needWarm =
        !cacheFresh ||
        im.cachedSubmit.isSpuDirect ||
        (!im.cachedSubmit.isSelfRtt &&
         (!im.hasBatch || !im.batchBasePtr || im.batchSliceIdx >= RSX_VTX_RING_SLICES ||
          im.cachedSubmit.primType != primType));

    if (needWarm) {
        uint32_t firstIdx = vertCount;
        if (__builtin_expect(verts[firstPrimIdx].adc == 0u, 1)) {
            firstIdx = firstPrimIdx;
        } else {
            for (uint32_t i = firstPrimIdx + step; i < vertCount; i += step) {
                if (verts[i].adc == 0u) {
                    firstIdx = i;
                    break;
                }
            }
        }
        if (__builtin_expect(firstIdx >= vertCount, 0)) {
            if (outEmittedTris)
                *outEmittedTris = 0u;
            return true;
        }
        startIdx = firstIdx;

        const PrepareBatchResult prep = PrepareBatchUnlocked(stateBatch.state, primType, drawStateVersion);
        if (__builtin_expect(prep != PrepareBatchResult::Ready, 0)) {
            if (prep == PrepareBatchResult::SkipDraw) {
                emitted = countSkipTris(startIdx, im.cachedSubmit.scissorSkip);
            } else if (prep == PrepareBatchResult::Fallback) {
                emitted = submitRemainingUnlocked(startIdx);
            }
            if (outEmittedTris)
                *outEmittedTris = emitted;
            return true;
        }
    } else if (__builtin_expect(im.cachedSubmit.isSelfRtt || !im.hasBatch || !im.batchBasePtr, 0)) {
        emitted = submitRemainingUnlocked(firstPrimIdx);
        if (outEmittedTris)
            *outEmittedTris = emitted;
        return true;
    }

    // 3) Hot direct emission loop into dev.vtx_mem: !cs.isSelfRtt && !cs.skipDraw && im.hasBatch.
    if (__builtin_expect(startIdx < vertCount, 1)) {
        if (im.batchKey.ate && im.batchKey.texAllOpaque && !im.batchHasLowVtxAlpha) {
            uint32_t allHigh = 0x80u;
            for (uint32_t k = 0u; k < vertCount; ++k)
                allHigh &= verts[k].a;
            if (__builtin_expect(allHigh == 0u, 0))
                im.batchHasLowVtxAlpha = true;
        }
        const CachedSubmitState &cs = im.cachedSubmit;
        const float ofx             = cs.ofx;
        const float ofy             = cs.ofy;
        const float invMaxZ         = cs.invMaxZ;
        const bool  tme             = cs.tme;
        const bool  fst             = cs.fst;
        const float stScaleU        = fst ? cs.uvScaleU : cs.stScaleU;
        const float stScaleV        = fst ? cs.uvScaleV : cs.stScaleV;
        const bool  iip             = cs.iip;

        if (isSprite) {
#ifdef __ALTIVEC__
            if (__builtin_expect(!tme || fst, 1)) {
                emitted = tme
                    ? im.EmitDirectSpritesVec<true>(verts, startIdx, vertCount, cs)
                    : im.EmitDirectSpritesVec<false>(verts, startIdx, vertCount, cs);
            } else
#endif
            for (uint32_t i = startIdx; i < vertCount; i += 2u) {
                if (verts[i].adc != 0u)
                    continue;
                if (__builtin_expect(im.batchVertCount + 6u > im.batchCapVerts, 0)) {
                    im.FlushBatchAndReopenForDirect(tme);
                    if (__builtin_expect(!im.hasBatch || !im.batchBasePtr, 0))
                        break;
                }
                const Vu1DirectVert &v0 = verts[i - 1u];
                const Vu1DirectVert &v1 = verts[i];
                const float x0 = v0.x - ofx, y0 = v0.y - ofy;
                const float x1 = v1.x - ofx, y1 = v1.y - ofy;
                const float z1 = normalizeDepthFast(v1.z, invMaxZ);
                float u0 = 0.0f, tv0 = 0.0f, u1 = 0.0f, tv1 = 0.0f;
                if (tme) {
                    if (fst) {
                        u0  = v0.s * stScaleU;
                        tv0 = v0.t * stScaleV;
                        u1  = v1.s * stScaleU;
                        tv1 = v1.t * stScaleV;
                    } else {
                        const float q0 = (std::fabs(v0.q) > 1.0e-8f) ? v0.q : 1.0f;
                        const float q1 = (std::fabs(v1.q) > 1.0e-8f) ? v1.q : 1.0f;
                        u0  = (v0.s / q0) * stScaleU;
                        tv0 = (v0.t / q0) * stScaleV;
                        u1  = (v1.s / q1) * stScaleU;
                        tv1 = (v1.t / q1) * stScaleV;
                    }
                }
                RsxGsVertex *dst = im.batchBasePtr + im.batchVertCount;
                const RsxGsVertex tl{ x0, y0, z1, 1.0f, u0, tv0, v1.r, v1.g, v1.b, v1.a, v1.fog, 0, 0, 0 };
                const RsxGsVertex tr{ x1, y0, z1, 1.0f, u1, tv0, v1.r, v1.g, v1.b, v1.a, v1.fog, 0, 0, 0 };
                const RsxGsVertex bl{ x0, y1, z1, 1.0f, u0, tv1, v1.r, v1.g, v1.b, v1.a, v1.fog, 0, 0, 0 };
                const RsxGsVertex br{ x1, y1, z1, 1.0f, u1, tv1, v1.r, v1.g, v1.b, v1.a, v1.fog, 0, 0, 0 };
                dst[0] = tl; dst[1] = tr; dst[2] = bl;
                dst[3] = tr; dst[4] = br; dst[5] = bl;
                if (v1.a < 0x80u)
                    im.batchHasLowVtxAlpha = true;
                im.batchVertCount += 6u;
                im.batchVertsInsideScissor = false;
                ++emitted;
                ++im.stats.primitivesSubmitted;
                im.stats.trianglesEmitted += 2u;
            }
        } else {
#ifdef __ALTIVEC__
            const bool unitSt = cs.unitSt;
            if (__builtin_expect(primType == GS_PRIM_TRISTRIP, 1)) {
                if (tme) {
                    if (__builtin_expect(unitSt, 1)) {
                        emitted = iip
                            ? im.EmitDirectTriStripVec<1, true>(verts, startIdx, vertCount, cs)
                            : im.EmitDirectTriStripVec<1, false>(verts, startIdx, vertCount, cs);
                    } else {
                        emitted = iip
                            ? im.EmitDirectTriStripVec<2, true>(verts, startIdx, vertCount, cs)
                            : im.EmitDirectTriStripVec<2, false>(verts, startIdx, vertCount, cs);
                    }
                } else {
                    emitted = iip
                        ? im.EmitDirectTriStripVec<0, true>(verts, startIdx, vertCount, cs)
                        : im.EmitDirectTriStripVec<0, false>(verts, startIdx, vertCount, cs);
                }
            } else if (primType == GS_PRIM_TRIFAN) {
                if (tme) {
                    if (__builtin_expect(unitSt, 1)) {
                        emitted = iip
                            ? im.EmitDirectTriFanVec<1, true>(verts, startIdx, vertCount, cs)
                            : im.EmitDirectTriFanVec<1, false>(verts, startIdx, vertCount, cs);
                    } else {
                        emitted = iip
                            ? im.EmitDirectTriFanVec<2, true>(verts, startIdx, vertCount, cs)
                            : im.EmitDirectTriFanVec<2, false>(verts, startIdx, vertCount, cs);
                    }
                } else {
                    emitted = iip
                        ? im.EmitDirectTriFanVec<0, true>(verts, startIdx, vertCount, cs)
                        : im.EmitDirectTriFanVec<0, false>(verts, startIdx, vertCount, cs);
                }
            } else { // GS_PRIM_TRIANGLE
                if (tme) {
                    if (__builtin_expect(unitSt, 1)) {
                        emitted = iip
                            ? im.EmitDirectTrianglesVec<1, true>(verts, startIdx, vertCount, cs)
                            : im.EmitDirectTrianglesVec<1, false>(verts, startIdx, vertCount, cs);
                    } else {
                        emitted = iip
                            ? im.EmitDirectTrianglesVec<2, true>(verts, startIdx, vertCount, cs)
                            : im.EmitDirectTrianglesVec<2, false>(verts, startIdx, vertCount, cs);
                    }
                } else {
                    emitted = iip
                        ? im.EmitDirectTrianglesVec<0, true>(verts, startIdx, vertCount, cs)
                        : im.EmitDirectTrianglesVec<0, false>(verts, startIdx, vertCount, cs);
                }
            }
#else
            auto convertVert = [&](RsxGsVertex &o, const Vu1DirectVert &v) noexcept __attribute__((always_inline)) {
                o.x = v.x - ofx;
                o.y = v.y - ofy;
                o.z = normalizeDepthFast(v.z, invMaxZ);
                if (tme) {
                    o.u = v.s * stScaleU;
                    o.v = v.t * stScaleV;
                    o.q = fst ? 1.0f : ((std::fabs(v.q) > 1.0e-8f) ? v.q : 1.0f);
                } else {
                    o.u = 0.0f;
                    o.v = 0.0f;
                    o.q = 1.0f;
                }
                o.r   = v.r;
                o.g   = v.g;
                o.b   = v.b;
                o.a   = v.a;
                o.fog = v.fog;
                o.p0  = 0u;
                o.p1  = 0u;
                o.p2  = 0u;
            };

            auto flushIfFull = [&]() -> bool {
                if (im.batchVertCount + 3u > im.batchCapVerts)
                    im.FlushBatchAndReopenForDirect(tme);
                return im.hasBatch && im.batchBasePtr != nullptr;
            };

            if (primType == GS_PRIM_TRISTRIP) {
                RsxGsVertex prev0{}, prev1{}, cur{};
                convertVert(prev0, verts[startIdx - 2u]);
                convertVert(prev1, verts[startIdx - 1u]);
                for (uint32_t i = startIdx; i < vertCount; ++i) {
                    convertVert(cur, verts[i]);
                    if (verts[i].adc == 0u) {
                        if (!flushIfFull())
                            break;
                        RsxGsVertex *dst = im.batchBasePtr + im.batchVertCount;
                        dst[0] = prev0;
                        dst[1] = prev1;
                        dst[2] = cur;
                        if (!iip) {
                            dst[0].r = cur.r; dst[0].g = cur.g; dst[0].b = cur.b; dst[0].a = cur.a;
                            dst[1].r = cur.r; dst[1].g = cur.g; dst[1].b = cur.b; dst[1].a = cur.a;
                        }
                        im.batchVertCount += 3u;
                        im.batchVertsInsideScissor = false;
                        ++emitted;
                        ++im.stats.primitivesSubmitted;
                        ++im.stats.trianglesEmitted;
                    }
                    prev0 = prev1;
                    prev1 = cur;
                }
            } else if (primType == GS_PRIM_TRIFAN) {
                RsxGsVertex v0{}, prev1{}, cur{};
                convertVert(v0, verts[0]);
                convertVert(prev1, verts[startIdx - 1u]);
                for (uint32_t i = startIdx; i < vertCount; ++i) {
                    convertVert(cur, verts[i]);
                    if (verts[i].adc == 0u) {
                        if (!flushIfFull())
                            break;
                        RsxGsVertex *dst = im.batchBasePtr + im.batchVertCount;
                        dst[0] = v0;
                        dst[1] = prev1;
                        dst[2] = cur;
                        if (!iip) {
                            dst[0].r = cur.r; dst[0].g = cur.g; dst[0].b = cur.b; dst[0].a = cur.a;
                            dst[1].r = cur.r; dst[1].g = cur.g; dst[1].b = cur.b; dst[1].a = cur.a;
                        }
                        im.batchVertCount += 3u;
                        im.batchVertsInsideScissor = false;
                        ++emitted;
                        ++im.stats.primitivesSubmitted;
                        ++im.stats.trianglesEmitted;
                    }
                    prev1 = cur;
                }
            } else {
                for (uint32_t i = startIdx; i < vertCount; i += 3u) {
                    if (verts[i].adc != 0u)
                        continue;
                    if (!flushIfFull())
                        break;
                    RsxGsVertex *dst = im.batchBasePtr + im.batchVertCount;
                    convertVert(dst[0], verts[i - 2u]);
                    convertVert(dst[1], verts[i - 1u]);
                    convertVert(dst[2], verts[i]);
                    if (!iip) {
                        dst[0].r = dst[2].r; dst[0].g = dst[2].g; dst[0].b = dst[2].b; dst[0].a = dst[2].a;
                        dst[1].r = dst[2].r; dst[1].g = dst[2].g; dst[1].b = dst[2].b; dst[1].a = dst[2].a;
                    }
                    im.batchVertCount += 3u;
                    im.batchVertsInsideScissor = false;
                    ++emitted;
                    ++im.stats.primitivesSubmitted;
                    ++im.stats.trianglesEmitted;
                }
            }
#endif
        }

        if (tme) {
            if (im.lastResolvedEntry && im.IsL1BackingAlive(*im.lastResolvedEntry))
                im.contentCache[im.lastResolvedEntry->l2Idx].lastUseVtxSeq = im.dev.vtx_seq + 2u;
            if (im.hasBatch && im.batchKey.texIsB8 && im.batchKey.clutRow < Impl::kClutAtlasRows)
                im.clutRowUseSeq[im.batchKey.clutRow] = im.dev.vtx_seq + 1u;
        }
    }

    if (outEmittedTris)
        *outEmittedTris = emitted;
    return true;
}

[[gnu::noinline, gnu::cold]] void GSRsxBackend::SubmitDirectRsxTrisFallback(
    const GSPrimitiveBatch &stateBatch,
    uint32_t drawStateVersion,
    uint32_t vtxStartSlot,
    uint32_t triVertCount)
{
    Impl &im = *m_impl;
    const Vu1DirectVert *const src =
        reinterpret_cast<const Vu1DirectVert *>(im.dev.spu_vtx_mem) + vtxStartSlot;
    GSPrimitiveBatch triBatch{};
    triBatch.state           = stateBatch.state;
    triBatch.state.prim.type = GS_PRIM_TRIANGLE;
    triBatch.vertexCount     = 3u;
    auto toGs = [](const Vu1DirectVert &v) noexcept -> GSVertex {
        GSVertex g{};
        g.x = v.x; g.y = v.y; g.z = static_cast<double>(v.z);
        g.r = v.r; g.g = v.g; g.b = v.b; g.a = v.a;
        g.q = v.q; g.s = v.s; g.t = v.t;
        g.u = 0u; g.v = 0u; g.fog = v.fog;
        return g;
    };
    for (uint32_t i = 0u; i + 2u < triVertCount; i += 3u) {
        triBatch.vertices[0] = toGs(src[i + 0u]);
        triBatch.vertices[1] = toGs(src[i + 1u]);
        triBatch.vertices[2] = toGs(src[i + 2u]);
        SubmitUnlocked(triBatch, false, drawStateVersion);
    }
}

bool GSRsxBackend::SubmitDirectRsxTris(const GSPrimitiveBatch &stateBatch,
                                       uint32_t drawStateVersion,
                                       uint32_t vtxStartSlot,
                                       uint32_t triVertCount,
                                       uint32_t vtxEndMonotonic,
                                       bool hasLowAlpha,
                                       uint8_t primType,
                                       uint32_t *outEmittedTris)
{
    const uint32_t numTris = triVertCount / 3u;
    if (outEmittedTris)
        *outEmittedTris = 0u;
    if (__builtin_expect(numTris == 0u, 0))
        return true;

    const bool     alreadyLocked = (t_lockedRsxBackend == this);
    const uint64_t profHint      = g_gsLastDirectSubmitNs;
    const bool     profEnabled   = !(alreadyLocked && profHint == ~0ull);
    const uint8_t  profShift     = (alreadyLocked && profHint == 1ull) ? 6u : 0u;
    ConditionalLock lk(m_impl->mutex, alreadyLocked);
    ScopedExclTimer profSub(g_rsxProfSubNs, profEnabled ? &g_gsLastDirectSubmitNs : nullptr,
                            profShift, profEnabled);

    Impl &im = *m_impl;
    if (__builtin_expect(!im.dev.spu_vtx_mem, 0))
        return false;

    const bool cacheFresh =
        im.cachedSubmit.valid &&
        im.cachedSubmit.drawStateVer == drawStateVersion &&
        im.cachedSubmit.cpuUploadEpoch == im.cpuUploadEpoch &&
        im.cachedSubmit.clutVersion == im.clutVersion &&
        im.cachedSubmit.texRingGen == im.dev.tex_ring_gen;

    // 1) Cached skipDraw (scissor-culled or ATST=NEVER).
    if (__builtin_expect(cacheFresh && im.cachedSubmit.skipDraw, 0)) {
        im.stats.primitivesSubmitted += numTris;
        if (im.cachedSubmit.scissorSkip)
            im.stats.scissorSkips += numTris;
        if (outEmittedTris)
            *outEmittedTris = numTris;
        return true;
    }

    // 2) Ultra-hot O(1) contiguous merge into open SPE 0 RSX batch (ZERO vertex reads/writes!).
    // Pass 50: Cached generation bounds avoid a 36-cycle Cell PPU hardware `divwu` (~170k calls/2s)!
    uint32_t curSpuGen;
    if (__builtin_expect(vtxEndMonotonic > im.spuVtxGenStart && vtxEndMonotonic <= im.spuVtxGenEnd, 1)) {
        curSpuGen = im.spuVtxWrapGen;
    } else {
        const uint32_t spuVtxCap = im.spuVtxCapCached;
        curSpuGen = __builtin_expect(im.spuVtxCapShift != 0u, 1)
                        ? (((vtxEndMonotonic - 1u) >> im.spuVtxCapShift) + 1u)
                        : ((vtxEndMonotonic - 1u) / spuVtxCap + 1u);
        const uint32_t gStart = (curSpuGen - 1u) * spuVtxCap;
        const uint32_t gEnd   = gStart + spuVtxCap;
        if (curSpuGen == im.spuVtxWrapGen && gEnd > gStart) {
            im.spuVtxGenStart = gStart;
            im.spuVtxGenEnd   = gEnd;
        }
    }
    if (__builtin_expect(cacheFresh && im.cachedSubmit.isSpuDirect &&
                         im.hasBatch && im.batchSliceIdx == Impl::kSpuRsxVtxSliceId &&
                         im.spuVtxWrapGen == curSpuGen &&
                         (im.batchStartVert + im.batchVertCount) == vtxStartSlot &&
                         (im.batchVertCount + triVertCount) <= Impl::kMaxSpuBatchVerts, 1))
    {
        im.batchVertCount += triVertCount;
        if (hasLowAlpha)
            im.batchHasLowVtxAlpha = true;
        im.batchVertsInsideScissor = false;
        im.spuVtxLastSlot = vtxStartSlot + triVertCount;
        if (static_cast<int32_t>(vtxEndMonotonic - im.spuVtxSubmittedMonotonic) > 0)
            im.spuVtxSubmittedMonotonic = vtxEndMonotonic;
        im.stats.primitivesSubmitted += numTris;
        im.stats.trianglesEmitted += numTris;
        // lastUseVtxSeq & clutRowUseSeq were already stamped when this batch opened and dev.vtx_seq
        // only advances inside FlushBatch(), so avoid 2 dirtying L2 stores on every strip merge!
        if (__builtin_expect((im.spuVtxSubmittedMonotonic - im.spuVtxLastFencedMonotonic) >= 65536u, 0))
            im.EmitSpuVtxMidFrameFence();
        if (outEmittedTris)
            *outEmittedTris = numTris;
        return true;
    }

    // 3) State transition / wrap / batch reopen.
    if (curSpuGen != im.spuVtxWrapGen) {
        if (im.hasBatch && im.batchSliceIdx == Impl::kSpuRsxVtxSliceId)
            im.FlushBatch();
        im.spuVtxWrapGen = curSpuGen;
        const uint32_t spuVtxCap = im.spuVtxCapCached;
        const uint32_t gStart = (curSpuGen - 1u) * spuVtxCap;
        const uint32_t gEnd   = gStart + spuVtxCap;
        im.spuVtxGenStart = (gEnd > gStart) ? gStart : 0u;
        im.spuVtxGenEnd   = (gEnd > gStart) ? gEnd   : 0u;
    }
    const PrepareBatchResult prep =
        PrepareBatchUnlocked(stateBatch.state, primType, drawStateVersion,
                             /*isSpuDirect=*/true, vtxStartSlot, triVertCount);
    if (__builtin_expect(prep != PrepareBatchResult::Ready, 0)) {
        if (prep == PrepareBatchResult::SkipDraw) {
            im.stats.primitivesSubmitted += numTris;
            if (im.cachedSubmit.scissorSkip)
                im.stats.scissorSkips += numTris;
            if (outEmittedTris)
                *outEmittedTris = numTris;
            return true;
        }
        if (prep == PrepareBatchResult::Fallback) {
            // Rare self-RTT / refraction draw: replay pre-expanded triangles via cold helper.
            SubmitDirectRsxTrisFallback(stateBatch, drawStateVersion, vtxStartSlot, triVertCount);
            if (outEmittedTris)
                *outEmittedTris = numTris;
            return true;
        }
        return false;
    }

    im.batchVertCount += triVertCount;
    if (hasLowAlpha)
        im.batchHasLowVtxAlpha = true;
    im.batchVertsInsideScissor = false;
    im.spuVtxLastSlot = vtxStartSlot + triVertCount;
    if (static_cast<int32_t>(vtxEndMonotonic - im.spuVtxSubmittedMonotonic) > 0)
        im.spuVtxSubmittedMonotonic = vtxEndMonotonic;
    im.stats.primitivesSubmitted += numTris;
    im.stats.trianglesEmitted += numTris;
    if (im.cachedSubmit.tme) {
        if (im.lastResolvedEntry && im.IsL1BackingAlive(*im.lastResolvedEntry))
            im.contentCache[im.lastResolvedEntry->l2Idx].lastUseVtxSeq = im.dev.vtx_seq + 2u;
        if (im.hasBatch && im.batchKey.texIsB8 && im.batchKey.clutRow < Impl::kClutAtlasRows)
            im.clutRowUseSeq[im.batchKey.clutRow] = im.dev.vtx_seq + 1u;
    }
    if (__builtin_expect((im.spuVtxSubmittedMonotonic - im.spuVtxLastFencedMonotonic) >= 65536u, 0))
        im.EmitSpuVtxMidFrameFence();

    if (outEmittedTris)
        *outEmittedTris = numTris;
    return true;
}

void GSRsxBackend::Flush()
{
    // Intentional lightweight no-op: GS::processGIFPacket calls Flush() after EVERY
    // tiny VU1 XGKICK packet (4,000+ times/frame!). State transitions, transfers,
    // clears, Sync(), and Present() all call FlushBatch() explicitly, so keeping
    // Flush() lazy preserves full draw batching across consecutive XGKICKs!
}

void GSRsxBackend::TextureFlush()
{
    // Intentional lightweight no-op: page epochs (UploadImage/CommitDirtyPages) and
    // per-RT needsTexBarrier already guarantee exact RSX texture cache coherency
    // without shattering active vertex batches on every GS_REG_TEXFLUSH!
}

void GSRsxBackend::Sync(GSSyncReason reason)
{
    // Present() immediately flushes under m_impl->mutex right after rsx_wait_flip/prevGate;
    // skipping the redundant pre-Present Sync(Presentation) eliminates a double mutex stall
    // against VUThread on every single frame!
    if (reason == GSSyncReason::Presentation)
        return;
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    if (m_impl->profFrameState == 2 && m_impl->hasBatch) {
        ++m_impl->profFlushSync;
        m_impl->profLastSplit = "sync";
    }
    m_impl->FlushAllPending();
    if (!m_impl->rsxReady.load(std::memory_order_acquire))
        return;
    // Only full Reset / DebugReadback require a blocking CPU<->GPU rsx_finish() stall!
    // GSSyncReason::Finish (GS_REG_FINISH/SIGNAL/LABEL) and Presentation just flush
    // the FIFO non-blockingly so Vulkan/RSX runs asynchronously at full speed.
    if (reason == GSSyncReason::Reset || reason == GSSyncReason::DebugReadback) {
        ++m_impl->stats.syncFinishStalls;
        {
            ScopedExclTimer profGate(g_rsxProfGateNs);
            rsx_finish(&m_impl->dev);
        }
        m_impl->RetireAllSpuVtxFences();
        m_impl->drawsSinceGate  = 0u;
        m_impl->drawsSinceFlush = 0u;
    } else if (m_impl->dev.ctx) {
        if (reason == GSSyncReason::Finish && m_impl->drawsSinceGate >= 1024u) {
            {
                ScopedExclTimer profGate(g_rsxProfGateNs);
                rsx_field_gate(&m_impl->dev, 1u);
            }
            m_impl->drawsSinceGate  = 0u;
            m_impl->drawsSinceFlush = 0u;
        } else {
            rsxFlushBuffer(m_impl->dev.ctx);
            m_impl->drawsSinceFlush = 0u;
        }
    }
}

PresentationFrame GSRsxBackend::Present(const GSPresentationRequest &request)
{
    // Defense-in-depth: skip duplicate 60 Hz Present calls when 2P split-screen hasn't
    // committed a new frame (eliminates duplicate HDMI flips and rsx_wait_flip stalls).
    if (ShouldSkipDuplicateCoopPresent())
        return {};

    // Wait for the previous display flip AND frame N-2 GPU completion label OUTSIDE m_impl->mutex.
    // Using prevPresentGateSeq (N-2) unlocks true 3-buffer overlap across our 3 display buffers
    // and 3 vertex ring slices (RSX_DISPLAY_BUFFERS=3, RSX_VTX_RING_SLICES=3, 8 MiB spu_vtx_mem).
    if (m_impl->rsxReady.load(std::memory_order_acquire)) {
        {
            ScopedExclTimer profWait(g_rsxProfPresWaitNs);
            rsx_wait_flip(&m_impl->dev);
        }
        const uint32_t prevPrevGate = m_impl->prevPresentGateSeq.load(std::memory_order_acquire);
        if (prevPrevGate != 0u) {
            ScopedExclTimer profGpuWait(g_rsxProfPresGpuWaitNs);
            rsx_vtx_wait_seq(prevPrevGate);
        }
    }

    // Boost VUThread SMT priority before locking m_impl->mutex so MainThread (prio 980)
    // never suffers priority inversion behind a low-SMT VUThread chain scope.
    ps2x::asyncvif::notifyEeWaitingOnWorker();
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    {
        ScopedExclTimer profPres(g_rsxProfPresNs);
        if (m_impl->profFrameState == 2 && m_impl->hasBatch) {
            ++m_impl->profFlushPres;
            m_impl->profLastSplit = "pres";
        }
        m_impl->FlushAllPending();
        if (__builtin_expect(m_impl->deferredUploadCount > 0u, 0))
            m_impl->SnapshotDeferredForPresent();
        m_impl->lastRttCopyValid = false;
        m_impl->lastRttCopyUsedByRefract = false;
        m_impl->refractRectCount = 0u;
        if (!m_impl->EnsureRsxInit())
            return {};

        // Decode CRTC circuits (exact match to GSCpuBackend::decodeCircuit).
        const bool     enable1          = (request.pmode & 0x1ull) != 0ull;
        const bool     enable2          = (request.pmode & 0x2ull) != 0ull;
        const bool     mmod             = ((request.pmode >> 5u) & 0x1ull) != 0ull;
        const bool     slbg             = ((request.pmode >> 7u) & 0x1ull) != 0ull;
        const uint32_t alp              = static_cast<uint32_t>((request.pmode >> 8u) & 0xFFull);
        const bool     halfHeightBuffer = (request.smode2 & 0x3ull) == 0x3ull;

        const CrtcCircuit c1 = decodeCircuit(enable1, request.dispfb1, request.display1, halfHeightBuffer);
        const CrtcCircuit c2 = decodeCircuit(enable2, request.dispfb2, request.display2, halfHeightBuffer);

        // Extract CRTC BGCOLOR (low 24 bits: R | G<<8 | B<<16 -> RSX 0x00RRGGBB).
        const uint32_t bgR   = static_cast<uint32_t>(request.bgcolor & 0xFFu);
        const uint32_t bgG   = static_cast<uint32_t>((request.bgcolor >> 8u) & 0xFFu);
        const uint32_t bgB   = static_cast<uint32_t>((request.bgcolor >> 16u) & 0xFFu);
        const uint32_t bgRgb = (bgR << 16u) | (bgG << 8u) | bgB;

        bool presented = false;
        bool usedCpuStaging = false;
        PresentDumpInfo dumpInfo{};

        const uint64_t latchedCoopSeq = m_impl->coopCommitSeq.load(std::memory_order_acquire);
        const int activeCoopMode = m_impl->coopMode.load(std::memory_order_acquire);
        if (activeCoopMode != 0 && m_impl->coopHalvesAllocated) {
            const uint32_t f0 = m_impl->coopHalfFrontIdx[0].load(std::memory_order_acquire) & 1u;
            const uint32_t f1 = m_impl->coopHalfFrontIdx[1].load(std::memory_order_acquire) & 1u;
            const auto &topSrc = (activeCoopMode == 2) ? m_impl->coopHalves[f1][1] : m_impl->coopHalves[f0][0];
            const auto &botSrc = (activeCoopMode == 3) ? m_impl->coopHalves[f0][0] : m_impl->coopHalves[f1][1];
            if (topSrc.valid && botSrc.valid) {
                const uint32_t remapOpaque = GCM_TEXTURE_REMAP_MODE(
                    GCM_TEXTURE_REMAP_ORDER_XYXY,
                    GCM_TEXTURE_REMAP_COLOR_A, GCM_TEXTURE_REMAP_COLOR_R,
                    GCM_TEXTURE_REMAP_COLOR_G, GCM_TEXTURE_REMAP_COLOR_B,
                    GCM_TEXTURE_REMAP_TYPE_ONE, GCM_TEXTURE_REMAP_TYPE_REMAP,
                    GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP);
                const float fW = static_cast<float>(Impl::kCoopMaxW);
                const float fH = static_cast<float>(Impl::kCoopMaxH);
                const float tu1 = (static_cast<float>(std::min(topSrc.srcW, Impl::kCoopMaxW)) - 0.5f) / fW;
                const float tv1 = (static_cast<float>(std::min(topSrc.srcH, Impl::kCoopMaxH)) - 0.5f) / fH;
                const float bu1 = (static_cast<float>(std::min(botSrc.srcW, Impl::kCoopMaxW)) - 0.5f) / fW;
                const float bv1 = (static_cast<float>(std::min(botSrc.srcH, Impl::kCoopMaxH)) - 0.5f) / fH;
                const int topBlend = (activeCoopMode == 2) ? 1 : 0; // P1 dead => dark tint spectate P2
                const int botBlend = (activeCoopMode == 3) ? 1 : 0; // P2 dead => dark tint spectate P1
                constexpr uint32_t kSpecTint = 0x004A4A4Au;

                // Pixel-exact horizontal divider bar between P1 (top) and P2 (bottom) across 480p/720p/1080p
                const uint16_t dw = static_cast<uint16_t>(m_impl->dev.disp_w > 0u ? m_impl->dev.disp_w : 1280u);
                const uint16_t dh = static_cast<uint16_t>(m_impl->dev.disp_h > 0u ? m_impl->dev.disp_h : 720u);
                const uint16_t seamHalfPx = (dh >= 1000u) ? 2u : 1u;
                const float seamNdc = static_cast<float>(seamHalfPx * 2u) / static_cast<float>(dh);

                // Top half (P1: y in [+seamNdc..+1])
                rsx_blit_texture_to_display_rect(&m_impl->dev, topSrc.rsxOffset, Impl::kCoopPitch,
                                                 Impl::kCoopMaxW, Impl::kCoopMaxH, remapOpaque,
                                                 0.0f, 0.0f, tu1, tv1,
                                                 -1.0f, seamNdc, 1.0f, 1.0f,
                                                 1, 0, bgRgb, topBlend, kSpecTint, 1, 1);
                // Bottom half (P2: y in [-1..-seamNdc])
                rsx_blit_texture_to_display_rect(&m_impl->dev, botSrc.rsxOffset, Impl::kCoopPitch,
                                                 Impl::kCoopMaxW, Impl::kCoopMaxH, remapOpaque,
                                                 0.0f, 0.0f, bu1, bv1,
                                                 -1.0f, -1.0f, 1.0f, -seamNdc,
                                                 0, 0, bgRgb, botBlend, kSpecTint, 1, 0);
                rsx_clear_display_scissor_rect(&m_impl->dev, 0u, static_cast<uint16_t>((dh / 2u) - seamHalfPx),
                                               dw, static_cast<uint16_t>(seamHalfPx * 2u), 0x00101010u);

                // Crisp resolution-scaled corner tags & dead-player status banners
                const float ovScale = std::clamp(static_cast<float>(dh) / 720.0f, 0.75f, 1.5f);
                const float padLeft = 14.0f * ovScale;
                const float padTop  = 8.0f * ovScale;
                m_impl->DrawCoopOverlaySlot(0u, padLeft, padTop, ovScale);
                m_impl->DrawCoopOverlaySlot(1u, padLeft, static_cast<float>(dh / 2u) + padTop, ovScale);
                m_impl->DrawCoopOverlaySlot(2u, -1.0f, padTop, 1.25f * ovScale);
                if (activeCoopMode == 2)
                    m_impl->DrawCoopOverlaySlot(3u, -1.0f, static_cast<float>(dh / 4u) - 18.0f * ovScale, 1.5f * ovScale);
                else if (activeCoopMode == 3)
                    m_impl->DrawCoopOverlaySlot(4u, -1.0f, static_cast<float>((dh * 3u) / 4u) - 18.0f * ovScale, 1.5f * ovScale);

                m_impl->stats.lastDispFbp    = 0u;
                m_impl->stats.lastDispW      = topSrc.srcW;
                m_impl->stats.lastDispH      = topSrc.srcH;
                m_impl->stats.lastDispSource = 1u;
                m_impl->lastPresentedCoopSeq  = latchedCoopSeq;
                m_impl->lastPresentedCoopMode = activeCoopMode;
                presented = true;
            }
        }
        else if (activeCoopMode == 0) {
            m_impl->lastPresentedCoopMode = 0;
        }

        if (!presented) {
            if (c1.enabled && c2.enabled && !slbg && (c1.fbp != c2.fbp || c1.dby != c2.dby)) {
                const bool c2Ok = m_impl->BlitCircuitToDisplay(c2, bgRgb, true, 256, usedCpuStaging, dumpInfo);
                if (c2Ok) {
                    presented = true;
                    const int blendFactor = mmod ? static_cast<int>(alp) : 0x80;
                    if (blendFactor > 0) {
                        const int effBlend = (blendFactor >= 255) ? 256 : blendFactor;
                        m_impl->BlitCircuitToDisplay(c1, bgRgb, false, effBlend, usedCpuStaging, dumpInfo);
                    }
                } else {
                    presented = m_impl->BlitCircuitToDisplay(c1, bgRgb, true, 256, usedCpuStaging, dumpInfo);
                }
            } else if (c1.enabled) {
                presented = m_impl->BlitCircuitToDisplay(c1, bgRgb, true, 256, usedCpuStaging, dumpInfo);
            } else if (c2.enabled) {
                presented = m_impl->BlitCircuitToDisplay(c2, bgRgb, true, 256, usedCpuStaging, dumpInfo);
            }
        }

        // Fallbacks when CRTC display registers are unset or target FBP has no content yet.
        if (!presented && request.hasPreferredSource) {
            if (ColorTarget *prefRt = m_impl->FindColorTarget(request.preferredSource.fbp)) {
                if (prefRt->hasGpuContent) {
                    const uint32_t prefW = std::min<uint32_t>(
                        std::max<uint32_t>(request.preferredSource.fbw, 1u) * 64u, prefRt->width);
                    const uint32_t prefH = std::min<uint32_t>(m_impl->cfg.ps2Height, prefRt->height);
                    m_impl->BlitColorTargetToDisplay(*prefRt, 0u, 0u, prefW, prefH,
                                                     bgRgb, true, 256, dumpInfo);
                    presented = true;
                }
            }
        }

        if (!presented) {
            if (ColorTarget *recentRt = m_impl->FindMostRecentGpuColorTarget()) {
                const uint32_t cropW = std::min<uint32_t>(m_impl->cfg.ps2Width, recentRt->width);
                const uint32_t cropH = std::min<uint32_t>(m_impl->cfg.ps2Height, recentRt->height);
                m_impl->BlitColorTargetToDisplay(*recentRt, 0u, 0u, cropW, cropH,
                                                 bgRgb, true, 256, dumpInfo);
                presented = true;
            }
        }

        if (!presented) {
            // Nothing rendered yet: clear display backbuffer to CRTC BGCOLOR.
            rsx_blit_texture_to_display(&m_impl->dev, 0u, 0u, 0u, 0u, 0u,
                                        0.0f, 0.0f, 1.0f, 1.0f,
                                        m_impl->cfg.widescreen16x9 ? 1 : 0, bgRgb, 1, 256);
            m_impl->stats.lastDispFbp    = c1.enabled ? c1.fbp : (c2.enabled ? c2.fbp : 0u);
            m_impl->stats.lastDispW      = 0u;
            m_impl->stats.lastDispH      = 0u;
            m_impl->stats.lastDispSource = 0u;
        }

        // Fullscreen mode (Pause menu / God Reel / Toast / Stage Warp modal): draw slot 2 and modal menu slots 5..16.
        if (activeCoopMode == 0) {
            const uint32_t ovMask = m_impl->coopOverlayActiveMask.load(std::memory_order_acquire);
            if ((ovMask & (1u << 2u)) != 0u) {
                const uint16_t fdh = static_cast<uint16_t>(m_impl->dev.disp_h > 0u ? m_impl->dev.disp_h : 720u);
                const float fScale = std::clamp(static_cast<float>(fdh) / 720.0f, 0.75f, 1.5f);
                m_impl->DrawCoopOverlaySlot(2u, -1.0f, 10.0f * fScale, 1.25f * fScale);
            }
            const uint32_t menuMask = (ovMask >> Impl::kCoopMenuSlotBase) & ((1u << Impl::kCoopMenuSlotCount) - 1u);
            if (menuMask != 0u) {
                const uint16_t fdh = static_cast<uint16_t>(m_impl->dev.disp_h > 0u ? m_impl->dev.disp_h : 720u);
                const float fScale = std::clamp(static_cast<float>(fdh) / 720.0f, 0.75f, 1.5f);
                const float lineScale = 1.25f * fScale;
                const float rowStep   = (static_cast<float>(Impl::kCoopOvlH) + 3.0f) * lineScale;
                const float baseY     = 96.0f * fScale;
                for (uint32_t i = 0u; i < Impl::kCoopMenuSlotCount; ++i) {
                    if ((menuMask & (1u << i)) != 0u)
                        m_impl->DrawCoopOverlaySlot(Impl::kCoopMenuSlotBase + i, -1.0f, baseY + static_cast<float>(i) * rowStep, lineScale);
                }
            }
        }

        m_impl->stats.activeColorTargets = m_impl->CountActiveColorTargets();
        ++m_impl->stats.presents;

        // Optional debug PPM frame dump (zero cost unless GH_PS3_DUMP_DIR is set).
        m_impl->DumpFramePpmIfEnabled(dumpInfo);

        // Single backend label (RSX_LABEL_VTX_RING) + single rsxFlushBuffer (via rsx_present_flip_nowait)!
        uint32_t vtxSeq = 0u;
        {
            ScopedExclTimer profGate(g_rsxProfGateNs);
            vtxSeq = rsx_vtx_next_slice_noflush(&m_impl->dev);
        }
        m_impl->RecordSpuVtxFence(vtxSeq);
        m_impl->drawsSinceGate        = 0u;
        m_impl->drawsSinceFlush       = 0u;
        m_impl->texMissesSinceGate    = 0u;
        m_impl->texMissBytesSinceGate = 0u;
        rsx_present_flip_nowait(&m_impl->dev);
        const uint32_t prevLast = m_impl->lastPresentGateSeq.exchange(vtxSeq, std::memory_order_acq_rel);
        m_impl->prevPresentGateSeq.store(prevLast, std::memory_order_release);

        // Reset cached RSX pipeline state (XMB may clobber state across flips).
        m_impl->InvalidateRsxStateCache();
    }

    // Two-phase one-shot single-frame profiling (executed AFTER flip & state invalidation,
    // outside profPres so logging does not skew exclusive timing accumulators):
    //   Phase 0: heavy Event.rel cutscene DoF/heat-haze (rttHits >= 18000)
    //   Phase 1: live interactive Stage 1-1 gameplay (presents >= 2100)
    auto resetProfFrame = [&]() noexcept {
        m_impl->profDrawIdx        = 0u;
        m_impl->profRttLogs        = 0u;
        m_impl->profDateDraws = m_impl->profFbaDraws = m_impl->profPabeDraws = 0u;
        m_impl->profAdDraws = m_impl->profUnmappedBlend = m_impl->profWrapClamp = 0u;
        m_impl->profTexMissLogs    = 0u;
        m_impl->profSelfSnaps      = 0u;
        m_impl->profNonSelfBars    = 0u;
        m_impl->profScMerged       = 0u;
        m_impl->profCopySkipped    = 0u;
        m_impl->profSplitDst       = m_impl->profSplitTex   = m_impl->profSplitSc    = m_impl->profSplitBlend  = 0u;
        m_impl->profSplitDepth     = m_impl->profSplitMask  = m_impl->profSplitVp    = m_impl->profSplitSelfOv = 0u;
        m_impl->profSplitVtx       = m_impl->profSplitOther = 0u;
        m_impl->profFlushXfer      = m_impl->profFlushGate  = m_impl->profFlushSync  = m_impl->profFlushPres   = 0u;
        m_impl->profPass2          = 0u;
        m_impl->profTexContentHits = m_impl->profTexMissStale = m_impl->profTexMissEvict = m_impl->profTexMissCold = 0u;
        m_impl->profTexChStale     = m_impl->profTexChEvict   = m_impl->profTexChCold    = 0u;
        m_impl->profTexBlkHit      = m_impl->profTexBlkMiss   = 0u;
        m_impl->profTexBlkOv       = m_impl->profTexReuse     = 0u;
        m_impl->profResFastNs      = m_impl->profResClutNs    = m_impl->profResL1Ns      = 0ull;
        m_impl->profResHashNs      = m_impl->profResDecNs     = 0ull;
        m_impl->profResFastCnt     = m_impl->profResClutCnt   = m_impl->profResL1Cnt     = m_impl->profResHashCnt = 0u;
        m_impl->profLastSplit      = "start";
        m_impl->profSnapUpNs       = g_rsxProfUpNs.load(std::memory_order_relaxed);
        m_impl->profSnapResNs      = g_rsxProfResNs.load(std::memory_order_relaxed);
        m_impl->profSnapSubNs      = g_rsxProfSubNs.load(std::memory_order_relaxed);
        m_impl->profSnapFlNs       = g_rsxProfFlNs.load(std::memory_order_relaxed);
        m_impl->profSnapGateNs     = g_rsxProfGateNs.load(std::memory_order_relaxed);
        m_impl->profSnapPresNs     = g_rsxProfPresNs.load(std::memory_order_relaxed);
        m_impl->profSnapPresWaitNs = g_rsxProfPresWaitNs.load(std::memory_order_relaxed);
    };

    const bool s_profDrawEnabled = isProfDrawEnabled();
    if (s_profDrawEnabled && m_impl->profFrameState == 0 &&
        ((m_impl->profPhase == 0 && m_impl->stats.rttHits >= 18000u) ||
         (m_impl->profPhase == 1 && m_impl->stats.presents >= 2350u) ||
         (m_impl->profPhase == 2 && m_impl->stats.presents >= 2600u))) {
        m_impl->profFrameState = 1;
    } else if (s_profDrawEnabled && m_impl->profFrameState == 1) {
        m_impl->profFrameState = 2;
        resetProfFrame();
    } else if (s_profDrawEnabled && m_impl->profFrameState == 2) {
        const uint32_t minDraws = (m_impl->profPhase >= 1) ? 100u : 50u;
        const bool needHeavy = false;
        if (m_impl->profDrawIdx < minDraws || needHeavy) {
            // Skip odd/empty duplicate field and stay in recording state for the next real 3D frame!
            resetProfFrame();
        } else {
            const double tUp       = static_cast<double>(ps3::vsync::ticksToNs(g_rsxProfUpNs.load(std::memory_order_relaxed)       - m_impl->profSnapUpNs))       * 1e-6;
            const double tRes      = static_cast<double>(ps3::vsync::ticksToNs(g_rsxProfResNs.load(std::memory_order_relaxed)      - m_impl->profSnapResNs))      * 1e-6;
            const double tSub      = static_cast<double>(ps3::vsync::ticksToNs(g_rsxProfSubNs.load(std::memory_order_relaxed)      - m_impl->profSnapSubNs))      * 1e-6;
            const double tFl       = static_cast<double>(ps3::vsync::ticksToNs(g_rsxProfFlNs.load(std::memory_order_relaxed)       - m_impl->profSnapFlNs))       * 1e-6;
            const double tGate     = static_cast<double>(ps3::vsync::ticksToNs(g_rsxProfGateNs.load(std::memory_order_relaxed)     - m_impl->profSnapGateNs))     * 1e-6;
            const double tPres     = static_cast<double>(ps3::vsync::ticksToNs(g_rsxProfPresNs.load(std::memory_order_relaxed)     - m_impl->profSnapPresNs))     * 1e-6;
            const double tPresWait = static_cast<double>(ps3::vsync::ticksToNs(g_rsxProfPresWaitNs.load(std::memory_order_relaxed) - m_impl->profSnapPresWaitNs)) * 1e-6;
            godhand::ps3::ttyLog(
                "[PROF-FRAME SUMMARY phase=%d] pres=%llu draws=%u pass2=%u selfSnaps=%u nonSelfBars=%u scMerged=%u copySkip=%u "
                "splits(dst=%u tex=%u sc=%u blend=%u depth=%u cmask=%u vp=%u selfOv=%u vtx=%u other=%u "
                "flushXfer=%u flushGate=%u flushSync=%u flushPres=%u) "
                "texM(contentHit=%u stale=%u evict=%u cold=%u blkOv=%u reuse=%u) "
                "ms(tUp=%.2f tRes=%.2f tSub=%.2f tFl=%.2f tGate=%.2f tPres=%.2f tPresWait=%.2f)",
                m_impl->profPhase,
                static_cast<unsigned long long>(m_impl->stats.presents),
                m_impl->profDrawIdx, m_impl->profPass2, m_impl->profSelfSnaps, m_impl->profNonSelfBars,
                m_impl->profScMerged, m_impl->profCopySkipped,
                m_impl->profSplitDst, m_impl->profSplitTex, m_impl->profSplitSc, m_impl->profSplitBlend,
                m_impl->profSplitDepth, m_impl->profSplitMask, m_impl->profSplitVp, m_impl->profSplitSelfOv,
                m_impl->profSplitVtx, m_impl->profSplitOther,
                m_impl->profFlushXfer, m_impl->profFlushGate, m_impl->profFlushSync, m_impl->profFlushPres,
                m_impl->profTexContentHits, m_impl->profTexMissStale, m_impl->profTexMissEvict,
                m_impl->profTexMissCold, m_impl->profTexBlkOv, m_impl->profTexReuse,
                tUp, tRes, tSub, tFl, tGate, tPres, tPresWait);
            godhand::ps3::ttyLog(
                "[PROF-RES phase=%d] fast=%.2fms(%u) clut=%.2fms(%u) l1=%.2fms(%u) hash=%.2fms(%u) dec=%.2fms "
                "chReason(stale=%u evict=%u cold=%u) blkHash(hit=%u miss=%u)",
                m_impl->profPhase,
                static_cast<double>(ps3::vsync::ticksToNs(m_impl->profResFastNs)) * 1e-6, m_impl->profResFastCnt,
                static_cast<double>(ps3::vsync::ticksToNs(m_impl->profResClutNs)) * 1e-6, m_impl->profResClutCnt,
                static_cast<double>(ps3::vsync::ticksToNs(m_impl->profResL1Ns))   * 1e-6, m_impl->profResL1Cnt,
                static_cast<double>(ps3::vsync::ticksToNs(m_impl->profResHashNs)) * 1e-6, m_impl->profResHashCnt,
                static_cast<double>(ps3::vsync::ticksToNs(m_impl->profResDecNs))  * 1e-6,
                m_impl->profTexChStale, m_impl->profTexChEvict, m_impl->profTexChCold,
                m_impl->profTexBlkHit, m_impl->profTexBlkMiss);
            godhand::ps3::ttyLog(
                "[PROF-GS-AUDIT phase=%d] date=%u fba=%u pabe=%u adBlend=%u unmappedBlend=%u wrapClamp=%u "
                "pmode=0x%llx c1(en=%d fbp=%u psm=%u) c2(en=%d fbp=%u psm=%u)",
                m_impl->profPhase, m_impl->profDateDraws, m_impl->profFbaDraws, m_impl->profPabeDraws,
                m_impl->profAdDraws, m_impl->profUnmappedBlend, m_impl->profWrapClamp,
                static_cast<unsigned long long>(request.pmode),
                ((request.pmode & 1ull) != 0ull) ? 1 : 0,
                static_cast<unsigned>((request.dispfb1 & 0x1FFull)),
                static_cast<unsigned>((request.dispfb1 >> 15u) & 0x1Fu),
                ((request.pmode & 2ull) != 0ull) ? 1 : 0,
                static_cast<unsigned>((request.dispfb2 & 0x1FFull)),
                static_cast<unsigned>((request.dispfb2 >> 15u) & 0x1Fu));
            ++m_impl->profPhase;
            m_impl->profFrameState = (m_impl->profPhase < 3) ? 0 : 3;
        }
    }

    // Self-presented natively via RSX -> return empty PresentationFrame{}.
    return {};
}

bool GSRsxBackend::ClearFramebuffer(const GSContext &context, uint32_t rgba)
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    if (m_impl->profFrameState == 2 && m_impl->hasBatch) {
        ++m_impl->profSplitOther;
        m_impl->profLastSplit = "clear";
    }
    m_impl->FlushAllPending();
    m_impl->lastRttCopyValid = false;
    m_impl->lastRttCopyUsedByRefract = false;
    m_impl->refractRectCount = 0u;
    m_impl->cachedSubmit.valid = false;
    if (!m_impl->EnsureRsxInit())
        return false;

    const uint32_t dstFbp = context.frame.fbp & 0x1FFu;
    const uint32_t dstFbw = std::max<uint32_t>(context.frame.fbw, 1u);
    const uint32_t dstZbp = context.zbuf.zbp & 0x1FFu;

    ColorTarget *dstRt = m_impl->GetOrCreateColorTarget(dstFbp, dstFbw, context.frame.psm);
    DepthTarget *dstZt = dstRt ? m_impl->GetOrCreateDepthTarget(dstZbp, dstRt->width) : nullptr;
    if (!dstRt || !dstZt)
        return false;

    const uint32_t rtW   = dstRt->width;
    const uint32_t rtH   = dstRt->height;
    const uint32_t rawY1 = static_cast<uint32_t>(context.scissor.y1) + 1u;
    const uint32_t scX0  = std::min<uint32_t>(context.scissor.x0, rtW);
    const uint32_t scY0  = std::min<uint32_t>(context.scissor.y0, rtH);
    const uint32_t scX1  = std::min<uint32_t>(static_cast<uint32_t>(context.scissor.x1) + 1u, rtW);
    const uint32_t scY1  = std::min<uint32_t>(rawY1, rtH);
    if (scX0 >= scX1 || scY0 >= scY1) {
        ++m_impl->stats.scissorSkips;
        return true;
    }

    m_impl->ObserveTargetHeight(*dstRt, rawY1);

    const uint32_t colorMask = mapColorMask(context.frame.fbmsk, context.frame.psm);
    const uint32_t rgbMask   = GCM_COLOR_MASK_R | GCM_COLOR_MASK_G | GCM_COLOR_MASK_B;
    const bool fullClear = (scX0 == 0u && scY0 == 0u &&
                            scX1 >= rtW && scY1 >= std::min<uint32_t>(rtH, 448u) &&
                            (colorMask & rgbMask) == rgbMask);
    if (!fullClear && m_impl->IsTargetCpuFresher(*dstRt)) {
        m_impl->SyncCpuVramToColorTarget(*dstRt, *dstZt);
    }

    if (!m_impl->rtTargetBound || m_impl->boundDstFbp != dstFbp || m_impl->boundDstZbp != dstZbp) {
        rsx_bind_color_depth_target(&m_impl->dev,
                                    dstRt->rsxOffset, dstRt->pitch,
                                    dstZt->rsxOffset, dstZt->pitch,
                                    rtW, rtH);
        m_impl->rtTargetBound = true;
        m_impl->boundDstFbp   = dstFbp;
        m_impl->boundDstZbp   = dstZbp;
        m_impl->boundRtW      = rtW;
        m_impl->boundRtH      = rtH;
        m_impl->scissorDirty  = true;
    }

    uint8_t r = static_cast<uint8_t>(rgba & 0xFFu);
    uint8_t g = static_cast<uint8_t>((rgba >> 8u) & 0xFFu);
    uint8_t b = static_cast<uint8_t>((rgba >> 16u) & 0xFFu);
    uint8_t a = static_cast<uint8_t>((rgba >> 24u) & 0xFFu);
    if ((context.fba & 1ull) != 0ull && context.frame.psm != GS_PSM_CT24)
        a |= 0x80u;

    const uint32_t argb = (static_cast<uint32_t>(a) << 24u) |
                          (static_cast<uint32_t>(r) << 16u) |
                          (static_cast<uint32_t>(g) << 8u) |
                          static_cast<uint32_t>(b);

    gcmContextData *ctx = m_impl->dev.ctx;
    rsxkit_reserve(ctx, 64u);
    rsxSetScissor(ctx, static_cast<u16>(scX0), static_cast<u16>(scY0),
                  static_cast<u16>(scX1 - scX0), static_cast<u16>(scY1 - scY0));
    rsxSetColorMask(ctx, colorMask);
    rsxSetClearColor(ctx, argb);
    // PS2 ClearFramebuffer clears ONLY color — NEVER wipe the Z/S buffer!
    rsxClearSurface(ctx, GCM_CLEAR_R | GCM_CLEAR_G | GCM_CLEAR_B | GCM_CLEAR_A);

    dstRt->hasGpuContent   = true;
    dstRt->gpuWriteEpoch   = ++m_impl->globalEpoch;
    dstRt->needsTexBarrier = true;
    dstRt->lastUseStamp    = ++m_impl->rtUseClock;

    m_impl->scissorDirty   = true;
    m_impl->colorMaskDirty = true;
    ++m_impl->stats.clears;
    return true;
}

uint32_t GSRsxBackend::ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes)
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    if (!dst || maxBytes == 0u || m_impl->localToHostReadPos >= m_impl->localToHostBuffer.size())
        return 0u;
    const size_t avail = m_impl->localToHostBuffer.size() - m_impl->localToHostReadPos;
    const size_t count = std::min<size_t>(maxBytes, avail);
    std::memcpy(dst, m_impl->localToHostBuffer.data() + m_impl->localToHostReadPos, count);
    m_impl->localToHostReadPos += count;
    m_impl->transferState.localToHostPendingBytes =
        m_impl->localToHostBuffer.size() - m_impl->localToHostReadPos;
    return static_cast<uint32_t>(count);
}

uint32_t GSRsxBackend::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    if (__builtin_expect(m_impl->fmvSlot.active && !m_impl->fmvSlot.vramMaterialized, 0))
        const_cast<Impl *>(m_impl.get())->MaterializeFmvSlotToVram(false);
    if (__builtin_expect(m_impl->deferredUploadCount > 0u, 0))
        const_cast<Impl *>(m_impl.get())->MaterializeAllDeferredUploads();
    return m_impl->ReadVramUnlocked(psm, base, bw, x, y);
}

void GSRsxBackend::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    if (!m_impl->vram)
        return;
    if (__builtin_expect(m_impl->fmvSlot.active && !m_impl->fmvSlot.vramMaterialized, 0))
        m_impl->MaterializeFmvSlotToVram(true);
    if (__builtin_expect(m_impl->deferredUploadCount > 0u, 0))
        m_impl->MaterializeAllDeferredUploads();
    uint64_t touched[kGsPageWords]{};
    const uint32_t a = m_impl->WriteVramRaw(psm, base, bw, x, y, value);
    markPageBit(touched, a);
    m_impl->CommitDirtyPages(touched, false, nullptr,
                             psmWriteChannelMask(static_cast<uint8_t>(psm & 0x3Fu)));
}

void GSRsxBackend::SnapshotVram(std::vector<uint8_t> &out) const
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    if (!m_impl->vram || m_impl->vramSize == 0u) {
        out.clear();
        return;
    }
    if (__builtin_expect(m_impl->fmvSlot.active && !m_impl->fmvSlot.vramMaterialized, 0))
        const_cast<Impl *>(m_impl.get())->MaterializeFmvSlotToVram(false);
    if (__builtin_expect(m_impl->deferredUploadCount > 0u, 0))
        const_cast<Impl *>(m_impl.get())->MaterializeAllDeferredUploads();
    out.resize(m_impl->vramSize);
    std::memcpy(out.data(), m_impl->vram, m_impl->vramSize);
}

GSTransferSnapshot GSRsxBackend::GetTransferSnapshot() const
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    GSTransferSnapshot snap = m_impl->transferState;
    snap.localToHostPendingBytes =
        (m_impl->localToHostReadPos < m_impl->localToHostBuffer.size())
            ? (m_impl->localToHostBuffer.size() - m_impl->localToHostReadPos)
            : 0u;
    return snap;
}

bool GSRsxBackend::ExportState(GSBackendState &out)
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    m_impl->MaterializePendingClut();
    if (m_impl->fmvSlot.active && !m_impl->fmvSlot.vramMaterialized)
        m_impl->MaterializeFmvSlotToVram(false);
    if (m_impl->deferredUploadCount > 0u)
        m_impl->MaterializeAllDeferredUploads();
    out.clut               = m_impl->clut;
    out.clutCbp            = m_impl->clutCbp;
    out.cachePageBase      = UINT32_MAX;
    out.cacheBytes.fill(0u);
    out.transfer           = m_impl->transfer;
    out.transferState      = m_impl->transferState;
    out.localToHost        = m_impl->localToHostBuffer;
    out.localToHostReadPos = static_cast<uint64_t>(m_impl->localToHostReadPos);
    return true;
}

bool GSRsxBackend::ImportState(const GSBackendState &state)
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    m_impl->FlushAllPending();
    m_impl->lastRttCopyValid = false;
    m_impl->lastRttCopyUsedByRefract = false;
    m_impl->refractRectCount = 0u;
    if (m_impl->rsxReady.load(std::memory_order_acquire)) {
        rsx_finish(&m_impl->dev);
        m_impl->ResetGpuTargets();
    }
    m_impl->clut               = state.clut;
    m_impl->clutCbp            = state.clutCbp;
    ++m_impl->clutVersion;
    m_impl->lastClutLoadValid  = false;
    m_impl->lastClutBlockCount = 0u;
    for (auto &cv : m_impl->clutVramCache) {
        cv.valid      = false;
        cv.lastPalIdx = UINT32_MAX;
    }
    m_impl->clutVramClock       = 1u;
    m_impl->activeClutVramIdx   = -1;
    m_impl->pendingClutVramIdx  = -1;
    m_impl->fastClutHashValid   = false;
    m_impl->fastClutVramSlotIdx = UINT32_MAX;
    for (auto &cp : m_impl->clutPalCache) {
        cp.valid    = false;
        cp.atlasRow = UINT16_MAX;
        cp.atlasGen = 0u;
    }
    if (++m_impl->clutAtlasGen == 0u)
        m_impl->clutAtlasGen = 1u;
    m_impl->clutRowOwnerPal.fill(UINT16_MAX);
    m_impl->clutRowUseSeq.fill(0u);
    m_impl->clutAtlasCursor    = 0u;
    m_impl->fmvSlot.active           = false;
    m_impl->fmvSlot.vramMaterialized = true;
    m_impl->fmvSlot.boundSinceWrite  = false;
    m_impl->fmvSlot.writeEpoch       = 0u;
    m_impl->fmvSlot.bufUseSeq[0]     = 0u;
    m_impl->fmvSlot.bufUseSeq[1]     = 0u;
    for (auto &du : m_impl->deferredUploads) {
        du.active      = false;
        du.isOwnedCopy    = false;
        du.blkMaskTrimmed = false;
        du.isNonRdram     = false;
        du.bucketBits     = 0ull;
        du.srcSlotIdx     = UINT32_MAX;
    }
    for (uint32_t w = 0u; w < kDeferredMaskWords; ++w)
        m_impl->deferredActiveMask[w] = 0ull;
    std::memset(m_impl->deferredBucketMask, 0, sizeof(m_impl->deferredBucketMask));
    m_impl->deferredUploadCount   = 0u;
    m_impl->deferredNonRdramCount = 0u;
    m_impl->deferredOwnedBytes    = 0u;
    for (auto &ru : m_impl->recentSrcUploads) {
        ru.dbp     = 0u;
        ru.slotIdx = UINT32_MAX;
        ru.epoch   = 0u;
    }
    m_impl->recentSrcUploadCursor = 0u;
    for (auto &sc : m_impl->srcTexHashCache) {
        sc.valid        = false;
        sc.hasSrcHash   = false;
        sc.hasConsumed  = false;
        sc.multiUse     = false;
        sc.exactStreak  = 0u;
        sc.fastHitCount = 0u;
        sc.blkMask      = BlockMask{};
    }
    m_impl->srcTexEaClock = 1u;
    for (auto &ea : m_impl->srcTexEaCache) {
        ea.valid   = false;
        ea.blkMask = BlockMask{};
    }
    m_impl->lastClutPal        = nullptr;
    m_impl->clutPalClock       = 1u;
    m_impl->lastResolvedEntry  = nullptr;
    m_impl->transfer           = state.transfer;
    m_impl->transferState      = state.transferState;
    m_impl->localToHostBuffer  = state.localToHost;
    m_impl->localToHostReadPos = static_cast<size_t>(state.localToHostReadPos);
    uint64_t allPages[kGsPageWords];
    for (uint32_t w = 0u; w < kGsPageWords; ++w)
        allPages[w] = ~0ull;
    m_impl->CommitDirtyPages(allPages, true, nullptr, kChanBoth);
    m_impl->blockHashEpoch.fill(UINT32_MAX);
    m_impl->blockHashMode.fill(0u);
    for (uint32_t b = 0u; b < kPageHashBanks; ++b) {
        m_impl->pageHashEpoch[b].fill(UINT32_MAX);
        m_impl->pageHashMode[b].fill(0u);
    }
    for (auto &vh : m_impl->vramHashCache)
        vh.valid = false;
    m_impl->vramHashClock = 1u;
    m_impl->uploadDedupTags.fill(UploadDedupTag{});
    for (auto &slot : m_impl->uploadDedup) {
        slot.hasFullHash = false;
        slot.missStreak = 0u;
        slot.exactHitStreak = 0u;
        slot.fastHitCount = 0u;
        slot.srcEa = 0ull;
        slot.blkMask = BlockMask{};
    }
    for (auto &pc : m_impl->prepCache)
        pc.valid = false;
    m_impl->ResetTexCacheAndAllocator();
    m_impl->cachedSubmit.valid = false;
    m_impl->texCacheNeedsInvalidate = true;
    return true;
}

bool GSRsxBackend::IsRsxInitialized() const
{
    return m_impl->rsxReady.load(std::memory_order_acquire);
}

void GSRsxBackend::SetWidescreen16x9(bool enabled)
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    m_cfg.widescreen16x9 = enabled;
    m_impl->cfg.widescreen16x9 = enabled;
}

void GSRsxBackend::SetHalfPixelOffset(float offsetX, float offsetY)
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    m_cfg.halfPixelOffsetX = offsetX;
    m_cfg.halfPixelOffsetY = offsetY;
    m_impl->cfg.halfPixelOffsetX = offsetX;
    m_impl->cfg.halfPixelOffsetY = offsetY;
    m_impl->cachedSubmit.valid = false;
    for (auto &pc : m_impl->prepCache)
        pc.valid = false;
}

RsxBackendStats GSRsxBackend::GetStats() const
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    RsxBackendStats out = m_impl->stats;
    out.texRingWraps     = m_impl->dev.tex_ring_wraps;
    out.texPoolUsedBytes = (m_impl->texBuddy.usedBytes >= m_impl->texBuddy.readyBytes)
                               ? (m_impl->texBuddy.usedBytes - m_impl->texBuddy.readyBytes)
                               : m_impl->texBuddy.usedBytes;
    out.texPoolCapBytes  = m_impl->dev.tex_pool_size;
    return out;
}

RsxVramLayout GSRsxBackend::GetVramLayout() const
{
    return m_impl->dev.layout;
}

const RsxDevice *GSRsxBackend::GetRsxDevice() const
{
    return &m_impl->dev;
}

uint32_t GSRsxBackend::QueryRetiredSpuVtxTail(uint32_t curPpuVtxTail) noexcept
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    return m_impl->QueryRetiredSpuVtxTail(curPpuVtxTail);
}

void GSRsxBackend::ForceFlushSpuVtxFence() noexcept
{
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    m_impl->EmitSpuVtxMidFrameFence();
}

extern "C" {
uint64_t rsx_prof_up_ns(void)
{
    return ps3::vsync::ticksToNs(g_rsxProfUpNs.load(std::memory_order_relaxed));
}
uint64_t rsx_prof_res_ns(void)
{
    return ps3::vsync::ticksToNs(g_rsxProfResNs.load(std::memory_order_relaxed));
}
uint64_t rsx_prof_sub_ns(void)
{
    return ps3::vsync::ticksToNs(g_rsxProfSubNs.load(std::memory_order_relaxed));
}
uint64_t rsx_prof_fl_ns(void)
{
    return ps3::vsync::ticksToNs(g_rsxProfFlNs.load(std::memory_order_relaxed));
}
uint64_t rsx_prof_gate_ns(void)
{
    return ps3::vsync::ticksToNs(g_rsxProfGateNs.load(std::memory_order_relaxed));
}
uint64_t rsx_prof_pres_ns(void)
{
    return ps3::vsync::ticksToNs(g_rsxProfPresNs.load(std::memory_order_relaxed));
}
uint64_t rsx_prof_pres_wait_ns(void)
{
    return ps3::vsync::ticksToNs(g_rsxProfPresWaitNs.load(std::memory_order_relaxed));
}
uint64_t rsx_prof_pres_gpu_wait_ns(void)
{
    return ps3::vsync::ticksToNs(g_rsxProfPresGpuWaitNs.load(std::memory_order_relaxed));
}
uint64_t rsx_prof_tex_content_hits(void)
{
    return g_rsxProfTexContentHits.load(std::memory_order_relaxed);
}
uint64_t rsx_prof_up_dedup_hits(void)
{
    return g_rsxProfUpDedupHits.load(std::memory_order_relaxed);
}
uint64_t rsx_prof_up_chunked(void)
{
    return g_rsxProfUpChunked.load(std::memory_order_relaxed);
}
uint64_t rsx_prof_up_blkov(void)
{
    return g_rsxProfUpBlkOv.load(std::memory_order_relaxed);
}
uint64_t rsx_prof_src_tex_hits(void)
{
    return g_rsxProfSrcTexHits.load(std::memory_order_relaxed);
}
uint64_t rsx_prof_def_mat(void)
{
    return g_rsxProfDefMat.load(std::memory_order_relaxed);
}
uint64_t rsx_prof_self_snaps(void)
{
    return g_rsxProfSelfSnaps.load(std::memory_order_relaxed);
}
uint64_t rsx_prof_nonself_bars(void)
{
    return g_rsxProfNonSelfBars.load(std::memory_order_relaxed);
}

void *ps3RsxGetSpuVtxRing(uint32_t *outCapVerts)
{
    if (outCapVerts)
        *outCapVerts = 0u;
    static const bool enabled = []() noexcept
    {
        const char *v = std::getenv("PS2X_SPU_DIRECT_RSX");
        return !(v && v[0] == '0');
    }();
    if (!enabled)
        return nullptr;
    GSRsxBackend *active = s_activeRsxBackend;
    if (!active || !active->IsRsxInitialized())
        return nullptr;
    const RsxDevice *dev = active->GetRsxDevice();
    if (!dev || !dev->spu_vtx_mem || dev->spu_vtx_size == 0u)
        return nullptr;
    if (outCapVerts)
        *outCapVerts = dev->spu_vtx_size / static_cast<uint32_t>(sizeof(RsxGsVertex));
    return dev->spu_vtx_mem;
}

uint32_t ps3RsxQueryRetiredSpuVtxTail(uint32_t curPpuVtxTail)
{
    GSRsxBackend *active = s_activeRsxBackend;
    if (!active)
        return curPpuVtxTail;
    return active->QueryRetiredSpuVtxTail(curPpuVtxTail);
}

void ps3RsxForceFlushSpuVtxFence(void)
{
    GSRsxBackend *active = s_activeRsxBackend;
    if (active)
        active->ForceFlushSpuVtxFence();
}

void ps3RsxSetRdramRange(const void *base, uint32_t sizeBytes)
{
    if (base && sizeBytes > 0u) {
        s_eeRdramBase = reinterpret_cast<uintptr_t>(base);
        s_eeRdramEnd  = s_eeRdramBase + static_cast<uintptr_t>(sizeBytes);
    } else {
        s_eeRdramBase = 0u;
        s_eeRdramEnd  = 0u;
    }
}

int ps3RsxCoopCaptureHalf(int halfIdx, uint32_t preferFbp, uint32_t cropW, uint32_t cropH)
{
    GSRsxBackend *active = s_activeRsxBackend;
    if (!active)
        return 0;
    return active->CoopCaptureHalf(halfIdx, preferFbp, cropW, cropH) ? 1 : 0;
}

int ps3RsxCoopClearCurrentTarget(uint32_t preferFbp, uint32_t preferZbp, uint32_t rgba)
{
    GSRsxBackend *active = s_activeRsxBackend;
    if (!active)
        return 0;
    return active->CoopClearCurrentTarget(preferFbp, preferZbp, rgba) ? 1 : 0;
}

void ps3RsxCoopCommitFrame(int mode, uint32_t cropW, uint32_t cropH)
{
    GSRsxBackend *active = s_activeRsxBackend;
    if (active)
        active->CoopCommitFrame(mode, cropW, cropH);
}

void ps3RsxCoopCommitSingleHalf(int halfIdx, int mode, uint32_t cropW, uint32_t cropH)
{
    GSRsxBackend *active = s_activeRsxBackend;
    if (active)
        active->CoopCommitSingleHalf(halfIdx, mode, cropW, cropH);
}

void ps2xPs3NotifyCoopCommit(void) noexcept;

bool ps3RsxShouldSkipDuplicateCoopPresent(void) noexcept
{
    GSRsxBackend *active = s_activeRsxBackend;
    return active ? active->ShouldSkipDuplicateCoopPresent() : false;
}

void ps3RsxCoopSetOverlayText(int slot, const char *text, uint32_t argbColor, uint32_t bgArgb)
{
    GSRsxBackend *active = s_activeRsxBackend;
    if (active)
        active->CoopSetOverlayText(slot, text, argbColor, bgArgb);
}

float ps3RsxGetDisplayAspect(void)
{
    GSRsxBackend *active = s_activeRsxBackend;
    if (active) {
        const RsxDevice *dev = active->GetRsxDevice();
        if (dev && dev->disp_aspect > 0.5f && dev->disp_aspect < 4.0f)
            return dev->disp_aspect;
    }
    return 16.0f / 9.0f;
}
}

bool GSRsxBackend::CoopCaptureHalf(int halfIdx, uint32_t preferFbp, uint32_t cropW, uint32_t cropH) noexcept
{
    if (halfIdx < 0 || halfIdx > 1)
        return false;
    if (!ps2x::asyncvif::onWorker())
        ps2x::asyncvif::notifyEeWaitingOnWorker();
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    m_impl->FlushAllPending();
    if (!m_impl->EnsureRsxInit() || !m_impl->EnsureCoopHalvesAllocated())
        return false;

    ColorTarget *srcRt = nullptr;
    if (preferFbp < 512u) {
        ColorTarget *cand = m_impl->FindColorTarget(preferFbp);
        if (cand && cand->hasGpuContent && cand->width >= 256u)
            srcRt = cand;
    }
    if (!srcRt && m_impl->boundDstFbp < 512u) {
        ColorTarget *cand = m_impl->FindColorTarget(m_impl->boundDstFbp);
        if (cand && cand->hasGpuContent && cand->width >= 512u)
            srcRt = cand;
    }
    if (!srcRt)
        srcRt = m_impl->FindMostRecentGpuColorTarget();
    if (!srcRt || !srcRt->allocated || srcRt->width == 0u || srcRt->height == 0u)
        return false;

    const uint32_t wi = m_impl->coopHalfWriteIdx[halfIdx] & 1u;
    Impl::CoopHalfTex &dst = m_impl->coopHalves[wi][halfIdx];
    const uint32_t copyW = std::min<uint32_t>(std::min<uint32_t>(cropW > 0u ? cropW : srcRt->width, srcRt->width), Impl::kCoopMaxW);
    const uint32_t copyH = std::min<uint32_t>(std::min<uint32_t>(cropH > 0u ? cropH : m_impl->cfg.ps2Height, srcRt->height), Impl::kCoopMaxH);

    // Wait for RSX to complete rendering into srcRt before VRAM->VRAM copy.
    rsxkit_reserve(m_impl->dev.ctx, 128u);
    rsxSetWaitForIdle(m_impl->dev.ctx);
    rsx_bind_color_depth_target(&m_impl->dev,
                                dst.rsxOffset, Impl::kCoopPitch,
                                m_impl->dev.ps2_depth_off, m_impl->dev.ps2_depth_pitch,
                                copyW, copyH);
    rsxSetScissor(m_impl->dev.ctx, 0u, 0u, static_cast<u16>(copyW), static_cast<u16>(copyH));

    const float u1 = static_cast<float>(copyW) / static_cast<float>(srcRt->width);
    const float v1 = static_cast<float>(copyH) / static_cast<float>(srcRt->height);
    const uint32_t remapOpaque = GCM_TEXTURE_REMAP_MODE(
        GCM_TEXTURE_REMAP_ORDER_XYXY,
        GCM_TEXTURE_REMAP_COLOR_A, GCM_TEXTURE_REMAP_COLOR_R,
        GCM_TEXTURE_REMAP_COLOR_G, GCM_TEXTURE_REMAP_COLOR_B,
        GCM_TEXTURE_REMAP_TYPE_ONE, GCM_TEXTURE_REMAP_TYPE_REMAP,
        GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP);
    rsx_blit_texture_to_current_target_ex(&m_impl->dev,
                                          srcRt->rsxOffset, srcRt->pitch,
                                          srcRt->width, srcRt->height,
                                          remapOpaque,
                                          0.0f, 0.0f, u1, v1,
                                          0 /* exact 1:1 nearest copy */,
                                          1 /* invalidate texture cache */);
    dst.srcW  = copyW;
    dst.srcH  = copyH;
    dst.valid = true;

    m_impl->rtTargetBound = false;
    m_impl->InvalidateRsxStateCache();
    ++m_impl->stats.vramBlits;
    return true;
}

bool GSRsxBackend::CoopClearCurrentTarget(uint32_t preferFbp, uint32_t preferZbp, uint32_t rgba) noexcept
{
    if (!ps2x::asyncvif::onWorker())
        ps2x::asyncvif::notifyEeWaitingOnWorker();
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    m_impl->FlushAllPending();
    m_impl->lastRttCopyValid = false;
    m_impl->lastRttCopyUsedByRefract = false;
    m_impl->refractRectCount = 0u;
    m_impl->cachedSubmit.valid = false;
    if (!m_impl->EnsureRsxInit())
        return false;

    const uint32_t fbp = (preferFbp < 512u) ? preferFbp : (m_impl->boundDstFbp < 512u ? m_impl->boundDstFbp : 0u);
    ColorTarget *dstRt = m_impl->FindColorTarget(fbp);
    if (!dstRt)
        dstRt = m_impl->FindMostRecentGpuColorTarget();
    if (!dstRt)
        return false;

    const uint8_t r = static_cast<uint8_t>(rgba & 0xFFu);
    const uint8_t g = static_cast<uint8_t>((rgba >> 8u) & 0xFFu);
    const uint8_t b = static_cast<uint8_t>((rgba >> 16u) & 0xFFu);
    const uint8_t a = static_cast<uint8_t>((rgba >> 24u) & 0xFFu);
    const uint32_t argb = (static_cast<uint32_t>(a) << 24u) |
                          (static_cast<uint32_t>(r) << 16u) |
                          (static_cast<uint32_t>(g) << 8u) |
                          static_cast<uint32_t>(b);

    gcmContextData *ctx = m_impl->dev.ctx;
    // Wait for any prior CoopCaptureHalf() texture read of dstRt to retire before clearing it.
    rsxkit_reserve(ctx, 128u);
    rsxSetWaitForIdle(ctx);
    rsxSetColorMask(ctx, GCM_COLOR_MASK_B | GCM_COLOR_MASK_G |
                         GCM_COLOR_MASK_R | GCM_COLOR_MASK_A);
    rsxSetDepthWriteEnable(ctx, GCM_TRUE);
    rsxSetClearColor(ctx, argb);
    rsxSetClearDepthStencil(ctx, 0x00000000u); // PS2 reverse-Z far plane = 0

    DepthTarget *primaryZt = nullptr;
    bool clearedColor = false;
    if (preferZbp < 512u) {
        primaryZt = m_impl->GetOrCreateDepthTarget(preferZbp, dstRt->width);
        if (!primaryZt)
            return false;
        rsx_bind_color_depth_target(&m_impl->dev,
                                    dstRt->rsxOffset, dstRt->pitch,
                                    primaryZt->rsxOffset, primaryZt->pitch,
                                    dstRt->width, dstRt->height);
        rsxSetScissor(ctx, 0u, 0u, static_cast<u16>(dstRt->width), static_cast<u16>(dstRt->height));
        rsxClearSurface(ctx, GCM_CLEAR_R | GCM_CLEAR_G | GCM_CLEAR_B |
                             GCM_CLEAR_A | GCM_CLEAR_Z | GCM_CLEAR_S);
        clearedColor = true;
    } else {
        // Auto mode (0xFFFF): CoopCaptureHalf() invalidated boundDstZbp right before us, and
        // God Hand uses ZBP=0xF8 (not 0xE0). Clear every active DepthTarget compatible with dstRt
        // so P2 never sees P1's stale reverse-Z depth buffer regardless of stage ZBP layout.
        for (auto &d : m_impl->depthTargets) {
            if (!d.allocated || !d.vramPtr || d.width < dstRt->width || d.height < dstRt->height)
                continue;
            rsxkit_reserve(ctx, 96u);
            rsx_bind_color_depth_target(&m_impl->dev,
                                        dstRt->rsxOffset, dstRt->pitch,
                                        d.rsxOffset, d.pitch,
                                        dstRt->width, dstRt->height);
            rsxSetScissor(ctx, 0u, 0u, static_cast<u16>(dstRt->width), static_cast<u16>(dstRt->height));
            const uint32_t mask = clearedColor
                ? (GCM_CLEAR_Z | GCM_CLEAR_S)
                : (GCM_CLEAR_R | GCM_CLEAR_G | GCM_CLEAR_B | GCM_CLEAR_A | GCM_CLEAR_Z | GCM_CLEAR_S);
            rsxClearSurface(ctx, mask);
            if (!primaryZt)
                primaryZt = &d;
            clearedColor = true;
        }
        if (!clearedColor) {
            const uint32_t fallbackZbp = (m_impl->boundDstZbp < 512u) ? m_impl->boundDstZbp : 0xF8u;
            primaryZt = m_impl->GetOrCreateDepthTarget(fallbackZbp, dstRt->width);
            if (!primaryZt)
                return false;
            rsx_bind_color_depth_target(&m_impl->dev,
                                        dstRt->rsxOffset, dstRt->pitch,
                                        primaryZt->rsxOffset, primaryZt->pitch,
                                        dstRt->width, dstRt->height);
            rsxSetScissor(ctx, 0u, 0u, static_cast<u16>(dstRt->width), static_cast<u16>(dstRt->height));
            rsxClearSurface(ctx, GCM_CLEAR_R | GCM_CLEAR_G | GCM_CLEAR_B |
                                 GCM_CLEAR_A | GCM_CLEAR_Z | GCM_CLEAR_S);
        }
    }

    dstRt->hasGpuContent   = true;
    dstRt->gpuWriteEpoch   = ++m_impl->globalEpoch;
    dstRt->needsTexBarrier = true;
    dstRt->lastUseStamp    = ++m_impl->rtUseClock;
    m_impl->rtTargetBound  = true;
    m_impl->boundDstFbp    = dstRt->fbp;
    m_impl->boundDstZbp    = primaryZt->zbp;
    m_impl->boundRtW       = dstRt->width;
    m_impl->boundRtH       = dstRt->height;
    m_impl->InvalidateRsxStateCache();
    ++m_impl->stats.clears;
    return true;
}

bool GSRsxBackend::ShouldSkipDuplicateCoopPresent() const noexcept
{
    const int curMode = m_impl->coopMode.load(std::memory_order_acquire);
    if (curMode == 0)
        return false;
    const uint64_t curSeq = m_impl->coopCommitSeq.load(std::memory_order_acquire);
    return curSeq != 0ull &&
           curSeq == m_impl->lastPresentedCoopSeq &&
           curMode == m_impl->lastPresentedCoopMode;
}

void GSRsxBackend::CoopCommitFrame(int mode, uint32_t cropW, uint32_t cropH) noexcept
{
    if (mode <= 0) {
        const int prevMode = m_impl->coopMode.exchange(0, std::memory_order_acq_rel);
        if (prevMode != 0) {
            m_impl->coopCommitSeq.fetch_add(1ull, std::memory_order_release);
            ps2xPs3NotifyCoopCommit();
        }
        return;
    }
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    m_impl->coopCropW.store(cropW > 0u ? cropW : 512u, std::memory_order_relaxed);
    m_impl->coopCropH.store(cropH > 0u ? cropH : 448u, std::memory_order_relaxed);
    if (mode == 2) {
        const uint32_t p1 = m_impl->coopHalfWriteIdx[1] & 1u;
        if (m_impl->coopHalves[p1][1].valid) {
            m_impl->coopHalfFrontIdx[1].store(p1, std::memory_order_release);
            m_impl->coopHalfWriteIdx[1] = p1 ^ 1u;
        }
    } else if (mode == 3) {
        const uint32_t p0 = m_impl->coopHalfWriteIdx[0] & 1u;
        if (m_impl->coopHalves[p0][0].valid) {
            m_impl->coopHalfFrontIdx[0].store(p0, std::memory_order_release);
            m_impl->coopHalfWriteIdx[0] = p0 ^ 1u;
        }
    } else {
        for (int h = 0; h < 2; ++h) {
            const uint32_t ph = m_impl->coopHalfWriteIdx[h] & 1u;
            if (m_impl->coopHalves[ph][h].valid) {
                m_impl->coopHalfFrontIdx[h].store(ph, std::memory_order_release);
                m_impl->coopHalfWriteIdx[h] = ph ^ 1u;
            }
        }
    }
    m_impl->coopMode.store(mode, std::memory_order_release);
    m_impl->coopCommitSeq.fetch_add(1ull, std::memory_order_release);
    ps2xPs3NotifyCoopCommit();
}

void GSRsxBackend::CoopCommitSingleHalf(int halfIdx, int mode, uint32_t cropW, uint32_t cropH) noexcept
{
    if (mode <= 0) {
        CoopCommitFrame(0, cropW, cropH);
        return;
    }
    if (halfIdx < 0 || halfIdx > 1)
        return;
    ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
    const uint32_t ph = m_impl->coopHalfWriteIdx[halfIdx] & 1u;
    if (m_impl->coopHalves[ph][halfIdx].valid) {
        m_impl->coopHalfFrontIdx[halfIdx].store(ph, std::memory_order_release);
        m_impl->coopHalfWriteIdx[halfIdx] = ph ^ 1u;
    }
    m_impl->coopCropW.store(cropW > 0u ? cropW : 512u, std::memory_order_relaxed);
    m_impl->coopCropH.store(cropH > 0u ? cropH : 448u, std::memory_order_relaxed);
    m_impl->coopMode.store(mode, std::memory_order_release);
    m_impl->coopCommitSeq.fetch_add(1ull, std::memory_order_release);
    ps2xPs3NotifyCoopCommit();
}

void GSRsxBackend::CoopSetOverlayText(int slot, const char *text, uint32_t argbColor, uint32_t bgArgb) noexcept
{
    if (slot < 0 || static_cast<uint32_t>(slot) >= Impl::kCoopSlotCount)
        return;
    const uint32_t uSlot = static_cast<uint32_t>(slot);
    const uint32_t bit   = 1u << uSlot;
    const char *safeText = text ? text : "";

    // Fast lock-free exit when clearing an already-inactive slot (avoids stalling EE on VUThread!).
    if (safeText[0] == '\0' && (m_impl->coopOverlayActiveMask.load(std::memory_order_relaxed) & bit) == 0u)
        return;

    bool needAlloc = false;
    {
        std::lock_guard<std::mutex> ovLk(m_impl->coopOverlayMutex);
        Impl::CoopOverlayTex &ov = m_impl->coopOverlays[uSlot];
        if (safeText[0] == '\0') {
            ov.active  = false;
            ov.text[0] = '\0';
            m_impl->coopOverlayActiveMask.fetch_and(~bit, std::memory_order_release);
            if (m_impl->coopMode.load(std::memory_order_acquire) != 0) {
                m_impl->coopCommitSeq.fetch_add(1ull, std::memory_order_release);
                ps2xPs3NotifyCoopCommit();
            }
            return;
        }
        if (ov.active && ov.colorArgb == argbColor && ov.bgArgb == bgArgb &&
            std::strncmp(ov.text, safeText, sizeof(ov.text) - 1u) == 0) {
            return; // Unchanged — zero work and NEVER touches m_impl->mutex!
        }
        needAlloc = (ov.vramPtr == nullptr);
    }

    // One-time lazy GDDR3 allocation (at most 5 times per run, strict lock order: mutex -> coopOverlayMutex).
    if (needAlloc) {
        ConditionalLock lk(m_impl->mutex, t_lockedRsxBackend == this);
        std::lock_guard<std::mutex> ovLk(m_impl->coopOverlayMutex);
        if (!m_impl->EnsureCoopOverlayAllocated(uSlot))
            return;
    }

    std::lock_guard<std::mutex> ovLk(m_impl->coopOverlayMutex);
    Impl::CoopOverlayTex &ov = m_impl->coopOverlays[uSlot];
    if (!ov.vramPtr)
        return;

    std::strncpy(ov.text, safeText, sizeof(ov.text) - 1u);
    ov.text[sizeof(ov.text) - 1u] = '\0';
    ov.colorArgb = argbColor;
    ov.bgArgb    = bgArgb;

    const size_t len = std::min<size_t>(std::strlen(ov.text), 41u); // 41 * 12 + 12 = 504 <= 512
    const uint32_t padX = 6u;
    const uint32_t glyphW = 10u; // 5px * 2x scale
    const uint32_t advX = 12u;   // 10px + 2px gap
    const uint32_t boxW = std::min<uint32_t>(padX * 2u + static_cast<uint32_t>(len) * advX - 2u, Impl::kCoopOvlW);
    const uint32_t strideU32 = Impl::kCoopOvlPitch / 4u;
    auto *pix = static_cast<volatile uint32_t *>(ov.vramPtr);

    // Fill background pill + 1px dark border (RSX linear A8R8G8B8, native big-endian u32 on PPU).
    const uint32_t border = 0xE0000000u | ((argbColor >> 1u) & 0x007F7F7Fu);
    for (uint32_t y = 0u; y < Impl::kCoopOvlH; ++y) {
        const bool isEdgeY = (y == 0u || y == Impl::kCoopOvlH - 1u);
        for (uint32_t x = 0u; x < boxW; ++x) {
            const bool isEdgeX = (x == 0u || x == boxW - 1u);
            pix[y * strideU32 + x] = (isEdgeY || isEdgeX) ? border : bgArgb;
        }
        for (uint32_t x = boxW; x < Impl::kCoopOvlW; ++x)
            pix[y * strideU32 + x] = 0u;
    }

    // Rasterize 5x7 glyphs at crisp 2x scale (10x14 px, centered vertically at y=5..18) with 1px drop shadow.
    const uint32_t shadow = 0xFF000000u;
    for (size_t i = 0u; i < len; ++i) {
        uint8_t rows[7]{};
        Impl::lookupGlyph5x7(ov.text[i], rows);
        const uint32_t gx = padX + static_cast<uint32_t>(i) * advX;
        const uint32_t gy = 5u;
        for (uint32_t ry = 0u; ry < 7u; ++ry) {
            const uint8_t bits = rows[ry];
            for (uint32_t rx = 0u; rx < 5u; ++rx) {
                if ((bits & (0x10u >> rx)) == 0u)
                    continue;
                const uint32_t px = gx + rx * 2u;
                const uint32_t py = gy + ry * 2u;
                if (px + 2u < Impl::kCoopOvlW && py + 2u < Impl::kCoopOvlH) {
                    pix[(py + 1u) * strideU32 + (px + 2u)] = shadow;
                    pix[(py + 2u) * strideU32 + (px + 1u)] = shadow;
                    pix[(py + 2u) * strideU32 + (px + 2u)] = shadow;
                }
                if (px + 1u < Impl::kCoopOvlW && py + 1u < Impl::kCoopOvlH) {
                    pix[py * strideU32 + px]               = argbColor;
                    pix[py * strideU32 + px + 1u]          = argbColor;
                    pix[(py + 1u) * strideU32 + px]        = argbColor;
                    pix[(py + 1u) * strideU32 + px + 1u]   = argbColor;
                }
            }
        }
    }
    (void)glyphW;
    ov.textPxW       = boxW;
    ov.dirtyTexCache = true;
    ov.active        = true;
#if defined(__PPU__) || defined(__powerpc64__)
    __asm__ volatile("eieio" ::: "memory");
#endif
    // Note: texture cache invalidation is issued by DrawCoopOverlaySlot on the RSX lock holder
    // so CoopSetOverlayText NEVER touches dev.ctx or blocks on VUThread's m_impl->mutex!
    m_impl->coopOverlayActiveMask.fetch_or(bit, std::memory_order_release);
    if (m_impl->coopMode.load(std::memory_order_acquire) != 0) {
        m_impl->coopCommitSeq.fetch_add(1ull, std::memory_order_release);
        ps2xPs3NotifyCoopCommit();
    }
}
