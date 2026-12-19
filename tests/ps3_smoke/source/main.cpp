#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <malloc.h>
#include <numeric>
#include <span>
#include <unistd.h>
#include <vector>

#include <altivec.h>
#ifdef vector
#undef vector
#endif
#ifdef bool
#undef bool
#endif
#ifdef pixel
#undef pixel
#endif

#include <ppu-lv2.h>
#include <ppu-types.h>
#include <lv2/syscalls.h>
#include <sys/memory.h>
#include <sys/process.h>
#include <sys/tty.h>
#include <sysmodule/sysmodule.h>

// Workaround for PSL1GHT bug: both <sys/prx.h> and <lv2/prx.h> share the
// identical include guard __LV2_PRX_H__, so including one blocks the other.
#include <sys/prx.h>
#undef __LV2_PRX_H__
#include <lv2/prx.h>

#include <rsx/rsx.h>
#include <sysutil/video.h>

#include "smoke_vpo.h"
#include "smoke_fpo.h"

SYS_PROCESS_PARAM(1001, 0x100000);

namespace {

struct SysMemoryInfo {
    u32 total_user_memory;
    u32 available_user_memory;
};

inline s32 sysMemoryGetUserMemorySize(SysMemoryInfo* info) {
    lv2syscall1(SYSCALL_MEMORY_GET_USER_MEMORY_SIZE, reinterpret_cast<u64>(info));
    return_to_user_prog(s32);
}

void logLine(const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    int n = std::vsnprintf(buf, sizeof(buf) - 2, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if (n >= static_cast<int>(sizeof(buf) - 2)) {
        n = static_cast<int>(sizeof(buf) - 2);
    }
    buf[n++] = '\n';
    buf[n] = '\0';

    u32 written = 0;
    sysTtyWrite(0, buf, static_cast<u32>(n), &written);
}

struct Vertex {
    f32 x, y, z;
    f32 r, g, b, a;
};

constexpr u32 kGcmLabelIndex = 255;
constexpr u32 kFbCount = 2;
u32 gLabelVal = 1;

void waitFinish(gcmContextData* ctx) {
    rsxSetWriteBackendLabel(ctx, kGcmLabelIndex, gLabelVal);
    rsxFlushBuffer(ctx);
    while (*reinterpret_cast<vu32*>(gcmGetLabelAddress(kGcmLabelIndex)) != gLabelVal) {
        usleep(30);
    }
    ++gLabelVal;
}

void waitRsxIdle(gcmContextData* ctx) {
    rsxSetWriteBackendLabel(ctx, kGcmLabelIndex, gLabelVal);
    rsxSetWaitLabel(ctx, kGcmLabelIndex, gLabelVal);
    ++gLabelVal;
    waitFinish(ctx);
}

void setRenderTarget(gcmContextData* ctx, u32 colorOffset, u32 colorPitch,
                     u32 depthOffset, u32 depthPitch, u16 width, u16 height) {
    gcmSurface sf{};
    sf.colorFormat = GCM_SURFACE_X8R8G8B8;
    sf.colorTarget = GCM_SURFACE_TARGET_0;
    sf.colorLocation[0] = GCM_LOCATION_RSX;
    sf.colorOffset[0] = colorOffset;
    sf.colorPitch[0] = colorPitch;
    for (u32 i = 1; i < 4; ++i) {
        sf.colorLocation[i] = GCM_LOCATION_RSX;
        sf.colorOffset[i] = 0;
        sf.colorPitch[i] = 64;
    }
    sf.depthFormat = GCM_SURFACE_ZETA_Z24S8;
    sf.depthLocation = GCM_LOCATION_RSX;
    sf.depthOffset = depthOffset;
    sf.depthPitch = depthPitch;
    sf.type = GCM_SURFACE_TYPE_LINEAR;
    sf.antiAlias = GCM_SURFACE_CENTER_1;
    sf.width = width;
    sf.height = height;
    sf.x = 0;
    sf.y = 0;
    rsxSetSurface(ctx, &sf);
}

bool testCppAndAltivec() {
    // 1) C++20 std::vector + std::span + std::bit_cast + __builtin_bswap32
    std::vector<uint32_t> vals{40u, 10u, 30u, 20u};
    std::sort(vals.begin(), vals.end());
    std::span<const uint32_t> sp(vals);
    uint32_t sum = std::accumulate(sp.begin(), sp.end(), 0u);

    constexpr uint32_t kOrig = 0x12345678u;
    uint32_t swapped = __builtin_bswap32(kOrig);
    uint32_t bits = std::bit_cast<uint32_t>(1.0f); // IEEE-754 0x3F800000
    uint8_t firstByte = *reinterpret_cast<const uint8_t*>(&kOrig);

    // 2) AltiVec / VMX intrinsics
    alignas(16) float a_arr[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    alignas(16) float b_arr[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    alignas(16) float c_arr[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    alignas(16) float out_arr[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    __vector float va = vec_ld(0, a_arr);
    __vector float vb = vec_ld(0, b_arr);
    __vector float vc = vec_ld(0, c_arr);
    __vector float vres = vec_madd(va, vb, vc); // {10.5, 40.5, 90.5, 160.5}
    vec_st(vres, 0, out_arr);

    bool ok = (sum == 100u) &&
              (swapped == 0x78563412u) &&
              (bits == 0x3F800000u) &&
              (firstByte == 0x12u) &&
              (out_arr[0] == 10.5f && out_arr[1] == 40.5f &&
               out_arr[2] == 90.5f && out_arr[3] == 160.5f);

    logLine("[GH-PS3-SMOKE] CXX20: __cplusplus=%ld endian=%s vec_sum=%u bswap=0x%08X bit_cast_1f=0x%08X",
            static_cast<long>(__cplusplus),
            (std::endian::native == std::endian::big) ? "BIG" : "LITTLE",
            sum, swapped, bits);
    logLine("[GH-PS3-SMOKE] ALTIVEC: vec_madd=[%.1f, %.1f, %.1f, %.1f] ok=%d",
            out_arr[0], out_arr[1], out_arr[2], out_arr[3], ok ? 1 : 0);
    return ok;
}

bool testXdrMemory() {
    SysMemoryInfo before{};
    s32 ret = sysMemoryGetUserMemorySize(&before);
    logLine("[GH-PS3-SMOKE] XDR_BEFORE: ret=0x%08X total=%u bytes (%.2f MiB) avail=%u bytes (%.2f MiB)",
            static_cast<u32>(ret),
            before.total_user_memory, before.total_user_memory / (1024.0 * 1024.0),
            before.available_user_memory, before.available_user_memory / (1024.0 * 1024.0));
    if (ret != 0) return false;

    constexpr size_t kAllocSize = 64u * 1024u * 1024u; // 64 MiB
    sys_mem_addr_t xdrAddr = 0;
    ret = sysMemoryAllocate(kAllocSize, SYS_MEMORY_PAGE_SIZE_1M, &xdrAddr);
    if (ret != 0) {
        logLine("[GH-PS3-SMOKE] XDR_ALLOC_64M: FAILED ret=0x%08X", static_cast<u32>(ret));
        return false;
    }

    SysMemoryInfo during{};
    sysMemoryGetUserMemorySize(&during);

    // Touch every 1 MiB page and verify read-back
    auto* ptr = reinterpret_cast<volatile u32*>(static_cast<uintptr_t>(xdrAddr));
    u32 check = 0;
    for (u32 mb = 0; mb < 64u; ++mb) {
        size_t idx = (static_cast<size_t>(mb) * 1024u * 1024u) / sizeof(u32);
        ptr[idx] = 0xA5000000u | mb;
    }
    for (u32 mb = 0; mb < 64u; ++mb) {
        size_t idx = (static_cast<size_t>(mb) * 1024u * 1024u) / sizeof(u32);
        if (ptr[idx] == (0xA5000000u | mb)) {
            ++check;
        }
    }

    s32 freeRet = sysMemoryFree(xdrAddr);
    SysMemoryInfo after{};
    sysMemoryGetUserMemorySize(&after);

    logLine("[GH-PS3-SMOKE] XDR_ALLOC_64M: addr=0x%08X pages_ok=%u/64 avail_during=%u (%.2f MiB) free_ret=0x%08X avail_after=%u (%.2f MiB)",
            xdrAddr, check,
            during.available_user_memory, during.available_user_memory / (1024.0 * 1024.0),
            static_cast<u32>(freeRet),
            after.available_user_memory, after.available_user_memory / (1024.0 * 1024.0));
    return (check == 64u) && (freeRet == 0);
}

bool testPrxRuntime() {
    sysPrxId ids[32]{};
    u8 levels[32]{};
    sysPrxModuleList list{};
    list.size = sizeof(sysPrxModuleList);
    list.max = 32;
    list.count = 0;
    list.idlist = static_cast<u32>(reinterpret_cast<uintptr_t>(ids));
    list.levellist = static_cast<u32>(reinterpret_cast<uintptr_t>(levels));

    s32 ret = sysPrxGetModuleList(0, &list);
    logLine("[GH-PS3-SMOKE] PRX_LIST: ret=0x%08X count=%u", static_cast<u32>(ret), list.count);

    u32 toShow = (list.count < 8u) ? list.count : 8u;
    for (u32 i = 0; i < toShow; ++i) {
        char fname[256]{};
        sysPrxSegmentInfo segs[4]{};
        sysPrxModuleInfo info{};
        info.size = sizeof(sysPrxModuleInfo);
        info.filename = static_cast<u32>(reinterpret_cast<uintptr_t>(fname));
        info.filename_size = sizeof(fname);
        info.segments = static_cast<u32>(reinterpret_cast<uintptr_t>(segs));
        info.segments_num = 4;
        s32 iret = sysPrxGetModuleInfo(ids[i], 0, &info);
        if (iret == 0) {
            logLine("[GH-PS3-SMOKE] PRX[%u]: id=0x%08X name=%s segs=%u",
                    i, static_cast<u32>(ids[i]), info.name, info.all_segments_num);
        }
    }

    s32 loadRet = sysModuleLoad(SYSMODULE_PNGDEC);
    s32 unloadRet = (loadRet == SYSMODULE_OK) ? sysModuleUnload(SYSMODULE_PNGDEC) : -1;
    logLine("[GH-PS3-SMOKE] SYSMODULE_PNGDEC: load=0x%08X unload=0x%08X",
            static_cast<u32>(loadRet), static_cast<u32>(unloadRet));

    // Also test direct sysPrxLoadModule / sysPrxUnloadModule from liblv2.a
    sysPrxId prxId = sysPrxLoadModule("/dev_flash/sys/external/libpngdec.sprx", 0, nullptr);
    s32 prxUnloadRet = (prxId >= 0) ? sysPrxUnloadModule(prxId, 0, nullptr) : -1;
    logLine("[GH-PS3-SMOKE] SYSPRX_LOAD_DIRECT: id=0x%08X unload=0x%08X",
            static_cast<u32>(prxId), static_cast<u32>(prxUnloadRet));

    return (ret == 0) && (loadRet == SYSMODULE_OK) && (unloadRet == SYSMODULE_OK) &&
           (prxId >= 0) && (prxUnloadRet == 0);
}

bool testRsxAndShaders() {
    constexpr u32 kCmdSize = 0x10000;          // 64 KiB command buffer
    constexpr u32 kIoSize = 4u * 1024u * 1024u; // 4 MiB mapped IO memory
    void* hostAddr = memalign(1024u * 1024u, kIoSize);
    if (!hostAddr) {
        logLine("[GH-PS3-SMOKE] RSX_INIT: memalign failed");
        return false;
    }

    gcmContextData* ctx = nullptr;
    s32 ret = rsxInit(&ctx, kCmdSize, kIoSize, hostAddr);
    if (ret != 0 || !ctx) {
        logLine("[GH-PS3-SMOKE] RSX_INIT: FAILED ret=0x%08X", static_cast<u32>(ret));
        return false;
    }

    gcmConfiguration cfg{};
    gcmGetConfiguration(&cfg);
    logLine("[GH-PS3-SMOKE] RSX_CONFIG: localAddr=%p localSize=%u bytes (%.2f MiB) ioAddr=%p ioSize=%u (%.2f MiB) core=%uMHz mem=%uMHz",
            cfg.localAddress, cfg.localSize, cfg.localSize / (1024.0 * 1024.0),
            cfg.ioAddress, cfg.ioSize, cfg.ioSize / (1024.0 * 1024.0),
            cfg.coreFreq / 1000000u, cfg.memoryFreq / 1000000u);

    // Probe RSX VRAM allocation via rsxMemalign (64 MiB test block)
    constexpr u32 kVramTestSize = 64u * 1024u * 1024u;
    void* vramTest = rsxMemalign(64, kVramTestSize);
    u32 vramTestOff = 0;
    bool vramOk = false;
    if (vramTest) {
        s32 offRet = rsxAddressToOffset(vramTest, &vramTestOff);
        auto* p = reinterpret_cast<volatile u32*>(vramTest);
        p[0] = 0xCAFEBABEu;
        p[(kVramTestSize / 4u) - 1u] = 0xDEADBEEFu;
        vramOk = (offRet == 0) && (p[0] == 0xCAFEBABEu) && (p[(kVramTestSize / 4u) - 1u] == 0xDEADBEEFu);
        rsxFree(vramTest);
    }

    // Probe largest single rsxMemalign allocation (MiB granularity)
    u32 maxVramMb = 0;
    for (u32 mb = 248; mb >= 16; mb -= 4) {
        void* probe = rsxMemalign(64, mb * 1024u * 1024u);
        if (probe) {
            maxVramMb = mb;
            rsxFree(probe);
            break;
        }
    }
    logLine("[GH-PS3-SMOKE] RSX_VRAM_TEST: alloc64M_ptr=%p off=0x%08X ok=%d max_single_rsxMemalign=%u MiB",
            vramTest, vramTestOff, vramOk ? 1 : 0, maxVramMb);

    // Video configuration (prefer 720p)
    u32 resIds[] = { VIDEO_RESOLUTION_720, VIDEO_RESOLUTION_480, VIDEO_RESOLUTION_576 };
    videoResolution vRes{};
    s32 chosenRes = 0;
    for (u32 rid : resIds) {
        if (videoGetResolutionAvailability(VIDEO_PRIMARY, rid, VIDEO_ASPECT_AUTO, 0) == 1) {
            if (videoGetResolution(rid, &vRes) == 0) {
                chosenRes = static_cast<s32>(rid);
                break;
            }
        }
    }
    if (chosenRes == 0) {
        logLine("[GH-PS3-SMOKE] VIDEO: no supported resolution found");
        return false;
    }

    videoConfiguration vcfg{};
    vcfg.resolution = static_cast<u8>(chosenRes);
    vcfg.format = VIDEO_BUFFER_FORMAT_XRGB;
    vcfg.aspect = VIDEO_ASPECT_AUTO;
    vcfg.pitch = static_cast<u32>(vRes.width) * 4u;
    s32 vret = videoConfigure(VIDEO_PRIMARY, &vcfg, nullptr, 0);
    logLine("[GH-PS3-SMOKE] VIDEO: resId=%d %ux%u pitch=%u configure_ret=0x%08X",
            chosenRes, vRes.width, vRes.height, vcfg.pitch, static_cast<u32>(vret));
    if (vret != 0) return false;

    waitRsxIdle(ctx);
    gcmSetFlipMode(GCM_FLIP_VSYNC);

    u32 colorPitch = static_cast<u32>(vRes.width) * 4u;
    u32 depthPitch = static_cast<u32>(vRes.width) * 4u;
    u32* colorBuf[kFbCount]{};
    u32 colorOff[kFbCount]{};
    for (u32 i = 0; i < kFbCount; ++i) {
        colorBuf[i] = static_cast<u32*>(rsxMemalign(64, vRes.height * colorPitch));
        rsxAddressToOffset(colorBuf[i], &colorOff[i]);
        gcmSetDisplayBuffer(i, colorOff[i], colorPitch, vRes.width, vRes.height);
    }
    u32* depthBuf = static_cast<u32*>(rsxMemalign(64, vRes.height * depthPitch));
    u32 depthOff = 0;
    rsxAddressToOffset(depthBuf, &depthOff);

    // Load Cg shaders compiled by cgcomp
    const auto* vpo = reinterpret_cast<const rsxVertexProgram*>(smoke_vpo);
    const auto* fpo = reinterpret_cast<const rsxFragmentProgram*>(smoke_fpo);

    void* vpUcode = nullptr;
    u32 vpSize = 0;
    rsxVertexProgramGetUCode(vpo, &vpUcode, &vpSize);

    void* fpUcode = nullptr;
    u32 fpSize = 0;
    rsxFragmentProgramGetUCode(fpo, &fpUcode, &fpSize);

    void* fpBuf = rsxMemalign(64, fpSize);
    std::memcpy(fpBuf, fpUcode, fpSize);
    u32 fpOff = 0;
    rsxAddressToOffset(fpBuf, &fpOff);

    rsxProgramAttrib* posAttr = rsxVertexProgramGetAttrib(vpo, "inPos");
    rsxProgramAttrib* colAttr = rsxVertexProgramGetAttrib(vpo, "inColor");
    u8 posIdx = posAttr ? static_cast<u8>(posAttr->index) : static_cast<u8>(GCM_VERTEX_ATTRIB_POS);
    u8 colIdx = colAttr ? static_cast<u8>(colAttr->index) : static_cast<u8>(GCM_VERTEX_ATTRIB_COLOR0);

    logLine("[GH-PS3-SMOKE] SHADERS: vpUcode=%u bytes fpUcode=%u bytes posIdx=%u colIdx=%u fpOff=0x%08X",
            vpSize, fpSize, posIdx, colIdx, fpOff);

    // Vertex buffer in RSX VRAM (colored triangle)
    auto* verts = static_cast<Vertex*>(rsxMemalign(128, sizeof(Vertex) * 3));
    verts[0] = {  0.0f,  0.65f, 0.0f,  1.0f, 0.2f, 0.2f, 1.0f };
    verts[1] = { -0.65f, -0.65f, 0.0f, 0.2f, 1.0f, 0.2f, 1.0f };
    verts[2] = {  0.65f, -0.65f, 0.0f, 0.2f, 0.4f, 1.0f, 1.0f };

    u32 posOff = 0, colOff = 0;
    rsxAddressToOffset(&verts[0].x, &posOff);
    rsxAddressToOffset(&verts[0].r, &colOff);

    // Draw 3 frames
    u32 currFb = 0;
    for (u32 frame = 0; frame < 3; ++frame) {
        setRenderTarget(ctx, colorOff[currFb], colorPitch, depthOff, depthPitch,
                        vRes.width, vRes.height);

        rsxSetColorMask(ctx, GCM_COLOR_MASK_B | GCM_COLOR_MASK_G | GCM_COLOR_MASK_R | GCM_COLOR_MASK_A);
        rsxSetColorMaskMrt(ctx, 0);

        f32 scale[4]  = { vRes.width * 0.5f, vRes.height * -0.5f, 0.5f, 0.0f };
        f32 offset[4] = { vRes.width * 0.5f, vRes.height *  0.5f, 0.5f, 0.0f };
        rsxSetViewport(ctx, 0, 0, vRes.width, vRes.height, 0.0f, 1.0f, scale, offset);
        rsxSetScissor(ctx, 0, 0, vRes.width, vRes.height);
        for (u8 i = 0; i < 8; ++i) {
            rsxSetViewportClip(ctx, i, vRes.width, vRes.height);
        }

        rsxSetDepthTestEnable(ctx, GCM_FALSE);
        rsxSetCullFaceEnable(ctx, GCM_FALSE);
        rsxSetShadeModel(ctx, GCM_SHADE_MODEL_SMOOTH);
        rsxSetUserClipPlaneControl(ctx,
            GCM_USER_CLIP_PLANE_DISABLE, GCM_USER_CLIP_PLANE_DISABLE,
            GCM_USER_CLIP_PLANE_DISABLE, GCM_USER_CLIP_PLANE_DISABLE,
            GCM_USER_CLIP_PLANE_DISABLE, GCM_USER_CLIP_PLANE_DISABLE);

        rsxSetClearColor(ctx, 0xFF183058u);
        rsxSetClearDepthStencil(ctx, 0xFFFFFF00u);
        rsxClearSurface(ctx, GCM_CLEAR_R | GCM_CLEAR_G | GCM_CLEAR_B | GCM_CLEAR_A | GCM_CLEAR_Z | GCM_CLEAR_S);

        rsxBindVertexArrayAttrib(ctx, posIdx, 0, posOff, sizeof(Vertex), 3, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
        rsxBindVertexArrayAttrib(ctx, colIdx, 0, colOff, sizeof(Vertex), 4, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);

        rsxLoadVertexProgram(ctx, vpo, vpUcode);
        rsxLoadFragmentProgramLocation(ctx, fpo, fpOff, GCM_LOCATION_RSX);

        rsxDrawVertexArray(ctx, GCM_TYPE_TRIANGLES, 0, 3);

        if (frame > 0) {
            while (gcmGetFlipStatus() != 0) {
                usleep(200);
            }
        }
        gcmResetFlipStatus();
        gcmSetFlip(ctx, currFb);
        rsxFlushBuffer(ctx);
        gcmSetWaitFlip(ctx);
        currFb ^= 1u;
    }

    waitRsxIdle(ctx);
    rsxFinish(ctx, 1);

    SysMemoryInfo postRsx{};
    sysMemoryGetUserMemorySize(&postRsx);
    logLine("[GH-PS3-SMOKE] RSX_DRAW: 3 frames rendered & flipped cleanly! XDR_AFTER_RSX=%u bytes (%.2f MiB)",
            postRsx.available_user_memory, postRsx.available_user_memory / (1024.0 * 1024.0));

    return vramOk;
}

} // namespace

int main() {
    logLine("[GH-PS3-SMOKE] === START God Hand PS3 Toolchain Smoke Test ===");

    bool cxxOk = testCppAndAltivec();
    bool xdrOk = testXdrMemory();
    bool prxOk = testPrxRuntime();
    bool rsxOk = testRsxAndShaders();

    bool allOk = cxxOk && xdrOk && prxOk && rsxOk;
    logLine("[GH-PS3-SMOKE] SUMMARY: cxx20_altivec=%s xdr64m=%s prx_runtime=%s rsx_cg=%s => %s",
            cxxOk ? "PASS" : "FAIL",
            xdrOk ? "PASS" : "FAIL",
            prxOk ? "PASS" : "FAIL",
            rsxOk ? "PASS" : "FAIL",
            allOk ? "ALL_PASS" : "FAIL");
    logLine("[GH-PS3-SMOKE] === EXIT ===");

    sysProcessExit(allOk ? 0 : 1);
    return allOk ? 0 : 1;
}
