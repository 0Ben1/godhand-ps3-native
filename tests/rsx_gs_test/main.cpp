#include "gs_rsx_backend.h"
#include "ps3_endian.h"

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include <ppu-types.h>
#include <sys/process.h>
#include <sys/tty.h>

extern "C" {
extern const u8 gs_tex_fpo[];
}

SYS_PROCESS_PARAM(1001, 0x100000);

namespace
{

void logLine(const char *fmt, ...)
{
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    int n = std::vsnprintf(buf, sizeof(buf) - 2, fmt, ap);
    va_end(ap);
    if (n < 0)
        return;
    if (n >= static_cast<int>(sizeof(buf) - 2))
        n = static_cast<int>(sizeof(buf) - 2);
    buf[n++] = '\n';
    buf[n]   = '\0';

    u32 written = 0;
    sysTtyWrite(0, buf, static_cast<u32>(n), &written);
}

inline uint32_t packRgbaLe(uint8_t r, uint8_t g, uint8_t b, uint8_t a)
{
    return static_cast<uint32_t>(r) |
           (static_cast<uint32_t>(g) << 8u) |
           (static_cast<uint32_t>(b) << 16u) |
           (static_cast<uint32_t>(a) << 24u);
}

inline uint64_t makeTestReg(bool ate, uint8_t atst, uint8_t aref, uint8_t afail,
                            bool date, bool datm, bool zte, uint8_t ztst)
{
    return (static_cast<uint64_t>(ate ? 1u : 0u) << 0u) |
           (static_cast<uint64_t>(atst & 7u)     << 1u) |
           (static_cast<uint64_t>(aref)          << 4u) |
           (static_cast<uint64_t>(afail & 3u)    << 12u) |
           (static_cast<uint64_t>(date ? 1u : 0u)<< 14u) |
           (static_cast<uint64_t>(datm ? 1u : 0u)<< 15u) |
           (static_cast<uint64_t>(zte ? 1u : 0u) << 16u) |
           (static_cast<uint64_t>(ztst & 3u)     << 17u);
}

inline uint64_t makeAlphaReg(uint8_t a, uint8_t b, uint8_t c, uint8_t d, uint8_t fix)
{
    return (static_cast<uint64_t>(a & 3u) << 0u) |
           (static_cast<uint64_t>(b & 3u) << 2u) |
           (static_cast<uint64_t>(c & 3u) << 4u) |
           (static_cast<uint64_t>(d & 3u) << 6u) |
           (static_cast<uint64_t>(fix)    << 32u);
}

inline uint64_t makeClampReg(uint8_t wms, uint8_t wmt,
                             uint16_t minU, uint16_t maxU,
                             uint16_t minV, uint16_t maxV)
{
    return (static_cast<uint64_t>(wms & 3u)     << 0u) |
           (static_cast<uint64_t>(wmt & 3u)     << 2u) |
           (static_cast<uint64_t>(minU & 0x3FFu)<< 4u) |
           (static_cast<uint64_t>(maxU & 0x3FFu)<< 14u) |
           (static_cast<uint64_t>(minV & 0x3FFu)<< 24u) |
           (static_cast<uint64_t>(maxV & 0x3FFu)<< 34u);
}

inline uint32_t swizzleClutCSM1(uint32_t i)
{
    return (i & ~0x18u) | ((i & 0x08u) << 1u) | ((i & 0x10u) >> 1u);
}

inline uint32_t swapHalves(uint32_t w)
{
    return (w << 16u) | (w >> 16u);
}

uint32_t countPcDisableBits(const void *ucode, uint32_t size)
{
    const auto *w = static_cast<const uint32_t *>(ucode);
    const uint32_t n = size / 4u;
    uint32_t count = 0u;
    for (uint32_t i = 0u; i + 4u <= n;) {
        const uint32_t w0 = swapHalves(w[i]);
        bool hasConst = false;
        for (int s = 1; s < 4; ++s) {
            if ((swapHalves(w[i + s]) & 3u) == 2u)
                hasConst = true;
        }
        if ((swapHalves(w[i + 3u]) & 0x80000000u) != 0u)
            ++count;
        i += hasConst ? 8u : 4u;
        if ((w0 & 1u) != 0u)
            break;
    }
    return count;
}

bool testPerspectiveFixHelper()
{
    const auto *fp = reinterpret_cast<const rsxFragmentProgram *>(gs_tex_fpo);
    void *ucode = nullptr;
    u32 size = 0u;
    rsxFragmentProgramGetUCode(fp, &ucode, &size);
    if (!ucode || size == 0u)
        return false;

    std::vector<uint8_t> copy(size);
    std::memcpy(copy.data(), ucode, size);
    const uint32_t before = countPcDisableBits(copy.data(), size);
    rsxkit_fp_fix_perspective(copy.data(), size);
    const uint32_t after = countPcDisableBits(copy.data(), size);

    logLine("[RSX-GS-TEST] FP_PC_FIX: gs_tex_fpo ucode=%uB pc_disable_before=%u pc_disable_after=%u",
            size, before, after);
    return (before > 0u) && (after == 0u);
}

GSContext makeDefaultContext()
{
    GSContext ctx{};
    ctx.frame.fbp   = 0u;
    ctx.frame.fbw   = 10u; // 640 px
    ctx.frame.psm   = GS_PSM_CT32;
    ctx.frame.fbmsk = 0u;

    ctx.zbuf.zbp    = 140u;
    ctx.zbuf.psm    = GS_PSM_Z24;
    ctx.zbuf.zmask  = false;

    ctx.scissor.x0  = 0u;
    ctx.scissor.y0  = 0u;
    ctx.scissor.x1  = 639u;
    ctx.scissor.y1  = 447u;

    ctx.xyoffset.ofx = 0u;
    ctx.xyoffset.ofy = 0u;

    ctx.test  = makeTestReg(false, 1u, 0u, 0u, false, false, true, 2u); // ZTE=1, GEQUAL
    ctx.alpha = makeAlphaReg(0u, 1u, 0u, 1u, 0x80u);
    ctx.clamp = makeClampReg(1u, 1u, 0u, 0u, 0u, 0u); // CLAMP
    return ctx;
}

bool testVramSwizzleAndTransfers(GSRsxBackend &backend)
{
    // 1. Direct ReadVram / WriteVram endian roundtrip across PSM formats.
    const uint32_t ct32Val = packRgbaLe(0x12u, 0x34u, 0x56u, 0x78u);
    backend.WriteVram(GS_PSM_CT32, 64u, 2u, 17u, 9u, ct32Val);
    const uint32_t ct32Read = backend.ReadVram(GS_PSM_CT32, 64u, 2u, 17u, 9u);

    const uint32_t ct24Val = 0x00654321u;
    backend.WriteVram(GS_PSM_CT24, 96u, 2u, 3u, 4u, ct24Val);
    const uint32_t ct24Read = backend.ReadVram(GS_PSM_CT24, 96u, 2u, 3u, 4u);

    const uint32_t ct16Val = 0xBEEFu;
    backend.WriteVram(GS_PSM_CT16, 128u, 2u, 23u, 15u, ct16Val);
    const uint32_t ct16Read = backend.ReadVram(GS_PSM_CT16, 128u, 2u, 23u, 15u);

    backend.WriteVram(GS_PSM_T8, 160u, 2u, 33u, 19u, 0xA7u);
    const uint32_t t8Read = backend.ReadVram(GS_PSM_T8, 160u, 2u, 33u, 19u);

    backend.WriteVram(GS_PSM_T4, 192u, 2u, 11u, 7u, 0x0Du);
    const uint32_t t4Read = backend.ReadVram(GS_PSM_T4, 192u, 2u, 11u, 7u);

    const uint32_t z24Val = 0x00ABCDEFu;
    backend.WriteVram(GS_PSM_Z24, 224u, 2u, 5u, 6u, z24Val);
    const uint32_t z24Read = backend.ReadVram(GS_PSM_Z24, 224u, 2u, 5u, 6u);

    bool rwOk = (ct32Read == ct32Val) && (ct24Read == ct24Val) &&
                (ct16Read == ct16Val) && (t8Read == 0xA7u) &&
                (t4Read == 0x0Du) && (z24Read == z24Val);

    // 2. Upload 32x32 PSMCT32 checkerboard via BeginTransfer + UploadImage (raw LE bytes).
    constexpr uint32_t kChkW = 32u, kChkH = 32u;
    constexpr uint32_t kChkTbp = 512u; // block 512 (page 16)
    std::vector<uint8_t> checkerBytes(kChkW * kChkH * 4u);
    for (uint32_t y = 0u; y < kChkH; ++y) {
        for (uint32_t x = 0u; x < kChkW; ++x) {
            const bool white = (((x >> 2u) ^ (y >> 2u)) & 1u) == 0u;
            const uint32_t idx = (y * kChkW + x) * 4u;
            checkerBytes[idx + 0u] = white ? 0xF0u : 0x20u; // R
            checkerBytes[idx + 1u] = white ? 0xE0u : 0x60u; // G
            checkerBytes[idx + 2u] = white ? 0x40u : 0xD0u; // B
            checkerBytes[idx + 3u] = 0x80u;                 // A (PS2 1.0 alpha)
        }
    }

    GSTransferCommand cmd{};
    cmd.bitbltbuf.dbp  = kChkTbp;
    cmd.bitbltbuf.dbw  = 1u;
    cmd.bitbltbuf.dpsm = GS_PSM_CT32;
    cmd.trxpos.dsax    = 0u;
    cmd.trxpos.dsay    = 0u;
    cmd.trxreg.rrw     = kChkW;
    cmd.trxreg.rrh     = kChkH;
    cmd.direction      = 0u; // Host -> Local

    backend.BeginTransfer(cmd);
    backend.UploadImage(checkerBytes.data(), static_cast<uint32_t>(checkerBytes.size()));

    // Verify uploaded pixels via ReadVram.
    const uint32_t p00 = backend.ReadVram(GS_PSM_CT32, kChkTbp, 1u, 0u, 0u);
    const uint32_t p40 = backend.ReadVram(GS_PSM_CT32, kChkTbp, 1u, 4u, 0u);
    bool uploadOk = (p00 == packRgbaLe(0xF0u, 0xE0u, 0x40u, 0x80u)) &&
                    (p40 == packRgbaLe(0x20u, 0x60u, 0xD0u, 0x80u));

    // 3. Re-upload IDENTICAL bytes -> verify ARUS upload hash dedup skips swizzle!
    const RsxBackendStats beforeDedup = backend.GetStats();
    backend.BeginTransfer(cmd);
    backend.UploadImage(checkerBytes.data(), static_cast<uint32_t>(checkerBytes.size()));
    const RsxBackendStats afterDedup = backend.GetStats();
    bool dedupOk = (afterDedup.uploadDedupHits == beforeDedup.uploadDedupHits + 1u) &&
                   (afterDedup.uploadDedupBytesSaved == beforeDedup.uploadDedupBytesSaved + checkerBytes.size());

    // 4. Local -> Host transfer verification (8x2 strip).
    GSTransferCommand l2h{};
    l2h.bitbltbuf.sbp  = kChkTbp;
    l2h.bitbltbuf.sbw  = 1u;
    l2h.bitbltbuf.spsm = GS_PSM_CT32;
    l2h.trxpos.ssax    = 0u;
    l2h.trxpos.ssay    = 0u;
    l2h.trxreg.rrw     = 8u;
    l2h.trxreg.rrh     = 2u;
    l2h.direction      = 1u; // Local -> Host
    backend.BeginTransfer(l2h);

    uint8_t readback[8u * 2u * 4u]{};
    const uint32_t got = backend.ConsumeLocalToHostBytes(readback, sizeof(readback));
    bool l2hOk = (got == sizeof(readback)) &&
                 (std::memcmp(readback, checkerBytes.data(), 32u) == 0);

    // 5. SnapshotVram & state export/import roundtrip.
    std::vector<uint8_t> snap;
    backend.SnapshotVram(snap);
    GSBackendState saved{};
    bool stateOk = backend.ExportState(saved) && backend.ImportState(saved);
    bool snapOk  = (snap.size() == 4u * 1024u * 1024u) && stateOk;

    logLine("[RSX-GS-TEST] VRAM_XFER: rw=%d upload=%d dedup=%d(hits=%llu,saved=%lluB) l2h=%d(got=%u) snapState=%d",
            rwOk ? 1 : 0, uploadOk ? 1 : 0, dedupOk ? 1 : 0,
            static_cast<unsigned long long>(afterDedup.uploadDedupHits),
            static_cast<unsigned long long>(afterDedup.uploadDedupBytesSaved),
            l2hOk ? 1 : 0, got, snapOk ? 1 : 0);

    return rwOk && uploadOk && dedupOk && l2hOk && snapOk;
}

void uploadPalettizedAssets(GSRsxBackend &backend)
{
    // 1. Upload 256-entry PSMCT32 CLUT at block 640 in CSM1 16x16 swizzled layout.
    constexpr uint32_t kClutCbp = 640u;
    std::vector<uint8_t> clutBytes(16u * 16u * 4u, 0u);
    for (uint32_t entry = 0u; entry < 256u; ++entry) {
        const uint32_t swz = swizzleClutCSM1(entry);
        const uint32_t x = swz & 0x0Fu;
        const uint32_t y = swz >> 4u;
        const uint32_t off = (y * 16u + x) * 4u;
        clutBytes[off + 0u] = static_cast<uint8_t>(entry);
        clutBytes[off + 1u] = static_cast<uint8_t>(255u - entry);
        clutBytes[off + 2u] = static_cast<uint8_t>((entry * 3u) & 0xFFu);
        clutBytes[off + 3u] = (entry < 16u) ? 0x00u : 0x80u;
    }
    GSTransferCommand clutCmd{};
    clutCmd.bitbltbuf.dbp  = kClutCbp;
    clutCmd.bitbltbuf.dbw  = 1u;
    clutCmd.bitbltbuf.dpsm = GS_PSM_CT32;
    clutCmd.trxreg.rrw     = 16u;
    clutCmd.trxreg.rrh     = 16u;
    clutCmd.direction      = 0u;
    backend.BeginTransfer(clutCmd);
    backend.UploadImage(clutBytes.data(), static_cast<uint32_t>(clutBytes.size()));

    // 2. Upload 64x64 PSMT8 texture at block 704.
    constexpr uint32_t kT8Tbp = 704u;
    std::vector<uint8_t> t8Bytes(64u * 64u);
    for (uint32_t y = 0u; y < 64u; ++y) {
        for (uint32_t x = 0u; x < 64u; ++x) {
            t8Bytes[y * 64u + x] = static_cast<uint8_t>(((x * 4u) ^ (y * 2u)) & 0xFFu);
        }
    }
    GSTransferCommand t8Cmd{};
    t8Cmd.bitbltbuf.dbp  = kT8Tbp;
    t8Cmd.bitbltbuf.dbw  = 1u;
    t8Cmd.bitbltbuf.dpsm = GS_PSM_T8;
    t8Cmd.trxreg.rrw     = 64u;
    t8Cmd.trxreg.rrh     = 64u;
    t8Cmd.direction      = 0u;
    backend.BeginTransfer(t8Cmd);
    backend.UploadImage(t8Bytes.data(), static_cast<uint32_t>(t8Bytes.size()));

    // 3. Upload 32x32 PSMT4 texture at block 768.
    constexpr uint32_t kT4Tbp = 768u;
    std::vector<uint8_t> t4Bytes((32u * 32u) / 2u);
    for (size_t i = 0u; i < t4Bytes.size(); ++i) {
        const uint8_t lo = static_cast<uint8_t>((i * 2u) & 0x0Fu);
        const uint8_t hi = static_cast<uint8_t>((i * 2u + 1u) & 0x0Fu);
        t4Bytes[i] = static_cast<uint8_t>(lo | (hi << 4u));
    }
    GSTransferCommand t4Cmd{};
    t4Cmd.bitbltbuf.dbp  = kT4Tbp;
    t4Cmd.bitbltbuf.dbw  = 1u;
    t4Cmd.bitbltbuf.dpsm = GS_PSM_T4;
    t4Cmd.trxreg.rrw     = 32u;
    t4Cmd.trxreg.rrh     = 32u;
    t4Cmd.direction      = 0u;
    backend.BeginTransfer(t4Cmd);
    backend.UploadImage(t4Bytes.data(), static_cast<uint32_t>(t4Bytes.size()));

    // 4. Upload 16x16 PSMCT16 direct texture at block 832.
    constexpr uint32_t kC16Tbp = 832u;
    std::vector<uint8_t> c16Bytes(16u * 16u * 2u);
    for (uint32_t i = 0u; i < 16u * 16u; ++i) {
        const uint16_t pix = static_cast<uint16_t>((i & 31u) | (((i >> 4u) & 31u) << 5u) | (24u << 10u) | 0x8000u);
        c16Bytes[i * 2u + 0u] = static_cast<uint8_t>(pix & 0xFFu);
        c16Bytes[i * 2u + 1u] = static_cast<uint8_t>(pix >> 8u);
    }
    GSTransferCommand c16Cmd{};
    c16Cmd.bitbltbuf.dbp  = kC16Tbp;
    c16Cmd.bitbltbuf.dbw  = 1u;
    c16Cmd.bitbltbuf.dpsm = GS_PSM_CT16;
    c16Cmd.trxreg.rrw     = 16u;
    c16Cmd.trxreg.rrh     = 16u;
    c16Cmd.direction      = 0u;
    backend.BeginTransfer(c16Cmd);
    backend.UploadImage(c16Bytes.data(), static_cast<uint32_t>(c16Bytes.size()));

    // Trigger LoadClut for PSMT8 + CSM1!
    GSTex0Reg tex0{};
    tex0.tbp0 = kT8Tbp;
    tex0.tbw  = 1u;
    tex0.psm  = GS_PSM_T8;
    tex0.tw   = 6u; // 64
    tex0.th   = 6u; // 64
    tex0.tcc  = 1u;
    tex0.tfx  = 1u; // DECAL
    tex0.cbp  = kClutCbp;
    tex0.cpsm = GS_PSM_CT32;
    tex0.csm  = 0u; // CSM1
    tex0.csa  = 0u;
    tex0.cld  = 1u;
    GSTexClutReg texclut{};
    backend.LoadClut(tex0, texclut);
}

bool verifyDecodedGddr3Textures(const GSRsxBackend &backend)
{
    const RsxDevice *dev = backend.GetRsxDevice();
    if (!dev || !dev->tex_pool)
        return false;

    const auto *pool = static_cast<const uint8_t *>(dev->tex_pool);

    // Texture 0: PSMCT32 32x32 at offset 0, pitch 128 (size = 4096B).
    // Verify zero-copy [R, G, B, A] byte layout matches RSX REMAP(B, A, R, G)!
    const uint8_t *ct32_p00 = pool + 0u;
    const uint8_t *ct32_p40 = pool + 4u * 4u;
    const bool ct32Ok =
        (ct32_p00[0] == 0xF0u && ct32_p00[1] == 0xE0u && ct32_p00[2] == 0x40u && ct32_p00[3] == 0x80u) &&
        (ct32_p40[0] == 0x20u && ct32_p40[1] == 0x60u && ct32_p40[2] == 0xD0u && ct32_p40[3] == 0x80u);

    // Texture 1: PSMT8 + CSM1 64x64 at offset 4096, pitch 256 (size = 16384B).
    // Check indices inside CSM1 swapped blocks:
    //   (x=2, y=0) -> idx = 8   (block 8..15)  -> [8, 247, 24, 0x00]
    //   (x=4, y=0) -> idx = 16  (block 16..23) -> [16, 239, 48, 0x80]
    //   (x=5, y=3) -> idx = 18  (block 16..23) -> [18, 237, 54, 0x80]
    const uint8_t *t8Base = pool + 4096u;
    const uint8_t *t8_20  = t8Base + 0u * 256u + 2u * 4u;
    const uint8_t *t8_40  = t8Base + 0u * 256u + 4u * 4u;
    const uint8_t *t8_53  = t8Base + 3u * 256u + 5u * 4u;
    const bool t8Csm1Ok =
        (t8_20[0] ==  8u && t8_20[1] == 247u && t8_20[2] == 24u && t8_20[3] == 0x00u) &&
        (t8_40[0] == 16u && t8_40[1] == 239u && t8_40[2] == 48u && t8_40[3] == 0x80u) &&
        (t8_53[0] == 18u && t8_53[1] == 237u && t8_53[2] == 54u && t8_53[3] == 0x80u);

    // Texture 2: PSMT4 32x32 at offset 4096 + 16384 = 20480, pitch 128 (size = 4096B).
    // Pixel (10, 0) has nibble idx = 10 (inside CSM1 block 8..15!) -> [10, 245, 30, 0x00]
    const uint8_t *t4Base = pool + 20480u;
    const uint8_t *t4_a0  = t4Base + 10u * 4u;
    const bool t4Ok =
        (t4_a0[0] == 10u && t4_a0[1] == 245u && t4_a0[2] == 30u && t4_a0[3] == 0x00u);

    // Texture 3: PSMCT16 16x16 at offset 20480 + 4096 = 24576, pitch 64 (size = 1024B).
    // Pixel (3, 1) has i = 19: r=(19&31)<<3=152, g=((19>>4)&31)<<3=8, b=24<<3=192, a=ta1=0x80.
    const uint8_t *c16Base = pool + 24576u;
    const uint8_t *c16_31  = c16Base + 1u * 64u + 3u * 4u;
    const bool c16Ok =
        (c16_31[0] == 152u && c16_31[1] == 8u && c16_31[2] == 192u && c16_31[3] == 0x80u);

    logLine("[RSX-GS-TEST] GDDR3_TEX_DECODE: ct32=%d t8_csm1=%d t4_csm1=%d ct16_texa=%d",
            ct32Ok ? 1 : 0, t8Csm1Ok ? 1 : 0, t4Ok ? 1 : 0, c16Ok ? 1 : 0);
    return ct32Ok && t8Csm1Ok && t4Ok && c16Ok;
}

void renderSyntheticFrame(GSRasterBackend &backend, uint32_t frameIdx)
{
    GSContext ctx = makeDefaultContext();

    // Clear 640x448 PS2 RT to dark navy-slate.
    backend.ClearFramebuffer(ctx, packRgbaLe(0x18u, 0x24u, 0x40u, 0x80u));

    const float anim = static_cast<float>(frameIdx) * 8.0f;

    // 1. Untextured Gouraud Colored Triangle (with reverse-Z depth write)
    {
        GSPrimitiveBatch b{};
        b.vertexCount = 3u;
        b.state.context = ctx;
        b.state.prim.type = GS_PRIM_TRIANGLE;
        b.state.prim.iip  = true;
        b.state.prim.tme  = false;
        b.state.prim.abe  = false;

        b.vertices[0] = { 120.0f + anim,  40.0f, 8000000.0, 255,  32,  32, 128, 1.0f, 0, 0, 0, 0, 255 };
        b.vertices[1] = {  40.0f + anim, 210.0f, 8000000.0,  32, 255,  32, 128, 1.0f, 0, 0, 0, 0, 255 };
        b.vertices[2] = { 200.0f + anim, 210.0f, 8000000.0,  32,  64, 255, 128, 1.0f, 0, 0, 0, 0, 255 };
        backend.Submit(b);
    }

    // 2. PSMCT32 Checkerboard Textured Quad (2 triangles, STQ + MODULATE)
    {
        GSPrimitiveBatch b{};
        b.vertexCount = 3u;
        b.state.context = ctx;
        b.state.context.tex0.tbp0 = 512u;
        b.state.context.tex0.tbw  = 1u;
        b.state.context.tex0.psm  = GS_PSM_CT32;
        b.state.context.tex0.tw   = 5u; // 32
        b.state.context.tex0.th   = 5u; // 32
        b.state.context.tex0.tcc  = 1u;
        b.state.context.tex0.tfx  = 0u; // MODULATE
        b.state.context.clamp     = makeClampReg(0u, 0u, 0u, 0u, 0u, 0u); // REPEAT
        b.state.textureWidth      = 32u;
        b.state.textureHeight     = 32u;
        b.state.linearFilter      = false;
        b.state.prim.type = GS_PRIM_TRIANGLE;
        b.state.prim.iip  = true;
        b.state.prim.tme  = true;
        b.state.prim.fst  = false; // STQ perspective

        GSVertex tl{ 240.0f,  40.0f, 9000000.0, 128, 128, 128, 128, 1.0f, 0.0f, 0.0f, 0, 0, 255 };
        GSVertex tr{ 400.0f,  40.0f, 9000000.0, 128, 128, 128, 128, 1.0f, 2.0f, 0.0f, 0, 0, 255 };
        GSVertex bl{ 240.0f, 200.0f, 9000000.0, 128, 128, 128, 128, 1.0f, 0.0f, 2.0f, 0, 0, 255 };
        GSVertex br{ 400.0f, 200.0f, 9000000.0, 128, 128, 128, 128, 1.0f, 2.0f, 2.0f, 0, 0, 255 };

        b.vertices = { tl, tr, bl };
        backend.Submit(b);
        b.vertices = { tr, br, bl };
        backend.Submit(b);
    }

    // 3. PSMT8 + CSM1 Palettized Sprite (GS_PRIM_SPRITE, UV + DECAL + ATE cutout)
    {
        GSPrimitiveBatch b{};
        b.vertexCount = 2u;
        b.state.context = ctx;
        b.state.context.tex0.tbp0 = 704u;
        b.state.context.tex0.tbw  = 1u;
        b.state.context.tex0.psm  = GS_PSM_T8;
        b.state.context.tex0.tw   = 6u; // 64
        b.state.context.tex0.th   = 6u; // 64
        b.state.context.tex0.tcc  = 1u;
        b.state.context.tex0.tfx  = 1u; // DECAL
        b.state.context.tex0.cbp  = 640u;
        b.state.context.tex0.cpsm = GS_PSM_CT32;
        b.state.context.tex0.csm  = 0u; // CSM1
        b.state.context.tex0.csa  = 0u;
        b.state.context.test      = makeTestReg(true, 5u, 0x40u, 0u, false, false, true, 2u); // ATE GEQUAL 0x40
        b.state.context.clamp     = makeClampReg(2u, 2u, 4u, 59u, 4u, 59u); // REGION_CLAMP
        b.state.textureWidth      = 64u;
        b.state.textureHeight     = 64u;
        b.state.linearFilter      = true;
        b.state.prim.type = GS_PRIM_SPRITE;
        b.state.prim.tme  = true;
        b.state.prim.fst  = true;

        b.vertices[0] = { 440.0f,  40.0f, 10000000.0, 128, 128, 128, 128, 1.0f, 0, 0, 0u,        0u,        255 };
        b.vertices[1] = { 590.0f, 190.0f, 10000000.0, 128, 128, 128, 128, 1.0f, 0, 0, 64u * 16u, 64u * 16u, 255 };
        backend.Submit(b);
    }

    // 4. PSMT4 + PSMCT16 decode sprites (with HIGHLIGHT / HIGHLIGHT2 + AFAIL=1 2-pass)
    {
        GSPrimitiveBatch b{};
        b.vertexCount = 2u;
        b.state.context = ctx;
        b.state.context.tex0.tbp0 = 768u;
        b.state.context.tex0.tbw  = 1u;
        b.state.context.tex0.psm  = GS_PSM_T4;
        b.state.context.tex0.tw   = 5u;
        b.state.context.tex0.th   = 5u;
        b.state.context.tex0.tcc  = 1u;
        b.state.context.tex0.tfx  = 2u; // HIGHLIGHT
        b.state.context.tex0.cbp  = 640u;
        b.state.context.tex0.cpsm = GS_PSM_CT32;
        b.state.context.tex0.csm  = 0u;
        b.state.context.test      = makeTestReg(true, 5u, 0x40u, 1u, false, false, true, 2u); // AFAIL=FB_ONLY 2-pass!
        b.state.textureWidth      = 32u;
        b.state.textureHeight     = 32u;
        b.state.prim.type = GS_PRIM_SPRITE;
        b.state.prim.tme  = true;
        b.state.prim.fst  = true;
        b.vertices[0] = {  40.0f, 240.0f, 9500000.0, 128, 128, 128, 64, 1.0f, 0, 0, 0u,        0u,        255 };
        b.vertices[1] = { 120.0f, 320.0f, 9500000.0, 128, 128, 128, 64, 1.0f, 0, 0, 32u * 16u, 32u * 16u, 255 };
        backend.Submit(b);

        // PSMCT16 direct texture with TEXA
        b.state.context.tex0.tbp0 = 832u;
        b.state.context.tex0.psm  = GS_PSM_CT16;
        b.state.context.tex0.tw   = 4u;
        b.state.context.tex0.th   = 4u;
        b.state.context.tex0.tfx  = 3u; // HIGHLIGHT2
        b.state.context.test      = ctx.test;
        b.state.texa              = { 0x00u, true, 0x80u };
        b.state.textureWidth      = 16u;
        b.state.textureHeight     = 16u;
        b.vertices[0] = { 140.0f, 240.0f, 9500000.0, 128, 128, 128, 64, 1.0f, 0, 0, 0u,        0u,        255 };
        b.vertices[1] = { 220.0f, 320.0f, 9500000.0, 128, 128, 128, 64, 1.0f, 0, 0, 16u * 16u, 16u * 16u, 255 };
        backend.Submit(b);
    }

    // 5. Alpha-Blended Quads (0101 standard + 0201 additive overlap + write-only Z)
    {
        GSPrimitiveBatch b{};
        b.vertexCount = 2u;
        b.state.context = ctx;
        b.state.context.alpha = makeAlphaReg(0u, 1u, 0u, 1u, 0x40u); // Cs*As + Cd*(1-As)
        b.state.context.test  = makeTestReg(true, 6u, 0x10u, 0u, false, false, false, 1u); // ZTE=0, ZMSK=0 (write-only Z!)
        b.state.prim.type = GS_PRIM_SPRITE;
        b.state.prim.tme  = false;
        b.state.prim.abe  = true;
        b.state.prim.fge  = true;
        b.state.fogR      = 0x20u;
        b.state.fogG      = 0x40u;
        b.state.fogB      = 0x80u;

        b.vertices[0] = { 240.0f, 240.0f, 11000000.0, 255, 180,  40, 0x40u, 1.0f, 0, 0, 0, 0, 200 };
        b.vertices[1] = { 380.0f, 380.0f, 11000000.0, 255, 180,  40, 0x40u, 1.0f, 0, 0, 0, 0, 200 };
        backend.Submit(b);

        // Overlapping translucent quad (RPCS3 self-blend guard flushes prior quad)
        b.vertices[0] = { 290.0f, 270.0f, 11500000.0,  40, 220, 255, 0x40u, 1.0f, 0, 0, 0, 0, 255 };
        b.vertices[1] = { 420.0f, 400.0f, 11500000.0,  40, 220, 255, 0x40u, 1.0f, 0, 0, 0, 0, 255 };
        backend.Submit(b);

        // Additive glow quad (0201: Cs*As + Cd)
        b.state.context.alpha = makeAlphaReg(0u, 2u, 0u, 1u, 0x80u);
        b.vertices[0] = { 260.0f, 260.0f, 12000000.0, 128,  64, 255, 0x30u, 1.0f, 0, 0, 0, 0, 255 };
        b.vertices[1] = { 340.0f, 340.0f, 12000000.0, 128,  64, 255, 0x30u, 1.0f, 0, 0, 0, 0, 255 };
        backend.Submit(b);
    }

    // 6. Scissor Test: valid clamped rect + out-of-bounds/empty skip safety
    {
        GSPrimitiveBatch b{};
        b.vertexCount = 3u;
        b.state.context = ctx;
        b.state.context.scissor = { 440u, 599u, 240u, 420u };
        b.state.prim.type = GS_PRIM_TRIANGLE;
        b.state.prim.iip  = false; // Flat shaded
        b.state.prim.tme  = false;
        b.vertices[0] = { 420.0f, 220.0f, 13000000.0, 255,   0,   0, 128, 1.0f, 0, 0, 0, 0, 255 };
        b.vertices[1] = { 620.0f, 220.0f, 13000000.0,   0, 255,   0, 128, 1.0f, 0, 0, 0, 0, 255 };
        b.vertices[2] = { 520.0f, 430.0f, 13000000.0, 240, 200,  40, 128, 1.0f, 0, 0, 0, 0, 255 };
        backend.Submit(b);

        // Out-of-bounds scissor: skipped safely without hanging RSX.
        b.state.context.scissor = { 700u, 900u, 500u, 600u };
        backend.Submit(b);

        // Inverted empty scissor: skipped safely.
        b.state.context.scissor = { 300u, 100u, 300u, 100u };
        backend.Submit(b);
    }

    // 7. Line & Point primitives
    {
        GSPrimitiveBatch b{};
        b.vertexCount = 2u;
        b.state.context = ctx;
        b.state.prim.type = GS_PRIM_LINE;
        b.state.prim.iip  = true;
        b.vertices[0] = {  40.0f, 400.0f, 14000000.0, 255, 255, 255, 128, 1.0f, 0, 0, 0, 0, 255 };
        b.vertices[1] = { 600.0f, 400.0f, 14000000.0, 255,  80,  80, 128, 1.0f, 0, 0, 0, 0, 255 };
        backend.Submit(b);

        b.vertexCount = 1u;
        b.state.prim.type = GS_PRIM_POINT;
        b.vertices[0] = { 320.0f, 224.0f, 15000000.0, 255, 255,   0, 128, 1.0f, 0, 0, 0, 0, 255 };
        backend.Submit(b);
    }

    backend.TextureFlush();
    backend.Flush();
    backend.Sync(GSSyncReason::Presentation);
}

} // namespace

int main()
{
    logLine("[RSX-GS-TEST] === START PlayStation 3 RSX GS Backend Verification ===");

    const bool fpFixOk = testPerspectiveFixHelper();

    RsxBackendConfig cfg{};
    cfg.targetResolution  = 720u;
    cfg.ps2Width          = 640u;
    cfg.ps2Height         = 448u;
    cfg.texPoolBytes      = 64u * 1024u * 1024u;
    cfg.vtxSliceBytes     = 4u * 1024u * 1024u;
    cfg.widescreen16x9    = false;
    cfg.enableUploadDedup = true;
    cfg.fieldQueueDepth   = 2u;

    std::vector<uint8_t> ps2Vram(4u * 1024u * 1024u, 0u);
    auto backend = std::make_unique<GSRsxBackend>(cfg);
    backend->Initialize(ps2Vram.data(), static_cast<uint32_t>(ps2Vram.size()));

    const bool rsxOk = backend->IsRsxInitialized() && !backend->WantsRawGif();
    const RsxVramLayout layout = backend->GetVramLayout();
    const RsxDevice *dev = backend->GetRsxDevice();
    const RsxBackendStats initStats = backend->GetStats();

    logLine("[RSX-GS-TEST] INIT: rsxReady=%d wantsRawGif=%d disp=%ux%u(pitch=%u) ps2=%ux%u(pitch=%u)",
            rsxOk ? 1 : 0, backend->WantsRawGif() ? 1 : 0,
            dev ? dev->disp_w : 0u, dev ? dev->disp_h : 0u, dev ? dev->disp_pitch : 0u,
            dev ? dev->ps2_w : 0u, dev ? dev->ps2_h : 0u, dev ? dev->ps2_color_pitch : 0u);

    logLine("[RSX-GS-TEST] SHADER_UCODE: main_vp=%uB untex_fp=%uB tex_fp=%uB blit_vp=%uB blit_fp=%uB",
            initStats.shaderMainVpUcodeBytes,
            initStats.shaderUntexFpUcodeBytes,
            initStats.shaderTexFpUcodeBytes,
            initStats.shaderBlitVpUcodeBytes,
            initStats.shaderBlitFpUcodeBytes);

    logLine("[RSX-GS-TEST] VRAM_LAYOUT: dispFB=%uB dispZ=%uB ps2C=%uB ps2Z=%uB texPool=%uB shadersVbo=%uB totalGDDR3=%uB (%.2f MiB)",
            layout.display_buf_bytes, layout.display_depth_bytes,
            layout.ps2_color_bytes, layout.ps2_depth_bytes,
            layout.tex_pool_bytes, layout.shader_vbo_bytes,
            layout.total_gddr3_bytes, layout.total_gddr3_bytes / (1024.0 * 1024.0));

    logLine("[RSX-GS-TEST] XDR_LAYOUT: hostFifo=%uB (%.2f MiB) vtxRing=%uB (%.2f MiB, 3x%u MiB) ps2VramMirror=4.00 MiB",
            layout.xdr_host_bytes, layout.xdr_host_bytes / (1024.0 * 1024.0),
            layout.xdr_vtx_ring_bytes, layout.xdr_vtx_ring_bytes / (1024.0 * 1024.0),
            cfg.vtxSliceBytes / (1024u * 1024u));

    const bool shadersOk =
        initStats.shaderMainVpUcodeBytes  > 0u &&
        initStats.shaderUntexFpUcodeBytes > 0u &&
        initStats.shaderTexFpUcodeBytes   > 0u &&
        initStats.shaderBlitVpUcodeBytes  > 0u &&
        initStats.shaderBlitFpUcodeBytes  > 0u;

    bool vramOk      = false;
    bool texDecodeOk = false;
    bool presentOk   = true;
    if (rsxOk && shadersOk) {
        vramOk = testVramSwizzleAndTransfers(*backend);
        uploadPalettizedAssets(*backend);

        // Render and present 5 synthetic frames (frames 0..2 in 4:3, frames 3..4 in 16:9).
        for (uint32_t frame = 0u; frame < 5u; ++frame) {
            backend->SetWidescreen16x9(frame >= 3u);
            renderSyntheticFrame(*backend, frame);

            if (frame == 0u) {
                texDecodeOk = verifyDecodedGddr3Textures(*backend);
            }

            GSPresentationRequest req{};
            req.pmode     = 0x1ull;
            req.bgcolor   = 0x00100804ull;
            req.vsyncTick = frame + 1u;
            PresentationFrame pf = backend->Present(req);
            if (static_cast<bool>(pf)) {
                presentOk = false; // RSX self-presents and returns empty PresentationFrame
            }
            logLine("[RSX-GS-TEST] FRAME %u presented (aspect=%s)",
                    frame, (frame >= 3u) ? "16:9" : "4:3");
        }

        backend->Sync(GSSyncReason::Finish);
    }

    const RsxBackendStats st = backend->GetStats();
    const bool renderStatsOk =
        (st.presents == 5u) &&
        (st.clears == 5u) &&
        (st.drawCalls >= 30u) &&     // includes AFAIL 2-pass extra draw calls!
        (st.trianglesEmitted >= 50u) &&
        (st.scissorSkips == 10u) &&  // 2 invalid scissors x 5 frames
        (st.clutLoads >= 1u) &&
        (st.texCacheMisses == 4u) && // CT32 + T8 + T4 + CT16 decoded once on frame 0
        (st.texCacheHits >= 16u);    // 4 textures x 4 remaining frames hit cache!

    logLine("[RSX-GS-TEST] STATS: prims=%llu tris=%llu draws=%llu scissorSkips=%llu texHits=%llu texMisses=%llu clutLoads=%llu presents=%llu clears=%llu",
            static_cast<unsigned long long>(st.primitivesSubmitted),
            static_cast<unsigned long long>(st.trianglesEmitted),
            static_cast<unsigned long long>(st.drawCalls),
            static_cast<unsigned long long>(st.scissorSkips),
            static_cast<unsigned long long>(st.texCacheHits),
            static_cast<unsigned long long>(st.texCacheMisses),
            static_cast<unsigned long long>(st.clutLoads),
            static_cast<unsigned long long>(st.presents),
            static_cast<unsigned long long>(st.clears));

    // Clean RSX teardown before process exit.
    backend.reset();

    const bool allPass = fpFixOk && rsxOk && shadersOk && vramOk && texDecodeOk && presentOk && renderStatsOk;
    logLine("[RSX-GS-TEST] SUMMARY: fpPcFix=%s rsxInit=%s shaders=%s vramXferDedup=%s gddr3TexDecode=%s present=%s renderStats=%s => %s",
            fpFixOk ? "PASS" : "FAIL",
            rsxOk ? "PASS" : "FAIL",
            shadersOk ? "PASS" : "FAIL",
            vramOk ? "PASS" : "FAIL",
            texDecodeOk ? "PASS" : "FAIL",
            presentOk ? "PASS" : "FAIL",
            renderStatsOk ? "PASS" : "FAIL",
            allPass ? "ALL_PASS" : "FAIL");
    logLine("[RSX-GS-TEST] === EXIT ===");

    sysProcessExit(allPass ? 0 : 1);
    return allPass ? 0 : 1;
}
