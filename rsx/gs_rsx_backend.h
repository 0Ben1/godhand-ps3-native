#pragma once

#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_backend_state.h"

#include "rsx_helpers.h"

#include <cstdint>
#include <memory>
#include <vector>

struct RsxBackendConfig
{
    uint32_t targetResolution   = 720u;                 // 720 (default) or 1080
    uint32_t ps2Width           = 640u;                 // PS2 native render target width
    uint32_t ps2Height          = 448u;                 // PS2 native render target height
    uint32_t texPoolBytes       = 24u * 1024u * 1024u;  // 24 MiB GDDR3 texture pool (L2 content-hashed cache keeps streaming textures resident)
    uint32_t vtxSliceBytes      = 2u * 1024u * 1024u;   // Per-slice PPU XDR vertex ring (x3 = 6 MiB; SPE 0 owns dedicated 16 MiB RSX ring)
    float    halfPixelOffsetX   = 0.0f;                 // Optional half-pixel offset X
    float    halfPixelOffsetY   = 0.0f;                 // Optional half-pixel offset Y
    bool     widescreen16x9     = false;                // false = 4:3 pillarbox, true = 16:9 stretch
    bool     enableUploadDedup  = true;                 // ARUS Pillar 1 upload content-hash dedup
    uint8_t  fieldQueueDepth    = 2u;                   // ARUS Pillar 4 max unretired RSX fields
};

struct RsxBackendStats
{
    uint64_t primitivesSubmitted    = 0u;
    uint64_t trianglesEmitted       = 0u;
    uint64_t drawCalls              = 0u;
    uint64_t scissorSkips           = 0u;
    uint64_t texCacheHits           = 0u;
    uint64_t texContentHits         = 0u;
    uint64_t texCacheMisses         = 0u;
    uint64_t clutLoads              = 0u;
    uint64_t uploadCalls            = 0u;
    uint64_t uploadDedupHits        = 0u;
    uint64_t uploadDedupBytesSaved  = 0u;
    uint64_t presents               = 0u;
    uint64_t clears                 = 0u;
    uint64_t rttHits                = 0u;
    uint64_t rttBarriers            = 0u;
    uint64_t vramBlits              = 0u;
    uint64_t cpuVramSyncs           = 0u;
    uint64_t syncFinishStalls       = 0u;
    uint32_t texRingWraps           = 0u;
    uint32_t texPoolUsedBytes       = 0u;
    uint32_t texPoolCapBytes        = 0u;
    uint32_t activeColorTargets     = 0u;
    uint32_t lastDispFbp            = 0u;
    uint32_t lastDispW              = 0u;
    uint32_t lastDispH              = 0u;
    uint32_t lastDispSource         = 0u; // 0=none, 1=gpu_rt, 2=cpu_vram
    uint32_t shaderMainVpUcodeBytes = 0u;
    uint32_t shaderUntexFpUcodeBytes= 0u;
    uint32_t shaderTexFpUcodeBytes  = 0u;
    uint32_t shaderBlitVpUcodeBytes = 0u;
    uint32_t shaderBlitFpUcodeBytes = 0u;
};

struct Vu1DirectVert;

class GSRsxBackend final : public GSRasterBackend, public GSBackendStateAccess
{
public:
    explicit GSRsxBackend(const RsxBackendConfig &cfg = {});
    ~GSRsxBackend() override;

    GSRsxBackend(const GSRsxBackend &) = delete;
    GSRsxBackend &operator=(const GSRsxBackend &) = delete;

    // ------------------------------------------------------------------
    // GSRasterBackend overrides (exact match to runtime/gs/gs_backend.h)
    // ------------------------------------------------------------------
    void Initialize(uint8_t *vram, uint32_t vramSize) override;
    void Reset() override;

    void Submit(const GSPrimitiveBatch &batch) override;
    bool SubmitDirectStrip(const GSPrimitiveBatch &stateBatch,
                           uint32_t drawStateVersion,
                           const Vu1DirectVert *verts,
                           uint32_t vertCount,
                           uint8_t primType,
                           uint32_t *outEmittedTris);
    bool SubmitDirectRsxTris(const GSPrimitiveBatch &stateBatch,
                             uint32_t drawStateVersion,
                             uint32_t vtxStartSlot,
                             uint32_t triVertCount,
                             uint32_t vtxEndMonotonic,
                             bool hasLowAlpha,
                             uint8_t primType,
                             uint32_t *outEmittedTris);
    void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) override;

    void BeginTransfer(const GSTransferCommand &command) override;
    void UploadImage(const uint8_t *data, uint32_t sizeBytes) override;

    void Flush() override;
    void TextureFlush() override;
    void Sync(GSSyncReason reason) override;
    PresentationFrame Present(const GSPresentationRequest &request) override;

    bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override;
    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override;

    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override;
    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override;
    void SnapshotVram(std::vector<uint8_t> &out) const override;
    GSTransferSnapshot GetTransferSnapshot() const override;

    bool WantsRawGif() const override { return false; }

    // ------------------------------------------------------------------
    // GSBackendStateAccess overrides
    // ------------------------------------------------------------------
    bool ExportState(GSBackendState &out) override;
    bool ImportState(const GSBackendState &state) override;

    // ------------------------------------------------------------------
    // PS3 RSX configuration & diagnostics
    // ------------------------------------------------------------------
    bool IsRsxInitialized() const;
    void SetWidescreen16x9(bool enabled);
    void SetHalfPixelOffset(float offsetX, float offsetY);
    RsxBackendStats GetStats() const;
    RsxVramLayout GetVramLayout() const;
    const RsxDevice *GetRsxDevice() const;
    uint32_t QueryRetiredSpuVtxTail(uint32_t curPpuVtxTail) noexcept;
    void     ForceFlushSpuVtxFence() noexcept;

    // 2P split-screen ping-pong capture, clear, commit, and tiny badge overlay helpers.
    bool     CoopCaptureHalf(int halfIdx, uint32_t preferFbp, uint32_t cropW, uint32_t cropH) noexcept;
    bool     CoopClearCurrentTarget(uint32_t preferFbp, uint32_t preferZbp, uint32_t rgba) noexcept;
    void     CoopCommitFrame(int mode, uint32_t cropW, uint32_t cropH) noexcept;
    void     CoopCommitSingleHalf(int halfIdx, int mode, uint32_t cropW, uint32_t cropH) noexcept;
    void     CoopSetOverlayText(int slot, const char *text, uint32_t argbColor, uint32_t bgArgb) noexcept;
    bool     ShouldSkipDuplicateCoopPresent() const noexcept;

private:
    enum class PrepareBatchResult : uint8_t
    {
        Ready    = 0u,
        SkipDraw = 1u,
        Fallback = 2u,
        Abort    = 3u,
    };

    void SubmitUnlocked(const GSPrimitiveBatch &batch, bool alreadyLocked, uint32_t drawVer);
    void SubmitDirectRsxTrisFallback(const GSPrimitiveBatch &stateBatch,
                                     uint32_t drawStateVersion,
                                     uint32_t vtxStartSlot,
                                     uint32_t triVertCount);
    PrepareBatchResult PrepareBatchUnlocked(const GSDrawState &state, uint8_t primType, uint32_t drawVer,
                                            bool isSpuDirect = false, uint32_t spuStartVert = 0u,
                                            uint32_t spuVertCount = 0u);

    struct Impl;
    RsxBackendConfig      m_cfg{};
    std::unique_ptr<Impl> m_impl;
};

using GSBackendRSX = GSRsxBackend;

// Continuous lightweight PPU timebase (mftb) exclusive profiling accumulators.
extern "C" {
uint64_t rsx_prof_up_ns(void);
uint64_t rsx_prof_res_ns(void);
uint64_t rsx_prof_sub_ns(void);
uint64_t rsx_prof_fl_ns(void);
uint64_t rsx_prof_gate_ns(void);
uint64_t rsx_prof_pres_ns(void);
uint64_t rsx_prof_pres_wait_ns(void);
uint64_t rsx_prof_tex_content_hits(void);
uint64_t rsx_prof_up_dedup_hits(void);
uint64_t rsx_prof_up_chunked(void);
uint64_t rsx_prof_up_blkov(void);
uint64_t rsx_prof_src_tex_hits(void);
uint64_t rsx_prof_def_mat(void);

// Zero-copy SPE 0 -> RSX vertex ring bridge (PS3 Pass 25/26).
void    *ps3RsxGetSpuVtxRing(uint32_t *outCapVerts);
uint32_t ps3RsxQueryRetiredSpuVtxTail(uint32_t curPpuVtxTail);
void     ps3RsxForceFlushSpuVtxFence(void);
void     ps3RsxSetRdramRange(const void *base, uint32_t sizeBytes);

// 2P split-screen RSX compositor bridge (zero extra CPU readback; lazy 4 MiB GDDR3 ping-pong).
// mode: 0 = off (normal fullscreen/4:3), 1 = split P1 top + P2 bottom,
//       2 = split P1 dead (dark spectate P2) + P2 bottom,
//       3 = split P1 top + P2 dead (dark spectate P1).
int      ps3RsxCoopCaptureHalf(int halfIdx, uint32_t preferFbp, uint32_t cropW, uint32_t cropH);
int      ps3RsxCoopClearCurrentTarget(uint32_t preferFbp, uint32_t preferZbp, uint32_t rgba);
void     ps3RsxCoopCommitFrame(int mode, uint32_t cropW, uint32_t cropH);
void     ps3RsxCoopCommitSingleHalf(int halfIdx, int mode, uint32_t cropW, uint32_t cropH);
// slot: 0 = P1 top-left badge, 1 = P2 bottom-left badge, 2 = top-center banner (menus/toast),
//       3 = P1 center dead banner, 4 = P2 center dead banner,
//       5..16 = centered modal menu panel lines (e.g. Stage Warp quick menu).
void     ps3RsxCoopSetOverlayText(int slot, const char *text, uint32_t argbColor, uint32_t bgArgb);
float    ps3RsxGetDisplayAspect(void);
}
