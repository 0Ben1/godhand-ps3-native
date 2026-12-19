/* SPDX-License-Identifier: MIT */
/*
 * Low-level PlayStation 3 RSX / libgcm helper layer for God Hand PS3 port.
 *
 * Adapted from rsxkit (MIT License):
 *   - fifo_callback / rsxkit_reserve (explicit "memory" clobber)
 *   - rsxkit_fp_fix_perspective (clear SRC2 bit 31 in NV40 FP ucode)
 *   - XMB-safe videoConfigure & PPU-side flip waiting (no gcmSetWaitFlip stall)
 */
#include "rsx_helpers.h"

#include <malloc.h>
#include <stddef.h>
#include <string.h>
#include <sys/systime.h>
#include <sysutil/video.h>

#define RSX_DEFAULT_CMD_SIZE       (1u * 1024u * 1024u)
#define RSX_DEFAULT_HOST_SIZE      (4u * 1024u * 1024u)
#define RSX_DEFAULT_VTX_SLICE_SIZE (4u * 1024u * 1024u)
#define RSX_DEFAULT_TEX_POOL_SIZE  (64u * 1024u * 1024u)
#define RSX_DEFAULT_PS2_W          640u
#define RSX_DEFAULT_PS2_H          448u

#define RSX_SURF_ALIGN 128u
#define RSX_TEX_ALIGN  128u
#define RSX_PITCH_ALIGN 64u

/* NV40 fragment program instruction bits (after 16-bit halfword swap). */
#define FP_END          0x00000001u
#define FP_SRC_TYPE(w)  ((w) & 3u)
#define FP_SRC_CONST    2u
#define FP_DISABLE_PC   0x80000000u

typedef struct BlitVertex {
    float x, y, z, w;
    float u, v;
} BlitVertex; /* 24 bytes */

static inline uint32_t align_up(uint32_t v, uint32_t a)
{
    return (v + a - 1u) & ~(a - 1u);
}

static inline uint32_t swap_halves(uint32_t w)
{
    return (w << 16) | (w >> 16);
}

/*
 * Invoke libgcm's 32-bit OPD context callback with an explicit "memory"
 * clobber so GCC reloads ctx->current and ctx->end after segment wrap.
 */
static s32 __attribute__((noinline)) rsx_fifo_callback(gcmContextData *context, u32 count)
{
    register u64 r3 __asm__("r3") = (u64)(uintptr_t)context;
    register u64 r4 __asm__("r4") = count;
    u32 opd = (u32)context->callback;
    __asm__ __volatile__(
        "stdu 1,-128(1)\n\t"
        "std 2,40(1)\n\t"
        "lwz 0,0(%2)\n\t"
        "lwz 2,4(%2)\n\t"
        "mtctr 0\n\t"
        "bctrl\n\t"
        "ld 2,40(1)\n\t"
        "addi 1,1,128\n\t"
        : "+r"(r3), "+r"(r4)
        : "b"((u64)opd)
        : "r0", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12",
          "ctr", "lr", "xer", "cr0", "cr1", "cr5", "cr6", "cr7", "memory");
    return (s32)r3;
}

void rsxkit_reserve_slow(gcmContextData *ctx, uint32_t words)
{
    if (!ctx)
        return;
    rsx_fifo_callback(ctx, words);
}

void rsxkit_reserve(gcmContextData *ctx, uint32_t words)
{
    if (!ctx)
        return;
    if (ctx->current + words <= ctx->end)
        return;
    rsx_fifo_callback(ctx, words);
}

void rsxkit_fp_fix_perspective(void *ucode, uint32_t size)
{
    if (!ucode || size < 16u)
        return;
    uint32_t *words = (uint32_t *)ucode;
    uint32_t n = size / 4u;
    for (uint32_t i = 0; i + 4u <= n;) {
        uint32_t *insn = words + i;
        uint32_t w0 = swap_halves(insn[0]);
        int has_const = 0;
        for (int s = 1; s < 4; ++s) {
            if (FP_SRC_TYPE(swap_halves(insn[s])) == FP_SRC_CONST)
                has_const = 1;
        }
        uint32_t w3 = swap_halves(insn[3]) & ~FP_DISABLE_PC;
        insn[3] = swap_halves(w3);
        i += has_const ? 8u : 4u;
        if (w0 & FP_END)
            break;
    }
}

void rsx_load_vp_consts(gcmContextData *ctx, uint32_t base_const,
                        uint32_t count_vec4, const float *data)
{
    if (!ctx || !data || count_vec4 == 0u)
        return;
    /* Each 8-vec4 chunk uses up to 34 FIFO words; reserve conservatively. */
    uint32_t chunks = (count_vec4 + 7u) / 8u;
    rsxkit_reserve(ctx, chunks * 40u + 8u);
    rsxLoadVertexProgramParameterBlock(ctx, base_const, count_vec4, data);
}

void *rsx_fp_upload(const rsxFragmentProgram *fp, uint32_t *out_offset, uint32_t *out_size)
{
    if (!fp || !out_offset)
        return NULL;
    void *ucode = NULL;
    u32 size = 0;
    rsxFragmentProgramGetUCode(fp, &ucode, &size);
    if (!ucode || size == 0u)
        return NULL;
    void *buf = rsxMemalign(64, size);
    if (!buf)
        return NULL;
    memcpy(buf, ucode, size);
    rsxkit_fp_fix_perspective(buf, size);
    rsxAddressToOffset(buf, out_offset);
    if (out_size)
        *out_size = size;
    return buf;
}

void rsx_emit_label(RsxDevice *dev, uint8_t label_idx, uint32_t value, int flush)
{
    if (!dev || !dev->ctx)
        return;
    rsxkit_reserve(dev->ctx, 16u);
    rsxSetWriteBackendLabel(dev->ctx, label_idx, value);
    if (flush)
        rsxFlushBuffer(dev->ctx);
}

uint32_t rsx_vtx_done_seq(void)
{
    volatile uint32_t *label = (volatile uint32_t *)gcmGetLabelAddress(RSX_LABEL_VTX_RING);
    return *label;
}

void rsx_wait_label(RsxDevice *dev, uint8_t label_idx, uint32_t value)
{
    if (!dev || !dev->ctx)
        return;
    volatile uint32_t *label = (volatile uint32_t *)gcmGetLabelAddress(label_idx);
    if ((int32_t)(*label - value) >= 0)
        return;
    rsxFlushBuffer(dev->ctx);
    while ((int32_t)(*label - value) < 0)
        sysUsleep(100);
}

void rsx_finish(RsxDevice *dev)
{
    if (!dev || !dev->ctx)
        return;
    uint32_t v = ++dev->finish_seq;
    rsx_emit_label(dev, RSX_LABEL_FINISH, v, 1);
    rsx_wait_label(dev, RSX_LABEL_FINISH, v);
}

uint32_t rsx_fence_emit(RsxDevice *dev)
{
    if (!dev || !dev->ctx)
        return 0u;
    uint32_t v = ++dev->fence_seq;
    rsx_emit_label(dev, RSX_LABEL_FENCE, v, 1);
    return v;
}

int rsx_fence_done(uint32_t fence)
{
    volatile uint32_t *label = (volatile uint32_t *)gcmGetLabelAddress(RSX_LABEL_FENCE);
    return (int32_t)(*label - fence) >= 0;
}

void rsx_fence_wait(RsxDevice *dev, uint32_t fence)
{
    rsx_wait_label(dev, RSX_LABEL_FENCE, fence);
}

void rsx_field_gate(RsxDevice *dev, uint32_t max_in_flight)
{
    if (!dev || !dev->ctx)
        return;
    uint32_t seq = ++dev->field_seq;
    rsx_emit_label(dev, RSX_LABEL_FIELD_GATE, seq, 1);
    if (max_in_flight == 0u)
        max_in_flight = 1u;
    if (seq > max_in_flight)
        rsx_wait_label(dev, RSX_LABEL_FIELD_GATE, seq - max_in_flight);
}

uint32_t rsx_field_gate_emit(RsxDevice *dev)
{
    if (!dev || !dev->ctx)
        return 0u;
    uint32_t seq = ++dev->field_seq;
    rsx_emit_label(dev, RSX_LABEL_FIELD_GATE, seq, 1);
    return seq;
}

void rsx_field_gate_wait(uint32_t target_seq)
{
    if (target_seq == 0u)
        return;
    volatile uint32_t *label = (volatile uint32_t *)gcmGetLabelAddress(RSX_LABEL_FIELD_GATE);
    while ((int32_t)(*label - target_seq) < 0)
        sysUsleep(100);
}

static int init_video_720p(RsxDevice *dev, uint32_t target_res, uint32_t *out_pitch)
{
    static const int32_t modes_720[] = {
        VIDEO_RESOLUTION_720, VIDEO_RESOLUTION_1080, VIDEO_RESOLUTION_480, VIDEO_RESOLUTION_576
    };
    static const int32_t modes_1080[] = {
        VIDEO_RESOLUTION_1080, VIDEO_RESOLUTION_720, VIDEO_RESOLUTION_480, VIDEO_RESOLUTION_576
    };
    const int32_t *modes = (target_res == 1080u) ? modes_1080 : modes_720;

    videoResolution res;
    memset(&res, 0, sizeof(res));
    int32_t chosen = -1;
    for (int i = 0; i < 4; ++i) {
        if (videoGetResolutionAvailability(VIDEO_PRIMARY, modes[i], VIDEO_ASPECT_AUTO, 0) == 1 &&
            videoGetResolution(modes[i], &res) == 0) {
            chosen = modes[i];
            break;
        }
    }
    if (chosen < 0)
        return RSX_EVIDEO;

    videoState st;
    memset(&st, 0, sizeof(st));
    int have_state = (videoGetState(VIDEO_PRIMARY, 0, &st) == 0);

    videoConfiguration cur;
    memset(&cur, 0, sizeof(cur));
    int have_cur = (videoGetConfiguration(VIDEO_PRIMARY, &cur, NULL) == 0);

    uint32_t pitch = align_up((uint32_t)res.width * 4u, RSX_PITCH_ALIGN);
    videoConfiguration vc;
    memset(&vc, 0, sizeof(vc));
    if (have_cur && cur.resolution == (u8)chosen &&
        cur.format == VIDEO_BUFFER_FORMAT_XRGB &&
        cur.pitch >= (uint32_t)res.width * 4u) {
        /* Preserve XMB pitch/aspect to avoid double HDMI renegotiation on PS3. */
        vc = cur;
        pitch = cur.pitch;
    } else {
        vc.resolution = (u8)chosen;
        vc.format = VIDEO_BUFFER_FORMAT_XRGB;
        vc.aspect = VIDEO_ASPECT_AUTO;
        vc.pitch = pitch;
    }

    if (videoConfigure(VIDEO_PRIMARY, &vc, NULL, 0) != 0)
        return RSX_EVIDEO;

    int wide = (chosen == VIDEO_RESOLUTION_720 || chosen == VIDEO_RESOLUTION_1080);
    if (have_state && st.displayMode.aspect != VIDEO_ASPECT_AUTO)
        wide = (st.displayMode.aspect == VIDEO_ASPECT_16_9);

    dev->disp_w = res.width;
    dev->disp_h = res.height;
    dev->disp_aspect = wide ? (16.0f / 9.0f) : (4.0f / 3.0f);
    dev->mode_id = chosen;
    *out_pitch = pitch;
    return RSX_OK;
}

static void init_blit_quads(RsxDevice *dev)
{
    /* Quad 0 (verts 0..3): 4:3 pillarboxed on display aspect. */
    float x43 = (dev->disp_aspect > (4.0f / 3.0f)) ? ((4.0f / 3.0f) / dev->disp_aspect) : 1.0f;
    float y43 = (dev->disp_aspect < (4.0f / 3.0f)) ? (dev->disp_aspect / (4.0f / 3.0f)) : 1.0f;

    BlitVertex *q = (BlitVertex *)dev->blit_vbo;
    /* 4:3 pillarboxed */
    q[0] = (BlitVertex){ -x43,  y43, 0.0f, 1.0f, 0.0f, 0.0f };
    q[1] = (BlitVertex){  x43,  y43, 0.0f, 1.0f, 1.0f, 0.0f };
    q[2] = (BlitVertex){ -x43, -y43, 0.0f, 1.0f, 0.0f, 1.0f };
    q[3] = (BlitVertex){  x43, -y43, 0.0f, 1.0f, 1.0f, 1.0f };
    /* 16:9 widescreen stretch */
    q[4] = (BlitVertex){ -1.0f,  1.0f, 0.0f, 1.0f, 0.0f, 0.0f };
    q[5] = (BlitVertex){  1.0f,  1.0f, 0.0f, 1.0f, 1.0f, 0.0f };
    q[6] = (BlitVertex){ -1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f };
    q[7] = (BlitVertex){  1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f };
}

int rsx_device_init(RsxDevice *dev, const RsxDeviceConfig *cfg,
                    const void *blit_vpo, const void *blit_fpo)
{
    if (!dev || !blit_vpo || !blit_fpo)
        return RSX_EARG;

    memset(dev, 0, sizeof(*dev));

    uint32_t cmd_size = (cfg && cfg->cmd_size) ? cfg->cmd_size : RSX_DEFAULT_CMD_SIZE;
    uint32_t host_size = (cfg && cfg->host_size) ? cfg->host_size : RSX_DEFAULT_HOST_SIZE;
    uint32_t vtx_slice = (cfg && cfg->vtx_slice_size) ? cfg->vtx_slice_size : RSX_DEFAULT_VTX_SLICE_SIZE;
    uint32_t tex_pool = (cfg && cfg->tex_pool_size) ? cfg->tex_pool_size : RSX_DEFAULT_TEX_POOL_SIZE;
    uint32_t ps2_w = (cfg && cfg->ps2_width) ? cfg->ps2_width : RSX_DEFAULT_PS2_W;
    uint32_t ps2_h = (cfg && cfg->ps2_height) ? cfg->ps2_height : RSX_DEFAULT_PS2_H;
    uint32_t target_res = (cfg && cfg->target_resolution) ? cfg->target_resolution : 720u;

    /* gcmInit / gcmMapMainMemory require 1 MiB alignment and 1 MiB size granularity. */
    host_size = align_up(host_size, 1u << 20);
    vtx_slice = align_up(vtx_slice, 1u << 20);

    dev->host_mem = memalign(1u << 20, host_size);
    if (!dev->host_mem)
        return RSX_ENOMEM;
    dev->host_size = host_size;

    if (rsxInit(&dev->ctx, cmd_size, host_size, dev->host_mem) != 0 || !dev->ctx) {
        rsx_device_shutdown(dev);
        return RSX_EINIT;
    }

    /* Zero-initialize all backend labels used by this layer. */
    *(volatile u32 *)gcmGetLabelAddress(RSX_LABEL_FINISH)     = 0u;
    *(volatile u32 *)gcmGetLabelAddress(RSX_LABEL_FENCE)      = 0u;
    *(volatile u32 *)gcmGetLabelAddress(RSX_LABEL_FIELD_GATE) = 0u;
    *(volatile u32 *)gcmGetLabelAddress(RSX_LABEL_VTX_RING)   = 0u;
    *(volatile u32 *)gcmGetLabelAddress(RSX_LABEL_TEX_RING)   = 0u;
    __sync_synchronize();

    uint32_t disp_pitch = 0;
    int rc = init_video_720p(dev, target_res, &disp_pitch);
    if (rc != RSX_OK) {
        rsx_device_shutdown(dev);
        return rc;
    }

    rsx_finish(dev);
    gcmSetFlipMode(GCM_FLIP_VSYNC);

    /* 1. Display front + back buffers (X8R8G8B8, 128-byte aligned). */
    dev->disp_pitch = disp_pitch;
    uint32_t disp_fb_bytes = dev->disp_h * dev->disp_pitch;
    for (uint32_t i = 0; i < RSX_DISPLAY_BUFFERS; ++i) {
        dev->disp_color[i] = rsxMemalign(RSX_SURF_ALIGN, disp_fb_bytes);
        if (!dev->disp_color[i]) {
            rsx_device_shutdown(dev);
            return RSX_ENOMEM;
        }
        memset(dev->disp_color[i], 0, disp_fb_bytes);
        rsxAddressToOffset(dev->disp_color[i], &dev->disp_color_off[i]);
        gcmSetDisplayBuffer((u8)i, dev->disp_color_off[i], dev->disp_pitch,
                            (u32)dev->disp_w, (u32)dev->disp_h);
    }

    /* 2. Display default depth buffer (Z24S8). */
    dev->disp_depth_pitch = align_up(dev->disp_w * 4u, RSX_PITCH_ALIGN);
    uint32_t disp_z_bytes = dev->disp_h * dev->disp_depth_pitch;
    dev->disp_depth = rsxMemalign(RSX_SURF_ALIGN, disp_z_bytes);
    if (!dev->disp_depth) {
        rsx_device_shutdown(dev);
        return RSX_ENOMEM;
    }
    memset(dev->disp_depth, 0, disp_z_bytes);
    rsxAddressToOffset(dev->disp_depth, &dev->disp_depth_off);

    /* 3. PS2 640x448 A8R8G8B8 color + Z24S8 depth render target. */
    dev->ps2_w = ps2_w;
    dev->ps2_h = ps2_h;
    dev->ps2_color_pitch = align_up(ps2_w * 4u, RSX_SURF_ALIGN);
    dev->ps2_depth_pitch = align_up(ps2_w * 4u, RSX_SURF_ALIGN);
    uint32_t ps2_c_bytes = ps2_h * dev->ps2_color_pitch;
    uint32_t ps2_z_bytes = ps2_h * dev->ps2_depth_pitch;

    dev->ps2_color = rsxMemalign(RSX_SURF_ALIGN, ps2_c_bytes);
    dev->ps2_depth = rsxMemalign(RSX_SURF_ALIGN, ps2_z_bytes);
    if (!dev->ps2_color || !dev->ps2_depth) {
        rsx_device_shutdown(dev);
        return RSX_ENOMEM;
    }
    memset(dev->ps2_color, 0, ps2_c_bytes);
    memset(dev->ps2_depth, 0, ps2_z_bytes);
    rsxAddressToOffset(dev->ps2_color, &dev->ps2_color_off);
    rsxAddressToOffset(dev->ps2_depth, &dev->ps2_depth_off);

    /* 4. Triple-buffered XDR vertex ring mapped via gcmMapMainMemory. */
    dev->vtx_slice_size = vtx_slice;
    dev->vtx_total_size = vtx_slice * RSX_VTX_RING_SLICES;
    dev->vtx_mem = memalign(1u << 20, dev->vtx_total_size);
    if (!dev->vtx_mem) {
        rsx_device_shutdown(dev);
        return RSX_ENOMEM;
    }
    if (gcmMapMainMemory(dev->vtx_mem, dev->vtx_total_size, &dev->vtx_io_offset) != 0) {
        free(dev->vtx_mem);
        dev->vtx_mem = NULL;
        rsx_device_shutdown(dev);
        return RSX_ENOMEM;
    }

    /* 4b. Dedicated 16 MiB RSX-mapped XDR ring for SPE 0 zero-copy triangles (524,288 verts,
     * power-of-2; prevents mid-frame circular fence stalls during 2P dual-viewport split-screen).
     * Falls back cleanly to 8 MiB if XDR allocation fails. */
    dev->spu_vtx_size = 16u << 20;
    dev->spu_vtx_mem = memalign(1u << 20, dev->spu_vtx_size);
    if (!dev->spu_vtx_mem) {
        dev->spu_vtx_size = 8u << 20;
        dev->spu_vtx_mem = memalign(1u << 20, dev->spu_vtx_size);
    }
    if (dev->spu_vtx_mem) {
        if (gcmMapMainMemory(dev->spu_vtx_mem, dev->spu_vtx_size, &dev->spu_vtx_io_offset) != 0) {
            free(dev->spu_vtx_mem);
            dev->spu_vtx_mem = NULL;
            dev->spu_vtx_io_offset = 0u;
            dev->spu_vtx_size = 0u;
        }
    } else {
        dev->spu_vtx_size = 0u;
    }

    /* 5. Linear GDDR3 texture pool allocator (safe fallback cascade down to 32 MiB). */
    dev->tex_pool = rsxMemalign(RSX_TEX_ALIGN, tex_pool);
    if (!dev->tex_pool) {
        static const uint32_t kFallbacks[] = {
            160u << 20, 144u << 20, 112u << 20, 64u << 20, 32u << 20
        };
        for (uint32_t fi = 0u; fi < (uint32_t)(sizeof(kFallbacks) / sizeof(kFallbacks[0])); ++fi) {
            if (kFallbacks[fi] < tex_pool) {
                dev->tex_pool = rsxMemalign(RSX_TEX_ALIGN, kFallbacks[fi]);
                if (dev->tex_pool) {
                    tex_pool = kFallbacks[fi];
                    break;
                }
            }
        }
    }
    if (!dev->tex_pool) {
        rsx_device_shutdown(dev);
        return RSX_ENOMEM;
    }
    dev->tex_pool_size = tex_pool;
    rsxAddressToOffset(dev->tex_pool, &dev->tex_pool_off);
    dev->tex_ring_head = 0u;
    dev->tex_ring_gen = 1u;

    /* 6. Blit shaders & static GDDR3 quad VBO. */
    dev->blit_vp = (const rsxVertexProgram *)blit_vpo;
    dev->blit_fp = (const rsxFragmentProgram *)blit_fpo;
    u32 vp_size = 0;
    rsxVertexProgramGetUCode(dev->blit_vp, &dev->blit_vp_ucode, &vp_size);
    dev->blit_fp_vram = rsx_fp_upload(dev->blit_fp, &dev->blit_fp_off, &dev->blit_fp_size);
    dev->blit_vbo = rsxMemalign(128, sizeof(BlitVertex) * 8u);
    if (!dev->blit_vp_ucode || !dev->blit_fp_vram || !dev->blit_vbo) {
        rsx_device_shutdown(dev);
        return RSX_ENOMEM;
    }
    rsxAddressToOffset(dev->blit_vbo, &dev->blit_vbo_off);
    init_blit_quads(dev);

    /* Record exact VRAM/XDR layout accounting. */
    dev->layout.display_buf_bytes   = disp_fb_bytes * RSX_DISPLAY_BUFFERS;
    dev->layout.display_depth_bytes = disp_z_bytes;
    dev->layout.ps2_color_bytes     = ps2_c_bytes;
    dev->layout.ps2_depth_bytes     = ps2_z_bytes;
    dev->layout.tex_pool_bytes      = dev->tex_pool_size;
    dev->layout.shader_vbo_bytes    = align_up(dev->blit_fp_size, 64u) + align_up(sizeof(BlitVertex) * 8u, 128u);
    dev->layout.total_gddr3_bytes   = dev->layout.display_buf_bytes +
                                      dev->layout.display_depth_bytes +
                                      dev->layout.ps2_color_bytes +
                                      dev->layout.ps2_depth_bytes +
                                      dev->layout.tex_pool_bytes +
                                      dev->layout.shader_vbo_bytes;
    dev->layout.xdr_host_bytes      = dev->host_size;
    dev->layout.xdr_vtx_ring_bytes  = dev->vtx_total_size + dev->spu_vtx_size;

    rsx_unbind_vertex_arrays(dev->ctx);
    dev->initialized = 1;
    return RSX_OK;
}

void rsx_device_shutdown(RsxDevice *dev)
{
    if (!dev)
        return;

    if (dev->ctx) {
        rsx_wait_flip(dev);
        rsx_finish(dev);
        rsxFinish(dev->ctx, 1);
    }

    if (dev->spu_vtx_mem) {
        if (dev->ctx)
            gcmUnmapEaIoAddress(dev->spu_vtx_mem);
        free(dev->spu_vtx_mem);
        dev->spu_vtx_mem = NULL;
        dev->spu_vtx_io_offset = 0u;
        dev->spu_vtx_size = 0u;
    }

    if (dev->vtx_mem) {
        if (dev->ctx)
            gcmUnmapEaIoAddress(dev->vtx_mem);
        free(dev->vtx_mem);
        dev->vtx_mem = NULL;
    }

    if (dev->blit_vbo)    { rsxFree(dev->blit_vbo);    dev->blit_vbo = NULL; }
    if (dev->blit_fp_vram){ rsxFree(dev->blit_fp_vram);dev->blit_fp_vram = NULL; }
    if (dev->tex_pool)    { rsxFree(dev->tex_pool);    dev->tex_pool = NULL; }
    if (dev->ps2_depth)   { rsxFree(dev->ps2_depth);   dev->ps2_depth = NULL; }
    if (dev->ps2_color)   { rsxFree(dev->ps2_color);   dev->ps2_color = NULL; }
    if (dev->disp_depth)  { rsxFree(dev->disp_depth);  dev->disp_depth = NULL; }
    for (uint32_t i = 0; i < RSX_DISPLAY_BUFFERS; ++i) {
        if (dev->disp_color[i]) {
            rsxFree(dev->disp_color[i]);
            dev->disp_color[i] = NULL;
        }
    }

    dev->ctx = NULL;
    dev->initialized = 0;
}

void rsx_unbind_vertex_arrays(gcmContextData *ctx)
{
    if (!ctx)
        return;
    rsxkit_reserve(ctx, 96u);
    for (u8 i = 0; i < 16u; ++i)
        rsxBindVertexArrayAttrib(ctx, i, 0, 0, 0, 0, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
}

void rsx_invalidate_vertex_cache_full(gcmContextData *ctx)
{
    if (!ctx)
        return;
    rsxkit_reserve(ctx, 8u);
    u32 *cmd = ctx->current;
    *cmd++ = (1u << 18u) | 0x1710u; /* NV4097_INVALIDATE_VERTEX_CACHE_FILE */
    *cmd++ = 0u;
    *cmd++ = 0x40000000u | (3u << 18u) | 0x1714u; /* 3x NV4097_INVALIDATE_VERTEX_FILE */
    *cmd++ = 0u;
    *cmd++ = 0u;
    *cmd++ = 0u;
    ctx->current = cmd;
}

void rsx_draw_arrays_fast(gcmContextData *ctx, u8 prim_type, u32 first, u32 count)
{
    if (!ctx || count == 0u)
        return;

    /*
     * Fast monotonic-slice draw: caller binds VTXBUF_ADDRESS once per vertex-ring
     * slice (emitting rsx_invalidate_vertex_cache_full once on slice bind/wrap) and
     * advances `first` monotonically across draws so real NV40 RSX never hits stale
     * pre-T&L vertex-file entries without paying 0x1710 + 3x 0x1714 per draw call.
     */
    const u32 total_chunks = (count + 255u) >> 8u;
    if (total_chunks <= 2047u) {
        rsxkit_reserve(ctx, total_chunks + 5u);
        u32 *cmd = ctx->current;
        *cmd++ = (1u << 18u) | 0x1808u;
        *cmd++ = (u32)prim_type;
        *cmd++ = (total_chunks == 1u)
                     ? ((1u << 18u) | 0x1814u)
                     : (0x40000000u | (total_chunks << 18u) | 0x1814u);
        u32 cur = first;
        u32 rem = count;
        while (rem > 0u) {
            const u32 chunk = (rem > 256u) ? 256u : rem;
            *cmd++ = ((chunk - 1u) << 24u) | (cur & 0x00FFFFFFu);
            cur += chunk;
            rem -= chunk;
        }
        *cmd++ = (1u << 18u) | 0x1808u;
        *cmd++ = 0u;
        ctx->current = cmd;
        return;
    }

    rsxkit_reserve(ctx, 2u);
    {
        u32 *cmd = ctx->current;
        *cmd++ = (1u << 18u) | 0x1808u;
        *cmd++ = (u32)prim_type;
        ctx->current = cmd;
    }

    u32 cur = first;
    u32 rem = count;
    while (rem > 0u) {
        const u32 rem_chunks = (rem + 255u) >> 8u;
        const u32 pkt_chunks = (rem_chunks > 2047u) ? 2047u : rem_chunks;
        rsxkit_reserve(ctx, pkt_chunks + 1u);
        u32 *cmd = ctx->current;
        *cmd++ = (pkt_chunks == 1u)
                     ? ((1u << 18u) | 0x1814u)
                     : (0x40000000u | (pkt_chunks << 18u) | 0x1814u);
        for (u32 i = 0u; i < pkt_chunks; ++i) {
            const u32 chunk = (rem > 256u) ? 256u : rem;
            *cmd++ = ((chunk - 1u) << 24u) | (cur & 0x00FFFFFFu);
            cur += chunk;
            rem -= chunk;
        }
        ctx->current = cmd;
    }

    rsxkit_reserve(ctx, 2u);
    ctx->current[0] = (1u << 18u) | 0x1808u;
    ctx->current[1] = 0u;
    ctx->current += 2;
}

void rsx_draw_arrays_no_inval(gcmContextData *ctx, u8 prim_type, u32 first, u32 count)
{
    if (!ctx || count == 0u)
        return;

    /*
     * Real PS3 NV40 RSX silicon caches fetched vertices by vertex index in BOTH
     * the Vertex Cache (0x1710) and pre-T&L Vertex File (0x1714). Updating
     * NV40TCL_VTXBUF_ADDRESS (0x1680) while reusing first=0 without invalidating
     * both caches causes real NV40 hardware to read stale vertices from prior draws
     * (exploding geometry and screen flickers on PS3, hidden on RPCS3).
     * Emit 0x1710 + 3x 0x1714 (6 FIFO words, matching PSL1GHT rsxInvalidateVertexCache
     * + rsxDrawVertexArray) right before NV4097_SET_BEGIN_END (0x1808).
     */
    const u32 total_chunks = (count + 255u) >> 8u;
    if (total_chunks <= 2047u) {
        rsxkit_reserve(ctx, total_chunks + 11u);
        u32 *cmd = ctx->current;
        *cmd++ = (1u << 18u) | 0x1710u; /* NV4097_INVALIDATE_VERTEX_CACHE_FILE */
        *cmd++ = 0u;
        *cmd++ = 0x40000000u | (3u << 18u) | 0x1714u; /* 3x NV4097_INVALIDATE_VERTEX_FILE */
        *cmd++ = 0u;
        *cmd++ = 0u;
        *cmd++ = 0u;
        *cmd++ = (1u << 18u) | 0x1808u;
        *cmd++ = (u32)prim_type;
        *cmd++ = (total_chunks == 1u)
                     ? ((1u << 18u) | 0x1814u)
                     : (0x40000000u | (total_chunks << 18u) | 0x1814u);
        u32 cur = first;
        u32 rem = count;
        while (rem > 0u) {
            const u32 chunk = (rem > 256u) ? 256u : rem;
            *cmd++ = ((chunk - 1u) << 24u) | (cur & 0x00FFFFFFu);
            cur += chunk;
            rem -= chunk;
        }
        *cmd++ = (1u << 18u) | 0x1808u;
        *cmd++ = 0u;
        ctx->current = cmd;
        return;
    }

    rsxkit_reserve(ctx, 8u);
    {
        u32 *cmd = ctx->current;
        *cmd++ = (1u << 18u) | 0x1710u; /* NV4097_INVALIDATE_VERTEX_CACHE_FILE */
        *cmd++ = 0u;
        *cmd++ = 0x40000000u | (3u << 18u) | 0x1714u; /* 3x NV4097_INVALIDATE_VERTEX_FILE */
        *cmd++ = 0u;
        *cmd++ = 0u;
        *cmd++ = 0u;
        *cmd++ = (1u << 18u) | 0x1808u;
        *cmd++ = (u32)prim_type;
        ctx->current = cmd;
    }

    u32 cur = first;
    u32 rem = count;
    while (rem > 0u) {
        const u32 rem_chunks = (rem + 255u) >> 8u;
        const u32 pkt_chunks = (rem_chunks > 2047u) ? 2047u : rem_chunks;
        rsxkit_reserve(ctx, pkt_chunks + 1u);
        u32 *cmd = ctx->current;
        *cmd++ = (pkt_chunks == 1u)
                     ? ((1u << 18u) | 0x1814u)
                     : (0x40000000u | (pkt_chunks << 18u) | 0x1814u);
        for (u32 i = 0u; i < pkt_chunks; ++i) {
            const u32 chunk = (rem > 256u) ? 256u : rem;
            *cmd++ = ((chunk - 1u) << 24u) | (cur & 0x00FFFFFFu);
            cur += chunk;
            rem -= chunk;
        }
        ctx->current = cmd;
    }

    rsxkit_reserve(ctx, 2u);
    ctx->current[0] = (1u << 18u) | 0x1808u;
    ctx->current[1] = 0u;
    ctx->current += 2;
}

static void set_common_viewport(gcmContextData *ctx, uint32_t w, uint32_t h)
{
    f32 scale[4]  = { (f32)w * 0.5f, (f32)h * -0.5f, 0.5f, 0.0f };
    f32 offset[4] = { (f32)w * 0.5f, (f32)h *  0.5f, 0.5f, 0.0f };
    rsxSetViewport(ctx, 0, 0, (u16)w, (u16)h, 0.0f, 1.0f, scale, offset);
    rsxSetScissor(ctx, 0, 0, (u16)w, (u16)h);
    for (u8 i = 0; i < 8u; ++i)
        rsxSetViewportClip(ctx, i, (u16)w, (u16)h);
    rsxSetZMinMaxControl(ctx, GCM_FALSE, GCM_TRUE, GCM_FALSE);
    rsxSetColorMaskMrt(ctx, 0);
    rsxSetUserClipPlaneControl(ctx,
        GCM_USER_CLIP_PLANE_DISABLE, GCM_USER_CLIP_PLANE_DISABLE,
        GCM_USER_CLIP_PLANE_DISABLE, GCM_USER_CLIP_PLANE_DISABLE,
        GCM_USER_CLIP_PLANE_DISABLE, GCM_USER_CLIP_PLANE_DISABLE);
}

void rsx_bind_color_depth_target(RsxDevice *dev,
                                 uint32_t color_off, uint32_t color_pitch,
                                 uint32_t depth_off, uint32_t depth_pitch,
                                 uint32_t w, uint32_t h)
{
    if (!dev || !dev->ctx || w == 0u || h == 0u)
        return;
    rsxkit_reserve(dev->ctx, 192u);

    gcmSurface sf;
    memset(&sf, 0, sizeof(sf));
    sf.colorFormat      = GCM_SURFACE_A8R8G8B8;
    sf.colorTarget      = GCM_SURFACE_TARGET_0;
    sf.colorLocation[0] = GCM_LOCATION_RSX;
    sf.colorOffset[0]   = color_off;
    sf.colorPitch[0]    = color_pitch;
    for (int i = 1; i < 4; ++i) {
        sf.colorLocation[i] = GCM_LOCATION_RSX;
        sf.colorOffset[i]   = 0;
        sf.colorPitch[i]    = 64;
    }
    sf.depthFormat   = GCM_SURFACE_ZETA_Z24S8;
    sf.depthLocation = GCM_LOCATION_RSX;
    sf.depthOffset   = depth_off;
    sf.depthPitch    = depth_pitch;
    sf.type          = GCM_SURFACE_TYPE_LINEAR;
    sf.antiAlias     = GCM_SURFACE_CENTER_1;
    sf.width         = (u16)w;
    sf.height        = (u16)h;
    sf.x             = 0;
    sf.y             = 0;

    rsxSetSurface(dev->ctx, &sf);
    set_common_viewport(dev->ctx, w, h);
    rsxSetShadeModel(dev->ctx, GCM_SHADE_MODEL_SMOOTH);
    rsxSetCullFaceEnable(dev->ctx, GCM_FALSE);
    rsxSetStencilTestEnable(dev->ctx, GCM_FALSE);
    rsxSetAlphaTestEnable(dev->ctx, GCM_FALSE);
    rsxSetLogicOpEnable(dev->ctx, GCM_FALSE);
    rsxSetBlendOptimization(dev->ctx, GCM_TRUE);
}

/* Pass 67: Lightweight RSX RT switch when static PS2 pipeline state is already bound. */
void rsx_set_ps2_surface_fast(RsxDevice *dev,
                              uint32_t color_off, uint32_t color_pitch,
                              uint32_t depth_off, uint32_t depth_pitch,
                              uint32_t w, uint32_t h,
                              uint32_t same_dims)
{
    if (!dev || !dev->ctx || w == 0u || h == 0u)
        return;
    rsxkit_reserve(dev->ctx, same_dims ? 48u : 112u);

    gcmSurface sf;
    memset(&sf, 0, sizeof(sf));
    sf.colorFormat      = GCM_SURFACE_A8R8G8B8;
    sf.colorTarget      = GCM_SURFACE_TARGET_0;
    sf.colorLocation[0] = GCM_LOCATION_RSX;
    sf.colorOffset[0]   = color_off;
    sf.colorPitch[0]    = color_pitch;
    for (int i = 1; i < 4; ++i) {
        sf.colorLocation[i] = GCM_LOCATION_RSX;
        sf.colorOffset[i]   = 0;
        sf.colorPitch[i]    = 64;
    }
    sf.depthFormat   = GCM_SURFACE_ZETA_Z24S8;
    sf.depthLocation = GCM_LOCATION_RSX;
    sf.depthOffset   = depth_off;
    sf.depthPitch    = depth_pitch;
    sf.type          = GCM_SURFACE_TYPE_LINEAR;
    sf.antiAlias     = GCM_SURFACE_CENTER_1;
    sf.width         = (u16)w;
    sf.height        = (u16)h;
    sf.x             = 0;
    sf.y             = 0;

    rsxSetSurface(dev->ctx, &sf);
    if (!same_dims) {
        f32 scale[4]  = { (f32)w * 0.5f, (f32)h * -0.5f, 0.5f, 0.0f };
        f32 offset[4] = { (f32)w * 0.5f, (f32)h *  0.5f, 0.5f, 0.0f };
        rsxSetViewport(dev->ctx, 0, 0, (u16)w, (u16)h, 0.0f, 1.0f, scale, offset);
        for (u8 i = 0; i < 8u; ++i)
            rsxSetViewportClip(dev->ctx, i, (u16)w, (u16)h);
    }
}

void rsx_bind_ps2_target(RsxDevice *dev)
{
    if (!dev || !dev->ctx)
        return;
    rsx_bind_color_depth_target(dev,
                                dev->ps2_color_off, dev->ps2_color_pitch,
                                dev->ps2_depth_off, dev->ps2_depth_pitch,
                                dev->ps2_w, dev->ps2_h);
}

void rsx_bind_display_target(RsxDevice *dev)
{
    if (!dev || !dev->ctx)
        return;
    rsxkit_reserve(dev->ctx, 192u);

    gcmSurface sf;
    memset(&sf, 0, sizeof(sf));
    sf.colorFormat      = GCM_SURFACE_X8R8G8B8;
    sf.colorTarget      = GCM_SURFACE_TARGET_0;
    sf.colorLocation[0] = GCM_LOCATION_RSX;
    sf.colorOffset[0]   = dev->disp_color_off[dev->cur_fb];
    sf.colorPitch[0]    = dev->disp_pitch;
    for (int i = 1; i < 4; ++i) {
        sf.colorLocation[i] = GCM_LOCATION_RSX;
        sf.colorOffset[i]   = 0;
        sf.colorPitch[i]    = 64;
    }
    sf.depthFormat   = GCM_SURFACE_ZETA_Z24S8;
    sf.depthLocation = GCM_LOCATION_RSX;
    sf.depthOffset   = dev->disp_depth_off;
    sf.depthPitch    = dev->disp_depth_pitch;
    sf.type          = GCM_SURFACE_TYPE_LINEAR;
    sf.antiAlias     = GCM_SURFACE_CENTER_1;
    sf.width         = (u16)dev->disp_w;
    sf.height        = (u16)dev->disp_h;
    sf.x             = 0;
    sf.y             = 0;

    rsxSetSurface(dev->ctx, &sf);
    set_common_viewport(dev->ctx, dev->disp_w, dev->disp_h);
    rsxSetColorMask(dev->ctx, GCM_COLOR_MASK_B | GCM_COLOR_MASK_G |
                              GCM_COLOR_MASK_R | GCM_COLOR_MASK_A);
    rsxSetDepthTestEnable(dev->ctx, GCM_FALSE);
    rsxSetDepthWriteEnable(dev->ctx, GCM_FALSE);
    rsxSetStencilTestEnable(dev->ctx, GCM_FALSE);
    rsxSetAlphaTestEnable(dev->ctx, GCM_FALSE);
    rsxSetBlendEnable(dev->ctx, GCM_FALSE);
    rsxSetCullFaceEnable(dev->ctx, GCM_FALSE);
    rsxSetShadeModel(dev->ctx, GCM_SHADE_MODEL_SMOOTH);
}

void *rsx_vtx_alloc(RsxDevice *dev, uint32_t bytes, uint32_t *out_io_offset)
{
    if (!dev || !dev->vtx_mem || bytes == 0u || bytes > dev->vtx_slice_size)
        return NULL;
    uint32_t aligned = align_up(bytes, 32u);
    if (dev->vtx_slice_used + aligned > dev->vtx_slice_size)
        return NULL;

    uint32_t slice_base = dev->vtx_slice_idx * dev->vtx_slice_size;
    uint32_t rel = slice_base + dev->vtx_slice_used;
    dev->vtx_slice_used += aligned;

    if (out_io_offset)
        *out_io_offset = dev->vtx_io_offset + rel;
    return (uint8_t *)dev->vtx_mem + rel;
}

static uint32_t vtx_next_slice_impl(RsxDevice *dev, int flush)
{
    if (!dev || !dev->ctx)
        return 0u;
    /* Stamp the slice we just finished submitting. */
    uint32_t seq = ++dev->vtx_seq;
    dev->vtx_slice_fence[dev->vtx_slice_idx] = seq;
    rsx_emit_label(dev, RSX_LABEL_VTX_RING, seq, flush);

    /* Advance to next slice and wait if RSX still reads it. */
    dev->vtx_slice_idx = (dev->vtx_slice_idx + 1u) % RSX_VTX_RING_SLICES;
    uint32_t wait_seq = dev->vtx_slice_fence[dev->vtx_slice_idx];
    if (wait_seq != 0u)
        rsx_wait_label(dev, RSX_LABEL_VTX_RING, wait_seq);
    dev->vtx_slice_used = 0u;
    return seq;
}

void rsx_vtx_next_slice(RsxDevice *dev)
{
    (void)vtx_next_slice_impl(dev, 1);
}

uint32_t rsx_vtx_next_slice_noflush(RsxDevice *dev)
{
    return vtx_next_slice_impl(dev, 0);
}

void rsx_vtx_wait_seq(uint32_t target_seq)
{
    if (target_seq == 0u)
        return;
    volatile uint32_t *label = (volatile uint32_t *)gcmGetLabelAddress(RSX_LABEL_VTX_RING);
    while ((int32_t)(*label - target_seq) < 0)
        sysUsleep(100);
}

int rsx_tex_alloc(RsxDevice *dev, uint32_t width, uint32_t height,
                  uint32_t bpp, RsxTexAlloc *out)
{
    if (!dev || !dev->tex_pool || !out || width == 0u || height == 0u || bpp == 0u)
        return RSX_EARG;

    uint32_t pitch = align_up(width * bpp, RSX_PITCH_ALIGN);
    uint32_t size = align_up(pitch * height, RSX_TEX_ALIGN);
    if (size > dev->tex_pool_size)
        return RSX_ENOMEM;

    uint32_t head = align_up(dev->tex_ring_head, RSX_TEX_ALIGN);
    if (head + size > dev->tex_pool_size) {
        /* Wait for all prior draws sampling the old lap before wrapping. */
        rsx_finish(dev);
        head = 0u;
        dev->tex_ring_gen++;
        dev->tex_ring_wraps++;
    }

    dev->tex_ring_head = head + size;
    out->cpu_ptr    = (uint8_t *)dev->tex_pool + head;
    out->rsx_offset = dev->tex_pool_off + head;
    out->pitch      = pitch;
    out->size       = size;
    out->ring_gen   = dev->tex_ring_gen;
    return RSX_OK;
}

void rsx_wait_flip(RsxDevice *dev)
{
    if (!dev || !dev->flip_pending)
        return;
    /* PPU-side flip wait (never gcmSetWaitFlip inside RSX FIFO). */
    while (gcmGetFlipStatus() != 0)
        sysUsleep(150);
    dev->flip_pending = 0;
}

static BlitVertex *alloc_blit_quad(RsxDevice *dev, uint32_t *out_io_off)
{
    BlitVertex *q = (BlitVertex *)rsx_vtx_alloc(dev, (uint32_t)(sizeof(BlitVertex) * 4u), out_io_off);
    if (!q) {
        rsx_vtx_next_slice(dev);
        q = (BlitVertex *)rsx_vtx_alloc(dev, (uint32_t)(sizeof(BlitVertex) * 4u), out_io_off);
    }
    return q;
}

void rsx_blit_texture_to_display(RsxDevice *dev,
                                 uint32_t tex_off, uint32_t tex_pitch,
                                 uint32_t tex_w, uint32_t tex_h,
                                 uint32_t remap,
                                 float u0, float v0, float u1, float v1,
                                 int widescreen_16x9, uint32_t bg_rgb,
                                 int clear_first, int alpha_blend_256)
{
    if (!dev || !dev->ctx || !dev->initialized)
        return;

    /* Allocate dynamic quad BEFORE emitting display state so slice wrap stays clean. */
    uint32_t vtx_io_off = 0u;
    BlitVertex *q = NULL;
    if (tex_w > 0u && tex_h > 0u && tex_pitch > 0u) {
        q = alloc_blit_quad(dev, &vtx_io_off);
        if (q) {
            float x = 1.0f;
            float y = 1.0f;
            if (!widescreen_16x9) {
                x = (dev->disp_aspect > (4.0f / 3.0f)) ? ((4.0f / 3.0f) / dev->disp_aspect) : 1.0f;
                y = (dev->disp_aspect < (4.0f / 3.0f)) ? (dev->disp_aspect / (4.0f / 3.0f)) : 1.0f;
            }
            q[0] = (BlitVertex){ -x,  y, 0.0f, 1.0f, u0, v0 };
            q[1] = (BlitVertex){  x,  y, 0.0f, 1.0f, u1, v0 };
            q[2] = (BlitVertex){ -x, -y, 0.0f, 1.0f, u0, v1 };
            q[3] = (BlitVertex){  x, -y, 0.0f, 1.0f, u1, v1 };
        }
    }

    rsxkit_reserve(dev->ctx, 384u);
    rsxSetWaitForIdle(dev->ctx);
    rsxInvalidateTextureCache(dev->ctx, GCM_INVALIDATE_TEXTURE);

    if (clear_first) {
        rsx_bind_display_target(dev);
        /* Fullscreen 16:9 blit overwrites every pixel of the 720p display buffer;
         * skip the redundant 3.68 MB rsxClearSurface fill unless letterboxing or blanking. */
        if (!widescreen_16x9 || !q) {
            rsxkit_reserve(dev->ctx, 256u);
            rsxSetClearColor(dev->ctx, bg_rgb & 0x00FFFFFFu);
            rsxSetClearDepthStencil(dev->ctx, 0x00000000u);
            rsxClearSurface(dev->ctx, GCM_CLEAR_R | GCM_CLEAR_G | GCM_CLEAR_B | GCM_CLEAR_A);
        }
    }

    if (!q)
        return;

    if (!clear_first && alpha_blend_256 < 256) {
        uint32_t a8 = (alpha_blend_256 < 0) ? 0u : (uint32_t)alpha_blend_256;
        if (a8 > 255u)
            a8 = 255u;
        uint32_t bc = (a8 << 24u) | (a8 << 16u) | (a8 << 8u) | a8;
        rsxSetBlendEnable(dev->ctx, GCM_TRUE);
        rsxSetBlendEquation(dev->ctx, GCM_FUNC_ADD, GCM_FUNC_ADD);
        rsxSetBlendFunc(dev->ctx, GCM_CONSTANT_ALPHA, GCM_ONE_MINUS_CONSTANT_ALPHA,
                        GCM_ONE, GCM_ZERO);
        rsxSetBlendColor(dev->ctx, bc, 0u);
    } else {
        rsxSetBlendEnable(dev->ctx, GCM_FALSE);
    }

    gcmTexture tex;
    memset(&tex, 0, sizeof(tex));
    tex.format    = GCM_TEXTURE_FORMAT_A8R8G8B8 | GCM_TEXTURE_FORMAT_LIN | GCM_TEXTURE_FORMAT_NRM;
    tex.mipmap    = 1;
    tex.dimension = GCM_TEXTURE_DIMS_2D;
    tex.cubemap   = GCM_FALSE;
    tex.remap     = remap;
    tex.width     = (u16)tex_w;
    tex.height    = (u16)tex_h;
    tex.depth     = 1;
    tex.location  = GCM_LOCATION_RSX;
    tex.pitch     = tex_pitch;
    tex.offset    = tex_off;

    rsxLoadTexture(dev->ctx, 0, &tex);
    rsxTextureControl(dev->ctx, 0, GCM_TRUE, 0 << 8, 12 << 8, GCM_TEXTURE_MAX_ANISO_1);
    rsxTextureFilter(dev->ctx, 0, 0, GCM_TEXTURE_LINEAR, GCM_TEXTURE_LINEAR,
                     GCM_TEXTURE_CONVOLUTION_QUINCUNX);
    rsxTextureWrapMode(dev->ctx, 0,
                       GCM_TEXTURE_CLAMP_TO_EDGE, GCM_TEXTURE_CLAMP_TO_EDGE,
                       GCM_TEXTURE_CLAMP_TO_EDGE, 0, GCM_TEXTURE_ZFUNC_LESS, 0);

    /* Only unbind COLOR0/COLOR1 (attrs 3 & 4) unused by blit_vp instead of all 16 attrs.
     * rsx_draw_arrays_no_inval emits 0x1710 + 3x 0x1714 AFTER binding POS/TEX0 below. */
    rsxkit_reserve(dev->ctx, 128u);
    rsxBindVertexArrayAttrib(dev->ctx, GCM_VERTEX_ATTRIB_COLOR0, 0, 0, 0, 0, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
    rsxBindVertexArrayAttrib(dev->ctx, GCM_VERTEX_ATTRIB_COLOR1, 0, 0, 0, 0, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);

    rsxLoadVertexProgram(dev->ctx, dev->blit_vp, dev->blit_vp_ucode);
    rsxLoadFragmentProgramLocation(dev->ctx, dev->blit_fp, dev->blit_fp_off, GCM_LOCATION_RSX);

    rsxBindVertexArrayAttrib(dev->ctx, GCM_VERTEX_ATTRIB_POS, 0,
                             vtx_io_off + (u32)offsetof(BlitVertex, x),
                             sizeof(BlitVertex), 4, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_CELL);
    rsxBindVertexArrayAttrib(dev->ctx, GCM_VERTEX_ATTRIB_TEX0, 0,
                             vtx_io_off + (u32)offsetof(BlitVertex, u),
                             sizeof(BlitVertex), 2, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_CELL);

    rsx_draw_arrays_no_inval(dev->ctx, GCM_TYPE_TRIANGLE_STRIP, 0, 4);
}

void rsx_blit_texture_to_display_rect(RsxDevice *dev,
                                      uint32_t tex_off, uint32_t tex_pitch,
                                      uint32_t tex_w, uint32_t tex_h,
                                      uint32_t remap,
                                      float u0, float v0, float u1, float v1,
                                      float ndc_x0, float ndc_y0,
                                      float ndc_x1, float ndc_y1,
                                      int bind_target, int clear_bg, uint32_t bg_rgb,
                                      int blend_mode, uint32_t tint_rgb,
                                      int linear_filter, int wait_idle)
{
    if (!dev || !dev->ctx || !dev->initialized)
        return;

    uint32_t vtx_io_off = 0u;
    BlitVertex *q = NULL;
    if (tex_w > 0u && tex_h > 0u && tex_pitch > 0u) {
        q = alloc_blit_quad(dev, &vtx_io_off);
        if (q) {
            q[0] = (BlitVertex){ ndc_x0, ndc_y1, 0.0f, 1.0f, u0, v0 };
            q[1] = (BlitVertex){ ndc_x1, ndc_y1, 0.0f, 1.0f, u1, v0 };
            q[2] = (BlitVertex){ ndc_x0, ndc_y0, 0.0f, 1.0f, u0, v1 };
            q[3] = (BlitVertex){ ndc_x1, ndc_y0, 0.0f, 1.0f, u1, v1 };
        }
    }

    rsxkit_reserve(dev->ctx, 384u);
    if (wait_idle) {
        rsxSetWaitForIdle(dev->ctx);
        rsxInvalidateTextureCache(dev->ctx, GCM_INVALIDATE_TEXTURE);
    }

    if (bind_target) {
        rsx_bind_display_target(dev);
        if (clear_bg || !q) {
            rsxkit_reserve(dev->ctx, 128u);
            rsxSetClearColor(dev->ctx, bg_rgb & 0x00FFFFFFu);
            rsxSetClearDepthStencil(dev->ctx, 0x00000000u);
            rsxClearSurface(dev->ctx, GCM_CLEAR_R | GCM_CLEAR_G | GCM_CLEAR_B | GCM_CLEAR_A);
        }
    }

    if (!q)
        return;

    if (blend_mode == 1) {
        rsxSetBlendEnable(dev->ctx, GCM_TRUE);
        rsxSetBlendEquation(dev->ctx, GCM_FUNC_ADD, GCM_FUNC_ADD);
        rsxSetBlendFunc(dev->ctx, GCM_CONSTANT_COLOR, GCM_ZERO, GCM_ONE, GCM_ZERO);
        rsxSetBlendColor(dev->ctx, 0xFF000000u | (tint_rgb & 0x00FFFFFFu), 0u);
    } else if (blend_mode == 2) {
        rsxSetBlendEnable(dev->ctx, GCM_TRUE);
        rsxSetBlendEquation(dev->ctx, GCM_FUNC_ADD, GCM_FUNC_ADD);
        rsxSetBlendFunc(dev->ctx, GCM_SRC_ALPHA, GCM_ONE_MINUS_SRC_ALPHA, GCM_ONE, GCM_ZERO);
    } else {
        rsxSetBlendEnable(dev->ctx, GCM_FALSE);
    }

    gcmTexture tex;
    memset(&tex, 0, sizeof(tex));
    tex.format    = GCM_TEXTURE_FORMAT_A8R8G8B8 | GCM_TEXTURE_FORMAT_LIN | GCM_TEXTURE_FORMAT_NRM;
    tex.mipmap    = 1;
    tex.dimension = GCM_TEXTURE_DIMS_2D;
    tex.cubemap   = GCM_FALSE;
    tex.remap     = remap;
    tex.width     = (u16)tex_w;
    tex.height    = (u16)tex_h;
    tex.depth     = 1;
    tex.location  = GCM_LOCATION_RSX;
    tex.pitch     = tex_pitch;
    tex.offset    = tex_off;

    rsxLoadTexture(dev->ctx, 0, &tex);
    rsxTextureControl(dev->ctx, 0, GCM_TRUE, 0 << 8, 12 << 8, GCM_TEXTURE_MAX_ANISO_1);
    u8 filt = linear_filter ? GCM_TEXTURE_LINEAR : GCM_TEXTURE_NEAREST;
    rsxTextureFilter(dev->ctx, 0, 0, filt, filt, GCM_TEXTURE_CONVOLUTION_QUINCUNX);
    rsxTextureWrapMode(dev->ctx, 0,
                       GCM_TEXTURE_CLAMP_TO_EDGE, GCM_TEXTURE_CLAMP_TO_EDGE,
                       GCM_TEXTURE_CLAMP_TO_EDGE, 0, GCM_TEXTURE_ZFUNC_LESS, 0);

    rsxkit_reserve(dev->ctx, 128u);
    rsxBindVertexArrayAttrib(dev->ctx, GCM_VERTEX_ATTRIB_COLOR0, 0, 0, 0, 0, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
    rsxBindVertexArrayAttrib(dev->ctx, GCM_VERTEX_ATTRIB_COLOR1, 0, 0, 0, 0, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);

    rsxLoadVertexProgram(dev->ctx, dev->blit_vp, dev->blit_vp_ucode);
    rsxLoadFragmentProgramLocation(dev->ctx, dev->blit_fp, dev->blit_fp_off, GCM_LOCATION_RSX);

    rsxBindVertexArrayAttrib(dev->ctx, GCM_VERTEX_ATTRIB_POS, 0,
                             vtx_io_off + (u32)offsetof(BlitVertex, x),
                             sizeof(BlitVertex), 4, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_CELL);
    rsxBindVertexArrayAttrib(dev->ctx, GCM_VERTEX_ATTRIB_TEX0, 0,
                             vtx_io_off + (u32)offsetof(BlitVertex, u),
                             sizeof(BlitVertex), 2, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_CELL);

    rsx_draw_arrays_no_inval(dev->ctx, GCM_TYPE_TRIANGLE_STRIP, 0, 4);
}

void rsx_clear_display_scissor_rect(RsxDevice *dev,
                                    uint16_t x, uint16_t y, uint16_t w, uint16_t h,
                                    uint32_t rgb)
{
    if (!dev || !dev->ctx || !dev->initialized || w == 0u || h == 0u)
        return;
    rsxkit_reserve(dev->ctx, 64u);
    rsxSetColorMask(dev->ctx, GCM_COLOR_MASK_B | GCM_COLOR_MASK_G |
                              GCM_COLOR_MASK_R | GCM_COLOR_MASK_A);
    rsxSetScissor(dev->ctx, x, y, w, h);
    rsxSetClearColor(dev->ctx, 0xFF000000u | (rgb & 0x00FFFFFFu));
    rsxClearSurface(dev->ctx, GCM_CLEAR_R | GCM_CLEAR_G | GCM_CLEAR_B | GCM_CLEAR_A);
    rsxSetScissor(dev->ctx, 0u, 0u, (u16)dev->disp_w, (u16)dev->disp_h);
}

void rsx_blit_texture_to_current_target_ex(RsxDevice *dev,
                                           uint32_t tex_off, uint32_t tex_pitch,
                                           uint32_t tex_w, uint32_t tex_h,
                                           uint32_t remap,
                                           float u0, float v0, float u1, float v1,
                                           int linear_filter,
                                           int invalidate_tex_cache)
{
    if (!dev || !dev->ctx || !dev->initialized || tex_w == 0u || tex_h == 0u || tex_pitch == 0u)
        return;

    uint32_t vtx_io_off = 0u;
    BlitVertex *q = alloc_blit_quad(dev, &vtx_io_off);
    if (!q)
        return;

    q[0] = (BlitVertex){ -1.0f,  1.0f, 0.0f, 1.0f, u0, v0 };
    q[1] = (BlitVertex){  1.0f,  1.0f, 0.0f, 1.0f, u1, v0 };
    q[2] = (BlitVertex){ -1.0f, -1.0f, 0.0f, 1.0f, u0, v1 };
    q[3] = (BlitVertex){  1.0f, -1.0f, 0.0f, 1.0f, u1, v1 };

    rsxkit_reserve(dev->ctx, 320u);
    if (invalidate_tex_cache)
        rsxInvalidateTextureCache(dev->ctx, GCM_INVALIDATE_TEXTURE);

    rsxSetColorMask(dev->ctx, GCM_COLOR_MASK_B | GCM_COLOR_MASK_G |
                              GCM_COLOR_MASK_R | GCM_COLOR_MASK_A);
    rsxSetDepthTestEnable(dev->ctx, GCM_FALSE);
    rsxSetDepthWriteEnable(dev->ctx, GCM_FALSE);
    rsxSetStencilTestEnable(dev->ctx, GCM_FALSE);
    rsxSetAlphaTestEnable(dev->ctx, GCM_FALSE);
    rsxSetBlendEnable(dev->ctx, GCM_FALSE);
    rsxSetCullFaceEnable(dev->ctx, GCM_FALSE);

    gcmTexture tex;
    memset(&tex, 0, sizeof(tex));
    tex.format    = GCM_TEXTURE_FORMAT_A8R8G8B8 | GCM_TEXTURE_FORMAT_LIN | GCM_TEXTURE_FORMAT_NRM;
    tex.mipmap    = 1;
    tex.dimension = GCM_TEXTURE_DIMS_2D;
    tex.cubemap   = GCM_FALSE;
    tex.remap     = remap;
    tex.width     = (u16)tex_w;
    tex.height    = (u16)tex_h;
    tex.depth     = 1;
    tex.location  = GCM_LOCATION_RSX;
    tex.pitch     = tex_pitch;
    tex.offset    = tex_off;

    rsxLoadTexture(dev->ctx, 0, &tex);
    rsxTextureControl(dev->ctx, 0, GCM_TRUE, 0 << 8, 12 << 8, GCM_TEXTURE_MAX_ANISO_1);
    u8 filt = linear_filter ? GCM_TEXTURE_LINEAR : GCM_TEXTURE_NEAREST;
    rsxTextureFilter(dev->ctx, 0, 0, filt, filt, GCM_TEXTURE_CONVOLUTION_QUINCUNX);
    rsxTextureWrapMode(dev->ctx, 0,
                       GCM_TEXTURE_CLAMP_TO_EDGE, GCM_TEXTURE_CLAMP_TO_EDGE,
                       GCM_TEXTURE_CLAMP_TO_EDGE, 0, GCM_TEXTURE_ZFUNC_LESS, 0);

    /* Only unbind COLOR0/COLOR1 (attrs 3 & 4) unused by blit_vp instead of all 16 attrs.
     * rsx_draw_arrays_no_inval emits 0x1710 + 3x 0x1714 AFTER binding POS/TEX0 below. */
    rsxkit_reserve(dev->ctx, 128u);
    rsxBindVertexArrayAttrib(dev->ctx, GCM_VERTEX_ATTRIB_COLOR0, 0, 0, 0, 0, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
    rsxBindVertexArrayAttrib(dev->ctx, GCM_VERTEX_ATTRIB_COLOR1, 0, 0, 0, 0, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);

    rsxLoadVertexProgram(dev->ctx, dev->blit_vp, dev->blit_vp_ucode);
    rsxLoadFragmentProgramLocation(dev->ctx, dev->blit_fp, dev->blit_fp_off, GCM_LOCATION_RSX);

    rsxBindVertexArrayAttrib(dev->ctx, GCM_VERTEX_ATTRIB_POS, 0,
                             vtx_io_off + (u32)offsetof(BlitVertex, x),
                             sizeof(BlitVertex), 4, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_CELL);
    rsxBindVertexArrayAttrib(dev->ctx, GCM_VERTEX_ATTRIB_TEX0, 0,
                             vtx_io_off + (u32)offsetof(BlitVertex, u),
                             sizeof(BlitVertex), 2, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_CELL);

    rsx_draw_arrays_no_inval(dev->ctx, GCM_TYPE_TRIANGLE_STRIP, 0, 4);
}

void rsx_blit_texture_to_current_target(RsxDevice *dev,
                                        uint32_t tex_off, uint32_t tex_pitch,
                                        uint32_t tex_w, uint32_t tex_h,
                                        uint32_t remap,
                                        float u0, float v0, float u1, float v1,
                                        int linear_filter)
{
    rsx_blit_texture_to_current_target_ex(dev, tex_off, tex_pitch, tex_w, tex_h,
                                          remap, u0, v0, u1, v1, linear_filter, 1);
}

void rsx_blit_t8h_compose_to_current_target(RsxDevice *dev,
                                            uint32_t src_off, uint32_t src_pitch,
                                            uint32_t src_w, uint32_t src_h,
                                            uint32_t lut_off, uint32_t lut_pitch,
                                            const rsxFragmentProgram *compose_fp,
                                            uint32_t compose_fp_off)
{
    if (!dev || !dev->ctx || !dev->initialized || !compose_fp ||
        src_w == 0u || src_h == 0u || src_pitch == 0u || lut_pitch == 0u)
        return;

    uint32_t vtx_io_off = 0u;
    BlitVertex *q = alloc_blit_quad(dev, &vtx_io_off);
    if (!q)
        return;

    q[0] = (BlitVertex){ -1.0f,  1.0f, 0.0f, 1.0f, 0.0f, 0.0f };
    q[1] = (BlitVertex){  1.0f,  1.0f, 0.0f, 1.0f, 1.0f, 0.0f };
    q[2] = (BlitVertex){ -1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f };
    q[3] = (BlitVertex){  1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f };

    rsxkit_reserve(dev->ctx, 384u);
    rsxSetScissor(dev->ctx, 0u, 0u, (u16)src_w, (u16)src_h);
    rsxSetColorMask(dev->ctx, GCM_COLOR_MASK_A);
    rsxSetDepthTestEnable(dev->ctx, GCM_FALSE);
    rsxSetDepthWriteEnable(dev->ctx, GCM_FALSE);
    rsxSetStencilTestEnable(dev->ctx, GCM_FALSE);
    rsxSetAlphaTestEnable(dev->ctx, GCM_FALSE);
    rsxSetBlendEnable(dev->ctx, GCM_FALSE);
    rsxSetCullFaceEnable(dev->ctx, GCM_FALSE);

    const uint32_t identRemap = GCM_TEXTURE_REMAP_MODE(
        GCM_TEXTURE_REMAP_ORDER_XYXY,
        GCM_TEXTURE_REMAP_COLOR_A, GCM_TEXTURE_REMAP_COLOR_R,
        GCM_TEXTURE_REMAP_COLOR_G, GCM_TEXTURE_REMAP_COLOR_B,
        GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP,
        GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP);

    gcmTexture srcTex;
    memset(&srcTex, 0, sizeof(srcTex));
    srcTex.format    = GCM_TEXTURE_FORMAT_A8R8G8B8 | GCM_TEXTURE_FORMAT_LIN | GCM_TEXTURE_FORMAT_NRM;
    srcTex.mipmap    = 1;
    srcTex.dimension = GCM_TEXTURE_DIMS_2D;
    srcTex.cubemap   = GCM_FALSE;
    srcTex.remap     = identRemap;
    srcTex.width     = (u16)src_w;
    srcTex.height    = (u16)src_h;
    srcTex.depth     = 1;
    srcTex.location  = GCM_LOCATION_RSX;
    srcTex.pitch     = src_pitch;
    srcTex.offset    = src_off;
    rsxLoadTexture(dev->ctx, 0, &srcTex);
    rsxTextureControl(dev->ctx, 0, GCM_TRUE, 0 << 8, 12 << 8, GCM_TEXTURE_MAX_ANISO_1);
    rsxTextureFilter(dev->ctx, 0, 0, GCM_TEXTURE_NEAREST, GCM_TEXTURE_NEAREST, GCM_TEXTURE_CONVOLUTION_QUINCUNX);
    rsxTextureWrapMode(dev->ctx, 0,
                       GCM_TEXTURE_CLAMP_TO_EDGE, GCM_TEXTURE_CLAMP_TO_EDGE,
                       GCM_TEXTURE_CLAMP_TO_EDGE, 0, GCM_TEXTURE_ZFUNC_LESS, 0);

    gcmTexture lutTex;
    memset(&lutTex, 0, sizeof(lutTex));
    lutTex.format    = GCM_TEXTURE_FORMAT_A8R8G8B8 | GCM_TEXTURE_FORMAT_LIN | GCM_TEXTURE_FORMAT_NRM;
    lutTex.mipmap    = 1;
    lutTex.dimension = GCM_TEXTURE_DIMS_2D;
    lutTex.cubemap   = GCM_FALSE;
    lutTex.remap     = identRemap;
    lutTex.width     = 256;
    lutTex.height    = 8;
    lutTex.depth     = 1;
    lutTex.location  = GCM_LOCATION_RSX;
    lutTex.pitch     = lut_pitch;
    lutTex.offset    = lut_off;
    rsxLoadTexture(dev->ctx, 1, &lutTex);
    rsxTextureControl(dev->ctx, 1, GCM_TRUE, 0 << 8, 12 << 8, GCM_TEXTURE_MAX_ANISO_1);
    rsxTextureFilter(dev->ctx, 1, 0, GCM_TEXTURE_NEAREST, GCM_TEXTURE_NEAREST, GCM_TEXTURE_CONVOLUTION_QUINCUNX);
    rsxTextureWrapMode(dev->ctx, 1,
                       GCM_TEXTURE_CLAMP_TO_EDGE, GCM_TEXTURE_CLAMP_TO_EDGE,
                       GCM_TEXTURE_CLAMP_TO_EDGE, 0, GCM_TEXTURE_ZFUNC_LESS, 0);

    rsxBindVertexArrayAttrib(dev->ctx, GCM_VERTEX_ATTRIB_COLOR0, 0, 0, 0, 0, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
    rsxBindVertexArrayAttrib(dev->ctx, GCM_VERTEX_ATTRIB_COLOR1, 0, 0, 0, 0, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);

    rsxLoadVertexProgram(dev->ctx, dev->blit_vp, dev->blit_vp_ucode);
    rsxLoadFragmentProgramLocation(dev->ctx, compose_fp, compose_fp_off, GCM_LOCATION_RSX);

    rsxBindVertexArrayAttrib(dev->ctx, GCM_VERTEX_ATTRIB_POS, 0,
                             vtx_io_off + (u32)offsetof(BlitVertex, x),
                             sizeof(BlitVertex), 4, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_CELL);
    rsxBindVertexArrayAttrib(dev->ctx, GCM_VERTEX_ATTRIB_TEX0, 0,
                             vtx_io_off + (u32)offsetof(BlitVertex, u),
                             sizeof(BlitVertex), 2, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_CELL);

    rsx_draw_arrays_no_inval(dev->ctx, GCM_TYPE_TRIANGLE_STRIP, 0, 4);
}

void rsx_blit_ps2_to_display(RsxDevice *dev, int widescreen_16x9, uint32_t bg_rgb)
{
    if (!dev || !dev->ctx || !dev->initialized)
        return;

    /* Ensure the previous flip retired before overwriting the display backbuffer. */
    rsx_wait_flip(dev);

    uint32_t remap = GCM_TEXTURE_REMAP_MODE(
        GCM_TEXTURE_REMAP_ORDER_XYXY,
        GCM_TEXTURE_REMAP_COLOR_A, GCM_TEXTURE_REMAP_COLOR_R,
        GCM_TEXTURE_REMAP_COLOR_G, GCM_TEXTURE_REMAP_COLOR_B,
        GCM_TEXTURE_REMAP_TYPE_ONE, GCM_TEXTURE_REMAP_TYPE_REMAP,
        GCM_TEXTURE_REMAP_TYPE_REMAP, GCM_TEXTURE_REMAP_TYPE_REMAP);

    rsx_blit_texture_to_display(dev,
                                dev->ps2_color_off, dev->ps2_color_pitch,
                                dev->ps2_w, dev->ps2_h, remap,
                                0.0f, 0.0f, 1.0f, 1.0f,
                                widescreen_16x9, bg_rgb, 1, 256);
}

void rsx_present_flip_nowait(RsxDevice *dev)
{
    if (!dev || !dev->ctx || !dev->initialized)
        return;
    gcmResetFlipStatus();
    rsxkit_reserve(dev->ctx, 64u);
    for (uint32_t tries = 0u; tries < 200u; ++tries) {
        if (gcmSetFlip(dev->ctx, (u8)dev->cur_fb) == 0)
            break;
        sysUsleep(200);
    }
    rsxFlushBuffer(dev->ctx);
    dev->flip_pending = 1;
    dev->cur_fb = (dev->cur_fb + 1u) % RSX_DISPLAY_BUFFERS;
}

void rsx_present_flip(RsxDevice *dev)
{
    if (!dev || !dev->ctx || !dev->initialized)
        return;
    rsx_wait_flip(dev);
    rsx_present_flip_nowait(dev);
}
