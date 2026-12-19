/* SPDX-License-Identifier: MIT */
/*
 * Low-level PlayStation 3 RSX / libgcm helper layer for God Hand PS3 port.
 *
 * FIFO reservation (rsxkit_reserve), fragment program perspective-bit fix
 * (rsxkit_fp_fix_perspective), and XMB-safe video configuration adapted from
 * rsxkit (MIT License).
 */
#ifndef PS3_PORT_RSX_HELPERS_H
#define PS3_PORT_RSX_HELPERS_H

#include <stdint.h>
#include <rsx/rsx.h>
#include <sysutil/video.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Dedicated GCM backend label indices (zero-initialized on device init). */
enum {
    RSX_LABEL_FINISH     = 64,
    RSX_LABEL_FENCE      = 65,
    RSX_LABEL_FIELD_GATE = 66,
    RSX_LABEL_VTX_RING   = 67,
    RSX_LABEL_TEX_RING   = 68
};

enum {
    RSX_OK     =  0,
    RSX_EARG   = -1,
    RSX_EINIT  = -2,
    RSX_EVIDEO = -3,
    RSX_ENOMEM = -4
};

#define RSX_VTX_RING_SLICES 3u
#define RSX_DISPLAY_BUFFERS 3u

typedef struct RsxDeviceConfig {
    uint32_t cmd_size;          /* RSX FIFO command size (default 1 MiB) */
    uint32_t host_size;         /* rsxInit host XDR size (default 4 MiB, 1 MiB aligned) */
    uint32_t vtx_slice_size;    /* Per-slice XDR vertex ring size (default 4 MiB, 1 MiB aligned) */
    uint32_t tex_pool_size;     /* Linear GDDR3 texture ring pool size (default 64 MiB) */
    uint32_t ps2_width;         /* PS2 render target width (default 640) */
    uint32_t ps2_height;        /* PS2 render target height (default 448) */
    uint32_t target_resolution; /* Preferred display height: 720 (default) or 1080 */
} RsxDeviceConfig;

typedef struct RsxTexAlloc {
    void    *cpu_ptr;
    uint32_t rsx_offset;
    uint32_t pitch;
    uint32_t size;
    uint32_t ring_gen;
} RsxTexAlloc;

typedef struct RsxVramLayout {
    uint32_t display_buf_bytes;  /* 2 x 1280x720 X8R8G8B8 */
    uint32_t display_depth_bytes;/* 1 x 1280x720 Z24S8 */
    uint32_t ps2_color_bytes;    /* 1 x 640x448 A8R8G8B8 */
    uint32_t ps2_depth_bytes;    /* 1 x 640x448 Z24S8 */
    uint32_t tex_pool_bytes;     /* Linear GDDR3 texture ring */
    uint32_t shader_vbo_bytes;   /* Blit FP ucode + static blit VBO */
    uint32_t total_gddr3_bytes;
    uint32_t xdr_host_bytes;     /* rsxInit command + host buffer */
    uint32_t xdr_vtx_ring_bytes; /* 3-slice mapped XDR vertex ring */
} RsxVramLayout;

typedef struct RsxDevice {
    gcmContextData *ctx;
    void           *host_mem;
    uint32_t        host_size;

    /* Display double-buffered X8R8G8B8 + default Z24S8 */
    void           *disp_color[RSX_DISPLAY_BUFFERS];
    uint32_t        disp_color_off[RSX_DISPLAY_BUFFERS];
    uint32_t        disp_pitch;
    void           *disp_depth;
    uint32_t        disp_depth_off;
    uint32_t        disp_depth_pitch;
    uint32_t        disp_w;
    uint32_t        disp_h;
    float           disp_aspect;
    int32_t         mode_id;
    uint32_t        cur_fb;
    int             flip_pending;

    /* PS2 native render target (640x448 A8R8G8B8 + Z24S8) */
    void           *ps2_color;
    uint32_t        ps2_color_off;
    uint32_t        ps2_color_pitch;
    void           *ps2_depth;
    uint32_t        ps2_depth_off;
    uint32_t        ps2_depth_pitch;
    uint32_t        ps2_w;
    uint32_t        ps2_h;

    /* Triple-buffered XDR vertex ring mapped via gcmMapMainMemory */
    void           *vtx_mem;
    uint32_t        vtx_io_offset;
    uint32_t        vtx_total_size;
    uint32_t        vtx_slice_size;
    uint32_t        vtx_slice_idx;
    uint32_t        vtx_slice_used;
    uint32_t        vtx_slice_fence[RSX_VTX_RING_SLICES];
    uint32_t        vtx_seq;

    /* Dedicated 8 MiB RSX-mapped XDR vertex ring written directly by SPE 0 */
    void           *spu_vtx_mem;
    uint32_t        spu_vtx_io_offset;
    uint32_t        spu_vtx_size;

    /* Linear GDDR3 texture ring allocator */
    void           *tex_pool;
    uint32_t        tex_pool_off;
    uint32_t        tex_pool_size;
    uint32_t        tex_ring_head;
    uint32_t        tex_ring_gen;
    uint32_t        tex_ring_wraps;

    /* Static blit quad VBO (2 quads: 4:3 pillarboxed & 16:9 stretch) + shaders */
    void                     *blit_vbo;
    uint32_t                  blit_vbo_off;
    const rsxVertexProgram   *blit_vp;
    void                     *blit_vp_ucode;
    const rsxFragmentProgram *blit_fp;
    void                     *blit_fp_vram;
    uint32_t                  blit_fp_off;
    uint32_t                  blit_fp_size;

    /* Monotonic label sequence counters */
    uint32_t        finish_seq;
    uint32_t        fence_seq;
    uint32_t        field_seq;

    RsxVramLayout   layout;
    int             initialized;
} RsxDevice;

/*
 * Safe RSX FIFO space reservation with explicit "memory" clobber around the
 * 32-bit OPD context callback (avoids PSL1GHT rsxContextCallback GCC bug).
 * Fast-path inline check avoids an out-of-line function call on 99.9%+ of draws.
 */
void rsxkit_reserve(gcmContextData *ctx, uint32_t words);
void rsxkit_reserve_slow(gcmContextData *ctx, uint32_t words);

static inline void rsxkit_reserve_inline(gcmContextData *ctx, uint32_t words)
{
    if (__builtin_expect(ctx && (ctx->current + words > ctx->end), 0))
        rsxkit_reserve_slow(ctx, words);
}

/*
 * Fast inline RSX FIFO emitters for callers that have ALREADY reserved
 * sufficient FIFO space via rsxkit_reserve_inline(). Eliminates 15-25+
 * out-of-line librsx.a calls (each with a 144-192B stack frame and redundant
 * ctx->current/end check) per draw in FlushBatch().
 */
static inline u32 *rsx_fifo_set_scissor(u32 *cmd, u16 x, u16 y, u16 w, u16 h)
{
    *cmd++ = (2u << 18u) | 0x08C0u;
    *cmd++ = ((u32)w << 16u) | (u32)x;
    *cmd++ = ((u32)h << 16u) | (u32)y;
    return cmd;
}

static inline u32 *rsx_fifo_set_color_mask(u32 *cmd, u32 mask)
{
    *cmd++ = (1u << 18u) | 0x0324u;
    *cmd++ = mask;
    return cmd;
}

static inline u32 *rsx_fifo_set_blend_enable(u32 *cmd, u32 enable)
{
    *cmd++ = (1u << 18u) | 0x0310u;
    *cmd++ = enable;
    return cmd;
}

static inline u32 *rsx_fifo_set_blend_func(u32 *cmd, u16 src_rgb, u16 dst_rgb,
                                           u16 src_alpha, u16 dst_alpha)
{
    *cmd++ = (2u << 18u) | 0x0314u;
    *cmd++ = ((u32)src_alpha << 16u) | (u32)src_rgb;
    *cmd++ = ((u32)dst_alpha << 16u) | (u32)dst_rgb;
    return cmd;
}

static inline u32 *rsx_fifo_set_blend_equation(u32 *cmd, u16 eq_rgb, u16 eq_alpha)
{
    *cmd++ = (1u << 18u) | 0x0320u;
    *cmd++ = ((u32)eq_alpha << 16u) | (u32)eq_rgb;
    return cmd;
}

static inline u32 *rsx_fifo_set_blend_color(u32 *cmd, u32 color0, u32 color1)
{
    *cmd++ = (1u << 18u) | 0x031Cu;
    *cmd++ = color0;
    *cmd++ = (1u << 18u) | 0x037Cu;
    *cmd++ = color1;
    return cmd;
}

static inline u32 *rsx_fifo_set_depth_state(u32 *cmd, u32 test_en, u32 write_en, u32 func)
{
    if (!test_en && !write_en) {
        *cmd++ = (2u << 18u) | 0x0A70u; /* DEPTH_WRITE_ENABLE (0x0A70), DEPTH_TEST_ENABLE (0x0A74) */
        *cmd++ = 0u;
        *cmd++ = 0u;
    } else {
        *cmd++ = (3u << 18u) | 0x0A6Cu; /* DEPTH_FUNC (0x0A6C), DEPTH_WRITE_ENABLE (0x0A70), DEPTH_TEST_ENABLE (0x0A74) */
        *cmd++ = func;
        *cmd++ = write_en;
        *cmd++ = 1u;
    }
    return cmd;
}

static inline u32 *rsx_fifo_set_alpha_test_enable(u32 *cmd, u32 enable)
{
    *cmd++ = (1u << 18u) | 0x0304u;
    *cmd++ = enable;
    return cmd;
}

static inline u32 *rsx_fifo_set_alpha_func(u32 *cmd, u32 func, u32 ref)
{
    *cmd++ = (2u << 18u) | 0x0308u;
    *cmd++ = func;
    *cmd++ = ref;
    return cmd;
}

static inline u32 *rsx_fifo_set_logic_op_enable(u32 *cmd, u32 enable)
{
    *cmd++ = (1u << 18u) | 0x0374u;
    *cmd++ = enable;
    return cmd;
}

static inline u32 *rsx_fifo_set_logic_op(u32 *cmd, u32 op)
{
    *cmd++ = (1u << 18u) | 0x0378u;
    *cmd++ = op;
    return cmd;
}

static inline u32 *rsx_fifo_wait_for_idle(u32 *cmd)
{
    *cmd++ = (1u << 18u) | 0x0110u;
    *cmd++ = 0u;
    return cmd;
}

static inline u32 *rsx_fifo_invalidate_tex_cache(u32 *cmd, u32 type)
{
    *cmd++ = (1u << 18u) | 0x1FD8u;
    *cmd++ = type;
    return cmd;
}

static inline u32 *rsx_fifo_invalidate_vertex_cache_full(u32 *cmd)
{
    *cmd++ = (1u << 18u) | 0x1710u; /* NV4097_INVALIDATE_VERTEX_CACHE_FILE */
    *cmd++ = 0u;
    *cmd++ = 0x40000000u | (3u << 18u) | 0x1714u; /* 3x NV4097_INVALIDATE_VERTEX_FILE */
    *cmd++ = 0u;
    *cmd++ = 0u;
    *cmd++ = 0u;
    return cmd;
}

static inline u32 *rsx_fifo_load_texture_2d(u32 *cmd, u32 unit,
                                            u32 offset, u32 pitch,
                                            u16 width, u16 height,
                                            u8 format, u32 remap)
{
    const u32 base = 0x1A00u + (unit << 5u);
    const u32 fmtWord = ((u32)format << 8u) | (1u << 16u) | (2u << 4u) | 1u | 0x8008u;
    *cmd++ = (2u << 18u) | base;
    *cmd++ = offset;
    *cmd++ = fmtWord;
    *cmd++ = (1u << 18u) | (base + 0x10u);
    *cmd++ = remap;
    *cmd++ = (1u << 18u) | (base + 0x18u);
    *cmd++ = ((u32)width << 16u) | (u32)height;
    *cmd++ = (1u << 18u) | (0x1840u + (unit << 2u));
    *cmd++ = (1u << 20u) | pitch;
    return cmd;
}

static inline u32 *rsx_fifo_tex_control_default(u32 *cmd, u32 unit)
{
    /* GCM_TRUE, minlod=0<<8, maxlod=12<<8, maxaniso=GCM_TEXTURE_MAX_ANISO_1 (0) */
    *cmd++ = (1u << 18u) | (0x1A0Cu + (unit << 5u));
    *cmd++ = (1u << 31u) | ((12u << 8u) << 7u);
    return cmd;
}

static inline u32 *rsx_fifo_tex_filter_default(u32 *cmd, u32 unit, u8 filt)
{
    /* bias=0, min=filt, mag=filt, conv=GCM_TEXTURE_CONVOLUTION_QUINCUNX (1) */
    *cmd++ = (1u << 18u) | (0x1A14u + (unit << 5u));
    *cmd++ = ((u32)filt << 24u) | ((u32)filt << 16u) | (1u << 13u);
    return cmd;
}

static inline u32 *rsx_fifo_tex_wrap_default(u32 *cmd, u32 unit, u8 wrap_s, u8 wrap_t)
{
    /* wrap_r=GCM_TEXTURE_CLAMP_TO_EDGE (3), unsignedRemap=0, zfunc=GCM_TEXTURE_ZFUNC_LESS (1), gamma=0 */
    *cmd++ = (1u << 18u) | (0x1A08u + (unit << 5u));
    *cmd++ = (u32)wrap_s | ((u32)wrap_t << 8u) | (3u << 16u) | (1u << 28u);
    return cmd;
}

static inline u32 *rsx_fifo_load_vp_consts(u32 *cmd, uint32_t base_const,
                                           uint32_t count_vec4, const float *data)
{
    const u32 *src = (const u32 *)data;
    while (count_vec4 > 0u) {
        const uint32_t chunk = (count_vec4 > 8u) ? 8u : count_vec4;
        const uint32_t words = chunk * 4u;
        *cmd++ = ((words + 1u) << 18u) | 0x1EFCu;
        *cmd++ = base_const;
        for (uint32_t i = 0u; i < words; i += 4u) {
            cmd[0] = src[0];
            cmd[1] = src[1];
            cmd[2] = src[2];
            cmd[3] = src[3];
            cmd += 4;
            src += 4;
        }
        base_const += chunk;
        count_vec4 -= chunk;
    }
    return cmd;
}

/* Inline fast-path draw arrays when caller has already reserved (total_chunks + 5) words. */
static inline u32 *rsx_fifo_draw_arrays_fast(u32 *cmd, u8 prim_type, u32 first, u32 count)
{
    const u32 total_chunks = (count + 255u) >> 8u;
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
    return cmd;
}

/*
 * Clear cgcomp's spurious SRC2 bit 31 (perspective-correction disable) from
 * every instruction of an NV40 fragment program microcode buffer in-place.
 */
void rsxkit_fp_fix_perspective(void *ucode, uint32_t size);

/*
 * Safe vertex program constant upload using rsxLoadVertexProgramParameterBlock
 * (NEVER calls broken PSL1GHT rsxSetVertexProgramConstants).
 */
void rsx_load_vp_consts(gcmContextData *ctx, uint32_t base_const,
                        uint32_t count_vec4, const float *data);

/*
 * Upload a compiled rsxFragmentProgram's microcode into 64-byte aligned GDDR3
 * VRAM and run rsxkit_fp_fix_perspective() on it. Returns VRAM CPU pointer
 * (free with rsxFree) or NULL on OOM.
 */
void *rsx_fp_upload(const rsxFragmentProgram *fp, uint32_t *out_offset, uint32_t *out_size);

/* Initialize / tear down RSX context, 720p display, PS2 RT, vertex & texture rings. */
int  rsx_device_init(RsxDevice *dev, const RsxDeviceConfig *cfg,
                     const void *blit_vpo, const void *blit_fpo);
void rsx_device_shutdown(RsxDevice *dev);

/* Non-blocking read of the retired RSX vertex-ring label sequence. */
uint32_t rsx_vtx_done_seq(void);

/* Backend label / fence synchronization helpers. */
void     rsx_emit_label(RsxDevice *dev, uint8_t label_idx, uint32_t value, int flush);
void     rsx_wait_label(RsxDevice *dev, uint8_t label_idx, uint32_t value);
void     rsx_finish(RsxDevice *dev);
uint32_t rsx_fence_emit(RsxDevice *dev);
int      rsx_fence_done(uint32_t fence);
void     rsx_fence_wait(RsxDevice *dev, uint32_t fence);
void     rsx_field_gate(RsxDevice *dev, uint32_t max_in_flight);
uint32_t rsx_field_gate_emit(RsxDevice *dev);
void     rsx_field_gate_wait(uint32_t target_seq);

/* Render target & vertex array helpers. */
void rsx_unbind_vertex_arrays(gcmContextData *ctx);
void rsx_invalidate_vertex_cache_full(gcmContextData *ctx);
void rsx_draw_arrays_no_inval(gcmContextData *ctx, u8 prim_type, u32 first, u32 count);
void rsx_draw_arrays_fast(gcmContextData *ctx, u8 prim_type, u32 first, u32 count);
void rsx_bind_color_depth_target(RsxDevice *dev,
                                 uint32_t color_off, uint32_t color_pitch,
                                 uint32_t depth_off, uint32_t depth_pitch,
                                 uint32_t w, uint32_t h);
void rsx_set_ps2_surface_fast(RsxDevice *dev,
                              uint32_t color_off, uint32_t color_pitch,
                              uint32_t depth_off, uint32_t depth_pitch,
                              uint32_t w, uint32_t h,
                              uint32_t same_dims);
void rsx_bind_ps2_target(RsxDevice *dev);
void rsx_bind_display_target(RsxDevice *dev);

/* Triple-buffered XDR vertex ring allocation. */
void    *rsx_vtx_alloc(RsxDevice *dev, uint32_t bytes, uint32_t *out_io_offset);
void     rsx_vtx_next_slice(RsxDevice *dev);
uint32_t rsx_vtx_next_slice_noflush(RsxDevice *dev);
void     rsx_vtx_wait_seq(uint32_t target_seq);

/* Linear GDDR3 texture ring allocation (128-byte offset, 64-byte pitch). */
int rsx_tex_alloc(RsxDevice *dev, uint32_t width, uint32_t height,
                  uint32_t bpp, RsxTexAlloc *out);

/* Blit arbitrary linear GDDR3 texture to display backbuffer or current RT. */
void rsx_blit_texture_to_display(RsxDevice *dev,
                                 uint32_t tex_off, uint32_t tex_pitch,
                                 uint32_t tex_w, uint32_t tex_h,
                                 uint32_t remap,
                                 float u0, float v0, float u1, float v1,
                                 int widescreen_16x9, uint32_t bg_rgb,
                                 int clear_first, int alpha_blend_256);
/*
 * Blit a linear GDDR3 A8R8G8B8 texture to an arbitrary NDC rect [ndc_x0..ndc_x1] x
 * [ndc_y0..ndc_y1] (y1 = top, y0 = bottom) on the current display backbuffer.
 *   blend_mode:
 *     0 = opaque overwrite
 *     1 = constant RGB multiply tint (dst = src * tint_rgb, for darkened spectator half)
 *     2 = source alpha blend (dst = src * src.a + dst * (1 - src.a), for tiny HUD badges)
 *   bind_target: nonzero binds disp_color[cur_fb] (and optionally clears if clear_bg != 0).
 */
void rsx_blit_texture_to_display_rect(RsxDevice *dev,
                                      uint32_t tex_off, uint32_t tex_pitch,
                                      uint32_t tex_w, uint32_t tex_h,
                                      uint32_t remap,
                                      float u0, float v0, float u1, float v1,
                                      float ndc_x0, float ndc_y0,
                                      float ndc_x1, float ndc_y1,
                                      int bind_target, int clear_bg, uint32_t bg_rgb,
                                      int blend_mode, uint32_t tint_rgb,
                                      int linear_filter, int wait_idle);
void rsx_clear_display_scissor_rect(RsxDevice *dev,
                                    uint16_t x, uint16_t y, uint16_t w, uint16_t h,
                                    uint32_t rgb);
void rsx_blit_texture_to_current_target_ex(RsxDevice *dev,
                                           uint32_t tex_off, uint32_t tex_pitch,
                                           uint32_t tex_w, uint32_t tex_h,
                                           uint32_t remap,
                                           float u0, float v0, float u1, float v1,
                                           int linear_filter,
                                           int invalidate_tex_cache);
void rsx_blit_texture_to_current_target(RsxDevice *dev,
                                        uint32_t tex_off, uint32_t tex_pitch,
                                        uint32_t tex_w, uint32_t tex_h,
                                        uint32_t remap,
                                        float u0, float v0, float u1, float v1,
                                        int linear_filter);
void rsx_blit_t8h_compose_to_current_target(RsxDevice *dev,
                                            uint32_t src_off, uint32_t src_pitch,
                                            uint32_t src_w, uint32_t src_h,
                                            uint32_t lut_off, uint32_t lut_pitch,
                                            const rsxFragmentProgram *compose_fp,
                                            uint32_t compose_fp_off);

/* Legacy 640x448 PS2 RT -> display blit & VSync flip helpers. */
void rsx_blit_ps2_to_display(RsxDevice *dev, int widescreen_16x9, uint32_t bg_rgb);
void rsx_wait_flip(RsxDevice *dev);
void rsx_present_flip_nowait(RsxDevice *dev);
void rsx_present_flip(RsxDevice *dev);

#ifdef __cplusplus
}
#endif

#endif /* PS3_PORT_RSX_HELPERS_H */
