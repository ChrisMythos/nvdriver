"""Offline compiled-C + structural tests for Ada/NVDisplay 2Heads1OR (4K@240Hz)."""

from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODESET_SOURCE = ROOT / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"
DRM_SOURCE = ROOT / "kernel-open/nvidia-drm/nvidia_rs_drm.c"


def extract_function(source: str, signature: str) -> str:
    pos = 0
    while True:
        start = source.index(signature, pos)
        i = source.index(")", start) + 1
        while i < len(source) and source[i] in " \t\r\n":
            i += 1
        if i < len(source) and source[i] == ";":
            pos = i + 1
            continue
        brace = source.index("{", i)
        break
    depth = 0
    in_line_comment = False
    in_block_comment = False
    in_string = False
    escaped = False
    i = brace
    while i < len(source):
        ch = source[i]
        nxt = source[i + 1] if i + 1 < len(source) else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
        elif in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 1
        elif in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        else:
            if ch == "/" and nxt == "/":
                in_line_comment = True
                i += 1
            elif ch == "/" and nxt == "*":
                in_block_comment = True
                i += 1
            elif ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return source[start : i + 1]
        i += 1
    raise AssertionError(f"Unclosed brace for {signature}")


def extract_block(source: str, start_marker: str, end_marker: str) -> str:
    start = source.index(start_marker)
    end = source.index(end_marker, start) + len(end_marker)
    return source[start:end]


HEAD_ALLOC_HARNESS_TOP = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef uint8_t u8;
typedef int8_t s8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef int32_t s32;
typedef uint64_t u64;
typedef int64_t s64;

#define NV_RS_KMS_MAX_HEADS 4U

struct nv_rs_kms_gpu_caps {
    u8 display_present;
    u8 max_heads;
    u32 core_channel_class;
    u32 max_single_head_pclk_khz;
};

struct nv_rs_kms_mode_timings {
    u32 pixel_clock_khz;
    u16 hdisplay, hsync_start, hsync_end, htotal;
    u16 vdisplay, vsync_start, vsync_end, vtotal;
    u32 flags;
};

struct nv_rs_kms_head_state {
    bool hw_active;
    bool hw_2heads1or;
    u8 hw_primary;
    u8 hw_secondary;
};

struct nv_rs_kms_device {
    u32 num_heads;
    struct nv_rs_kms_gpu_caps caps;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
};
"""


DRM_2H1OR_HARNESS_TOP = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef int32_t s32;
typedef uint64_t u64;
typedef int64_t s64;

#define NV_RS_KMS_MAX_HEADS 4U
#define NV_RS_CRTC_MAX_PENDING_FLIP_FBS 4U
#define DRM_COLOR_LUT_MAX 256
#define GFP_KERNEL 0
#define READ_ONCE(x) (x)

enum drm_mode_status {
    MODE_OK = 0,
    MODE_CLOCK_LOW = 1,
    MODE_CLOCK_HIGH = 2,
    MODE_BAD_HVALUE = 3,
};

struct drm_display_mode {
    int hdisplay, vdisplay, clock;
    int htotal, hsync_start, hsync_end;
};
struct drm_color_lut { u16 red, green, blue, reserved; };
struct drm_color_ctm { u64 matrix[9]; };
struct drm_property_blob { u64 length; void *data; };
struct drm_format_info { u32 format; };
struct drm_framebuffer { const struct drm_format_info *format; };
struct drm_plane_state { struct drm_framebuffer *fb; };
struct drm_plane { struct drm_plane_state *state; };
struct drm_device { int unused; };
struct drm_crtc { struct drm_device *dev; struct drm_plane *primary; };
struct drm_connector_state { struct drm_crtc *crtc; };
struct drm_connector { struct drm_device *dev; struct drm_connector_state *state; };
struct drm_crtc_state {
    bool enable, active, async_flip, needs_modeset, color_mgmt_changed;
    struct drm_property_blob *degamma_lut, *ctm, *gamma_lut;
    struct drm_display_mode adjusted_mode;
};
typedef struct drm_crtc_state nv_rs_drm_atomic_state_t;
typedef const struct drm_display_mode nv_rs_drm_mode_valid_t;

struct nv_rs_drm_flip_retire_node { int unused; };
struct nv_rs_crtc_state {
    struct nv_rs_drm_flip_retire_node *retire_node_p, *retire_node_c;
};
struct nv_rs_drm_crtc {
    u32 ilut_dirty, disable_pending, pending_flip_old_fb_count;
};
struct nv_rs_drm_connector {
    struct drm_connector base;
    struct { u32 dpy_id, type, sor_index; } info;
};
struct nv_rs_kms_mode_timings {
    u32 pixel_clock_khz;
    u16 hdisplay, hsync_start, hsync_end, htotal;
    u16 vdisplay, vsync_start, vsync_end, vtotal;
    u32 flags;
};

struct nv_rs_kms_gpu_caps {
    u8 display_present;
    u8 max_heads;
    u32 core_channel_class;
    u32 max_single_head_pclk_khz;
};
struct nv_rs_drm_device {
    struct nv_rs_kms_gpu_caps caps;
    void *kms_dev;
    u32 num_connectors;
    struct nv_rs_drm_connector *connectors;
};

static struct nv_rs_drm_device mock_nv_dev;
static struct nv_rs_drm_crtc mock_nv_crtc = {0};
static struct nv_rs_drm_connector mock_nv_conn = {0};
static struct nv_rs_drm_flip_retire_node mock_retire_p = {0};
static struct nv_rs_drm_flip_retire_node mock_retire_c = {0};
static struct nv_rs_crtc_state mock_nv_crtc_state = {
    .retire_node_p = &mock_retire_p,
    .retire_node_c = &mock_retire_c,
};
static struct {
    int (*validate_mode)(void *dev, u32 dpy_id, u32 conn_type, u32 sor,
                         const struct nv_rs_kms_mode_timings *m, u32 fmt);
} nv_kms = { .validate_mode = NULL };
static bool readonly_probe = false;
static void *kzalloc(size_t sz, int f) { (void)sz; (void)f; return NULL; }
static struct nv_rs_drm_device *to_nv_drm_dev(struct drm_device *dev) {
    (void)dev;
    return &mock_nv_dev;
}
static struct nv_rs_drm_crtc *to_nv_crtc(struct drm_crtc *c) {
    (void)c;
    return &mock_nv_crtc;
}
static struct nv_rs_drm_connector *to_nv_conn(struct drm_connector *c) {
    (void)c;
    return &mock_nv_conn;
}
static struct nv_rs_crtc_state *to_nv_crtc_state(struct drm_crtc_state *s) {
    (void)s;
    return &mock_nv_crtc_state;
}
static struct drm_crtc_state *drm_atomic_get_new_crtc_state(nv_rs_drm_atomic_state_t *s,
                                                            struct drm_crtc *c) {
    (void)c;
    return s;
}
static struct drm_plane_state *drm_atomic_get_new_plane_state(nv_rs_drm_atomic_state_t *s,
                                                              struct drm_plane *p) {
    (void)s; (void)p;
    return NULL;
}
static struct drm_plane_state *drm_atomic_get_old_plane_state(nv_rs_drm_atomic_state_t *s,
                                                              struct drm_plane *p) {
    (void)s; (void)p;
    return NULL;
}
static struct drm_connector_state *drm_atomic_get_new_connector_state(nv_rs_drm_atomic_state_t *s,
                                                                      struct drm_connector *c) {
    (void)s; (void)c;
    return NULL;
}
static bool drm_atomic_crtc_needs_modeset(const struct drm_crtc_state *s) {
    return s->needs_modeset;
}
static bool nv_rs_async_flip_fb_programmable(const struct nv_rs_drm_device *d,
                                             const struct drm_plane_state *ps) {
    (void)d; (void)ps;
    return true;
}
static bool nv_rs_drm_fourcc_is_fp16(u32 fmt) { (void)fmt; return false; }
static void nv_rs_drm_mode_to_kms_timings(const struct drm_display_mode *m,
                                          struct nv_rs_kms_mode_timings *t) {
    memset(t, 0, sizeof(*t));
    if (m) {
        t->pixel_clock_khz = (u32)m->clock;
        t->hdisplay = (u16)m->hdisplay;
        t->vdisplay = (u16)m->vdisplay;
    }
}
static int nv_rs_drm_validate_color_mgmt(u64 a, u64 b, u64 c) {
    (void)a; (void)b; (void)c; return 0;
}
static int nv_rs_drm_ctm_to_csc(const u64 *m, s32 *out) {
    (void)m; (void)out; return 0;
}
"""


SIM_2H1OR_HARNESS_TOP = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

typedef uint8_t u8;
typedef int8_t s8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef int32_t s32;
typedef uint64_t u64;
typedef int64_t s64;

#define __iomem
#define noinline
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_RS_KMS_MAX_CONNECTORS 16U
#define NV_RS_KMS_ELD_MAX_BYTES 96U
#define NV_RS_KMS_LUT_MAX_ENTRIES 1024U
#define KMS_VRR_STEP_RM  (1U << 0)
#define KMS_VRR_STEP_AUX (1U << 1)
#define KMS_VRR_STEP_ALL (KMS_VRR_STEP_RM | KMS_VRR_STEP_AUX)
struct list_head { struct list_head *next, *prev; };
#define LIST_HEAD(name) struct list_head name = { &(name), &(name) }
static inline void INIT_LIST_HEAD(struct list_head *l) { l->next = l; l->prev = l; }
static inline void list_del_init(struct list_head *e) {
    if (e->next && e->prev) { e->next->prev = e->prev; e->prev->next = e->next; }
    INIT_LIST_HEAD(e);
}
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define list_for_each_entry_safe(pos, n, head, member) \
    for (pos = container_of((head)->next, __typeof__(*pos), member), \
         n = container_of(pos->member.next, __typeof__(*pos), member); \
         &pos->member != (head); \
         pos = n, n = container_of(n->member.next, __typeof__(*n), member))
#define NV_RS_KMS_HEAD_FEAT_COLOR_MGMT (1U << 0)
#define NV_RS_KMS_CONN_VGA  0U
#define NV_RS_KMS_CONN_DP   1U
#define NV_RS_KMS_CONN_EDP  2U
#define NV_RS_KMS_CONN_HDMI 3U
#define NV_RS_KMS_COLORSPACE_DEFAULT    0U
#define NV_RS_KMS_COLORSPACE_BT2020_RGB 1U
#define NV_RS_KMS_COLORSPACE_BT2020_YCC 2U
#define NV_UDISP_CHANNEL_STRIDE 0x1000U
#define NV_KMS_H_DISP_COMMON 0x80003U
#define NV_KMS_H_NVDISPLAY 0xc1d00002U
#define NV_DPCD14_DSC_ENABLE 0x00160U
#define NV_DPCD_LINK_STATUS_BASE 0x00200U
#define NV_DPCD_LINK_STATUS_LEN 6U
#define NV_DPCD_SET_POWER 0x00600U
#define NV_DPCD_SET_POWER_D0 0x01U
#define NV_DPCD_SET_POWER_D3 0x02U
#define NV0073_CMD_DP_CTRL 0x00731343U
#define NV_DRM_FMT_ABGR16161616F 0x34314241U
#define NV_DRM_FMT_XBGR16161616F 0x34314258U
#define GFP_KERNEL 0
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define max_t(type, a, b) ((type)(a) > (type)(b) ? (type)(a) : (type)(b))
#define min_t(type, a, b) ((type)(a) < (type)(b) ? (type)(a) : (type)(b))
#define div_u64(a, b) ((a) / (b))
#define pr_info(...) do {} while (0)
#define pr_warn(...) do {} while (0)
#define pr_warn_ratelimited(...) do {} while (0)

typedef struct { int v; } atomic_t;
typedef struct { int64_t v; } atomic64_t;
static inline void atomic_set(atomic_t *a, int v) { a->v = v; }
static inline int atomic_read(const atomic_t *a) { return a->v; }
static inline s64 atomic64_read(const atomic64_t *a) { return a->v; }
static inline void atomic64_inc(atomic64_t *a) { a->v++; }
static inline s64 atomic64_cmpxchg(atomic64_t *a, s64 old, s64 nw) {
    s64 cur = a->v;
    if (cur == old) a->v = nw;
    return cur;
}
static inline void smp_mb__after_atomic(void) {}
static inline void wmb(void) {}
static inline void dma_wmb(void) {}

struct delayed_work { int dummy; };
struct workqueue_struct { int dummy; };
static struct workqueue_struct fake_wq;
static struct workqueue_struct *nv_rs_kms_wq = &fake_wq;
static int nv_rs_kms_lock;
static inline void mutex_lock(int *m) { (void)m; }
static inline void mutex_unlock(int *m) { (void)m; }
static inline void mod_delayed_work(struct workqueue_struct *wq, struct delayed_work *w, unsigned long d) {
    (void)wq; (void)w; (void)d;
}
static inline unsigned long msecs_to_jiffies(unsigned int m) { return m; }
#define jiffies 0UL
static inline unsigned int jiffies_to_msecs(unsigned long j) { return (unsigned int)j; }
static inline void usleep_range(unsigned long a, unsigned long b) { (void)a; (void)b; }
static inline void udelay(unsigned long u) { (void)u; }
static inline void msleep(unsigned int ms) { (void)ms; }
static inline void *kvzalloc(size_t sz, int f) { (void)f; return NULL; }
static inline void memcpy_toio(void *d, const void *s, size_t n) { (void)d; (void)s; (void)n; }

struct nv_rs_kms_gpu_caps {
    u8 display_present;
    u8 max_heads;
    u8 max_sors;
    u32 core_channel_class;
    u32 window_channel_class;
    u32 cursor_channel_class;
    u32 max_single_head_pclk_khz;
};
struct nv_rs_kms_mode_timings {
    u32 pixel_clock_khz;
    u16 hdisplay, hsync_start, hsync_end, htotal;
    u16 vdisplay, vsync_start, vsync_end, vtotal;
    u32 flags;
};
struct nv_rs_kms_hdr_metadata { u8 enabled; };
struct nv_rs_kms_lut_entry { u16 red, green, blue, reserved; };
struct nv_rs_kms_color_state {
    u32 head;
    u8 degamma_enabled, gamma_enabled, ctm_enabled;
    u32 degamma_len, gamma_len;
    const struct nv_rs_kms_lut_entry *degamma_lut, *gamma_lut;
    s32 ctm_csc[3][4];
};
struct nv_rs_dp_dsc_plan {
    u32 dsc_enabled, dual_mode, bpp_x16, slice_count, slice_width, slice_height;
    u32 slice_count_mask, link_bw, lane_count, tu_size, watermark, hblank_sym, vblank_sym;
    u32 dsc_ctrl_val, dsc_pps_ctrl_val, dsc_pps_head_val;
    u32 pps[32];
};
struct nv_rs_dp_link_prep { u32 dummy; };
struct nv_rs_kms_memory {
    u64 handle_id;
    u8 is_vidmem, block_linear;
    u64 vram_offset;
    u32 rm_ctxdma_handle;
};
struct nv_rs_kms_mem_entry { struct list_head link; struct nv_rs_kms_memory mem; };
struct nv_rs_kms_prime_pin { struct list_head link; };
struct nv_rs_kms_head_commit {
    u32 head, enable, dpy_id, connector_type, sor_index;
    struct nv_rs_kms_mode_timings mode;
    struct nv_rs_kms_memory *primary_mem, *cursor_mem;
    u64 primary_dma_addr, fb_offset, hw_vblank_seq;
    u32 fb_width, fb_height, fb_pitch, fb_format;
    u64 fb_modifier;
    s32 cursor_x, cursor_y;
    u32 cursor_w, cursor_h;
    u8 tearing, vrr_enabled, colorspace, colorspace_changed, max_bpc, hdr_changed;
    u8 vrr_capable, keep_power, primary_submitted, cursor_submitted;
    u8 out_applied, out_scanout_applied;
    u16 vrr_min_hz;
    u8 audio_eld[NV_RS_KMS_ELD_MAX_BYTES], audio_eld_len, audio_max_freq;
    struct nv_rs_kms_hdr_metadata hdr;
};
struct nv_rs_modeset_dma_buf { void *cpu_va; u64 dma_addr; };
struct nv_rs_kms_vrr_cleanup {
    bool vrr_pending, power_off_pending, has_vrr_head;
    u8 vrr_steps;
    u32 vrr_head, head, dpy_id, sor_proto;
    struct nv_rs_kms_mode_timings mode;
};
struct nv_rs_kms_head_state {
    struct nv_rs_kms_device *dev;
    u32 head;
    u8 active;
    atomic_t vblank_enabled, hw_vblank_seen, vblank_waiters_count;
    atomic64_t hw_vblank_seq;
    struct delayed_work vblank_work, hdr_sdr_work;
    int vblank_irq_slot;
    u32 dpy_id, flip_seq, lut_seq;
    struct nv_rs_kms_mode_timings mode;
    bool hw_active, hw_2heads1or;
    u8 hw_primary, hw_secondary;
    bool hw_win_owned, hw_ilut_armed, hw_ilut_dirty;
    bool hw_scanout_armed, hw_win_blanked, hw_disable_pending, hw_crc_disarm_pending;
    bool hw_win_latch_pending, hw_cur_latch_pending, hw_switch_pending, hw_detach_power_off_pending;
    bool hw_modeset_retry, hw_sor_claimed, hw_audio_active, hw_audio_failed;
    u32 hw_latch_win_hi, hw_latch_win_lo, hw_latch_win_ctx, hw_latch_win_off;
    u32 hw_latch_cur_hi, hw_latch_cur_lo, hw_latch_cur_ctx;
    u32 hw_audio_dpy_id, hw_audio_cleanup_mask, hw_audio_cleanup_dpy_id;
    u8 hw_audio_eld[NV_RS_KMS_ELD_MAX_BYTES], hw_audio_eld_len, hw_audio_max_freq;
    u32 hw_dpy_id, hw_sor, hw_secondary_sor, hw_sor_proto, hw_conn_type, hw_pending_cleanup_dpy_mask;
    u64 hw_cursor_handle_id;
    u32 hw_cursor_w, hw_fb_format;
    u8 hw_bpc, hw_colorspace;
    bool hdr_sdr_transitioning;
    struct nv_rs_kms_hdr_metadata hw_hdr;
    bool hw_vrr_enabled, hw_vrr_dirty, hw_vrr_lockout4, hw_vrr_cleanup_pending;
    u32 hw_vrr_cleanup_dpy_id, hw_vrr_cleanup_sor_proto;
    struct nv_rs_kms_mode_timings hw_vrr_cleanup_mode;
    u16 hw_vrr_min_hz;
    u8 vrr_enabled;
    struct nv_rs_kms_mode_timings hw_mode;
    bool hw_detach_pending, hw_disable_cleanup_pending, hw_dsc_enabled;
    u8 hw_dp_link_bw, hw_dp_lanes;
    struct nv_rs_dp_dsc_plan hw_dsc_plan, pending_dsc_plan;
    struct nv_rs_dp_link_prep pending_dp_prep;
    bool crc_notifier_ready;
    struct nv_rs_kms_memory *lut_mem;
    struct nv_rs_modeset_dma_buf lut_buf;
    void *lut_bar1_va;
    u8 *lut_shadow;
    u32 lut_ctxdma;
    bool lut_ready, color_programmed, hw_win_color_dirty;
    bool color_degamma_en, color_gamma_en, color_ctm_en;
    s32 color_ctm_csc[3][4];
};
struct nv_rs_kms_device {
    u32 gpu_id, h_client, num_heads;
    bool rm_open, rm_disp_ready, hw_channels_ready, has_physical_connectors, connector_probe_ok;
    bool hw_teardown_unconfirmed, hw_quiescing, pci_removed;
    int commit_lock;
    struct nv_rs_kms_gpu_caps caps;
    u8 *disp_bar0;
    struct nv_rs_modeset_dma_buf core_pb;
    u32 core_put;
    struct nv_rs_modeset_dma_buf win_pb[NV_RS_KMS_MAX_HEADS];
    u32 win_put[NV_RS_KMS_MAX_HEADS];
    bool win_ready[NV_RS_KMS_MAX_HEADS];
    bool hw_win_owned[NV_RS_KMS_MAX_HEADS];
    bool hw_win_ilut_armed[NV_RS_KMS_MAX_HEADS];
    s8 hw_vblank_api_head[NV_RS_KMS_MAX_HEADS];
    bool cursor_ready[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_kms_memory *default_lut;
    u32 dsc_teardown_sink_mask, dsc_teardown_fec_mask, dsc_teardown_fec_ready_mask;
    u32 dsc_disconnected_mask, vrr_power_off_retired_mask, dsc_pending_power_off_mask;
    u32 unquiesced_dpy_mask, unconfirmed_scanout_mask, detached_heads_since_reclaim;
    u64 dsc_teardown_gen;
    u32 dp_link_bad_mask;
    atomic_t closing;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
};

static bool readonly_probe = false;
static u8 fake_bar0[0x60000];
static u32 core_pb_buf[4096];
static u32 win_pb_buf[4][512];
static inline u32 readl(const volatile void *addr) {
    u32 v; memcpy(&v, (const void *)addr, sizeof(v)); return v;
}
static inline void writel(u32 v, volatile void *addr) {
    memcpy((void *)addr, &v, sizeof(v));
}

/* Method & control call recorders */
struct pb_entry { int ch; u32 method; u32 val; }; /* ch: -1=core, 0..3=win */
static struct pb_entry pb_log[2048];
static u32 pb_log_n = 0;
static u32 last_assign_sor_2h1or = 99U;
static u32 last_assign_sor_exclude = 0U;
static u32 last_config_stream_2h1or = 99U;
static u32 rg_status_queries = 0;
static u32 rg_status_heads_mask = 0U;
static u32 rg_status_head = 99U;
static u32 last_flush_head_mask = 0;
static u32 teardown_dsc_calls = 0;
static u32 power_calls = 0;
static bool mock_omit_sec_sor = false;
static bool mock_stale_2h1or_sor = false;
static bool mock_rg_lock_fail = false;
static u32 dp_powerdown_calls = 0U;
static u32 dp_powerdown_last_dpy = 0U;
static u32 dp_set_power_d0_calls = 0U;
static u32 dp_set_power_d3_calls = 0U;
static u32 dp_set_power_last_dpy = 0U;
static bool mock_dpcd_200_healthy = false;
static u8 mock_dpcd_160_val = 0U;

enum sim_event_kind {
    EV_CORE_DETACH_KICKOFF = 1,
    EV_CORE_ENABLE_KICKOFF = 2,
    EV_DP_SET_POWER_D3 = 3,
    EV_DP_POWERDOWN_LINK = 4,
    EV_DP_TRAIN_LINK = 5,
};
struct sim_event { enum sim_event_kind kind; u32 arg; };
static struct sim_event ev_log[256];
static u32 ev_log_n = 0U;
static bool pending_core_has_detach = false;
static void record_ev(enum sim_event_kind k, u32 arg) {
    if (ev_log_n < 256U) {
        ev_log[ev_log_n].kind = k;
        ev_log[ev_log_n].arg = arg;
        ev_log_n++;
    }
}

static bool nvdisp_pb_has_room(void *c, u32 put, u32 bytes, bool *wrap) {
    (void)c; (void)put; (void)bytes; *wrap = false; return true;
}
static bool nvdisp_pb_make_room(void *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 bytes) {
    (void)c; (void)pb; (void)put; (void)bytes; return true;
}
static void nvdisp_pb_apply_wrap(void *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, bool wrap) {
    (void)c; (void)pb; (void)put; (void)wrap;
}
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 m, u32 v) {
    int ch = -1;
    for (int i = 0; i < 4; i++) {
        if (pb->cpu_va == win_pb_buf[i]) { ch = i; break; }
    }
    if (pb_log_n < 2048U) {
        pb_log[pb_log_n].ch = ch;
        pb_log[pb_log_n].method = m;
        pb_log[pb_log_n].val = v;
        pb_log_n++;
    }
    if (ch == -1 && (m >= 0x2000U) && (((m - 0x2000U) & 0x3ffU) == 0x20U) && v == 0U)
        pending_core_has_detach = true;
    *put += 8U;
}
static void nvdisp_pb_kickoff(void *c, u32 put) {
    (void)put;
    if (c == fake_bar0) {
        record_ev(pending_core_has_detach ? EV_CORE_DETACH_KICKOFF : EV_CORE_ENABLE_KICKOFF, put);
        pending_core_has_detach = false;
    }
    for (int i = 0; i < 4; i++) {
        if (c == fake_bar0 + 0x10000U + i * NV_UDISP_CHANNEL_STRIDE) {
            u32 z = 0;
            memcpy(fake_bar0 + 0x10000U + i * NV_UDISP_CHANNEL_STRIDE + 0x800U + 0x240U, &z, 4);
            memcpy(fake_bar0 + 0x10000U + i * NV_UDISP_CHANNEL_STRIDE + 0x800U + 0x444U, &z, 4);
        }
    }
}
static bool nvdisp_pb_wait_idle(void *c, u32 put) { (void)c; (void)put; return true; }
static bool nvdisp_poll_armed_eq(void *reg, u32 mask, u32 expected) {
    (void)reg; (void)mask; (void)expected; return true;
}
static u32 nvdisp_fourcc_to_hw_fmt(u32 cls, u32 fmt) { (void)cls; return fmt ? fmt : 0xcfU; }
static bool nvdisp_fourcc_is_10bpc(u32 fmt) { return fmt == 10U; }
static u32 nvdisp_cursor_size_code(u32 w) { (void)w; return 1U; }
static u32 kms_rm_control(u32 c, u32 obj, u32 cmd, void *p, u32 sz) {
    (void)c; (void)obj; (void)sz;
    if (cmd == 0x00731152U) {
        u8 *b = (u8 *)p;
        u32 dpy_id = 0, type_p = 2U, type_s = 3U, type_1 = 1U;
        memcpy(&dpy_id, b + 0x04, 4);
        last_assign_sor_exclude = b[0x08];
        last_assign_sor_2h1or = b[0x14];
        if (b[0x14]) {
            memcpy(b + 0x28 + 0U * 8U, &dpy_id, 4);
            memcpy(b + 0x2c + 0U * 8U, &type_p, 4);
            if (!mock_omit_sec_sor) {
                memcpy(b + 0x28 + 2U * 8U, &dpy_id, 4);
                memcpy(b + 0x2c + 2U * 8U, &type_s, 4);
            }
        } else {
            u32 s = (dpy_id == 0x100U) ? 1U : ((dpy_id == 0x400U) ? 3U : 0U);
            u32 t = mock_stale_2h1or_sor ? type_p : type_1;
            memcpy(b + 0x28 + s * 8U, &dpy_id, 4);
            memcpy(b + 0x2c + s * 8U, &t, 4);
        }
    } else if (cmd == NV0073_CMD_DP_CTRL) {
        u32 dpy_id = 0U, dp_cmd = 0U, dp_data = 0U;
        memcpy(&dpy_id, (u8 *)p + 0x04, 4);
        memcpy(&dp_cmd, (u8 *)p + 0x08, 4);
        memcpy(&dp_data, (u8 *)p + 0x0c, 4);
        if (dp_cmd == 0x00000083U && dp_data == 0x00000600U) {
            dp_powerdown_calls++;
            dp_powerdown_last_dpy = dpy_id;
            record_ev(EV_DP_POWERDOWN_LINK, dpy_id);
        }
    } else if (cmd == 0x50700202U) {
        u32 lock = mock_rg_lock_fail ? 0U : 1U;
        memcpy(&rg_status_head, (u8 *)p + 0x04, 4);
        rg_status_heads_mask |= (1U << rg_status_head);
        memcpy((u8 *)p + 0x08, &lock, 4);
        rg_status_queries++;
    }
    return 0U;
}
static u32 kms_query_or_protocol_gsp(struct nv_rs_kms_device *dev, u32 dpy, u32 ct, u64 hz) {
    (void)dev; (void)dpy; (void)ct; (void)hz;
    return 0x8U; /* DP_A */
}
static void kms_enable_hdmi_gsp(struct nv_rs_kms_device *dev, u32 dpy, bool en) { (void)dev; (void)dpy; (void)en; }
static bool kms_train_hdmi_frl_gsp(struct nv_rs_kms_device *dev, u32 dpy, u64 hz) { (void)dev; (void)dpy; (void)hz; return true; }
static bool kms_dp_prepare_link_gsp(struct nv_rs_kms_device *dev, u32 dpy, u32 sor,
                                    const struct nv_rs_kms_mode_timings *m,
                                    u64 pclk_hz, bool is_10bpc, bool two_h,
                                    struct nv_rs_dp_link_prep *prep,
                                    struct nv_rs_dp_dsc_plan *plan) {
    (void)dev; (void)dpy; (void)sor; (void)m; (void)pclk_hz; (void)is_10bpc; (void)two_h;
    if (prep) memset(prep, 0, sizeof(*prep));
    if (plan) memset(plan, 0, sizeof(*plan));
    return true;
}
static bool kms_train_dp_link_prepared_gsp(struct nv_rs_kms_device *dev, u32 dpy, u32 sor, u32 head,
                                           u32 proto,
                                           const struct nv_rs_kms_mode_timings *m,
                                           u64 pclk_hz, bool is_10bpc, bool prev_dsc,
                                           bool two_h, const struct nv_rs_dp_link_prep *prep,
                                           struct nv_rs_dp_dsc_plan *plan) {
    u32 head_mask = (head < NV_RS_KMS_MAX_HEADS) ? (1U << head) : 0U;
    (void)sor; (void)proto; (void)m; (void)is_10bpc; (void)prev_dsc; (void)prep;
    if (two_h && dev) {
        for (u32 i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {
            const struct nv_rs_kms_head_state *oh = &dev->heads[i];
            if (oh->hw_active && oh->hw_2heads1or && oh->hw_primary == head &&
                oh->hw_secondary < NV_RS_KMS_MAX_HEADS)
                head_mask |= (1U << oh->hw_secondary);
        }
    }
    record_ev(EV_DP_TRAIN_LINK, dpy);
    last_flush_head_mask = head_mask;
    last_config_stream_2h1or = two_h ? 1U : 0U;
    memset(plan, 0, sizeof(*plan));
    plan->link_bw = 0x1eU;
    plan->lane_count = 4U;
    if (pclk_hz > 1340000000ULL) {
        plan->dsc_enabled = 1U;
        plan->dual_mode = two_h ? 1U : 0U;
        plan->slice_count = 8U;
        plan->dsc_ctrl_val = is_10bpc ? 0x00000233U : 0x000000b3U;
        plan->dsc_pps_ctrl_val = 0x7dU;
        plan->dsc_pps_head_val = 0U;
        mock_dpcd_160_val = 1U;
    } else {
        mock_dpcd_160_val = 0U;
    }
    mock_dpcd_200_healthy = true;
    return true;
}
static inline bool nvdisp_core_is_c9_plus(const struct nv_rs_kms_device *d) { return d->caps.core_channel_class >= 0xc97dU; }
static int kms_validate_mode_locked(struct nv_rs_kms_device *d, u32 dpy, u32 ct, u32 s, const struct nv_rs_kms_mode_timings *m, u32 fmt) {
    (void)d; (void)dpy; (void)ct; (void)s; (void)m; (void)fmt; return 0;
}
static u64 kms_head_hw_vblank_seq(struct nv_rs_kms_device *d, u32 h) { (void)d; (void)h; return 0ULL; }
static bool kms_dp_is_disconnected(const struct nv_rs_kms_device *d, u32 id) { (void)d; (void)id; return false; }
static bool kms_dp_has_pending_power_off(const struct nv_rs_kms_device *d, u32 id) { (void)d; (void)id; return false; }
static void kms_dp_set_pending_power_off(struct nv_rs_kms_device *d, u32 id, bool v) { (void)d; (void)id; (void)v; }
static void kms_dp_clear_pending_power_off(struct nv_rs_kms_device *d, u32 id) { (void)d; (void)id; }
static bool kms_dp_drain_head_pending_mask(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *h, u32 s) { (void)d; (void)h; (void)s; return true; }
static void kms_dp_record_rollback_cleanup(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *h, u32 id) { (void)d; (void)h; (void)id; }
static bool kms_sor_has_other_claimant(const struct nv_rs_kms_device *d, u32 h, u32 s, bool f) { (void)d; (void)h; (void)s; (void)f; return false; }
static bool kms_hw_quiesce_sor_heads(struct nv_rs_kms_device *d, u32 h, u32 s) { (void)d; (void)h; (void)s; return true; }
static bool kms_hw_disarm_crc_sync(struct nv_rs_kms_device *d, u32 h, u32 hb, void *cc) { (void)d; (void)h; (void)hb; (void)cc; return true; }
static void kms_audio_disable_head(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *h, bool p) { (void)d; (void)h; (void)p; }
static void kms_audio_enable_head(struct nv_rs_kms_device *d, u32 h, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) { (void)d; (void)h; (void)hs; (void)c; }
static void kms_audio_sync_live_head(struct nv_rs_kms_device *d, u32 h, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) { (void)d; (void)h; (void)hs; (void)c; }
static bool kms_head_lut_backed(const struct nv_rs_kms_head_state *h) { return h && h->lut_ready; }
static void kms_record_cur_latch_locked(const struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) { (void)d; (void)hs; (void)c; }
static void kms_dp_adopt_retained_cleanups_locked(struct nv_rs_kms_device *d) { (void)d; }
static void kms_vrr_adopt_retained_cleanups_locked(struct nv_rs_kms_device *d) { (void)d; }
static void kms_vrr_reclaim_parked_locked(struct nv_rs_kms_device *d, u32 g) { (void)d; (void)g; }
static void kms_collect_recovered_scanout_backing_locked(struct nv_rs_kms_device *d, struct list_head *m, struct list_head *p) { (void)d; (void)m; (void)p; }
static int kms_free_memory_entry(struct nv_rs_kms_device *d, struct nv_rs_kms_mem_entry *e) { (void)d; (void)e; return 0; }
static void kms_prime_pin_put(struct nv_rs_kms_prime_pin *p) { (void)p; }
static bool kms_vrr_has_free_cleanup_slot(struct nv_rs_kms_device *d, u32 id) { (void)d; (void)id; return true; }
static bool kms_vrr_has_cleanup_slots_for_commit(struct nv_rs_kms_device *d, u32 a, bool b, u32 c, bool e) { (void)d; (void)a; (void)b; (void)c; (void)e; return true; }
static u8 kms_vrr_teardown_rm_and_dp_steps(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, u8 w) { (void)d; (void)id; (void)p; (void)m; (void)w; return 0U; }
static bool kms_vrr_record_pending_cleanup_steps(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, bool po, u32 h, u8 st) { (void)d; (void)id; (void)p; (void)m; (void)po; (void)h; (void)st; return true; }
static void kms_vrr_clear_power_off_retired(struct nv_rs_kms_device *d, u32 id) { (void)d; (void)id; }
static bool kms_vrr_record_pending_power_off(struct nv_rs_kms_device *d, u32 id, u32 h) { (void)d; (void)id; (void)h; return true; }
static struct nv_rs_kms_vrr_cleanup *kms_vrr_find_pending_cleanup(struct nv_rs_kms_device *d, u32 id) { (void)d; (void)id; return NULL; }
static bool kms_vrr_drain_slot(struct nv_rs_kms_device *d, struct nv_rs_kms_vrr_cleanup *s, bool a) { (void)d; (void)s; (void)a; return true; }
static int kms_vrr_dpy_head_ownership(const struct nv_rs_kms_device *d, u32 id) { (void)d; (void)id; return 0; }
static bool kms_vrr_drain_head_cleanups(struct nv_rs_kms_device *d, u32 h, u32 skip) { (void)d; (void)h; (void)skip; return true; }
static int kms_vrr_drain_dpy_vrr_only(struct nv_rs_kms_device *d, u32 id) { (void)d; (void)id; return 0; }
static void kms_vrr_cancel_pending_power_off(struct nv_rs_kms_device *d, u32 id) { (void)d; (void)id; }
static void kms_vrr_retry_head_power_off_only(struct nv_rs_kms_device *d, u32 h, u32 skip) { (void)d; (void)h; (void)skip; }
static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *d, u32 a, u32 b, u32 c) {
    if (d) d->dsc_teardown_sink_mask |= (a | b | c);
}
static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *d) {
    return d ? d->dsc_teardown_sink_mask : 0U;
}
static bool kms_dp_teardown_dsc_gsp(struct nv_rs_kms_device *d, u32 dpy) {
    teardown_dsc_calls++;
    if (d) d->dsc_teardown_sink_mask &= ~dpy;
    return true;
}
static int kms_set_monitor_power_gsp(struct nv_rs_kms_device *d, u32 dpy, bool on) {
    (void)d; (void)dpy; (void)on; power_calls++; return 0;
}
static inline bool kms_monitor_power_off_settled(int rc) {
    return rc == 0 || rc == -EOPNOTSUPP || rc == -EINVAL;
}
static int kms_hw_disable_head(struct nv_rs_kms_device *d, u32 h, u32 hb, void *cc, void *wc) { (void)d; (void)h; (void)hb; (void)cc; (void)wc; return 0; }
static void kms_vrr_clear_elv_block_gsp(struct nv_rs_kms_device *d, u32 dpy) { (void)d; (void)dpy; }
static bool kms_vrr_record_pending_cleanup(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, bool po, u32 h) { (void)d; (void)id; (void)p; (void)m; (void)po; (void)h; return true; }
static int kms_vrr_setup_rm_and_dp(struct nv_rs_kms_device *d, u32 dpy, u32 p, bool a, bool b, const struct nv_rs_kms_mode_timings *m, const struct nv_rs_kms_mode_timings *pm, u16 mh, u16 pm_hz, bool *rb) {
    (void)d; (void)dpy; (void)p; (void)a; (void)b; (void)m; (void)pm; (void)mh; (void)pm_hz; (void)rb; return 0;
}
static bool kms_dp_aux_transfer_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 addr, u8 *buf, u32 len, bool wr) {
    (void)d;
    if (wr && addr == NV_DPCD_SET_POWER && len == 1U) {
        dp_set_power_last_dpy = dpy;
        if (*buf == NV_DPCD_SET_POWER_D0) {
            dp_set_power_d0_calls++;
        } else if (*buf == NV_DPCD_SET_POWER_D3) {
            dp_set_power_d3_calls++;
            record_ev(EV_DP_SET_POWER_D3, dpy);
        }
        return true;
    }
    if (!wr && addr == 0x00200U && len == 6U) {
        memset(buf, 0x77, 5U);
        buf[4] = 0x01U;
        if (!mock_dpcd_200_healthy)
            buf[2] = 0U;
        return true;
    }
    if (!wr && addr == 0x00160U && len == 1U) { *buf = mock_dpcd_160_val; return true; }
    if (!wr && addr == 0x00100U && len == 2U) { buf[0] = 0x1e; buf[1] = 4; return true; }
    return false;
}
static inline u32 kms_dp14_norm_lanes(u8 r) { return r & 0x1fU; }
static inline u32 nv_rs_drm_vrr_stall_lock_word(u8 en) { return en ? 0x1U : 0U; }
static inline u32 nv_rs_drm_vrr_display_rate_word(u8 en, u16 hz) { return en ? (0x80000000U | hz) : 0U; }
static inline int nv_rs_drm_csc_is_identity(const s32 *m) { (void)m; return 1; }
static inline int nv_rs_drm_pack_ilut_direct10(const struct nv_rs_kms_lut_entry *l, u32 n, u8 *dst, size_t b) { (void)l; (void)n; (void)dst; (void)b; return 0; }
static inline int nv_rs_drm_pack_olut_direct10(const struct nv_rs_kms_lut_entry *l, u32 n, u8 *dst, size_t b) { (void)l; (void)n; (void)dst; (void)b; return 0; }
static inline u32 kms_get_head_features_locked(struct nv_rs_kms_device *d, u32 h) { (void)d; (void)h; return NV_RS_KMS_HEAD_FEAT_COLOR_MGMT; }
static inline void kms_apply_head_color_and_hdr_gsp(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *h, bool f) { (void)d; (void)h; (void)f; }
#define kms_vrr_arm_lwsv_gsp(...) ((void)0)
#define kms_vrr_config_pstate_switch_gsp(...) (true)
"""


class TwoHeadsOneOrTests(unittest.TestCase):
    def test_modeset_head_allocation_conflict_and_release(self):
        ms = MODESET_SOURCE.read_text()
        funcs = "\n\n".join([
            HEAD_ALLOC_HARNESS_TOP,
            extract_function(ms, "static u32 kms_max_single_head_pclk_khz("),
            extract_function(ms, "static bool kms_supports_2heads1or("),
            extract_function(ms, "static bool kms_mode_needs_2heads1or("),
            extract_function(ms, "static bool kms_mode_valid_2heads1or("),
            extract_function(ms, "static int kms_alloc_hw_heads_for_commit("),
            r"""
int main(void) {
    struct nv_rs_kms_device dev;
    struct nv_rs_kms_mode_timings m_4k120 = {
        .pixel_clock_khz = 1269000,
        .hdisplay = 3840, .hsync_start = 3888, .hsync_end = 3920, .htotal = 4000,
        .vdisplay = 2160, .vsync_start = 2163, .vsync_end = 2168, .vtotal = 2222,
    };
    struct nv_rs_kms_mode_timings m_4k240 = {
        .pixel_clock_khz = 2331750,
        .hdisplay = 3840, .hsync_start = 3888, .hsync_end = 3920, .htotal = 4000,
        .vdisplay = 2160, .vsync_start = 2163, .vsync_end = 2168, .vtotal = 2429,
    };
    struct nv_rs_kms_mode_timings m_odd = m_4k240;
    struct nv_rs_kms_mode_timings m_over = m_4k240;
    u32 p = 99, s = 99;

    memset(&dev, 0, sizeof(dev));
    dev.num_heads = 4;
    dev.caps.display_present = 1;
    dev.caps.max_heads = 4;
    dev.caps.core_channel_class = 0xc77dU;
    dev.caps.max_single_head_pclk_khz = 1340000U;

    assert(!kms_mode_needs_2heads1or(&dev.caps, &m_4k120));
    assert(kms_mode_needs_2heads1or(&dev.caps, &m_4k240));
    assert(kms_mode_valid_2heads1or(&dev.caps, &m_4k240));

    m_odd.htotal = 4001;
    assert(!kms_mode_valid_2heads1or(&dev.caps, &m_odd));
    m_over.pixel_clock_khz = 2680001;
    assert(!kms_mode_valid_2heads1or(&dev.caps, &m_over));

    /* DP-3 (CRTC 0) active on hw 0 -> DP-5 (CRTC 1) 4K@240 takes hw pair (2, 3). */
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_primary = 0;
    dev.heads[0].hw_secondary = 0xffU;
    assert(kms_alloc_hw_heads_for_commit(&dev, 1U, true, &p, &s) == 0);
    assert(p == 2U && s == 3U);

    dev.heads[1].hw_active = true;
    dev.heads[1].hw_2heads1or = true;
    dev.heads[1].hw_primary = 2;
    dev.heads[1].hw_secondary = 3;

    /* Flexible single-head relocation (Stock GetFreeHeads):
     * hw 0 (CRTC 0) + hw (2,3) (CRTC 1) leaves hw 1 free -> CRTC 2 relocates to hw 1! */
    assert(kms_alloc_hw_heads_for_commit(&dev, 2U, false, &p, &s) == 0);
    assert(p == 1U && s == 0xffU);
    assert(kms_alloc_hw_heads_for_commit(&dev, 3U, false, &p, &s) == 0);
    assert(p == 1U && s == 0xffU);
    assert(kms_alloc_hw_heads_for_commit(&dev, 1U, false, &p, &s) == 0);
    assert(p == 1U && s == 0xffU);

    /* Occupy hw 1 with CRTC 2 -> all 4 hw heads (0,1,2,3) exhausted -> CRTC 3 returns -EBUSY! */
    dev.heads[2].hw_active = true;
    dev.heads[2].hw_2heads1or = false;
    dev.heads[2].hw_primary = 1;
    dev.heads[2].hw_secondary = 0xffU;
    assert(kms_alloc_hw_heads_for_commit(&dev, 3U, false, &p, &s) == -EBUSY);
    dev.heads[2].hw_active = false;

    /* Downshift CRTC 1 releases (2, 3), allowing CRTC 2 and 3 to take their natural heads again. */
    dev.heads[1].hw_2heads1or = false;
    dev.heads[1].hw_primary = 1;
    dev.heads[1].hw_secondary = 0xffU;
    assert(kms_alloc_hw_heads_for_commit(&dev, 2U, false, &p, &s) == 0 && p == 2U);
    assert(kms_alloc_hw_heads_for_commit(&dev, 3U, false, &p, &s) == 0 && p == 3U);

    /* Alienware CRTC 1 holding 2Heads1OR (0, 1) -> LG CRTC 0 reconnecting relocates to hw 2! */
    memset(dev.heads, 0, sizeof(dev.heads));
    dev.heads[1].hw_active = true;
    dev.heads[1].hw_2heads1or = true;
    dev.heads[1].hw_primary = 0;
    dev.heads[1].hw_secondary = 1;
    assert(kms_alloc_hw_heads_for_commit(&dev, 0U, false, &p, &s) == 0);
    assert(p == 2U && s == 0xffU);

    /* Two active 2Heads1OR pairs (0,1) + (2,3) exhaust all 4 hw heads -> 3rd CRTC hits -EBUSY. */
    dev.heads[2].hw_active = true;
    dev.heads[2].hw_2heads1or = true;
    dev.heads[2].hw_primary = 2;
    dev.heads[2].hw_secondary = 3;
    assert(kms_alloc_hw_heads_for_commit(&dev, 0U, false, &p, &s) == -EBUSY);
    assert(kms_alloc_hw_heads_for_commit(&dev, 3U, false, &p, &s) == -EBUSY);

    /* On a 2-head GPU, 2Heads1OR on (0, 1) exhausts all heads -> CRTC 1 single-head hits -EBUSY. */
    memset(dev.heads, 0, sizeof(dev.heads));
    dev.num_heads = 2;
    dev.caps.max_heads = 2;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_2heads1or = true;
    dev.heads[0].hw_primary = 0;
    dev.heads[0].hw_secondary = 1;
    assert(kms_alloc_hw_heads_for_commit(&dev, 1U, false, &p, &s) == -EBUSY);
    return 0;
}
""",
        ])
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "alloc_test"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", bin_path],
                input=funcs,
                text=True,
                check=True,
            )
            subprocess.run([bin_path], check=True)

    def test_drm_mode_valid_and_atomic_head_pairing(self):
        drm = DRM_SOURCE.read_text()
        prog = "\n\n".join([
            DRM_2H1OR_HARNESS_TOP,
            extract_function(drm, "static u32 nv_rs_drm_max_single_head_pclk_khz("),
            extract_function(drm, "static bool nv_rs_drm_supports_2heads1or("),
            extract_function(drm, "static int nv_rs_drm_validate_mode_timings("),
            extract_function(drm, "static int nv_rs_crtc_atomic_check("),
            extract_function(drm, "static u8 nv_rs_drm_pick_pair_mask("),
            extract_function(drm, "static u8 nv_rs_drm_pick_single_head_mask("),
            extract_function(drm, "static int nv_rs_drm_check_head_pairing("),
            extract_function(drm, "static enum drm_mode_status nv_rs_conn_mode_valid("),
            r"""
int main(void) {
    struct drm_device ddev = {0};
    struct drm_connector conn = { .dev = &ddev };
    struct drm_crtc crtc = { .dev = &ddev };
    struct drm_display_mode m240 = {
        .hdisplay = 3840, .vdisplay = 2160, .clock = 2331750,
        .htotal = 4000, .hsync_start = 3888, .hsync_end = 3920,
    };
    struct drm_display_mode m_over = m240;
    struct drm_display_mode m_odd = m240;
    struct drm_crtc_state st = {
        .enable = true, .active = true, .adjusted_mode = m240,
    };
    u8 cur[4] = {0}, out[4] = {0};

    mock_nv_dev.caps.display_present = 1;
    mock_nv_dev.caps.max_heads = 4;
    mock_nv_dev.caps.core_channel_class = 0xc77dU;
    mock_nv_dev.caps.max_single_head_pclk_khz = 1340000U;

    assert(nv_rs_conn_mode_valid(&conn, &m240) == MODE_OK);
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == 0);

    m_over.clock = 2680001;
    st.adjusted_mode = m_over;
    assert(nv_rs_conn_mode_valid(&conn, &m_over) == MODE_CLOCK_HIGH);
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == -EINVAL);

    m_odd.hdisplay = 3839;
    st.adjusted_mode = m_odd;
    assert(nv_rs_conn_mode_valid(&conn, &m_odd) == MODE_BAD_HVALUE);
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == -EINVAL);

    /* Multi-CRTC pairing check: CRTC 0 single + CRTC 1 2Heads1OR -> CRTC 1 gets (2,3). */
    assert(nv_rs_drm_check_head_pairing(4U, 0x3U, 0x2U, 0x3U, cur, out) == 0);
    assert(out[0] == 0x1U && out[1] == 0xcU);

    /* While CRTC 0 holds hw 0 and CRTC 1 holds (2,3), enabling CRTC 2 single-head succeeds
     * by relocating CRTC 2 onto free hw head 1 (Stock flexible allocation)! */
    cur[0] = 0x1U; cur[1] = 0xcU;
    assert(nv_rs_drm_check_head_pairing(4U, 0x7U, 0x2U, 0x4U, cur, out) == 0);
    assert(out[0] == 0x1U && out[1] == 0xcU && out[2] == 0x2U);

    /* With all 4 hw heads occupied (hw 0, hw 1, hw 2+3), enabling CRTC 3 fails cleanly with -EBUSY. */
    cur[2] = 0x2U;
    assert(nv_rs_drm_check_head_pairing(4U, 0xfU, 0x2U, 0x8U, cur, out) == -EBUSY);
    cur[2] = 0x0U;

    /* Alienware CRTC 1 holding 2Heads1OR (0,1) + LG CRTC 0 reconnecting -> CRTC 0 relocates to hw 2! */
    memset(cur, 0, sizeof(cur));
    cur[1] = 0x3U;
    assert(nv_rs_drm_check_head_pairing(4U, 0x3U, 0x2U, 0x1U, cur, out) == 0);
    assert(out[0] == 0x4U && out[1] == 0x3U);

    /* Fragmented-pair Order B retry: CRTC 0 single + CRTC 2 single + CRTC 1 2H1OR modesetting together
     * retries 2Heads1OR-first -> CRTC 1 gets (0,1), CRTC 0 gets hw 2, CRTC 2 gets hw 3! */
    memset(cur, 0, sizeof(cur));
    assert(nv_rs_drm_check_head_pairing(4U, 0x7U, 0x2U, 0x7U, cur, out) == 0);
    assert(out[1] == 0x3U && out[0] == 0x4U && out[2] == 0x8U);

    /* True -EBUSY: two 2Heads1OR pairs (0,1)+(2,3) + 3rd CRTC, or 2-head GPU with 2H1OR + single. */
    cur[0] = 0x3U; cur[2] = 0xcU;
    assert(nv_rs_drm_check_head_pairing(4U, 0x7U, 0x5U, 0x2U, cur, out) == -EBUSY);
    memset(cur, 0, sizeof(cur));
    cur[0] = 0x3U;
    assert(nv_rs_drm_check_head_pairing(2U, 0x3U, 0x1U, 0x2U, cur, out) == -EBUSY);

    /* Downshifting CRTC 1 back to single releases (2,3) for CRTC 2. */
    memset(cur, 0, sizeof(cur));
    cur[0] = 0x1U; cur[1] = 0xcU;
    assert(nv_rs_drm_check_head_pairing(4U, 0x7U, 0x0U, 0x6U, cur, out) == 0);
    assert(out[0] == 0x1U && out[1] == 0x2U && out[2] == 0x4U);
    return 0;
}
""",
        ])
        flush_fn = extract_function(drm, "static void nv_rs_crtc_atomic_flush(")
        self.assertIn("drm_atomic_crtc_needs_modeset(crtc_state) ||", flush_fn)

        flush_fn = extract_function(drm, "static void nv_rs_crtc_atomic_flush(")
        self.assertIn("drm_atomic_crtc_needs_modeset(crtc_state) ||", flush_fn)

        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "drm_2h1or_test"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", bin_path],
                input=prog,
                text=True,
                check=True,
            )
            subprocess.run([bin_path], check=True)

    def test_compiled_2heads1or_modeset_flip_lut_cursor_and_downshift(self):
        ms = MODESET_SOURCE.read_text()
        defines = "\n".join(
            line for line in ms.splitlines()
            if line.startswith("#define NVDISP_")
            or line.startswith("#define NV_RS_KMS_LUT_")
            or line.startswith("#define NV_RS_KMS_ILUT_")
            or line.startswith("#define NV_RS_KMS_OLUT_")
            or line.startswith("#define NV5070_CMD_GET_RG_STATUS")
            or line.startswith("#define NV0073_CMD_DFP_ASSIGN_SOR")
        )
        prog = "\n\n".join([
            SIM_2H1OR_HARNESS_TOP,
            defines,
            extract_function(ms, "static u32 kms_hw_remaining_sor_mask_proto("),
            extract_function(ms, "static u32 kms_hw_remaining_sor_mask(const struct nv_rs_kms_device *dev,\n\t\t\t\t     u32 exclude_api_head, u32 sor_idx)\n{"),
            extract_function(ms, "static inline void kms_warn_if_slow("),
            extract_function(ms, "static void kms_vblank_irq_trampoline("),
            extract_function(ms, "static u32 kms_assign_sor_mode_gsp("),
            extract_function(ms, "static void kms_dp_clear_disconnected("),
            extract_function(ms, "static bool kms_dp_powerdown_link_gsp("),
            extract_function(ms, "static noinline bool kms_dp_set_sink_power_state_gsp("),
            extract_function(ms, "static bool kms_dpcd_link_healthy("),
            extract_function(ms, "static noinline bool kms_dp_verify_trained_link_gsp("),
            extract_function(ms, "static u32 kms_max_single_head_pclk_khz("),
            extract_function(ms, "static bool kms_supports_2heads1or("),
            extract_function(ms, "static bool kms_mode_needs_2heads1or("),
            extract_function(ms, "static bool kms_mode_valid_2heads1or("),
            extract_function(ms, "static int kms_alloc_hw_heads_for_commit("),
            extract_function(ms, "static bool kms_wait_rg_scan_locked_gsp("),
            extract_function(ms, "static u32 nvdisp_cursor_ctrl_disabled("),
            extract_function(ms, "static void kms_hw_push_cursor_core("),
            extract_function(ms, "static bool kms_hw_cursor_imm_move("),
            extract_function(ms, "static inline u32 nvdisp_win_present_control("),
            extract_function(ms, "static void kms_hw_push_window_iso0("),
            extract_function(ms, "static inline bool nvdisp_fourcc_is_fp16("),
            extract_function(ms, "static inline bool kms_uses_fp16_pipe("),
            extract_function(ms, "static void kms_hw_push_core_update("),
            extract_function(ms, "static void kms_hw_push_win_update_fliplock("),
            extract_function(ms, "static void kms_hw_push_win_update("),
            extract_function(ms, "static bool kms_hw_attach_window_owner("),
            extract_function(ms, "static bool kms_hw_blank_window_sync("),
            extract_function(ms, "static noinline void kms_hw_push_vrr_core("),
            extract_function(ms, "static inline u32 kms_hw_head_set_control_2h1or("),
            extract_function(ms, "static noinline void kms_hw_push_vrr_core_section("),
            extract_function(ms, "static void kms_head_lut_c9_addr("),
            extract_function(ms, "static noinline void kms_hw_push_olut_core("),
            extract_function(ms, "static noinline void kms_hw_push_win_color("),
            extract_function(ms, "static noinline int kms_hw_apply_vrr_transition("),
            extract_function(ms, "static void kms_hw_push_detach_sors_core("),
            extract_function(ms, "static inline bool kms_head_has_olut("),
            extract_function(ms, "static void kms_hw_push_detach_hw_head_core("),
            extract_function(ms, "static bool kms_hw_wait_detach_core_armed("),
            extract_function(ms, "static bool kms_head_needs_quiesce(const struct nv_rs_kms_head_state *hs)\n{"),
            extract_function(ms, "static bool kms_hw_detach_head_core(struct nv_rs_kms_device *dev, u32 head)\n{"),
            extract_function(ms, "static int kms_hw_disable_head_commit("),
            extract_function(ms, "static void kms_hw_push_dsc_core("),
            extract_function(ms, "static bool kms_hw_quiesce_heads_for_enable("),
            extract_function(ms, "static bool kms_head_commit_wants_10bpc("),
            extract_function(ms, "static u32 kms_head_ctrl_or_val("),
            extract_function(ms, "static void kms_head_update_hdr_colorspace("),
            extract_block(ms, "struct kms_head_section_cfg {", "\n};"),
            extract_function(ms, "static noinline void kms_hw_push_head_section_core("),
            extract_function(ms, "static int kms_hw_commit_head("),
            extract_function(ms, "static int kms_commit_head("),
            extract_function(ms, "static bool kms_dp_recover_active_head_gsp("),
            extract_function(ms, "static noinline int kms_set_lut("),
            r"""
static bool has_pb_method(int ch, u32 m, u32 expected) {
    for (u32 i = 0; i < pb_log_n; i++) {
        if (pb_log[i].ch == ch && pb_log[i].method == m && pb_log[i].val == expected)
            return true;
    }
    return false;
}
static int count_pb_method(int ch, u32 m, u32 val) {
    int n = 0;
    for (u32 i = 0; i < pb_log_n; i++) {
        if (pb_log[i].ch == ch && pb_log[i].method == m && pb_log[i].val == val) n++;
    }
    return n;
}
int main(void) {
    struct nv_rs_kms_device dev;
    struct nv_rs_kms_memory default_lut = { .handle_id = 1ULL, .rm_ctxdma_handle = 0x101U };
    struct nv_rs_kms_memory fb_mem = { .handle_id = 2ULL, .rm_ctxdma_handle = 0x202U };
    struct nv_rs_kms_memory cur_mem = { .handle_id = 3ULL, .rm_ctxdma_handle = 0x303U };
    static u8 dummy_lut[0x5000];
    struct nv_rs_kms_head_commit c0 = {0}, c1 = {0}, c2 = {0};
    struct nv_rs_kms_lut_entry gam[256];
    struct nv_rs_kms_color_state color = {0};
    u32 hb2 = NVDISP_CORE_HEAD_BASE + 2U * 0x400U, hb3 = NVDISP_CORE_HEAD_BASE + 3U * 0x400U;
    u32 ready = 2U;

    memset(&dev, 0, sizeof(dev));
    dev.h_client = 0xc1d00001U;
    dev.num_heads = 4U;
    dev.rm_disp_ready = true;
    dev.hw_channels_ready = true;
    dev.has_physical_connectors = true;
    dev.connector_probe_ok = true;
    dev.caps.display_present = 1U;
    dev.caps.max_heads = 4U;
    dev.caps.max_sors = 4U;
    dev.caps.core_channel_class = 0xc77dU;
    dev.caps.window_channel_class = 0xc67eU;
    dev.caps.cursor_channel_class = 0xc67aU;
    dev.caps.max_single_head_pclk_khz = 1340000U;
    dev.disp_bar0 = fake_bar0;
    dev.core_pb.cpu_va = core_pb_buf;
    dev.default_lut = &default_lut;
    for (int i = 0; i < 4; i++) {
        dev.heads[i].dev = &dev;
        dev.heads[i].head = (u32)i;
        dev.heads[i].hw_primary = (u8)i;
        dev.heads[i].hw_secondary = 0xffU;
        dev.heads[i].hw_secondary_sor = 0xffU;
        dev.heads[i].lut_buf.cpu_va = dummy_lut;
        dev.heads[i].lut_ctxdma = 0x400U + (u32)i;
        dev.heads[i].lut_ready = true;
        dev.win_pb[i].cpu_va = win_pb_buf[i];
        dev.win_ready[i] = true;
        dev.cursor_ready[i] = true;
        dev.hw_vblank_api_head[i] = (s8)i;
        memcpy(fake_bar0 + 0x58000U + (u32)i * NV_UDISP_CHANNEL_STRIDE + 0x008U, &ready, 4);
    }

    /* 1. Enable CRTC 0 (DP-3) single-head on hw 0 */
    c0.head = 0U; c0.enable = 1U; c0.dpy_id = 0x100U; c0.connector_type = NV_RS_KMS_CONN_DP;
    c0.mode.pixel_clock_khz = 592000U; c0.mode.hdisplay = 2560U; c0.mode.hsync_start = 2608U;
    c0.mode.hsync_end = 2640U; c0.mode.htotal = 2720U;
    c0.mode.vdisplay = 1440U; c0.mode.vsync_start = 1443U; c0.mode.vsync_end = 1448U; c0.mode.vtotal = 1481U;
    c0.primary_mem = &fb_mem; c0.fb_width = 2560U; c0.fb_height = 1440U; c0.fb_pitch = 10240U;
    assert(kms_commit_head(&dev, &c0) == 0);
    assert(dev.heads[0].hw_active && !dev.heads[0].hw_2heads1or && dev.heads[0].hw_primary == 0U);

    /* 2. Switch CRTC 1 (DP-5) to 3840x2160@239.99Hz 10bpc (2Heads1OR on hw 2+3) */
    pb_log_n = 0; rg_status_queries = 0; rg_status_heads_mask = 0U;
    c1.head = 1U; c1.enable = 1U; c1.dpy_id = 0x200U; c1.connector_type = NV_RS_KMS_CONN_DP;
    c1.mode.pixel_clock_khz = 2331750U;
    c1.mode.hdisplay = 3840U; c1.mode.hsync_start = 3888U; c1.mode.hsync_end = 3920U; c1.mode.htotal = 4000U;
    c1.mode.vdisplay = 2160U; c1.mode.vsync_start = 2163U; c1.mode.vsync_end = 2168U; c1.mode.vtotal = 2429U;
    c1.primary_mem = &fb_mem; c1.fb_width = 3840U; c1.fb_height = 2160U; c1.fb_pitch = 15360U;
    c1.fb_format = 10U;
    c1.vrr_capable = 1U;
    c1.cursor_mem = &cur_mem; c1.cursor_w = 64U; c1.cursor_h = 64U; c1.cursor_x = 2500; c1.cursor_y = 100;
    assert(kms_commit_head(&dev, &c1) == 0);
    assert(dev.heads[1].hw_active && dev.heads[1].hw_2heads1or && dev.heads[1].hw_vrr_lockout4);
    assert(has_pb_method(-1, hb3 + NVDISP_HEAD_SET_CONTROL,
                         kms_hw_head_set_control_2h1or(2U, true, true)));
    assert(dev.heads[1].hw_primary == 2U && dev.heads[1].hw_secondary == 3U);
    assert(dev.heads[1].hw_sor == 0U && dev.heads[1].hw_secondary_sor == 2U);
    assert(last_assign_sor_2h1or == 1U && last_assign_sor_exclude == (1U << 1));
    assert(last_config_stream_2h1or == 1U);
    assert(last_flush_head_mask == (1U << 2));
    assert(rg_status_queries == 2U && rg_status_heads_mask == ((1U << 2) | (1U << 3)));

    /* Verify halved raster, pclk/2, RG_MERGE setup->master/slave, dual SOR owner (SOR0->hw2, SOR2->hw3), dual DSC */
    assert(has_pb_method(-1, NVDISP_CORE_SOR_SET_CTRL_BASE + 0U * 0x20U, (0x8U << 8) | (1U << 2)));
    assert(has_pb_method(-1, NVDISP_CORE_SOR_SET_CTRL_BASE + 2U * 0x20U, (0x8U << 8) | (1U << 3)));
    assert(has_pb_method(-1, hb2 + NVDISP_HEAD_SET_PCLK_FREQ, 1165875000U));
    assert(has_pb_method(-1, hb3 + NVDISP_HEAD_SET_PCLK_FREQ, 1165875000U));
    assert(has_pb_method(-1, hb2 + NVDISP_HEAD_SET_RASTER_SIZE, (2429U << 16) | 2000U));
    assert(has_pb_method(-1, hb3 + NVDISP_HEAD_SET_RASTER_SIZE, (2429U << 16) | 2000U));
    assert(has_pb_method(-1, hb2 + NVDISP_HEAD_SET_VP_SIZE_IN, (2160U << 16) | 1920U));
    assert(has_pb_method(-1, hb3 + NVDISP_HEAD_SET_VP_SIZE_OUT, (2160U << 16) | 1920U));
    assert(has_pb_method(-1, hb2 + NVDISP_HEAD_SET_TILE_POSITION, 0U));
    assert(has_pb_method(-1, hb3 + NVDISP_HEAD_SET_TILE_POSITION, 1U));
    assert(has_pb_method(-1, hb2 + NVDISP_HEAD_SET_LOCK_OFFSET, 27U));
    assert(has_pb_method(-1, hb3 + NVDISP_HEAD_SET_LOCK_OFFSET, 0U));
    assert(has_pb_method(-1, hb2 + NVDISP_HEAD_SET_DSC_CONTROL, 0x00000233U));
    assert(has_pb_method(-1, hb3 + NVDISP_HEAD_SET_DSC_CONTROL, 0x00000233U));
    assert(count_pb_method(-1, hb2 + NVDISP_HEAD_SET_RG_MERGE, NVDISP_RG_MERGE_MODE_SETUP) == 1);
    assert(count_pb_method(-1, hb3 + NVDISP_HEAD_SET_RG_MERGE, NVDISP_RG_MERGE_MODE_SETUP) == 1);
    assert(count_pb_method(-1, hb2 + NVDISP_HEAD_SET_RG_MERGE, NVDISP_RG_MERGE_MODE_MASTER) == 1);
    assert(count_pb_method(-1, hb3 + NVDISP_HEAD_SET_RG_MERGE, NVDISP_RG_MERGE_MODE_SLAVE) == 1);

    /* Dual-window POINT_IN split + interlocked FLIP_LOCK_PIN */
    assert(has_pb_method(2, NVDISP_WIN_SET_POINT_IN, 0U));
    assert(has_pb_method(3, NVDISP_WIN_SET_POINT_IN, 1920U));
    assert(has_pb_method(2, NVDISP_WIN_SET_CROPPED_SIZE_IN, (2160U << 16) | 1920U));
    assert(has_pb_method(3, NVDISP_WIN_SET_SIZE_OUT, (2160U << 16) | 1920U));
    assert(has_pb_method(2, NVDISP_WIN_SET_WIN_INTERLOCK_FLAGS, 1U << 3));
    assert(has_pb_method(3, NVDISP_WIN_SET_WIN_INTERLOCK_FLAGS, 1U << 2));
    assert(has_pb_method(2, NVDISP_WIN_UPDATE, ((0x14U + 2U) << 4) | 0x1U));
    assert(has_pb_method(3, NVDISP_WIN_UPDATE, ((0x14U + 2U) << 4) | 0x1U));

    /* Dual-head CursorImm x and (x - 1920) */
    assert(readl(fake_bar0 + 0x58000U + 2U * NV_UDISP_CHANNEL_STRIDE + 0x208U) == ((100U << 16) | 2500U));
    assert(readl(fake_bar0 + 0x58000U + 3U * NV_UDISP_CHANNEL_STRIDE + 0x208U) == ((100U << 16) | 580U));

    /* Vblank IRQ on hw 2 routes to api_head 1; hw 3 is ignored (no double increment) */
    kms_vblank_irq_trampoline((unsigned long)(uintptr_t)&dev, 2U, 0ULL);
    kms_vblank_irq_trampoline((unsigned long)(uintptr_t)&dev, 3U, 0ULL);
    assert(dev.heads[1].hw_vblank_seq.v == 1);
    assert(dev.heads[2].hw_vblank_seq.v == 0);

    /* Dual-head OLUT + ILUT update via kms_set_lut */
    pb_log_n = 0;
    color.head = 1U; color.gamma_enabled = 1U; color.gamma_len = 256U; color.gamma_lut = gam;
    color.degamma_enabled = 1U; color.degamma_len = 256U; color.degamma_lut = gam;
    assert(kms_set_lut(&dev, &color) == 0);
    assert(has_pb_method(-1, hb2 + NVDISP_HEAD_SET_CTX_DMA_OLUT, 0x401U));
    assert(has_pb_method(-1, hb3 + NVDISP_HEAD_SET_CTX_DMA_OLUT, 0x401U));
    assert(has_pb_method(2, NVDISP_WIN_SET_CTX_DMA_ILUT, 0x401U));
    assert(has_pb_method(3, NVDISP_WIN_SET_CTX_DMA_ILUT, 0x401U));

    /* Flexible single-head relocation: CRTC 0 on hw 0 + CRTC 1 2H1OR on (2,3) leaves hw 1 free,
     * so CRTC 3 relocates cleanly to hw 1; a 4th CRTC then exhausts all 4 hw heads -> -EBUSY. */
    c2 = c0; c2.head = 3U; c2.dpy_id = 0x400U;
    assert(kms_commit_head(&dev, &c2) == 0);
    assert(dev.heads[3].hw_active && !dev.heads[3].hw_2heads1or && dev.heads[3].hw_primary == 1U);
    {
        struct nv_rs_kms_head_commit c3 = c0;
        c3.head = 2U; c3.dpy_id = 0x800U;
        assert(kms_commit_head(&dev, &c3) == -EBUSY);
    }
    c2.enable = 0U;
    assert(kms_commit_head(&dev, &c2) == 0);
    assert(!dev.heads[3].hw_active);
    c2.enable = 1U;

    /* Dynamic VRR toggle on active 2Heads1OR NEVER mutates HEAD_SET_CONTROL (RG_MERGE==SLAVE)
     * and disables secondary STALL_LOCK with 0U (CRASH_LOCK, never 0x1000 LINE_LOCK)! */
    pb_log_n = 0;
    c1.vrr_enabled = 1U; c1.vrr_min_hz = 48U;
    assert(kms_commit_head(&dev, &c1) == 0);
    assert(count_pb_method(-1, hb3 + NVDISP_HEAD_SET_CONTROL,
                           kms_hw_head_set_control_2h1or(2U, true, true)) == 0);
    assert(count_pb_method(-1, hb3 + NVDISP_HEAD_SET_CONTROL,
                           kms_hw_head_set_control_2h1or(2U, true, false)) == 0);
    assert(has_pb_method(-1, hb3 + NVDISP_HEAD_SET_STALL_LOCK,
                         (1U << 0) | (1U << 2) | (0x1aU << 4)));
    pb_log_n = 0;
    c1.vrr_enabled = 0U; c1.vrr_min_hz = 0U;
    assert(kms_commit_head(&dev, &c1) == 0);
    assert(count_pb_method(-1, hb3 + NVDISP_HEAD_SET_CONTROL,
                           kms_hw_head_set_control_2h1or(2U, true, false)) == 0);
    assert(has_pb_method(-1, hb3 + NVDISP_HEAD_SET_STALL_LOCK, 0U));

    /* Active DP/DSC recovery on 2Heads1OR programs BOTH hw_p=2 and hw_s=3 + dual_mode=1 */
    pb_log_n = 0; last_config_stream_2h1or = 0U; last_flush_head_mask = 0U;
    mock_dpcd_200_healthy = false; mock_dpcd_160_val = 0U;
    assert(kms_dp_recover_active_head_gsp(&dev, &dev.heads[1], true));
    assert(last_config_stream_2h1or == 1U && last_flush_head_mask == ((1U << 2) | (1U << 3)));
    assert(dev.heads[1].hw_dp_link_bw == 0x1eU && dev.heads[1].hw_dp_lanes == 4U);
    assert(dev.dp_link_bad_mask == 0U);
    assert(has_pb_method(-1, hb2 + NVDISP_HEAD_SET_DSC_CONTROL, 0x00000233U));
    assert(has_pb_method(-1, hb3 + NVDISP_HEAD_SET_DSC_CONTROL, 0x00000233U));

    /* 1-Head DSC disable (4K@120 -> 4K@60 mode switch with keep_power=1) clears DSC_CONTROL/PPS_CTRL
     * unconditionally, skips DPMS power-off, calls DP powerdownLink (lanes=0), and 4K@60 programs RG_MERGE=DISABLE. */
    pb_log_n = 0;
    u32 pd_before_2h1or = dp_powerdown_calls;
    c1.mode.pixel_clock_khz = 1269000U; c1.mode.vtotal = 2222U;
    assert(kms_commit_head(&dev, &c1) == 0);
    assert(dp_powerdown_calls == pd_before_2h1or + 1U && dp_powerdown_last_dpy == 0x200U);
    assert(dev.heads[1].hw_active && !dev.heads[1].hw_2heads1or && dev.heads[1].hw_primary == 1U);
    assert(dev.heads[1].hw_secondary_sor == 0xffU);
    assert(has_pb_method(-1, NVDISP_CORE_SOR_SET_CTRL_BASE + 0U * 0x20U, 0U));
    assert(has_pb_method(-1, NVDISP_CORE_SOR_SET_CTRL_BASE + 2U * 0x20U, 0U));
    assert(has_pb_method(-1, hb2 + NVDISP_HEAD_SET_RG_MERGE, NVDISP_RG_MERGE_MODE_DISABLE));
    assert(has_pb_method(-1, hb3 + NVDISP_HEAD_SET_RG_MERGE, NVDISP_RG_MERGE_MODE_DISABLE));

    u32 hb1 = NVDISP_CORE_HEAD_BASE + 1U * 0x400U;
    u32 pwr_before_switch = power_calls;
    u32 pd_before_disable = dp_powerdown_calls;
    pb_log_n = 0;
    c1.enable = 0U; c1.keep_power = 1U;
    assert(kms_commit_head(&dev, &c1) == 0);
    assert(power_calls == pwr_before_switch);
    assert(dp_powerdown_calls == pd_before_disable + 1U && dp_powerdown_last_dpy == 0x200U);
    assert(has_pb_method(-1, hb1 + NVDISP_HEAD_SET_DSC_CONTROL, 0U));
    assert(has_pb_method(-1, hb1 + NVDISP_HEAD_SET_DSC_PPS_CTRL, 0U));

    /* Stale 2H1OR SOR tag from RM on 1-head modeset rejects cleanly (-ENODEV) without modeset. */
    mock_stale_2h1or_sor = true;
    c1.enable = 1U; c1.keep_power = 0U; c1.mode.pixel_clock_khz = 533250U; c1.fb_format = 0U;
    assert(kms_commit_head(&dev, &c1) == -ENODEV);
    mock_stale_2h1or_sor = false;

    pb_log_n = 0;
    assert(kms_commit_head(&dev, &c1) == 0);
    assert(has_pb_method(-1, hb1 + NVDISP_HEAD_SET_RG_MERGE, NVDISP_RG_MERGE_MODE_DISABLE));
    assert(kms_commit_head(&dev, &c2) == 0);
    c2.enable = 0U;
    assert(kms_commit_head(&dev, &c2) == 0);

    /* Missing 2H1OR_SECONDARY SOR from RM on 2Heads1OR rejects cleanly (-ENODEV) without modeset */
    mock_omit_sec_sor = true;
    pb_log_n = 0;
    c1.mode.pixel_clock_khz = 2331750U; c1.mode.vtotal = 2429U; c1.fb_format = 10U;
    assert(kms_commit_head(&dev, &c1) == -ENODEV);
    assert(!dev.heads[1].hw_active);
    assert(!has_pb_method(-1, hb2 + NVDISP_HEAD_SET_RG_MERGE, NVDISP_RG_MERGE_MODE_SETUP));
    mock_omit_sec_sor = false;
    return 0;
}
""",
        ])
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "sim_2h1or_test"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", bin_path],
                input=prog,
                text=True,
                check=True,
            )
            subprocess.run([bin_path], check=True)

    def test_single_head_dp_mode_switch_detaches_before_link_training(self):
        ms = MODESET_SOURCE.read_text()
        defines = "\n".join(
            line for line in ms.splitlines()
            if line.startswith("#define NVDISP_")
            or line.startswith("#define NV_RS_KMS_LUT_")
            or line.startswith("#define NV_RS_KMS_ILUT_")
            or line.startswith("#define NV_RS_KMS_OLUT_")
            or line.startswith("#define NV5070_CMD_GET_RG_STATUS")
            or line.startswith("#define NV0073_CMD_DFP_ASSIGN_SOR")
        )
        prog = "\n\n".join([
            SIM_2H1OR_HARNESS_TOP,
            defines,
            extract_function(ms, "static u32 kms_hw_remaining_sor_mask_proto("),
            extract_function(ms, "static u32 kms_hw_remaining_sor_mask(const struct nv_rs_kms_device *dev,\n\t\t\t\t     u32 exclude_api_head, u32 sor_idx)\n{"),
            extract_function(ms, "static inline void kms_warn_if_slow("),
            extract_function(ms, "static u32 kms_assign_sor_mode_gsp("),
            extract_function(ms, "static void kms_dp_clear_disconnected("),
            extract_function(ms, "static bool kms_dp_powerdown_link_gsp("),
            extract_function(ms, "static noinline bool kms_dp_set_sink_power_state_gsp("),
            extract_function(ms, "static u32 kms_max_single_head_pclk_khz("),
            extract_function(ms, "static bool kms_supports_2heads1or("),
            extract_function(ms, "static bool kms_mode_needs_2heads1or("),
            extract_function(ms, "static bool kms_mode_valid_2heads1or("),
            extract_function(ms, "static int kms_alloc_hw_heads_for_commit("),
            extract_function(ms, "static bool kms_wait_rg_scan_locked_gsp("),
            extract_function(ms, "static u32 nvdisp_cursor_ctrl_disabled("),
            extract_function(ms, "static void kms_hw_push_cursor_core("),
            extract_function(ms, "static bool kms_hw_cursor_imm_move("),
            extract_function(ms, "static inline u32 nvdisp_win_present_control("),
            extract_function(ms, "static void kms_hw_push_window_iso0("),
            extract_function(ms, "static inline bool nvdisp_fourcc_is_fp16("),
            extract_function(ms, "static inline bool kms_uses_fp16_pipe("),
            extract_function(ms, "static void kms_hw_push_core_update("),
            extract_function(ms, "static void kms_hw_push_win_update_fliplock("),
            extract_function(ms, "static void kms_hw_push_win_update("),
            extract_function(ms, "static bool kms_hw_attach_window_owner("),
            extract_function(ms, "static bool kms_hw_blank_window_sync("),
            extract_function(ms, "static noinline void kms_hw_push_vrr_core("),
            extract_function(ms, "static inline u32 kms_hw_head_set_control_2h1or("),
            extract_function(ms, "static noinline void kms_hw_push_vrr_core_section("),
            extract_function(ms, "static void kms_head_lut_c9_addr("),
            extract_function(ms, "static noinline void kms_hw_push_olut_core("),
            extract_function(ms, "static noinline void kms_hw_push_win_color("),
            extract_function(ms, "static noinline int kms_hw_apply_vrr_transition("),
            extract_function(ms, "static void kms_hw_push_detach_sors_core("),
            extract_function(ms, "static inline bool kms_head_has_olut("),
            extract_function(ms, "static void kms_hw_push_detach_hw_head_core("),
            extract_function(ms, "static bool kms_hw_wait_detach_core_armed("),
            extract_function(ms, "static bool kms_head_needs_quiesce(const struct nv_rs_kms_head_state *hs)\n{"),
            extract_function(ms, "static bool kms_hw_detach_head_core(struct nv_rs_kms_device *dev, u32 head)\n{"),
            extract_function(ms, "static int kms_hw_disable_head_commit("),
            extract_function(ms, "static void kms_hw_push_dsc_core("),
            extract_function(ms, "static bool kms_hw_quiesce_heads_for_enable("),
            extract_function(ms, "static bool kms_head_commit_wants_10bpc("),
            extract_function(ms, "static u32 kms_head_ctrl_or_val("),
            extract_function(ms, "static void kms_head_update_hdr_colorspace("),
            extract_block(ms, "struct kms_head_section_cfg {", "\n};"),
            extract_function(ms, "static noinline void kms_hw_push_head_section_core("),
            extract_function(ms, "static int kms_hw_commit_head("),
            extract_function(ms, "static int kms_commit_head("),
            r"""
static int find_ev(enum sim_event_kind kind, u32 start_idx) {
    for (u32 i = start_idx; i < ev_log_n; i++) {
        if (ev_log[i].kind == kind)
            return (int)i;
    }
    return -1;
}

int main(void) {
    struct nv_rs_kms_device dev;
    struct nv_rs_kms_memory default_lut = { .handle_id = 1ULL, .rm_ctxdma_handle = 0x101U };
    struct nv_rs_kms_memory fb_mem = { .handle_id = 2ULL, .rm_ctxdma_handle = 0x202U };
    static u8 dummy_lut[0x5000];
    struct nv_rs_kms_head_commit c = {0};
    u32 ready = 2U;

    memset(&dev, 0, sizeof(dev));
    dev.h_client = 0xc1d00001U;
    dev.num_heads = 4U;
    dev.rm_disp_ready = true;
    dev.hw_channels_ready = true;
    dev.has_physical_connectors = true;
    dev.connector_probe_ok = true;
    dev.caps.display_present = 1U;
    dev.caps.max_heads = 4U;
    dev.caps.max_sors = 4U;
    dev.caps.core_channel_class = 0xc77dU;
    dev.caps.window_channel_class = 0xc67eU;
    dev.caps.cursor_channel_class = 0xc67aU;
    dev.caps.max_single_head_pclk_khz = 1340000U;
    dev.disp_bar0 = fake_bar0;
    dev.core_pb.cpu_va = core_pb_buf;
    dev.default_lut = &default_lut;
    for (int i = 0; i < 4; i++) {
        dev.heads[i].dev = &dev;
        dev.heads[i].head = (u32)i;
        dev.heads[i].hw_primary = (u8)i;
        dev.heads[i].hw_secondary = 0xffU;
        dev.heads[i].hw_secondary_sor = 0xffU;
        dev.heads[i].lut_buf.cpu_va = dummy_lut;
        dev.heads[i].lut_ctxdma = 0x400U + (u32)i;
        dev.heads[i].lut_ready = true;
        dev.win_pb[i].cpu_va = win_pb_buf[i];
        dev.win_ready[i] = true;
        dev.cursor_ready[i] = true;
        dev.hw_vblank_api_head[i] = (s8)i;
        memcpy(fake_bar0 + 0x58000U + (u32)i * NV_UDISP_CHANNEL_STRIDE + 0x008U, &ready, 4);
    }

    /* 1. Initial single-head DP modeset: 2560x1440@144 */
    c.head = 0U; c.enable = 1U; c.dpy_id = 0x100U; c.connector_type = NV_RS_KMS_CONN_DP;
    c.mode.pixel_clock_khz = 592000U; c.mode.hdisplay = 2560U; c.mode.hsync_start = 2608U;
    c.mode.hsync_end = 2640U; c.mode.htotal = 2720U;
    c.mode.vdisplay = 1440U; c.mode.vsync_start = 1443U; c.mode.vsync_end = 1448U; c.mode.vtotal = 1481U;
    c.primary_mem = &fb_mem; c.fb_width = 2560U; c.fb_height = 1440U; c.fb_pitch = 10240U;
    assert(kms_commit_head(&dev, &c) == 0);
    assert(dev.heads[0].hw_active && !dev.heads[0].hw_2heads1or && dev.heads[0].hw_primary == 0U);

    /* 2. Single-head DP mode switch 1440p@144 -> 1080p@60 on SAME monitor:
     * MUST detach active head via Core BEFORE DP powerdownLink & link training, with NO D3! */
    ev_log_n = 0U; pb_log_n = 0U; dp_set_power_d3_calls = 0U;
    c.mode.pixel_clock_khz = 148500U; c.mode.hdisplay = 1920U; c.mode.hsync_start = 2008U;
    c.mode.hsync_end = 2052U; c.mode.htotal = 2200U;
    c.mode.vdisplay = 1080U; c.mode.vsync_start = 1084U; c.mode.vsync_end = 1089U; c.mode.vtotal = 1125U;
    c.fb_width = 1920U; c.fb_height = 1080U; c.fb_pitch = 7680U;
    assert(kms_commit_head(&dev, &c) == 0);
    {
        int i_detach = find_ev(EV_CORE_DETACH_KICKOFF, 0U);
        int i_pd = find_ev(EV_DP_POWERDOWN_LINK, 0U);
        int i_train = find_ev(EV_DP_TRAIN_LINK, 0U);
        int i_enable = find_ev(EV_CORE_ENABLE_KICKOFF, 0U);
        assert(i_detach >= 0 && i_pd > i_detach && i_train > i_pd && i_enable > i_train);
        assert(dp_set_power_d3_calls == 0U);
    }

    /* 3. Single-head DP mode switch 1080p@60 -> 1440p@144 on SAME monitor:
     * MUST also detach active head BEFORE DP powerdownLink & link training, with NO D3! */
    ev_log_n = 0U; pb_log_n = 0U; dp_set_power_d3_calls = 0U;
    c.mode.pixel_clock_khz = 592000U; c.mode.hdisplay = 2560U; c.mode.hsync_start = 2608U;
    c.mode.hsync_end = 2640U; c.mode.htotal = 2720U;
    c.mode.vdisplay = 1440U; c.mode.vsync_start = 1443U; c.mode.vsync_end = 1448U; c.mode.vtotal = 1481U;
    c.fb_width = 2560U; c.fb_height = 1440U; c.fb_pitch = 10240U;
    assert(kms_commit_head(&dev, &c) == 0);
    {
        int i_detach = find_ev(EV_CORE_DETACH_KICKOFF, 0U);
        int i_pd = find_ev(EV_DP_POWERDOWN_LINK, 0U);
        int i_train = find_ev(EV_DP_TRAIN_LINK, 0U);
        int i_enable = find_ev(EV_CORE_ENABLE_KICKOFF, 0U);
        assert(i_detach >= 0 && i_pd > i_detach && i_train > i_pd && i_enable > i_train);
        assert(dp_set_power_d3_calls == 0U);
    }

    /* 4. Switching away to a DIFFERENT DP monitor (0x100 -> 0x200):
     * MUST detach, send D3 to 0x100 BEFORE powerdownLink (non-DSC), then train 0x200! */
    ev_log_n = 0U; pb_log_n = 0U; dp_set_power_d3_calls = 0U;
    c.dpy_id = 0x200U;
    assert(kms_commit_head(&dev, &c) == 0);
    {
        int i_detach = find_ev(EV_CORE_DETACH_KICKOFF, 0U);
        int i_d3 = find_ev(EV_DP_SET_POWER_D3, 0U);
        int i_pd = find_ev(EV_DP_POWERDOWN_LINK, 0U);
        int i_train = find_ev(EV_DP_TRAIN_LINK, 0U);
        assert(i_detach >= 0 && i_d3 > i_detach && i_pd > i_d3 && i_train > i_pd);
        assert(dp_set_power_d3_calls == 1U && ev_log[i_d3].arg == 0x100U);
        assert(ev_log[i_train].arg == 0x200U);
    }
    return 0;
}
""",
        ])
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "dp_single_head_switch_test"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", bin_path],
                input=prog,
                text=True,
                check=True,
            )
            subprocess.run([bin_path], check=True)


if __name__ == "__main__":
    unittest.main()
