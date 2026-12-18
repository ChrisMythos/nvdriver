"""Record C57D/C67D/C77D core usage and cursor method payloads without a display device."""

import ctypes
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"

MOCK = r"""
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
typedef uint8_t u8;
typedef int8_t s8;
typedef uint32_t u32;
typedef uint64_t u64;
#define __iomem
#define noinline
#define jiffies 0UL
#define jiffies_to_msecs(x) (0U)
#define pr_warn(...) ((void)0)
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define NV_RS_KMS_MAX_HEADS 4
struct nv_rs_modeset_dma_buf { void *cpu_va; };
struct nv_rs_kms_head_state {
    u32 hw_dpy_id;
    u32 hw_sor;
    u32 hw_secondary_sor;
    u32 hw_sor_proto;
    bool hw_active;
    bool hw_2heads1or;
    u8   hw_primary;
    u8   hw_secondary;
    bool hw_scanout_armed;
    bool hw_win_owned;
    bool hw_win_blanked;
    bool hw_ilut_armed;
    bool hw_ilut_dirty;
    bool hw_win_latch_pending;
    bool hw_sor_claimed;
    bool crc_notifier_ready;
    bool hw_crc_disarm_pending;
    bool hw_vrr_enabled;
    bool hw_vrr_dirty;
    bool hw_vrr_lockout4;
    bool lut_ready;
};
struct nv_rs_kms_device {
    struct { u32 core_channel_class; u32 max_sors; } caps;
    bool hw_channels_ready;
    void *disp_bar0;
    struct nv_rs_modeset_dma_buf core_pb;
    struct nv_rs_modeset_dma_buf win_pb[NV_RS_KMS_MAX_HEADS];
    u32 core_put;
    u32 win_put[NV_RS_KMS_MAX_HEADS];
    bool win_ready[NV_RS_KMS_MAX_HEADS];
    bool hw_win_owned[NV_RS_KMS_MAX_HEADS];
    bool hw_win_ilut_armed[NV_RS_KMS_MAX_HEADS];
    s8   hw_vblank_api_head[NV_RS_KMS_MAX_HEADS];
    u32 detached_heads_since_reclaim;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
};
static void kms_vrr_clear_elv_block_gsp(struct nv_rs_kms_device *d, u32 id);
static void kms_hw_push_vrr_core(struct nv_rs_kms_device *d, u32 hb, bool en, unsigned short hz);
static inline u32 readl(const void *p) { (void)p; return 0U; }
static inline bool kms_hw_blank_window_sync(struct nv_rs_kms_device *d, u32 h, void __iomem *wc, bool cb) {
    (void)d; (void)h; (void)wc; (void)cb; return true;
}
#define pr_warn_ratelimited(...) ((void)0)
static inline bool nvdisp_core_is_c9_plus(const struct nv_rs_kms_device *dev) {
    return dev->caps.core_channel_class >= 0xc97dU;
}
struct memory { bool is_vidmem; u64 vram_offset; u32 rm_ctxdma_handle; };
struct nv_rs_kms_head_commit { struct memory *cursor_mem; u32 cursor_w; u32 dpy_id; };
static u32 payload[0x3000 / 4];
static u32 written[0x3000 / 4];
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 method, u32 word) {
    (void)pb; (void)put;
    assert((method & 3U) == 0U);
    if ((method / 4) < (sizeof(payload) / sizeof(payload[0]))) {
        payload[method / 4] = word;
        written[method / 4] = 1U;
    }
}
static bool nvdisp_pb_make_room(void *ctrl, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 bytes) {
    (void)ctrl; (void)pb; (void)put; (void)bytes;
    return true;
}
static void kms_audio_disable_head(struct nv_rs_kms_device *dev, struct nv_rs_kms_head_state *hs, bool pre) {
    (void)dev; (void)hs; (void)pre;
}
static void kms_vrr_clear_elv_block_gsp(struct nv_rs_kms_device *d, u32 id) { (void)d; (void)id; }
static void kms_hw_push_vrr_core(struct nv_rs_kms_device *d, u32 hb, bool en, unsigned short hz) { (void)d; (void)hb; (void)en; (void)hz; }
static void nvdisp_pb_kickoff(void *ctrl, u32 put) { (void)ctrl; (void)put; }
static bool nvdisp_pb_wait_idle(void *ctrl, u32 put) { (void)ctrl; (void)put; return true; }
static bool nvdisp_poll_armed_eq(void *a, u32 m, u32 e) { (void)a; (void)m; (void)e; return true; }
static void kms_hw_push_core_update(struct nv_rs_kms_device *d, u32 a, u32 b) { (void)d; (void)a; (void)b; }
"""


def function(source, prefix):
    start = source.index(prefix)
    return source[start:source.index("\n}", start) + 2]


class CoreBoundsTests(unittest.TestCase):
    def test_recorded_method_payloads(self):
        source = SOURCE.read_text()
        defines = "\n".join(line for line in source.splitlines() if line.startswith("#define NVDISP_") or line.startswith("#define NV_UDISP_CHANNEL_STRIDE"))
        cursor = function(source, "static void kms_hw_push_cursor_core(")
        section = function(source, "static noinline void kms_hw_push_head_section_core(")
        rem_sor_proto = function(source, "static u32 kms_hw_remaining_sor_mask_proto(")
        det_sors = function(source, "static void kms_hw_push_detach_sors_core(")
        has_olut = function(source, "static inline bool kms_head_has_olut(")
        det_hw = function(source, "static void kms_hw_push_detach_hw_head_core(")
        wait_det = function(source, "static bool kms_hw_wait_detach_core_armed(")
        detach = function(source, "static bool kms_hw_detach_head_core(struct nv_rs_kms_device *dev, u32 head)\n{")
        calls = re.findall(r"nvdisp_pb_push1\(.*?\);", section, re.S)
        selected = [call for call in calls if any(m in call for m in (
            "NVDISP_CORE_WIN_FMT_BOUNDS_OFF", "NVDISP_CORE_WIN_USAGE_BOUNDS_OFF",
            "NVDISP_HEAD_SET_USAGE_BOUNDS"))]
        self.assertEqual(len(selected), 3)
        bounds_block = "\n".join(selected)
        self.assertIn("NVDISP_HEAD_SET_CTRL_CURSOR", cursor)
        self.assertIn("kms_hw_push_cursor_core(", det_hw)
        wrapper = r"""
u32 run(unsigned int core, unsigned int width, unsigned int cursor_width, unsigned int method) {
    static u32 dummy_pb[16];
    static u32 dummy_bar0[16];
    struct nv_rs_kms_device device;
    struct nv_rs_kms_device *dev = &device;
    struct { bool is_c57d_plus; u32 head_w; } cfg_val = {core >= 0xc57dU, width}, *cfg = &cfg_val;
    struct memory mem = {true, 0x10000, 0x1234};
    struct nv_rs_kms_head_commit commit_val = {cursor_width ? &mem : 0, cursor_width, 1U};
    struct nv_rs_kms_head_commit *commit = &commit_val;
    u32 head = 0U, hbase = 0x2000U, win = 0U, sor = 0U, sor_proto = 0U;
    u32 ctrl_or = 0U, pclk_lo = 0U, pclk_hi = 0U;
    (void)sor; (void)sor_proto; (void)ctrl_or; (void)pclk_lo; (void)pclk_hi;
    memset(&device, 0, sizeof(device));
    device.caps.core_channel_class = core;
    device.hw_channels_ready = true;
    device.disp_bar0 = dummy_bar0;
    device.core_pb.cpu_va = dummy_pb;
    memset(payload, 0, sizeof(payload));
    memset(written, 0, sizeof(written));
    if (method == hbase + NVDISP_HEAD_SET_CTRL_CURSOR) {
        if (!kms_hw_detach_head_core(dev, head))
            return 0xdeadbeefU;
        if (!written[method / 4])
            return 0xdeadbeefU;
        return payload[method / 4];
    }
    if (method == 0) {
        kms_hw_push_cursor_core(dev, hbase, commit);
        method = hbase + NVDISP_HEAD_SET_CTRL_CURSOR;
        if (!written[method / 4])
            return 0xdeadbeefU;
        return payload[method / 4];
    }
    {
""" + bounds_block + r"""
    }
    if (!written[(NVDISP_CORE_WIN_SET_CTRL_BASE + NVDISP_CORE_WIN_FMT_BOUNDS_OFF) / 4] ||
        !written[(NVDISP_CORE_WIN_SET_CTRL_BASE + NVDISP_CORE_WIN_USAGE_BOUNDS_OFF) / 4] ||
        !written[(hbase + NVDISP_HEAD_SET_USAGE_BOUNDS) / 4])
        return 0xdeadbeefU;
    if (!written[method / 4])
        return 0xdeadbeefU;
    return payload[method / 4];
}
"""
        c9_plus = function(source, "static inline bool nvdisp_core_is_c9_plus(")
        disabled = "static u32 nvdisp_cursor_ctrl_disabled("
        program = "\n".join((MOCK, defines,
                             function(source, "static u32 nvdisp_cursor_size_code("),
                             function(source, disabled) if disabled in source else "",
                             cursor, rem_sor_proto, det_sors, has_olut, det_hw, wait_det,
                             detach, wrapper))
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "record.so"
            subprocess.run(["cc", "-shared", "-fPIC", "-Wall", "-Werror", "-x", "c",
                            "-", "-o", lib], input=program, text=True, check=True)
            run = ctypes.CDLL(str(lib)).run
            run.argtypes = [ctypes.c_uint32] * 4
            run.restype = ctypes.c_uint32
            for core in (0xc57d, 0xc67d, 0xc77d):
                for width in (640, 1920, 3840, 16384):
                    for method, expected in [(0x1004, 0x0e), (0x1010, 0x10110000 | (width + 22)),
                                             (0x2030, 0x1014), (0x209c, 0xcf), (0, 0xcf)]:
                        with self.subTest(core=hex(core), width=width, method=method):
                            self.assertEqual(run(core, width, 0, method), expected)
                for size, index in [(32, 0), (64, 1), (128, 2), (256, 3)]:
                    with self.subTest(core=hex(core), size=size):
                        self.assertEqual(run(core, 1920, size, 0), 0x800000cf | (index << 8))
            for method, expected in [(0x1004, 0x3ffff), (0x1010, 0x120000),
                                     (0x2030, 4), (0x209c, 0), (0, 0)]:
                self.assertEqual(run(0xc37d, 1920, 0, method), expected)

    def test_c37d_full_modeset_commit_emits_bounds(self):
        """PRRT_kwDOV-kH5s7E06PR: run the full production kms_hw_commit_head() path
        for a valid C37D modeset and verify all three bounds methods are emitted."""
        source = SOURCE.read_text()
        defines = "\n".join(
            line for line in source.splitlines()
            if line.startswith("#define NVDISP_")
            or line.startswith("#define NV_UDISP_CHANNEL_STRIDE")
        )
        c9_plus_fn = function(source, "static inline bool nvdisp_core_is_c9_plus(")
        iso0_fn = function(source, "static void kms_hw_push_window_iso0(")
        hw_vblank_fn = function(source, "static u64 kms_head_hw_vblank_seq(")
        kick_fn = function(source, "static void kms_hw_push_core_update(")
        head_ctrl_2h_fn = function(source, "static inline u32 kms_hw_head_set_control_2h1or(")
        vrr_sec_fn = function(source, "static noinline void kms_hw_push_vrr_core_section(")
        sec_cfg_def = function(source, "struct kms_head_section_cfg {") + ";"
        sec_fn = function(source, "static noinline void kms_hw_push_head_section_core(")
        commit_fn = function(source, "static int kms_hw_commit_head(")
        program = f"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef int8_t s8;
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;
typedef int64_t s64;
typedef struct {{ int64_t counter; }} atomic64_t;
static inline int64_t atomic64_read(const atomic64_t *v) {{ return v->counter; }}
static inline u64 nv_rs_modeset_hw_vblank_seq(u32 gpu_id, u32 head) {{ (void)gpu_id; (void)head; return 0ULL; }}
#define __iomem
#define noinline
#define jiffies 0UL
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_RS_KMS_CONN_DP 1U
#define NV_RS_KMS_CONN_HDMI 2U
#define NV_RS_KMS_CONN_EDP 3U
#define NV_RS_KMS_ELD_MAX_BYTES 96U
#define min_t(type, a, b) ((type)(a) < (type)(b) ? (type)(a) : (type)(b))
#define max_t(type, a, b) ((type)(a) > (type)(b) ? (type)(a) : (type)(b))
#define pr_warn(...) ((void)0)
#define pr_warn_ratelimited(...) ((void)0)
static inline u64 div_u64(u64 a, u32 b) {{ return a / b; }}
static inline u32 nv_rs_drm_vrr_display_rate_word(u8 en, u16 hz) {{ (void)en; (void)hz; return 0U; }}
static inline void kms_warn_if_slow(const char *s, unsigned long st, u32 a, u32 b) {{ (void)s; (void)st; (void)a; (void)b; }}

{defines}

struct nv_rs_modeset_dma_buf {{ void *cpu_va; }};
struct nv_rs_kms_memory {{
    u64 handle_id; u8 is_vidmem; u8 block_linear;
    u64 vram_offset; u32 rm_ctxdma_handle;
}};
struct nv_rs_kms_mode_timings {{
    u32 pixel_clock_khz, hdisplay, hsync_start, hsync_end, htotal;
    u32 vdisplay, vsync_start, vsync_end, vtotal, flags;
}};
struct nv_rs_dp_dsc_plan {{ u8 dsc_enabled; u32 link_bw, lane_count; }};
struct nv_rs_dp_link_prep {{ u32 dummy; }};
struct nv_rs_kms_hdr_metadata {{ u8 enabled, eotf; u8 pad[42]; }};
struct nv_rs_kms_vrr_cleanup {{ bool vrr_pending; bool power_off_pending; u32 head; }};
struct nv_rs_kms_head_state {{
    bool hw_active, hw_2heads1or, hw_modeset_retry, hw_win_owned, hw_win_blanked, hw_disable_pending;
    bool hw_detach_pending, hw_detach_power_off_pending, hw_switch_pending, hw_disable_cleanup_pending, hw_dsc_enabled;
    bool hw_scanout_armed, hw_sor_claimed;
    bool hw_ilut_armed, hw_ilut_dirty, hw_crc_disarm_pending, hw_win_latch_pending, hw_cur_latch_pending;
    bool hw_vrr_enabled, hw_vrr_dirty, hw_vrr_lockout4, lut_ready, color_programmed, hw_win_color_dirty, color_degamma_en;
    bool hw_audio_active, hw_audio_failed, crc_notifier_ready, hdr_sdr_transitioning;
    u8 hw_primary, hw_secondary, hw_bpc, hw_colorspace, hw_dp_link_bw, hw_dp_lanes;
    u16 hw_vrr_min_hz;
    int vblank_irq_slot;
    atomic64_t hw_vblank_seq;
    u32 hw_dpy_id, hw_sor, hw_secondary_sor, hw_sor_proto, hw_pending_cleanup_dpy_mask, lut_ctxdma;
    u32 hw_conn_type;
    u32 hw_audio_cleanup_mask, hw_audio_dpy_id, hw_audio_cleanup_dpy_id;
    u8 hw_audio_eld[NV_RS_KMS_ELD_MAX_BYTES], hw_audio_eld_len, hw_audio_max_freq;
    u32 hw_cursor_w, hw_fb_format;
    u32 hw_latch_win_ctx, hw_latch_win_off, hw_latch_win_hi, hw_latch_win_lo, hw_latch_cur_ctx;
    u64 hw_cursor_handle_id, flip_seq;
    struct nv_rs_kms_mode_timings hw_mode;
    struct nv_rs_kms_hdr_metadata hw_hdr;
    struct nv_rs_dp_dsc_plan hw_dsc_plan, pending_dsc_plan;
    struct nv_rs_dp_link_prep pending_dp_prep;
}};
struct nv_rs_kms_device {{
    u32 gpu_id, dp_link_bad_mask;
    bool rm_open, rm_disp_ready, connector_probe_ok, has_physical_connectors, hw_channels_ready;
    bool hw_teardown_unconfirmed, hw_quiescing, pci_removed;
    struct {{ u32 core_channel_class, window_channel_class, cursor_channel_class, max_sors, max_heads, max_single_head_pclk_khz; }} caps;
    void __iomem *disp_bar0;
    struct nv_rs_modeset_dma_buf core_pb, win_pb[NV_RS_KMS_MAX_HEADS];
    u32 core_put, win_put[NV_RS_KMS_MAX_HEADS];
    bool win_ready[NV_RS_KMS_MAX_HEADS], cursor_ready[NV_RS_KMS_MAX_HEADS];
    bool hw_win_owned[NV_RS_KMS_MAX_HEADS], hw_win_ilut_armed[NV_RS_KMS_MAX_HEADS];
    s8 hw_vblank_api_head[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_kms_memory *default_lut;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
}};
struct nv_rs_kms_head_commit {{
    u32 head, dpy_id, connector_type, sor_index;
    u8 enable, keep_power, tearing, vrr_enabled, vrr_capable, primary_submitted, cursor_submitted;
    u8 max_bpc, colorspace, hdr_changed, colorspace_changed;
    u16 vrr_min_hz;
    struct nv_rs_kms_mode_timings mode;
    struct nv_rs_kms_hdr_metadata hdr;
    struct nv_rs_kms_memory *primary_mem, *cursor_mem;
    u32 fb_width, fb_height, fb_pitch, fb_format, fb_offset;
    u64 fb_modifier, primary_dma_addr, hw_vblank_seq;
    s32 cursor_x, cursor_y;
    u32 cursor_w, cursor_h;
    u8 audio_eld[NV_RS_KMS_ELD_MAX_BYTES], audio_eld_len, audio_max_freq;
}};

static bool readonly_probe = false;
static u32 core_pb_tag = 0U, win_pb_tag = 1U;
static u8 mock_bar0[0x70000];
static u32 core_payload[0x3000 / 4];
static u32 core_written_put[0x3000 / 4];
static u32 core_update_put = 0U;

static bool nvdisp_pb_has_room(void __iomem *c, u32 put, u32 n, bool *wrap) {{
    (void)c; (void)put; (void)n; if (wrap) *wrap = false; return true;
}}
static bool nvdisp_pb_make_room(void __iomem *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 n) {{
    (void)c; (void)pb; (void)put; (void)n; return true;
}}
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 m, u32 d) {{
    assert((m & 3U) == 0U);
    *put += 8U;
    if (pb->cpu_va == &core_pb_tag) {{
        if ((m / 4U) < (sizeof(core_payload) / sizeof(core_payload[0]))) {{
            core_payload[m / 4U] = d;
            core_written_put[m / 4U] = *put;
        }}
        if (m == NVDISP_CORE_UPDATE)
            core_update_put = *put;
    }}
}}
static void nvdisp_pb_kickoff(void __iomem *c, u32 put) {{ (void)c; (void)put; }}
static bool nvdisp_pb_wait_idle(void __iomem *c, u32 put) {{ (void)c; (void)put; return true; }}
static void nvdisp_pb_apply_wrap(void __iomem *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, bool w) {{ (void)c; (void)pb; (void)put; (void)w; }}
static bool kms_wait_rg_scan_locked_gsp(struct nv_rs_kms_device *d, u32 h) {{ (void)d; (void)h; return true; }}
static u32 kms_hw_remaining_sor_mask(const struct nv_rs_kms_device *d, u32 e, u32 s) {{ (void)d; (void)e; (void)s; return 0U; }}
static void kms_hw_push_detach_hw_head_core(struct nv_rs_kms_device *d, u32 hb, bool v, bool o, bool t, bool c, const struct nv_rs_kms_head_commit *ec) {{ (void)d; (void)hb; (void)v; (void)o; (void)t; (void)c; (void)ec; }}
static void kms_hw_push_detach_sors_core(struct nv_rs_kms_device *d, u32 e, u32 s1, u32 s2, u32 p, bool w2h, u32 ms) {{ (void)d; (void)e; (void)s1; (void)s2; (void)p; (void)w2h; (void)ms; }}
static bool nvdisp_poll_armed_eq(void __iomem *a, u32 m, u32 e) {{ (void)a;(void)m;(void)e; return true; }}
static inline u32 nvdisp_win_present_control(u8 t) {{ (void)t; return 0x00000101U; }}
static void kms_hw_push_win_update_fliplock(struct nv_rs_kms_device *d, u32 w, u32 pctl, u32 flags, u32 pin) {{
    (void)d; (void)w; (void)pctl; (void)flags; (void)pin;
}}
static __attribute__((unused)) void kms_hw_push_win_update(struct nv_rs_kms_device *d, u32 w, u32 pctl, u32 flags) {{ (void)d;(void)w;(void)pctl;(void)flags; }}
static bool kms_uses_fp16_pipe(const struct nv_rs_kms_device *d) {{ (void)d; return false; }}
static bool nvdisp_fourcc_is_fp16(u32 f) {{ (void)f; return false; }}
static bool kms_hw_attach_window_owner(struct nv_rs_kms_device *d, u32 h, void __iomem *cc) {{ (void)d;(void)h;(void)cc; return true; }}
static int kms_hw_disable_head(struct nv_rs_kms_device *d, u32 h, u32 hb, void __iomem *cc, void __iomem *wc) {{ (void)d;(void)h;(void)hb;(void)cc;(void)wc; return 0; }}
static int kms_hw_disable_head_commit(struct nv_rs_kms_device *d, u32 h, u32 hb, void __iomem *cc, void __iomem *wc, bool kp, bool *os, bool *osa, bool *osca) {{ (void)d;(void)h;(void)hb;(void)cc;(void)wc;(void)kp;(void)os;(void)osa;(void)osca; return 0; }}
static bool kms_hw_quiesce_heads_for_enable(struct nv_rs_kms_device *d, u32 h, u32 dpy) {{ (void)d;(void)h;(void)dpy; return true; }}
static bool kms_hw_blank_window_sync(struct nv_rs_kms_device *d, u32 h, void __iomem *wc, bool w) {{ (void)d;(void)h;(void)wc;(void)w; return true; }}
static bool kms_hw_disarm_crc_sync(struct nv_rs_kms_device *d, u32 h, u32 hb, void __iomem *cc) {{ (void)d;(void)h;(void)hb;(void)cc; return true; }}
static void kms_audio_disable_head(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, bool p) {{ (void)d;(void)hs;(void)p; }}
static void kms_audio_enable_head(struct nv_rs_kms_device *d, u32 h, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) {{ (void)d;(void)h;(void)hs;(void)c; }}
static void kms_audio_sync_live_head(struct nv_rs_kms_device *d, u32 h, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) {{ (void)d;(void)h;(void)hs;(void)c; }}
static int kms_validate_mode_locked(struct nv_rs_kms_device *d, u32 dpy, u32 ct, u32 sor, const struct nv_rs_kms_mode_timings *m, u32 fmt) {{ (void)d;(void)dpy;(void)ct;(void)sor;(void)m;(void)fmt; return 0; }}
static bool kms_mode_needs_2heads1or(const void *caps, const struct nv_rs_kms_mode_timings *m) {{ (void)caps; (void)m; return false; }}
static bool kms_mode_valid_2heads1or(const void *caps, const struct nv_rs_kms_mode_timings *m) {{ (void)caps; (void)m; return false; }}
static int kms_alloc_hw_heads_for_commit(const struct nv_rs_kms_device *d, u32 api, bool w2h, u32 *op, u32 *os) {{ (void)d; (void)w2h; *op = api; *os = 0xffU; return 0; }}
static __attribute__((unused)) bool nvdisp_fourcc_is_10bpc(u32 f) {{ (void)f; return false; }}
static bool kms_head_commit_wants_10bpc(const struct nv_rs_kms_head_commit *c) {{ (void)c; return false; }}
static u32 kms_head_ctrl_or_val(const struct nv_rs_kms_device *d, const struct nv_rs_kms_mode_timings *m, u32 ct, u8 cs, bool b10) {{ (void)d;(void)m;(void)ct;(void)cs;(void)b10; return 1U; }}
static void kms_head_update_hdr_colorspace(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) {{ (void)d;(void)hs;(void)c; }}
static void kms_apply_head_color_and_hdr_gsp(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, bool f) {{ (void)d;(void)hs;(void)f; }}
static u32 nvdisp_fourcc_to_hw_fmt(u32 c, u32 f) {{ (void)c;(void)f; return 0xcfU; }}
static u32 kms_assign_sor_mode_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 fb, bool w2h, u32 excl, u32 *os2, bool *conf) {{ (void)d;(void)dpy;(void)w2h;(void)excl; if (os2) *os2 = 0xffU; if (conf) *conf = true; return fb; }}
static __attribute__((unused)) u32 kms_assign_sor_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 fb, bool *conf) {{ (void)d;(void)dpy; if (conf) *conf = true; return fb; }}
static u32 kms_query_or_protocol_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 ct, u64 hz) {{ (void)d;(void)dpy;(void)ct;(void)hz; return 1U; }}
static bool kms_dp_set_sink_power_state_gsp(struct nv_rs_kms_device *d, u32 dpy, bool d0) {{ (void)d;(void)dpy;(void)d0; return true; }}
static bool kms_dp_powerdown_link_gsp(struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; return true; }}
static bool kms_dp_prepare_link_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 sor, const struct nv_rs_kms_mode_timings *m, u64 hz, bool b10, bool w2h, struct nv_rs_dp_link_prep *p, struct nv_rs_dp_dsc_plan *plan) {{ (void)d;(void)dpy;(void)sor;(void)m;(void)hz;(void)b10;(void)w2h;(void)p;(void)plan; return true; }}
static bool kms_train_dp_link_prepared_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 sor, u32 h, u32 pr, const struct nv_rs_kms_mode_timings *m, u64 hz, bool b10, bool prev, bool w2h, const struct nv_rs_dp_link_prep *p, struct nv_rs_dp_dsc_plan *plan) {{ (void)d;(void)dpy;(void)sor;(void)h;(void)pr;(void)m;(void)hz;(void)b10;(void)prev;(void)w2h;(void)p;(void)plan; return true; }}
static bool kms_hw_quiesce_sor_heads(struct nv_rs_kms_device *d, u32 h, u32 s) {{ (void)d;(void)h;(void)s; return true; }}
static bool kms_sor_has_other_claimant(const struct nv_rs_kms_device *d, u32 h, u32 s, bool inc) {{ (void)d;(void)h;(void)s;(void)inc; return false; }}
static void kms_enable_hdmi_gsp(struct nv_rs_kms_device *d, u32 dpy, bool on) {{ (void)d;(void)dpy;(void)on; }}
static bool kms_train_hdmi_frl_gsp(struct nv_rs_kms_device *d, u32 dpy, u64 hz) {{ (void)d;(void)dpy;(void)hz; return true; }}
static void kms_hw_push_dsc_core(struct nv_rs_kms_device *d, u32 hb, const struct nv_rs_dp_dsc_plan *p) {{ (void)d;(void)hb;(void)p; }}
static void kms_hw_push_cursor_core(struct nv_rs_kms_device *d, u32 hb, const struct nv_rs_kms_head_commit *c) {{ (void)d;(void)hb;(void)c; }}
static bool kms_hw_cursor_imm_move(struct nv_rs_kms_device *d, u32 h, s32 x, s32 y, bool r) {{ (void)d;(void)h;(void)x;(void)y;(void)r; return true; }}
static int kms_set_monitor_power_gsp(struct nv_rs_kms_device *d, u32 dpy, bool on) {{ (void)d;(void)dpy;(void)on; return 0; }}
static inline bool kms_monitor_power_off_settled(int rc) {{ return rc == 0 || rc == -EOPNOTSUPP || rc == -EINVAL; }}
static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *d) {{ (void)d; return 0U; }}
static bool kms_dp_is_disconnected(const struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; return false; }}
static void kms_dp_clear_disconnected(struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; }}
static bool kms_dp_has_pending_power_off(const struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; return false; }}
static void kms_dp_clear_pending_power_off(struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; }}
static bool kms_dp_teardown_dsc_gsp(struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; return true; }}
static bool kms_dp_drain_head_pending_mask(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, u32 s) {{ (void)d;(void)hs;(void)s; return true; }}
static void kms_dp_record_rollback_cleanup(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, u32 dpy) {{ (void)d;(void)hs;(void)dpy; }}
static void kms_record_cur_latch_locked(const struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) {{ (void)d;(void)hs;(void)c; }}
#define KMS_VRR_STEP_ALL 3U
static int kms_vrr_drain_dpy_vrr_only(struct nv_rs_kms_device *d, u32 id) {{ (void)d;(void)id; return 0; }}
static bool kms_vrr_has_cleanup_slots_for_commit(struct nv_rs_kms_device *d, u32 o, bool no, u32 i, bool ni) {{ (void)d;(void)o;(void)no;(void)i;(void)ni; return true; }}
static void kms_vrr_clear_elv_block_gsp(struct nv_rs_kms_device *d, u32 id) {{ (void)d;(void)id; }}
static void kms_hw_push_vrr_core(struct nv_rs_kms_device *d, u32 hb, bool en, u16 hz) {{ (void)d;(void)hb;(void)en;(void)hz; }}
static bool kms_hw_detach_head_core(struct nv_rs_kms_device *d, u32 h) {{ (void)d;(void)h; return true; }}
static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *d, u32 s, u32 f, u32 fr) {{ (void)d;(void)s;(void)f;(void)fr; }}
static struct nv_rs_kms_vrr_cleanup *kms_vrr_find_pending_cleanup(struct nv_rs_kms_device *d, u32 id) {{ (void)d;(void)id; return NULL; }}
static u8 kms_vrr_teardown_rm_and_dp_steps(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, u8 w) {{ (void)d;(void)id;(void)p;(void)m;(void)w; return 0U; }}
static bool kms_vrr_record_pending_cleanup_steps(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, bool po, u32 h, u8 st) {{ (void)d;(void)id;(void)p;(void)m;(void)po;(void)h;(void)st; return true; }}
static bool kms_vrr_record_pending_cleanup(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, bool po, u32 h) {{ (void)d;(void)id;(void)p;(void)m;(void)po;(void)h; return true; }}
static bool kms_vrr_drain_slot(struct nv_rs_kms_device *d, struct nv_rs_kms_vrr_cleanup *s, bool a) {{ (void)d;(void)s;(void)a; return true; }}
static int kms_vrr_dpy_head_ownership(const struct nv_rs_kms_device *d, u32 id) {{ (void)d;(void)id; return 0; }}
static bool kms_vrr_record_pending_power_off(struct nv_rs_kms_device *d, u32 id, u32 h) {{ (void)d;(void)id;(void)h; return true; }}
static int kms_vrr_setup_rm_and_dp(struct nv_rs_kms_device *d, u32 id, u32 p, bool dr, bool wa, const struct nv_rs_kms_mode_timings *m, const struct nv_rs_kms_mode_timings *pm, u16 hz, u16 phz, bool *rb) {{ (void)d;(void)id;(void)p;(void)dr;(void)wa;(void)m;(void)pm;(void)hz;(void)phz; if (rb) *rb = false; return 0; }}
static bool kms_head_lut_backed(const struct nv_rs_kms_head_state *hs) {{ (void)hs; return false; }}
static void kms_hw_push_olut_core(struct nv_rs_kms_device *d, u32 hb, const struct nv_rs_kms_head_state *hs) {{ (void)d;(void)hb;(void)hs; }}
static void kms_hw_push_win_color(struct nv_rs_kms_device *d, u32 h, const struct nv_rs_kms_head_state *hs) {{ (void)d;(void)h;(void)hs; }}
static void kms_vrr_cancel_pending_power_off(struct nv_rs_kms_device *d, u32 id) {{ (void)d;(void)id; }}
static void kms_vrr_retry_head_power_off_only(struct nv_rs_kms_device *d, u32 h, u32 skip) {{ (void)d;(void)h;(void)skip; }}
static int kms_hw_apply_vrr_transition(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, u32 hb, const struct nv_rs_kms_head_commit *c, bool wv, bool cc, bool *os, bool *ot) {{ (void)d;(void)hs;(void)hb;(void)c;(void)wv;(void)cc;(void)os;(void)ot; return 0; }}

{c9_plus_fn}
{iso0_fn}
{hw_vblank_fn}
{kick_fn}
{head_ctrl_2h_fn}
{vrr_sec_fn}
{sec_cfg_def}
{sec_fn}
{commit_fn}

int main(void) {{
    struct nv_rs_kms_device dev;
    struct nv_rs_kms_head_commit c;
    struct nv_rs_kms_memory fb = {{ .handle_id = 1ULL, .is_vidmem = 1U, .vram_offset = 0x10000ULL, .rm_ctxdma_handle = 0xfeed0001U }};
    void __iomem *wait_ctrl = NULL;
    u32 wait_put = 0U;

    memset(&dev, 0, sizeof(dev));
    memset(&c, 0, sizeof(c));
    dev.has_physical_connectors = true;
    dev.hw_channels_ready = true;
    dev.caps.core_channel_class = 0xc37dU;
    dev.caps.window_channel_class = 0xc37eU;
    dev.caps.max_sors = 4U;
    dev.disp_bar0 = (void __iomem *)mock_bar0;
    dev.core_pb.cpu_va = &core_pb_tag;
    dev.win_pb[0].cpu_va = &win_pb_tag;
    dev.win_ready[0] = true;

    c.head = 0U; c.enable = 1U; c.dpy_id = 0x1000U; c.connector_type = NV_RS_KMS_CONN_HDMI;
    c.sor_index = 0U; c.fb_format = 8U;
    c.mode.pixel_clock_khz = 148500U;
    c.mode.hdisplay = 1920U; c.mode.hsync_start = 2008U; c.mode.hsync_end = 2052U; c.mode.htotal = 2200U;
    c.mode.vdisplay = 1080U; c.mode.vsync_start = 1084U; c.mode.vsync_end = 1089U; c.mode.vtotal = 1125U;
    c.primary_mem = &fb; c.fb_width = 1920U; c.fb_height = 1080U; c.fb_pitch = 1920U * 4U;

    assert(kms_hw_commit_head(&dev, &c, NULL, NULL, NULL, &wait_ctrl, &wait_put) == 0);
    assert(core_update_put > 0U);
    assert(core_written_put[0x1004U / 4U] > 0U && core_written_put[0x1004U / 4U] < core_update_put);
    assert(core_written_put[0x1010U / 4U] > 0U && core_written_put[0x1010U / 4U] < core_update_put);
    assert(core_written_put[0x2030U / 4U] > 0U && core_written_put[0x2030U / 4U] < core_update_put);
    assert(core_payload[0x1004U / 4U] == 0x3ffffU);
    assert(core_payload[0x1010U / 4U] == 0x120000U);
    assert(core_payload[0x2030U / 4U] == 4U);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "c37d_bounds_commit"
            subprocess.run(
                ["cc", "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-x", "c", "-", "-o", str(exe)],
                input=program,
                text=True,
                check=True,
            )
            subprocess.run([str(exe)], check=True)

    def test_full_commit_hblank_delay_writes(self):
        """Compile the full kms_hw_commit_head() and verify bounds, storage, and per-head HBLANK_DELAY writes."""
        source = SOURCE.read_text()
        defines = "\n".join(
            line for line in source.splitlines()
            if line.startswith("#define NVDISP_")
            or line.startswith("#define NV_UDISP_CHANNEL_STRIDE")
        )
        c9_plus_fn = function(source, "static inline bool nvdisp_core_is_c9_plus(")
        iso0_fn = function(source, "static void kms_hw_push_window_iso0(")
        hw_vblank_fn = function(source, "static u64 kms_head_hw_vblank_seq(")
        kick_fn = function(source, "static void kms_hw_push_core_update(")
        head_ctrl_2h_fn = function(source, "static inline u32 kms_hw_head_set_control_2h1or(")
        vrr_sec_fn = function(source, "static noinline void kms_hw_push_vrr_core_section(")
        sec_cfg_def = function(source, "struct kms_head_section_cfg {") + ";"
        sec_fn = function(source, "static noinline void kms_hw_push_head_section_core(")
        commit_fn = function(source, "static int kms_hw_commit_head(")

        harness = f"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
typedef int8_t s8;
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;
typedef int64_t s64;
typedef struct {{ int64_t counter; }} atomic64_t;
static inline int64_t atomic64_read(const atomic64_t *v) {{ return v->counter; }}
static inline u64 nv_rs_modeset_hw_vblank_seq(u32 gpu_id, u32 head) {{ (void)gpu_id; (void)head; return 0ULL; }}
#define __iomem
#define noinline
#define jiffies 0UL
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define pr_warn(...) ((void)0)
#define pr_warn_ratelimited pr_warn
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_RS_KMS_CONN_DP 1U
#define NV_RS_KMS_CONN_HDMI 2U
#define NV_RS_KMS_CONN_EDP 3U
#define NV_RS_KMS_ELD_MAX_BYTES 96U
#define min_t(type, a, b) ((type)(a) < (type)(b) ? (type)(a) : (type)(b))
#define max_t(type, a, b) ((type)(a) > (type)(b) ? (type)(a) : (type)(b))
{defines}
static inline u64 div_u64(u64 n, u32 d) {{ return n / d; }}
static inline u32 nv_rs_drm_vrr_display_rate_word(u8 en, u16 hz) {{ (void)en; (void)hz; return 0U; }}
static inline void kms_warn_if_slow(const char *s, unsigned long st, u32 a, u32 b) {{ (void)s; (void)st; (void)a; (void)b; }}

struct nv_rs_modeset_dma_buf {{ void *cpu_va; }};
struct nv_rs_kms_memory {{ u64 handle_id; u8 is_vidmem, block_linear; u64 vram_offset; u32 rm_ctxdma_handle; }};
struct nv_rs_kms_mode_timings {{
    u32 pixel_clock_khz, hdisplay, hsync_start, hsync_end, htotal;
    u32 vdisplay, vsync_start, vsync_end, vtotal, flags;
}};
struct nv_rs_dp_dsc_plan {{ u8 dsc_enabled; u32 link_bw, lane_count; }};
struct nv_rs_dp_link_prep {{ u32 dummy; }};
struct nv_rs_kms_hdr_metadata {{ u8 enabled, eotf; u8 pad[42]; }};
struct nv_rs_kms_vrr_cleanup {{ bool vrr_pending; bool power_off_pending; u32 head; }};
struct nv_rs_kms_head_state {{
    bool hw_active, hw_2heads1or, hw_modeset_retry, hw_win_owned, hw_win_blanked, hw_disable_pending;
    bool hw_detach_pending, hw_detach_power_off_pending, hw_switch_pending, hw_disable_cleanup_pending, hw_dsc_enabled;
    bool hw_scanout_armed, hw_sor_claimed;
    bool hw_ilut_armed, hw_ilut_dirty, hw_crc_disarm_pending, hw_win_latch_pending, hw_cur_latch_pending;
    bool hw_vrr_enabled, hw_vrr_dirty, hw_vrr_lockout4, lut_ready, color_programmed, hw_win_color_dirty, color_degamma_en;
    bool hw_audio_active, hw_audio_failed, crc_notifier_ready, hdr_sdr_transitioning;
    u8 hw_primary, hw_secondary, hw_bpc, hw_colorspace, hw_dp_link_bw, hw_dp_lanes;
    u16 hw_vrr_min_hz;
    int vblank_irq_slot;
    atomic64_t hw_vblank_seq;
    u32 hw_dpy_id, hw_sor, hw_secondary_sor, hw_sor_proto, hw_pending_cleanup_dpy_mask, lut_ctxdma;
    u32 hw_conn_type;
    u32 hw_audio_cleanup_mask, hw_audio_dpy_id, hw_audio_cleanup_dpy_id;
    u8 hw_audio_eld[NV_RS_KMS_ELD_MAX_BYTES], hw_audio_eld_len, hw_audio_max_freq;
    u32 hw_cursor_w, hw_fb_format;
    u32 hw_latch_win_ctx, hw_latch_win_off, hw_latch_win_hi, hw_latch_win_lo, hw_latch_cur_ctx;
    u64 hw_cursor_handle_id, flip_seq;
    struct nv_rs_kms_mode_timings hw_mode;
    struct nv_rs_kms_hdr_metadata hw_hdr;
    struct nv_rs_dp_dsc_plan hw_dsc_plan, pending_dsc_plan;
    struct nv_rs_dp_link_prep pending_dp_prep;
}};
struct nv_rs_kms_device {{
    u32 gpu_id, dp_link_bad_mask;
    bool rm_open, rm_disp_ready, connector_probe_ok, has_physical_connectors, hw_channels_ready;
    bool hw_teardown_unconfirmed, hw_quiescing, pci_removed;
    struct {{ u32 core_channel_class, window_channel_class, cursor_channel_class, max_sors, max_heads, max_single_head_pclk_khz; }} caps;
    void __iomem *disp_bar0;
    struct nv_rs_modeset_dma_buf core_pb, win_pb[NV_RS_KMS_MAX_HEADS];
    u32 core_put, win_put[NV_RS_KMS_MAX_HEADS];
    bool win_ready[NV_RS_KMS_MAX_HEADS], cursor_ready[NV_RS_KMS_MAX_HEADS];
    bool hw_win_owned[NV_RS_KMS_MAX_HEADS], hw_win_ilut_armed[NV_RS_KMS_MAX_HEADS];
    s8 hw_vblank_api_head[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_kms_memory *default_lut;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
}};
struct nv_rs_kms_head_commit {{
    u32 head, dpy_id, connector_type, sor_index;
    u8 enable, keep_power, tearing, vrr_enabled, vrr_capable, primary_submitted, cursor_submitted;
    u8 max_bpc, colorspace, hdr_changed, colorspace_changed;
    u16 vrr_min_hz;
    struct nv_rs_kms_mode_timings mode;
    struct nv_rs_kms_hdr_metadata hdr;
    struct nv_rs_kms_memory *primary_mem, *cursor_mem;
    u32 fb_width, fb_height, fb_pitch, fb_format, fb_offset;
    u64 fb_modifier, primary_dma_addr, hw_vblank_seq;
    s32 cursor_x, cursor_y;
    u32 cursor_w, cursor_h;
    u8 audio_eld[NV_RS_KMS_ELD_MAX_BYTES], audio_eld_len, audio_max_freq;
}};

static bool readonly_probe = false;
static u32 hblank_delay_writes[NV_RS_KMS_MAX_HEADS];
static u32 hblank_delay_payload[NV_RS_KMS_MAX_HEADS];
static u32 hblank_delay_put[NV_RS_KMS_MAX_HEADS];
static u32 hblank_delay_other_writes = 0U;
static u32 core_update_writes = 0U;
static u32 core_update_payload = 0xffffffffU;
static u32 core_update_put = 0U;
static u32 core_kicked_put = 0U;
static u32 kickoff_seq = 0U;
static u32 core_kickoff_seq = 0U;
static u32 core_update_first_kickoff_seq = 0U;
static u32 core_payload[0x5000 / 4];
static bool core_written[0x5000 / 4];
static u32 core_written_put[0x5000 / 4];
static u32 win_storage_writes = 0U;
static u32 win_storage_payload = 0xffffffffU;
static u32 win_storage_put = 0U;
static u32 win_update_writes = 0U;
static u32 win_update_payload = 0xffffffffU;
static u32 win_update_put = 0U;
static u32 win_kicked_put[NV_RS_KMS_MAX_HEADS];
static u32 win_kickoff_seq[NV_RS_KMS_MAX_HEADS];
static u32 win_update_first_kickoff_seq[NV_RS_KMS_MAX_HEADS];
static u32 active_head_stride = 0x400U;
static u32 core_pb_tag = 0U;
static u32 win_pb_tag = 1U;
static u8 mock_bar0[0x70000];

static bool nvdisp_pb_has_room(void __iomem *c, u32 put, u32 n, bool *wrap) {{
    (void)c; (void)put; (void)n; if (wrap) *wrap = false; return true;
}}
static bool nvdisp_pb_make_room(void __iomem *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 n) {{
    (void)c; (void)pb; (void)put; (void)n; return true;
}}
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 m, u32 d) {{
    *put += 8U;
    if (pb->cpu_va == &core_pb_tag) {{
        if ((m / 4U) < (sizeof(core_payload) / sizeof(core_payload[0]))) {{
            core_payload[m / 4U] = d;
            core_written[m / 4U] = true;
            core_written_put[m / 4U] = *put;
        }}
        if (m >= NVDISP_CORE_HEAD_BASE) {{
            u32 rel = m - NVDISP_CORE_HEAD_BASE;
            u32 h = rel / active_head_stride;
            u32 off = rel % active_head_stride;
            if (off == NVDISP_HEAD_SET_HBLANK_DELAY) {{
                if (h < NV_RS_KMS_MAX_HEADS) {{
                    hblank_delay_writes[h]++;
                    hblank_delay_payload[h] = d;
                    hblank_delay_put[h] = *put;
                }} else {{
                    hblank_delay_other_writes++;
                }}
            }}
        }}
        if (m == NVDISP_CORE_UPDATE) {{
            core_update_writes++;
            core_update_payload = d;
            core_update_put = *put;
        }}
    }} else if (pb->cpu_va == &win_pb_tag) {{
        if (m == NVDISP_WIN_SET_STORAGE) {{
            win_storage_writes++;
            win_storage_payload = d;
            win_storage_put = *put;
        }} else if (m == NVDISP_WIN_UPDATE) {{
            win_update_writes++;
            win_update_payload = d;
            win_update_put = *put;
        }}
    }}
}}
static void nvdisp_pb_kickoff(void __iomem *c, u32 put) {{
    uintptr_t off = (uintptr_t)c - (uintptr_t)mock_bar0;
    kickoff_seq++;
    if (off == 0U) {{
        core_kicked_put = put;
        core_kickoff_seq = kickoff_seq;
        if (core_update_put > 0U && put >= core_update_put && core_update_first_kickoff_seq == 0U)
            core_update_first_kickoff_seq = kickoff_seq;
    }} else if (off >= 0x10000U) {{
        u32 idx = (u32)((off - 0x10000U) / NV_UDISP_CHANNEL_STRIDE);
        assert(((off - 0x10000U) % NV_UDISP_CHANNEL_STRIDE) == 0U && idx < NV_RS_KMS_MAX_HEADS);
        win_kicked_put[idx] = put;
        win_kickoff_seq[idx] = kickoff_seq;
        if (win_update_put > 0U && put >= win_update_put && win_update_first_kickoff_seq[idx] == 0U)
            win_update_first_kickoff_seq[idx] = kickoff_seq;
    }}
}}
static bool nvdisp_pb_wait_idle(void __iomem *c, u32 put) {{ (void)c; (void)put; return true; }}
static void nvdisp_pb_apply_wrap(void __iomem *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, bool w) {{ (void)c; (void)pb; (void)put; (void)w; }}
static bool kms_wait_rg_scan_locked_gsp(struct nv_rs_kms_device *d, u32 h) {{ (void)d; (void)h; return true; }}
static u32 kms_hw_remaining_sor_mask(const struct nv_rs_kms_device *d, u32 e, u32 s) {{ (void)d; (void)e; (void)s; return 0U; }}
static void kms_hw_push_detach_hw_head_core(struct nv_rs_kms_device *d, u32 hb, bool v, bool o, bool t, bool c, const struct nv_rs_kms_head_commit *ec) {{ (void)d; (void)hb; (void)v; (void)o; (void)t; (void)c; (void)ec; }}
static void kms_hw_push_detach_sors_core(struct nv_rs_kms_device *d, u32 e, u32 s1, u32 s2, u32 p, bool w2h, u32 ms) {{ (void)d; (void)e; (void)s1; (void)s2; (void)p; (void)w2h; (void)ms; }}
static bool nvdisp_poll_armed_eq(void __iomem *a, u32 m, u32 e) {{ (void)a;(void)m;(void)e; return true; }}
static inline u32 nvdisp_win_present_control(u8 t) {{ (void)t; return NVDISP_WIN_PRESENT_MIN_INTERVAL_1; }}
static void kms_hw_push_win_update(struct nv_rs_kms_device *d, u32 head, u32 interlock_flags, u32 win_interlock_mask) {{
    nvdisp_pb_push1(&d->win_pb[head], &d->win_put[head], NVDISP_WIN_SET_INTERLOCK_FLAGS, interlock_flags);
    nvdisp_pb_push1(&d->win_pb[head], &d->win_put[head], NVDISP_WIN_SET_WIN_INTERLOCK_FLAGS, win_interlock_mask);
    nvdisp_pb_push1(&d->win_pb[head], &d->win_put[head], NVDISP_WIN_UPDATE, NVDISP_WIN_UPDATE_RELEASE_ELV_TRUE);
}}
static void kms_hw_push_win_update_fliplock(struct nv_rs_kms_device *d, u32 head, u32 interlock_flags, u32 win_interlock_mask, u32 pin) {{
    (void)pin;
    kms_hw_push_win_update(d, head, interlock_flags, win_interlock_mask);
}}
static bool kms_uses_fp16_pipe(const struct nv_rs_kms_device *d) {{ (void)d; return false; }}
static bool nvdisp_fourcc_is_fp16(u32 f) {{ (void)f; return false; }}
static bool kms_hw_attach_window_owner(struct nv_rs_kms_device *d, u32 h, void __iomem *cc) {{ (void)d;(void)h;(void)cc; return true; }}
static int kms_hw_disable_head(struct nv_rs_kms_device *d, u32 h, u32 hb, void __iomem *cc, void __iomem *wc) {{ (void)d;(void)h;(void)hb;(void)cc;(void)wc; return 0; }}
static int kms_hw_disable_head_commit(struct nv_rs_kms_device *d, u32 h, u32 hb, void __iomem *cc, void __iomem *wc, bool kp, bool *os, bool *osa, bool *osca) {{ (void)d;(void)h;(void)hb;(void)cc;(void)wc;(void)kp;(void)os;(void)osa;(void)osca; return 0; }}
static bool kms_hw_quiesce_heads_for_enable(struct nv_rs_kms_device *d, u32 h, u32 dpy) {{ (void)d;(void)h;(void)dpy; return true; }}
static bool kms_hw_blank_window_sync(struct nv_rs_kms_device *d, u32 h, void __iomem *wc, bool w) {{ (void)d;(void)h;(void)wc;(void)w; return true; }}
static bool kms_hw_disarm_crc_sync(struct nv_rs_kms_device *d, u32 h, u32 hb, void __iomem *cc) {{ (void)d;(void)h;(void)hb;(void)cc; return true; }}
static void kms_audio_disable_head(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, bool p) {{ (void)d;(void)hs;(void)p; }}
static void kms_audio_enable_head(struct nv_rs_kms_device *d, u32 h, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) {{ (void)d;(void)h;(void)hs;(void)c; }}
static void kms_audio_sync_live_head(struct nv_rs_kms_device *d, u32 h, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) {{ (void)d;(void)h;(void)hs;(void)c; }}
static int kms_validate_mode_locked(struct nv_rs_kms_device *d, u32 dpy, u32 ct, u32 sor, const struct nv_rs_kms_mode_timings *m, u32 fmt) {{ (void)d;(void)dpy;(void)ct;(void)sor;(void)m;(void)fmt; return 0; }}
static bool kms_mode_needs_2heads1or(const void *caps, const struct nv_rs_kms_mode_timings *m) {{ (void)caps; (void)m; return false; }}
static bool kms_mode_valid_2heads1or(const void *caps, const struct nv_rs_kms_mode_timings *m) {{ (void)caps; (void)m; return false; }}
static int kms_alloc_hw_heads_for_commit(const struct nv_rs_kms_device *d, u32 api, bool w2h, u32 *op, u32 *os) {{ (void)d; (void)w2h; *op = api; *os = 0xffU; return 0; }}
static __attribute__((unused)) bool nvdisp_fourcc_is_10bpc(u32 f) {{ (void)f; return false; }}
static bool kms_head_commit_wants_10bpc(const struct nv_rs_kms_head_commit *c) {{ (void)c; return false; }}
static u32 kms_head_ctrl_or_val(const struct nv_rs_kms_device *d, const struct nv_rs_kms_mode_timings *m, u32 ct, u8 cs, bool b10) {{ (void)d;(void)m;(void)ct;(void)cs;(void)b10; return 1U; }}
static void kms_head_update_hdr_colorspace(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) {{ (void)d;(void)hs;(void)c; }}
static void kms_apply_head_color_and_hdr_gsp(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, bool f) {{ (void)d;(void)hs;(void)f; }}
static u32 nvdisp_fourcc_to_hw_fmt(u32 c, u32 f) {{ (void)c;(void)f; return 0xcfU; }}
static u32 kms_assign_sor_mode_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 fb, bool w2h, u32 excl, u32 *os2, bool *conf) {{ (void)d;(void)dpy;(void)w2h;(void)excl; if (os2) *os2 = 0xffU; if (conf) *conf = true; return fb; }}
static __attribute__((unused)) u32 kms_assign_sor_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 fb, bool *conf) {{ (void)d;(void)dpy; if (conf) *conf = true; return fb; }}
static u32 kms_query_or_protocol_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 ct, u64 hz) {{ (void)d;(void)dpy;(void)ct;(void)hz; return 1U; }}
static bool kms_dp_set_sink_power_state_gsp(struct nv_rs_kms_device *d, u32 dpy, bool d0) {{ (void)d;(void)dpy;(void)d0; return true; }}
static bool kms_dp_powerdown_link_gsp(struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; return true; }}
static bool kms_dp_prepare_link_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 sor, const struct nv_rs_kms_mode_timings *m, u64 hz, bool b10, bool w2h, struct nv_rs_dp_link_prep *p, struct nv_rs_dp_dsc_plan *plan) {{ (void)d;(void)dpy;(void)sor;(void)m;(void)hz;(void)b10;(void)w2h;(void)p;(void)plan; return true; }}
static bool kms_train_dp_link_prepared_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 sor, u32 h, u32 pr, const struct nv_rs_kms_mode_timings *m, u64 hz, bool b10, bool prev, bool w2h, const struct nv_rs_dp_link_prep *p, struct nv_rs_dp_dsc_plan *plan) {{ (void)d;(void)dpy;(void)sor;(void)h;(void)pr;(void)m;(void)hz;(void)b10;(void)prev;(void)w2h;(void)p;(void)plan; return true; }}
static bool kms_hw_quiesce_sor_heads(struct nv_rs_kms_device *d, u32 h, u32 s) {{ (void)d;(void)h;(void)s; return true; }}
static bool kms_sor_has_other_claimant(const struct nv_rs_kms_device *d, u32 h, u32 s, bool inc) {{ (void)d;(void)h;(void)s;(void)inc; return false; }}
static void kms_enable_hdmi_gsp(struct nv_rs_kms_device *d, u32 dpy, bool on) {{ (void)d;(void)dpy;(void)on; }}
static bool kms_train_hdmi_frl_gsp(struct nv_rs_kms_device *d, u32 dpy, u64 hz) {{ (void)d;(void)dpy;(void)hz; return true; }}
static void kms_hw_push_dsc_core(struct nv_rs_kms_device *d, u32 hb, const struct nv_rs_dp_dsc_plan *p) {{ (void)d;(void)hb;(void)p; }}
static void kms_hw_push_cursor_core(struct nv_rs_kms_device *d, u32 hb, const struct nv_rs_kms_head_commit *c) {{ (void)d;(void)hb;(void)c; }}
static bool kms_hw_cursor_imm_move(struct nv_rs_kms_device *d, u32 h, s32 x, s32 y, bool r) {{ (void)d;(void)h;(void)x;(void)y;(void)r; return true; }}
static int kms_set_monitor_power_gsp(struct nv_rs_kms_device *d, u32 dpy, bool on) {{ (void)d;(void)dpy;(void)on; return 0; }}
static inline bool kms_monitor_power_off_settled(int rc) {{ return rc == 0 || rc == -EOPNOTSUPP || rc == -EINVAL; }}
static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *d) {{ (void)d; return 0U; }}
static bool kms_dp_is_disconnected(const struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; return false; }}
static void kms_dp_clear_disconnected(struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; }}
static bool kms_dp_has_pending_power_off(const struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; return false; }}
static void kms_dp_clear_pending_power_off(struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; }}
static bool kms_dp_teardown_dsc_gsp(struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; return true; }}
static bool kms_dp_drain_head_pending_mask(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, u32 s) {{ (void)d;(void)hs;(void)s; return true; }}
static void kms_dp_record_rollback_cleanup(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, u32 dpy) {{ (void)d;(void)hs;(void)dpy; }}
static void kms_record_cur_latch_locked(const struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) {{ (void)d;(void)hs;(void)c; }}
#define KMS_VRR_STEP_ALL 3U
static int kms_vrr_drain_dpy_vrr_only(struct nv_rs_kms_device *d, u32 id) {{ (void)d;(void)id; return 0; }}
static bool kms_vrr_has_cleanup_slots_for_commit(struct nv_rs_kms_device *d, u32 o, bool no, u32 i, bool ni) {{ (void)d;(void)o;(void)no;(void)i;(void)ni; return true; }}
static void kms_vrr_clear_elv_block_gsp(struct nv_rs_kms_device *d, u32 id) {{ (void)d;(void)id; }}
static void kms_hw_push_vrr_core(struct nv_rs_kms_device *d, u32 hb, bool en, u16 hz) {{ (void)d;(void)hb;(void)en;(void)hz; }}
static bool kms_hw_detach_head_core(struct nv_rs_kms_device *d, u32 h) {{ (void)d;(void)h; return true; }}
static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *d, u32 s, u32 f, u32 fr) {{ (void)d;(void)s;(void)f;(void)fr; }}
static struct nv_rs_kms_vrr_cleanup *kms_vrr_find_pending_cleanup(struct nv_rs_kms_device *d, u32 id) {{ (void)d;(void)id; return NULL; }}
static u8 kms_vrr_teardown_rm_and_dp_steps(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, u8 w) {{ (void)d;(void)id;(void)p;(void)m;(void)w; return 0U; }}
static bool kms_vrr_record_pending_cleanup_steps(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, bool po, u32 h, u8 st) {{ (void)d;(void)id;(void)p;(void)m;(void)po;(void)h;(void)st; return true; }}
static bool kms_vrr_record_pending_cleanup(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, bool po, u32 h) {{ (void)d;(void)id;(void)p;(void)m;(void)po;(void)h; return true; }}
static bool kms_vrr_drain_slot(struct nv_rs_kms_device *d, struct nv_rs_kms_vrr_cleanup *s, bool a) {{ (void)d;(void)s;(void)a; return true; }}
static int kms_vrr_dpy_head_ownership(const struct nv_rs_kms_device *d, u32 id) {{ (void)d;(void)id; return 0; }}
static bool kms_vrr_record_pending_power_off(struct nv_rs_kms_device *d, u32 id, u32 h) {{ (void)d;(void)id;(void)h; return true; }}
static int kms_vrr_setup_rm_and_dp(struct nv_rs_kms_device *d, u32 id, u32 p, bool dr, bool wa, const struct nv_rs_kms_mode_timings *m, const struct nv_rs_kms_mode_timings *pm, u16 hz, u16 phz, bool *rb) {{ (void)d;(void)id;(void)p;(void)dr;(void)wa;(void)m;(void)pm;(void)hz;(void)phz; if (rb) *rb = false; return 0; }}
static bool kms_head_lut_backed(const struct nv_rs_kms_head_state *hs) {{ (void)hs; return false; }}
static void kms_hw_push_olut_core(struct nv_rs_kms_device *d, u32 hb, const struct nv_rs_kms_head_state *hs) {{ (void)d;(void)hb;(void)hs; }}
static void kms_hw_push_win_color(struct nv_rs_kms_device *d, u32 h, const struct nv_rs_kms_head_state *hs) {{ (void)d;(void)h;(void)hs; }}
static void kms_vrr_cancel_pending_power_off(struct nv_rs_kms_device *d, u32 id) {{ (void)d;(void)id; }}
static void kms_vrr_retry_head_power_off_only(struct nv_rs_kms_device *d, u32 h, u32 skip) {{ (void)d;(void)h;(void)skip; }}
static int kms_hw_apply_vrr_transition(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, u32 hb, const struct nv_rs_kms_head_commit *c, bool wv, bool cc, bool *os, bool *ot) {{ (void)d;(void)hs;(void)hb;(void)c;(void)wv;(void)cc;(void)os;(void)ot; return 0; }}

{c9_plus_fn}
{iso0_fn}
{hw_vblank_fn}
{kick_fn}
{head_ctrl_2h_fn}
{vrr_sec_fn}
{sec_cfg_def}
{sec_fn}
{commit_fn}

static void run_full_commit_check(u32 core_class, u32 win_class, u32 head, u32 width,
                                  bool expect_hblank, u32 expect_storage) {{
    struct nv_rs_kms_device dev;
    struct nv_rs_kms_head_commit c;
    struct nv_rs_kms_memory fb = {{ .handle_id = 1ULL, .is_vidmem = 1U, .vram_offset = 0x10000ULL, .rm_ctxdma_handle = 0xfeed0001U }};
    void __iomem *wait_ctrl = NULL;
    u32 wait_put = 0U;
    u32 hbase;
    u32 fmt_m, usage_m, head_usage_m;
    bool is_c57d_plus = (core_class >= 0xc57dU);

    memset(&dev, 0, sizeof(dev));
    memset(&c, 0, sizeof(c));
    dev.has_physical_connectors = true;
    dev.hw_channels_ready = true;
    dev.caps.core_channel_class = core_class;
    dev.caps.window_channel_class = win_class;
    dev.caps.max_sors = 4U;
    dev.disp_bar0 = (void __iomem *)mock_bar0;
    dev.core_pb.cpu_va = &core_pb_tag;
    dev.win_pb[head].cpu_va = &win_pb_tag;
    dev.win_ready[head] = true;

    c.head = head; c.enable = 1U; c.dpy_id = 0x1000U << head; c.connector_type = NV_RS_KMS_CONN_HDMI;
    c.sor_index = head; c.fb_format = 8U;
    c.mode.pixel_clock_khz = 148500U;
    c.mode.hdisplay = width; c.mode.hsync_start = width + 88U; c.mode.hsync_end = width + 132U; c.mode.htotal = width + 280U;
    c.mode.vdisplay = 1080U; c.mode.vsync_start = 1084U; c.mode.vsync_end = 1089U; c.mode.vtotal = 1125U;
    c.primary_mem = &fb; c.fb_width = width; c.fb_height = 1080U; c.fb_pitch = width * 4U;

    active_head_stride = nvdisp_core_is_c9_plus(&dev) ? 0x800U : 0x400U;
    hbase = NVDISP_CORE_HEAD_BASE + head * active_head_stride;
    memset(hblank_delay_writes, 0, sizeof(hblank_delay_writes));
    memset(hblank_delay_payload, 0xff, sizeof(hblank_delay_payload));
    memset(hblank_delay_put, 0, sizeof(hblank_delay_put));
    hblank_delay_other_writes = 0U;
    core_update_writes = 0U;
    core_update_payload = 0xffffffffU;
    core_update_put = 0U;
    core_kicked_put = 0U;
    kickoff_seq = 0U;
    core_kickoff_seq = 0U;
    core_update_first_kickoff_seq = 0U;
    memset(core_payload, 0, sizeof(core_payload));
    memset(core_written, 0, sizeof(core_written));
    memset(core_written_put, 0, sizeof(core_written_put));
    win_storage_writes = 0U;
    win_storage_payload = 0xffffffffU;
    win_storage_put = 0U;
    win_update_writes = 0U;
    win_update_payload = 0xffffffffU;
    win_update_put = 0U;
    memset(win_kicked_put, 0, sizeof(win_kicked_put));
    memset(win_kickoff_seq, 0, sizeof(win_kickoff_seq));
    memset(win_update_first_kickoff_seq, 0, sizeof(win_update_first_kickoff_seq));

    assert(kms_hw_commit_head(&dev, &c, NULL, NULL, NULL, &wait_ctrl, &wait_put) == 0);
    if (wait_ctrl)
        assert(nvdisp_pb_wait_idle(wait_ctrl, wait_put));
    assert(core_update_writes == 1U && core_update_payload == 0x1U &&
           core_update_put > 0U && core_update_put <= core_kicked_put);

    /* Verify all three bounds methods actually emitted before CORE_UPDATE and within Core kickoff PUT. */
    fmt_m = NVDISP_CORE_WIN_SET_CTRL_BASE + NVDISP_CORE_WIN_FMT_BOUNDS_OFF + head * 0x80U;
    usage_m = NVDISP_CORE_WIN_SET_CTRL_BASE + NVDISP_CORE_WIN_USAGE_BOUNDS_OFF + head * 0x80U;
    head_usage_m = hbase + NVDISP_HEAD_SET_USAGE_BOUNDS;
    assert(core_written[fmt_m / 4U] && core_written_put[fmt_m / 4U] < core_update_put);
    assert(core_written[usage_m / 4U] && core_written_put[usage_m / 4U] < core_update_put);
    assert(core_written[head_usage_m / 4U] && core_written_put[head_usage_m / 4U] < core_update_put);
    assert(core_payload[fmt_m / 4U] == (is_c57d_plus ? 0x0eU : 0x3ffffU));
    assert(core_payload[usage_m / 4U] == (is_c57d_plus ? (0x10110000U | (width + 22U)) : 0x120000U));
    assert(core_payload[head_usage_m / 4U] == (is_c57d_plus ? 0x1014U : 0x4U));

    /* Verify Core's first covering kickoff precedes Window's first covering kickoff, and
     * NVDISP_WIN_SET_STORAGE precedes the sole WIN_UPDATE. */
    assert(core_update_first_kickoff_seq > 0U &&
           win_update_first_kickoff_seq[head] > core_update_first_kickoff_seq);
    assert(core_kickoff_seq > 0U && win_kickoff_seq[head] > core_kickoff_seq);
    assert(win_storage_writes == 1U && win_storage_payload == expect_storage);
    assert(win_update_writes == 1U && win_update_payload == 0x1U &&
           win_storage_put > 0U && win_storage_put < win_update_put &&
           win_update_put <= win_kicked_put[head]);

    /* Verify HBLANK_DELAY across every head address and zero payload inside submitted Core packet. */
    assert(hblank_delay_other_writes == 0U);
    for (u32 h = 0U; h < NV_RS_KMS_MAX_HEADS; h++) {{
        if (expect_hblank && h == head) {{
            assert(hblank_delay_writes[h] == 1U);
            assert(hblank_delay_payload[h] == 0U);
            assert(hblank_delay_put[h] > 0U && hblank_delay_put[h] < core_update_put);
        }} else {{
            assert(hblank_delay_writes[h] == 0U);
        }}
    }}
}}

int main(void) {{
    const u32 widths[] = {{ 640U, 1920U, 3840U, 16384U }};
    for (u32 wi = 0U; wi < 4U; wi++) {{
        run_full_commit_check(0xc37dU, 0xc37eU, 0U, widths[wi], false, 0x10U);
        run_full_commit_check(0xc57dU, 0xc57eU, 0U, widths[wi], false, 0x10U);
        run_full_commit_check(0xc67dU, 0xc67eU, 0U, widths[wi], true,  0x00U);
        run_full_commit_check(0xc77dU, 0xc77eU, 0U, widths[wi], true,  0x00U);
    }}
    /* Nonzero head fixtures (head 1): HBLANK_DELAY must target head 1 on C67D/C77D
     * and must NOT be written to any head on C37D/C57D. */
    run_full_commit_check(0xc37dU, 0xc37eU, 1U, 1920U, false, 0x10U);
    run_full_commit_check(0xc57dU, 0xc57eU, 1U, 1920U, false, 0x10U);
    run_full_commit_check(0xc67dU, 0xc67eU, 1U, 1920U, true,  0x00U);
    run_full_commit_check(0xc77dU, 0xc77eU, 1U, 1920U, true,  0x00U);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "hblank_delay_probe"
            subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                           input=harness, text=True, check=True)
            subprocess.run([probe], cwd=tmp, check=True, timeout=15)

    def test_turing_c57x_detach_runtime_behavior(self):
        """Exercise real kms_hw_blank_window_sync + kms_hw_detach_head_core with stateful non-zero readl."""
        source = SOURCE.read_text()
        defines = "\n".join(line for line in source.splitlines() if line.startswith("#define NVDISP_") or line.startswith("#define NV_UDISP_CHANNEL_STRIDE"))
        pctl_fn = function(source, "static inline u32 nvdisp_win_present_control(")
        c9_plus_fn = function(source, "static inline bool nvdisp_core_is_c9_plus(")
        poll_fn = function(source, "static bool nvdisp_poll_armed_eq(")
        win_upd_fl_fn = function(source, "static void kms_hw_push_win_update_fliplock(")
        win_upd_fn = function(source, "static void kms_hw_push_win_update(")
        blank_fn = function(source, "static bool kms_hw_blank_window_sync(")
        rem_sor_proto_fn = function(source, "static u32 kms_hw_remaining_sor_mask_proto(")
        core_upd_fn = function(source, "static void kms_hw_push_core_update(")
        rem_sor_proto_fn = function(source, "static u32 kms_hw_remaining_sor_mask_proto(")
        core_upd_fn = function(source, "static void kms_hw_push_core_update(")
        det_sors_fn = function(source, "static void kms_hw_push_detach_sors_core(")
        has_olut_fn = function(source, "static inline bool kms_head_has_olut(")
        det_hw_fn = function(source, "static void kms_hw_push_detach_hw_head_core(")
        wait_det_fn = function(source, "static bool kms_hw_wait_detach_core_armed(")
        detach_fn = function(source, "static bool kms_hw_detach_head_core(struct nv_rs_kms_device *dev, u32 head)\n{")
        cursor_disabled_fn = function(source, "static u32 nvdisp_cursor_ctrl_disabled(")

        harness = f"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
typedef uint8_t u8;
typedef int8_t s8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
#define __iomem
#define noinline
#define jiffies 0UL
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define pr_warn_ratelimited(...) ((void)0)
#define NV_RS_KMS_MAX_HEADS 4U
{defines}
struct nv_rs_kms_memory {{ bool is_vidmem; u64 vram_offset; u32 rm_ctxdma_handle; }};
struct nv_rs_modeset_dma_buf {{ void *cpu_va; }};
struct nv_rs_kms_head_state {{
    bool hw_active;
    bool hw_2heads1or;
    u8   hw_primary;
    u8   hw_secondary;
    bool hw_scanout_armed;
    bool hw_win_owned;
    bool hw_win_blanked;
    bool hw_ilut_armed;
    bool hw_ilut_dirty;
    bool hw_win_latch_pending;
    bool hw_vrr_enabled;
    bool hw_vrr_dirty;
    bool hw_vrr_lockout4;
    bool lut_ready;
    u32  hw_dpy_id;
    u32  hw_sor;
    u32  hw_secondary_sor;
    u32  hw_sor_proto;
    bool hw_sor_claimed;
    bool crc_notifier_ready;
    bool hw_crc_disarm_pending;
}};
struct nv_rs_kms_device {{
    bool hw_channels_ready;
    struct {{ u32 core_channel_class; u32 window_channel_class; u32 max_sors; }} caps;
    void __iomem *disp_bar0;
    struct nv_rs_modeset_dma_buf core_pb;
    u32 core_put;
    struct nv_rs_modeset_dma_buf win_pb[NV_RS_KMS_MAX_HEADS];
    u32 win_put[NV_RS_KMS_MAX_HEADS];
    bool win_ready[NV_RS_KMS_MAX_HEADS];
    bool hw_win_owned[NV_RS_KMS_MAX_HEADS];
    bool hw_win_ilut_armed[NV_RS_KMS_MAX_HEADS];
    s8   hw_vblank_api_head[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
    u32 detached_heads_since_reclaim;
}};
struct nv_rs_kms_head_commit {{ struct nv_rs_kms_memory *cursor_mem; u32 cursor_w; }};

static u32 mock_bar0_dummy[0x20000 / 4];
static u32 mock_armed_reads_before_zero = 0U;
static u32 mock_armed_read_count = 0U;
static bool mock_armed_stuck = false;
static u32 mock_armed_stuck_value = 0x12345678U;
static u32 mock_sleep_calls = 0U;
static unsigned int mock_sleep_a[256];
static unsigned int mock_sleep_b[256];
static u32 core_push_count = 0U;
static bool saw_win_kick = false;
static u32 win_kicked_put = 0U;
static u32 win_packet_start_put = 0U;
static u32 win_ctx_zero_put = 0U;
static u32 win_off_zero_put = 0U;
static u32 win_ctrl_zero_put = 0U;
static u32 win_update_count = 0U;
static u32 win_update_payload = 0xffffffffU;
static u32 win_update_put = 0U;
static bool win_iso0_nonzero = false;
static bool saw_valid_win_blank_packet = false;
static u32 win_valid_blank_put = 0U;
static bool saw_win_idle_ok = false;
static u32 win_idle_put = 0U;
static bool saw_core_kick = false;
static u32 core_kicked_put = 0U;
static u32 core_disp_id_writes = 0U;
static u32 core_disp_id_zero_put = 0U;
static u32 core_sor_zero_put = 0U;
static u32 core_update_writes = 0U;
static u32 core_update_zero_put = 0U;
static bool saw_core_idle_ok = false;
static u32 core_idle_put = 0U;
static u32 core_seq = 0U;
static u32 core_kick_seq = 0U;
static u32 core_idle_seq = 0U;
static bool saw_owner_none_write = false;
static bool saw_core_before_armed_zero = false;
static bool saw_sor_write = false;
static u32 last_sor_val = 0xffffffffU;

static u32 readl(const void *p) {{
    uintptr_t off = (uintptr_t)p - (uintptr_t)mock_bar0_dummy;
    if (off == NVDISP_WIN_ARMED_BAR0_BASE + NVDISP_WIN_SET_CTX_DMA_ISO0) {{
        if (!saw_win_idle_ok || !saw_valid_win_blank_packet ||
            win_valid_blank_put == 0U ||
            win_valid_blank_put != win_kicked_put ||
            win_idle_put != win_kicked_put)
            return 0xc0ffee01U;
        mock_armed_read_count++;
        if (mock_armed_stuck)
            return mock_armed_stuck_value;
        if (mock_armed_read_count <= mock_armed_reads_before_zero)
            return 0xc0ffee01U;
        return 0U;
    }}
    return 0U;
}}
static void usleep_range(unsigned int a, unsigned int b) {{
    assert(a <= b);
    if (mock_sleep_calls < (sizeof(mock_sleep_a) / sizeof(mock_sleep_a[0]))) {{
        mock_sleep_a[mock_sleep_calls] = a;
        mock_sleep_b[mock_sleep_calls] = b;
    }}
    mock_sleep_calls++;
}}
static bool nvdisp_pb_make_room(void *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 n) {{
    (void)c; (void)pb; (void)put; (void)n; return true;
}}
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 m, u32 d) {{
    *put += 8U;
    if (pb->cpu_va == (void *)0x2000) {{
        if (m == NVDISP_WIN_SET_CTX_DMA_ISO0) {{
            if (d == 0U)
                win_ctx_zero_put = *put;
            else
                win_iso0_nonzero = true;
        }} else if (m == NVDISP_WIN_SET_OFFSET_ISO0) {{
            if (d == 0U)
                win_off_zero_put = *put;
            else
                win_iso0_nonzero = true;
        }} else if (m == NVDISP_WIN_SET_CONTROL) {{
            if (d == NVDISP_WIN_PRESENT_MIN_INTERVAL_1)
                win_ctrl_zero_put = *put;
            else
                win_iso0_nonzero = true;
        }} else if (m == NVDISP_WIN_UPDATE) {{
            if (win_update_count == 0U) {{
                win_update_put = *put;
                win_update_payload = d;
            }}
            win_update_count++;
        }}
    }} else if (pb->cpu_va == (void *)0x1000) {{
        core_push_count++;
        if (!saw_win_idle_ok || mock_armed_read_count <= mock_armed_reads_before_zero)
            saw_core_before_armed_zero = true;
        if (m >= NVDISP_CORE_WIN_SET_CTRL_BASE &&
            m < NVDISP_CORE_WIN_SET_CTRL_BASE + NV_RS_KMS_MAX_HEADS * 2U * 0x80U &&
            ((m - NVDISP_CORE_WIN_SET_CTRL_BASE) % 0x80U) == 0U)
            saw_owner_none_write = true;
        if (m == NVDISP_CORE_SOR_SET_CTRL_BASE + 1U * 0x20U) {{
            saw_sor_write = true;
            last_sor_val = d;
            if (d == 0U)
                core_sor_zero_put = *put;
        }}
        if (m == NVDISP_CORE_HEAD_BASE + NVDISP_HEAD_SET_DISPLAY_ID0) {{
            core_disp_id_writes++;
            if (d == 0U)
                core_disp_id_zero_put = *put;
        }}
        if (m == NVDISP_CORE_UPDATE) {{
            core_update_writes++;
            if (d == 0U || d == NVDISP_CORE_UPDATE_RELEASE_ELV_TRUE)
                core_update_zero_put = *put;
        }}
    }}
}}
static void nvdisp_pb_kickoff(void *c, u32 put) {{
    uintptr_t off = (uintptr_t)c - (uintptr_t)mock_bar0_dummy;
    if (off == 0x10000U) {{
        saw_win_kick = true;
        win_kicked_put = put;
        if (!win_iso0_nonzero &&
            win_update_count == 1U &&
            win_update_payload == NVDISP_WIN_UPDATE_RELEASE_ELV_TRUE &&
            win_ctx_zero_put > win_packet_start_put &&
            win_off_zero_put > win_packet_start_put &&
            win_ctrl_zero_put > win_packet_start_put &&
            win_update_put > win_ctx_zero_put &&
            win_update_put > win_off_zero_put &&
            win_update_put > win_ctrl_zero_put &&
            win_update_put <= put) {{
            saw_valid_win_blank_packet = true;
            win_valid_blank_put = put;
        }} else {{
            saw_valid_win_blank_packet = false;
            win_valid_blank_put = 0U;
        }}
        win_iso0_nonzero = false;
        win_update_count = 0U;
        win_update_payload = 0xffffffffU;
        win_packet_start_put = put;
    }} else if (off == 0U) {{
        saw_core_kick = true;
        core_kicked_put = put;
        core_kick_seq = ++core_seq;
    }}
}}
static bool nvdisp_pb_wait_idle(void *c, u32 put) {{
    uintptr_t off = (uintptr_t)c - (uintptr_t)mock_bar0_dummy;
    if (off == 0x10000U) {{
        if (!saw_win_kick || put == 0U || put != win_kicked_put)
            return false;
        saw_win_idle_ok = true;
        win_idle_put = put;
        return true;
    }}
    if (off == 0U) {{
        if (!saw_core_kick || put == 0U || put != core_kicked_put)
            return false;
        saw_core_idle_ok = true;
        core_idle_put = put;
        core_idle_seq = ++core_seq;
        return true;
    }}
    return false;
}}

static void kms_audio_disable_head(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, bool pre_modeset) {{
    (void)d; (void)hs; (void)pre_modeset;
}}
static void kms_vrr_clear_elv_block_gsp(struct nv_rs_kms_device *d, u32 id) {{ (void)d; (void)id; }}
static void kms_hw_push_vrr_core(struct nv_rs_kms_device *d, u32 hb, bool en, u16 hz) {{ (void)d; (void)hb; (void)en; (void)hz; }}

{c9_plus_fn}
{has_olut_fn}
{pctl_fn}
{poll_fn}
{cursor_disabled_fn}
static void kms_hw_push_cursor_core(struct nv_rs_kms_device *d, u32 hb, const struct nv_rs_kms_head_commit *c) {{
    (void)c;
    nvdisp_pb_push1(&d->core_pb, &d->core_put, hb + NVDISP_HEAD_SET_CTRL_CURSOR,
                    nvdisp_cursor_ctrl_disabled(d));
}}
{core_upd_fn}
{win_upd_fl_fn}
{win_upd_fn}
{blank_fn}
{rem_sor_proto_fn}
{det_sors_fn}
{det_hw_fn}
{wait_det_fn}
{detach_fn}

int main(void) {{
    struct nv_rs_kms_device dev;
    memset(&dev, 0, sizeof(dev));
    dev.hw_channels_ready = true;
    dev.caps.core_channel_class = 0xc57dU;
    dev.caps.window_channel_class = 0xc57eU;
    dev.caps.max_sors = 4U;
    dev.disp_bar0 = (void __iomem *)mock_bar0_dummy;
    dev.core_pb.cpu_va = (void *)0x1000;
    dev.win_pb[0].cpu_va = (void *)0x2000;
    dev.win_ready[0] = true;

    /* 1. Non-zero ARMED ISO0 transitions to 0 on 4th poll after Window kickoff + idle ->
     * Window blanks before Core, no OWNER_NONE (WIN_SET_CTRL) emitted, SOR cleared cleanly. */
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_scanout_armed = true;
    dev.heads[0].hw_sor = 1U;
    dev.heads[0].hw_sor_proto = 8U;
    dev.heads[0].hw_sor_claimed = true;
    mock_armed_reads_before_zero = 3U;
    mock_armed_read_count = 0U;
    mock_armed_stuck = false;
    saw_win_kick = false;
    win_kicked_put = 0U;
    win_packet_start_put = 0U;
    win_ctx_zero_put = 0U;
    win_off_zero_put = 0U;
    win_ctrl_zero_put = 0U;
    win_update_count = 0U;
    win_update_payload = 0xffffffffU;
    win_update_put = 0U;
    win_iso0_nonzero = false;
    saw_valid_win_blank_packet = false;
    win_valid_blank_put = 0U;
    saw_win_idle_ok = false;
    win_idle_put = 0U;
    dev.detached_heads_since_reclaim = 0U;
    saw_core_kick = false;
    core_kicked_put = 0U;
    core_disp_id_writes = 0U;
    core_disp_id_zero_put = 0U;
    core_sor_zero_put = 0U;
    core_update_writes = 0U;
    core_update_zero_put = 0U;
    saw_core_idle_ok = false;
    core_idle_put = 0U;
    core_seq = 0U;
    core_kick_seq = 0U;
    core_idle_seq = 0U;
    assert(kms_hw_detach_head_core(&dev, 0U));
    assert(saw_win_kick && saw_valid_win_blank_packet && saw_win_idle_ok &&
           win_valid_blank_put == win_kicked_put &&
           win_idle_put == win_kicked_put &&
           win_kicked_put == dev.win_put[0]);
    assert(core_disp_id_writes == 1U && core_disp_id_zero_put > 0U);
    assert(saw_sor_write && last_sor_val == 0U && core_sor_zero_put > 0U);
    assert(core_update_writes == 1U && core_update_zero_put > core_disp_id_zero_put &&
           core_update_zero_put > core_sor_zero_put);
    assert(saw_core_kick && core_kicked_put >= core_update_zero_put &&
           core_kicked_put == dev.core_put);
    assert(saw_core_idle_ok && core_idle_put == core_kicked_put &&
           core_idle_seq > core_kick_seq);
    assert(mock_armed_read_count == 4U);
    assert(!saw_core_before_armed_zero);
    assert(!saw_owner_none_write);
    assert(!dev.heads[0].hw_sor_claimed && !dev.heads[0].hw_scanout_armed);
    assert((dev.detached_heads_since_reclaim & 1U) == 1U);

    /* 2. Stuck non-zero ARMED ISO0 on an armed-only head (hw_scanout_armed=true,
     * hw_active=false) submits a valid NULL Window packet, fails detach before ANY
     * Core push, and preserves both hw_scanout_armed and hw_sor_claimed for retry. */
    dev.win_put[0] = 0U;
    dev.core_put = 0U;
    dev.detached_heads_since_reclaim = 0U;
    dev.heads[0].hw_active = false;
    dev.heads[0].hw_scanout_armed = true;
    dev.heads[0].hw_win_blanked = false;
    dev.heads[0].hw_sor = 1U;
    dev.heads[0].hw_sor_claimed = true;
    core_push_count = 0U;
    saw_win_kick = false;
    win_kicked_put = 0U;
    win_packet_start_put = 0U;
    win_ctx_zero_put = 0U;
    win_off_zero_put = 0U;
    win_ctrl_zero_put = 0U;
    win_update_count = 0U;
    win_update_payload = 0xffffffffU;
    win_update_put = 0U;
    win_iso0_nonzero = false;
    saw_valid_win_blank_packet = false;
    win_valid_blank_put = 0U;
    saw_win_idle_ok = false;
    win_idle_put = 0U;
    saw_core_kick = false;
    core_kicked_put = 0U;
    mock_armed_read_count = 0U;
    mock_armed_stuck = true;
    mock_armed_stuck_value = 0x12345678U;
    mock_sleep_calls = 0U;
    assert(!kms_hw_detach_head_core(&dev, 0U));
    assert(saw_win_kick && saw_valid_win_blank_packet && saw_win_idle_ok &&
           win_valid_blank_put == win_kicked_put &&
           win_idle_put == win_kicked_put &&
           win_kicked_put == dev.win_put[0]);
    assert(!dev.heads[0].hw_active && !dev.heads[0].hw_win_blanked);
    assert(dev.heads[0].hw_scanout_armed && dev.heads[0].hw_sor_claimed);
    assert((dev.detached_heads_since_reclaim & 1U) == 0U);
    assert(core_push_count == 0U && !saw_core_kick);
    assert(mock_armed_read_count == 201U);
    assert(mock_sleep_calls == 200U);
    for (u32 si = 0U; si < mock_sleep_calls; si++)
        assert(mock_sleep_a[si] == 500U && mock_sleep_b[si] == 1000U);

    /* 3. Stuck ISO0 value 0x00000100 (zero low byte) must fail detach with zero Core pushes
     * and obey the exact 200-request / 500-1000 us sleep budget. */
    dev.win_put[0] = 0U;
    dev.core_put = 0U;
    dev.detached_heads_since_reclaim = 0U;
    dev.heads[0].hw_active = false;
    dev.heads[0].hw_scanout_armed = true;
    dev.heads[0].hw_win_blanked = false;
    dev.heads[0].hw_sor = 1U;
    dev.heads[0].hw_sor_claimed = true;
    core_push_count = 0U;
    saw_win_kick = false;
    win_kicked_put = 0U;
    win_packet_start_put = 0U;
    win_ctx_zero_put = 0U;
    win_off_zero_put = 0U;
    win_ctrl_zero_put = 0U;
    win_update_count = 0U;
    win_update_payload = 0xffffffffU;
    win_update_put = 0U;
    win_iso0_nonzero = false;
    saw_valid_win_blank_packet = false;
    win_valid_blank_put = 0U;
    saw_win_idle_ok = false;
    win_idle_put = 0U;
    saw_core_kick = false;
    core_kicked_put = 0U;
    mock_armed_read_count = 0U;
    mock_armed_stuck = true;
    mock_armed_stuck_value = 0x00000100U;
    mock_sleep_calls = 0U;
    assert(!kms_hw_detach_head_core(&dev, 0U));
    assert((dev.detached_heads_since_reclaim & 1U) == 0U);
    assert(core_push_count == 0U && !saw_core_kick);
    assert(mock_armed_read_count == 201U);
    assert(mock_sleep_calls == 200U);
    for (u32 si = 0U; si < mock_sleep_calls; si++)
        assert(mock_sleep_a[si] == 500U && mock_sleep_b[si] == 1000U);

    /* 4. Stuck ISO0 value 0x00010000 (zero low halfword) must also fail detach with zero
     * Core pushes and obey the exact 200-request / 500-1000 us sleep budget. */
    dev.win_put[0] = 0U;
    dev.core_put = 0U;
    dev.detached_heads_since_reclaim = 0U;
    dev.heads[0].hw_active = false;
    dev.heads[0].hw_scanout_armed = true;
    dev.heads[0].hw_win_blanked = false;
    dev.heads[0].hw_sor = 1U;
    dev.heads[0].hw_sor_claimed = true;
    core_push_count = 0U;
    saw_win_kick = false;
    win_kicked_put = 0U;
    win_packet_start_put = 0U;
    win_ctx_zero_put = 0U;
    win_off_zero_put = 0U;
    win_ctrl_zero_put = 0U;
    win_update_count = 0U;
    win_update_payload = 0xffffffffU;
    win_update_put = 0U;
    win_iso0_nonzero = false;
    saw_valid_win_blank_packet = false;
    win_valid_blank_put = 0U;
    saw_win_idle_ok = false;
    win_idle_put = 0U;
    saw_core_kick = false;
    core_kicked_put = 0U;
    mock_armed_read_count = 0U;
    mock_armed_stuck = true;
    mock_armed_stuck_value = 0x00010000U;
    mock_sleep_calls = 0U;
    assert(!kms_hw_detach_head_core(&dev, 0U));
    assert((dev.detached_heads_since_reclaim & 1U) == 0U);
    assert(core_push_count == 0U && !saw_core_kick);
    assert(mock_armed_read_count == 201U);
    assert(mock_sleep_calls == 200U);
    for (u32 si = 0U; si < mock_sleep_calls; si++)
        assert(mock_sleep_a[si] == 500U && mock_sleep_b[si] == 1000U);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "c57x_detach_probe"
            subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                           input=harness, text=True, check=True)
            subprocess.run([probe], cwd=tmp, check=True, timeout=15)

    def test_scanout_backing_releases_once_head_core_detach_confirmed(self) -> None:
        src = SOURCE.read_text(encoding="utf-8")
        stopped_fn = function(src, "static bool kms_head_scanout_confirmed_stopped_locked(")
        retain_fn = function(src, "static void kms_retain_scanout_backing(")
        collect_fn = function(src, "static void kms_collect_recovered_scanout_backing_locked(")
        commit_fn = function(src, "static int kms_commit_head(")

        harness = f"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
#define NV_RS_KMS_MAX_HEADS 4U
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))

struct list_head {{ struct list_head *next, *prev; }};
#define LIST_HEAD(name) struct list_head name = {{ &(name), &(name) }}
static inline void INIT_LIST_HEAD(struct list_head *h) {{ h->next = h; h->prev = h; }}
static inline void list_add_tail(struct list_head *n, struct list_head *h) {{
    n->prev = h->prev; n->next = h; h->prev->next = n; h->prev = n;
}}
static inline void list_del(struct list_head *e) {{ e->prev->next = e->next; e->next->prev = e->prev; }}
static inline void list_del_init(struct list_head *e) {{ list_del(e); INIT_LIST_HEAD(e); }}
#define list_for_each_entry_safe(pos, n, head, member) \\
    for (pos = container_of((head)->next, __typeof__(*pos), member), \\
         n = container_of(pos->member.next, __typeof__(*pos), member); \\
         &pos->member != (head); \\
         pos = n, n = container_of(n->member.next, __typeof__(*n), member))

struct device {{ int refs; }};
struct sg_table {{ int dummy; }};
static struct device *get_device(struct device *d) {{ if (d) d->refs++; return d; }}
typedef struct {{ unsigned int refs; }} refcount_t;
static void refcount_inc(refcount_t *r) {{ r->refs++; }}

#define __iomem
#define READ_ONCE(x) (x)
static inline u32 readl(const void __iomem *p) {{ (void)p; return 0U; }}
static inline void usleep_range(unsigned int a, unsigned int b) {{ (void)a; (void)b; }}
static int nv_rs_kms_lock = 0;
static void mutex_lock(int *m) {{ assert(*m == 0); (*m)++; }}
static void mutex_unlock(int *m) {{ assert(*m == 1); (*m)--; }}

struct nv_rs_kms_mode_timings {{ u32 pixel_clock_khz; }};
struct nv_rs_kms_head_commit {{
    u32 head, dpy_id;
    u8 enable, vrr_enabled, out_applied, out_scanout_applied;
    struct nv_rs_kms_mode_timings mode;
}};
struct nv_rs_kms_head_state {{
    bool active, hw_active, hw_scanout_armed, hw_detach_pending, hw_disable_cleanup_pending, vrr_enabled;
    u32 dpy_id;
    u64 flip_seq;
    struct nv_rs_kms_mode_timings mode;
}};
struct nv_rs_kms_memory {{ u32 refcount; }};
struct nv_rs_kms_mem_entry {{
    struct list_head link;
    struct nv_rs_kms_memory mem;
    bool retained_scanout;
    u32 retained_scanout_head_mask;
    struct sg_table *sysmem_dma_sgt;
    struct device *sysmem_dma_dev;
}};
struct nv_rs_kms_prime_pin {{
    struct list_head link;
    refcount_t refs;
    bool retained;
    u32 retained_head_mask;
}};
struct nv_rs_kms_device {{
    u32 gpu_id, h_client, num_heads;
    u32 detached_heads_since_reclaim;
    bool pci_removed;
    int commit_lock;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
    struct list_head mem_list;
    struct list_head retained_prime_pins;
}};

static int mock_hw_commit_rc = 0;
static int mock_hw_commit_clear_detach_head = -1;
static int mock_hw_commit_rearm_head = -1;
static int mock_free_mem_calls = 0;
static int mock_pin_put_calls = 0;
static struct nv_rs_kms_mem_entry *mock_freed_mems[8];
static struct sg_table *mock_freed_sgts[8];
static struct device *mock_freed_dma_devs[8];
static struct nv_rs_kms_mem_entry *mock_last_freed_mem = NULL;
static struct sg_table *mock_last_freed_sgt = NULL;
static struct device *mock_last_freed_dma_dev = NULL;
static struct nv_rs_kms_prime_pin *mock_last_put_pin = NULL;
static void kms_dp_adopt_retained_cleanups_locked(struct nv_rs_kms_device *d) {{ (void)d; }}
static void kms_vrr_adopt_retained_cleanups_locked(struct nv_rs_kms_device *d) {{ (void)d; }}
static void kms_vrr_reclaim_parked_locked(struct nv_rs_kms_device *d, u32 g) {{ (void)d; (void)g; }}
static inline bool nvdisp_pb_wait_idle(void __iomem *c, u32 put) {{ (void)c; (void)put; return true; }}
static int kms_hw_commit_head(struct nv_rs_kms_device *d, struct nv_rs_kms_head_commit *c,
                              bool *out_submitted, bool *out_state_applied, bool *out_scanout_applied,
                              void __iomem **out_wait_win_ctrl, u32 *out_wait_win_put) {{
    (void)c;
    if (out_submitted) *out_submitted = false;
    if (out_state_applied) *out_state_applied = false;
    if (out_scanout_applied) *out_scanout_applied = false;
    if (out_wait_win_ctrl) *out_wait_win_ctrl = NULL;
    if (out_wait_win_put) *out_wait_win_put = 0;
    assert(d->commit_lock == 1 && nv_rs_kms_lock == 0);
    if (mock_hw_commit_clear_detach_head >= 0) {{
        u32 h = (u32)mock_hw_commit_clear_detach_head;
        d->heads[h].hw_active = false;
        d->heads[h].hw_scanout_armed = false;
        d->heads[h].hw_detach_pending = false;
        d->detached_heads_since_reclaim |= (1U << h);
    }}
    if (mock_hw_commit_rearm_head >= 0) {{
        u32 h = (u32)mock_hw_commit_rearm_head;
        d->heads[h].hw_detach_pending = false;
        d->heads[h].hw_active = true;
        d->heads[h].hw_scanout_armed = true;
        d->detached_heads_since_reclaim |= (1U << h);
    }}
    return mock_hw_commit_rc;
}}
static void kms_free_memory_entry(struct nv_rs_kms_device *d, struct nv_rs_kms_mem_entry *e) {{
    (void)d;
    assert(nv_rs_kms_lock == 0); /* Must release outside nv_rs_kms_lock */
    assert(mock_free_mem_calls < 8);
    mock_freed_mems[mock_free_mem_calls] = e;
    mock_freed_sgts[mock_free_mem_calls] = e->sysmem_dma_sgt;
    mock_freed_dma_devs[mock_free_mem_calls] = e->sysmem_dma_dev;
    mock_free_mem_calls++;
    mock_last_freed_mem = e;
    mock_last_freed_sgt = e->sysmem_dma_sgt;
    mock_last_freed_dma_dev = e->sysmem_dma_dev;
}}
static void kms_prime_pin_put(struct nv_rs_kms_prime_pin *p) {{
    assert(nv_rs_kms_lock == 0); /* Must release outside nv_rs_kms_lock */
    assert(p->refs.refs > 0);
    p->refs.refs--;
    mock_pin_put_calls++;
    mock_last_put_pin = p;
}}

{stopped_fn}
{retain_fn}
{collect_fn}
{commit_fn}

int main(void) {{
    struct nv_rs_kms_device dev;
    struct device dma_dev = {{ .refs = 1 }};
    struct sg_table sgt0 = {{ 1 }}, sgt1 = {{ 2 }};
    struct sg_table *sgt_ptr = &sgt0;
    struct nv_rs_kms_mem_entry mem0, mem1;
    struct nv_rs_kms_prime_pin pin0, pin1;
    struct nv_rs_kms_head_commit commit;

    memset(&dev, 0, sizeof(dev));
    dev.num_heads = 2U;
    INIT_LIST_HEAD(&dev.mem_list);
    INIT_LIST_HEAD(&dev.retained_prime_pins);

    /* Case 1: Core detach already confirmed on head 0 (hw_disable_cleanup_pending=true,
     * hw_active=hw_scanout_armed=hw_detach_pending=false): kms_retain_scanout_backing
     * MUST NOT pin memory, PRIME, or consume dma_sgt_io! */
    memset(&mem0, 0, sizeof(mem0));
    INIT_LIST_HEAD(&mem0.link);
    mem0.mem.refcount = 1U;
    list_add_tail(&mem0.link, &dev.mem_list);
    memset(&pin0, 0, sizeof(pin0));
    INIT_LIST_HEAD(&pin0.link);
    pin0.refs.refs = 1U;
    dev.heads[0].hw_disable_cleanup_pending = true;
    kms_retain_scanout_backing(&dev, 0U, &mem0.mem, &pin0, &sgt_ptr, &dma_dev);
    assert(!mem0.retained_scanout && mem0.retained_scanout_head_mask == 0U && mem0.mem.refcount == 1U);
    assert(!pin0.retained && pin0.retained_head_mask == 0U && pin0.refs.refs == 1U);
    assert(sgt_ptr == &sgt0 && mem0.sysmem_dma_sgt == NULL && dma_dev.refs == 1);

    /* Case 2: Both head 0 and head 1 have unconfirmed detach -> retention pins both.
     * Then head 0 becomes confirmed stopped WITHOUT setting detached_heads_since_reclaim
     * (e.g. cleanup-only disable retry), while head 1 remains hw_detach_pending=true.
     * kms_commit_head() MUST release head 0's mem0/pin0 outside nv_rs_kms_lock and
     * leave head 1's mem1/pin1 pinned! */
    memset(&mem1, 0, sizeof(mem1));
    INIT_LIST_HEAD(&mem1.link);
    mem1.mem.refcount = 1U;
    list_add_tail(&mem1.link, &dev.mem_list);
    memset(&pin1, 0, sizeof(pin1));
    INIT_LIST_HEAD(&pin1.link);
    pin1.refs.refs = 1U;

    dev.heads[0].hw_detach_pending = true;
    dev.heads[1].hw_detach_pending = true;
    kms_retain_scanout_backing(&dev, 0U, &mem0.mem, &pin0, &sgt_ptr, &dma_dev);
    assert(sgt_ptr == NULL && mem0.sysmem_dma_sgt == &sgt0 &&
           mem0.sysmem_dma_dev == &dma_dev && dma_dev.refs == 2);
    sgt_ptr = &sgt1;
    kms_retain_scanout_backing(&dev, 1U, &mem1.mem, &pin1, &sgt_ptr, &dma_dev);
    assert(sgt_ptr == NULL && mem1.sysmem_dma_sgt == &sgt1 &&
           mem1.sysmem_dma_dev == &dma_dev && dma_dev.refs == 3);
    assert(mem0.retained_scanout && mem0.retained_scanout_head_mask == 1U && mem0.mem.refcount == 2U);
    assert(pin0.retained && pin0.retained_head_mask == 1U && pin0.refs.refs == 2U);
    assert(mem1.retained_scanout && mem1.retained_scanout_head_mask == 2U && mem1.mem.refcount == 2U);
    assert(pin1.retained && pin1.retained_head_mask == 2U && pin1.refs.refs == 2U);

    /* Simulate DRM having dropped its own FB ref so only KMS retention holds mem0/mem1. */
    mem0.mem.refcount--;
    mem1.mem.refcount--;

    /* Head 0 is now confirmed stopped; detached_heads_since_reclaim == 0 (cleanup-only disable). */
    dev.heads[0].hw_detach_pending = false;
    dev.heads[0].hw_disable_cleanup_pending = false;
    dev.detached_heads_since_reclaim = 0U;
    memset(&commit, 0, sizeof(commit));
    commit.head = 0U;
    commit.enable = 0U;
    mock_hw_commit_rc = 0;
    assert(kms_commit_head(&dev, &commit) == 0);
    assert(mock_free_mem_calls == 1 && mock_last_freed_mem == &mem0);
    assert(mock_last_freed_sgt == &sgt0 && mock_last_freed_dma_dev == &dma_dev);
    assert(mock_pin_put_calls == 1 && mock_last_put_pin == &pin0 && pin0.refs.refs == 1U);
    assert(!mem0.retained_scanout && mem0.retained_scanout_head_mask == 0U && mem0.mem.refcount == 0U);
    assert(mem1.sysmem_dma_sgt == &sgt1 && mem1.sysmem_dma_dev == &dma_dev);
    assert(!pin0.retained && pin0.retained_head_mask == 0U);
    assert(mem1.retained_scanout && mem1.retained_scanout_head_mask == 2U && mem1.mem.refcount == 1U);
    assert(pin1.retained && pin1.retained_head_mask == 2U && pin1.refs.refs == 2U);

    /* Case 3: Armed-only head (hw_scanout_armed=true, hw_active=false, hw_detach_pending=false):
     * retain MUST take ownership and collection MUST leave it retained while armed. */
    struct nv_rs_kms_mem_entry mem_armed;
    struct nv_rs_kms_prime_pin pin_armed;
    struct sg_table sgt_armed = {{ 3 }};
    memset(&mem_armed, 0, sizeof(mem_armed));
    INIT_LIST_HEAD(&mem_armed.link);
    mem_armed.mem.refcount = 1U;
    list_add_tail(&mem_armed.link, &dev.mem_list);
    memset(&pin_armed, 0, sizeof(pin_armed));
    INIT_LIST_HEAD(&pin_armed.link);
    pin_armed.refs.refs = 1U;
    dev.heads[0].hw_active = false;
    dev.heads[0].hw_detach_pending = false;
    dev.heads[0].hw_scanout_armed = true;
    sgt_ptr = &sgt_armed;
    kms_retain_scanout_backing(&dev, 0U, &mem_armed.mem, &pin_armed, &sgt_ptr, &dma_dev);
    assert(sgt_ptr == NULL && mem_armed.sysmem_dma_sgt == &sgt_armed);
    assert(mem_armed.retained_scanout && mem_armed.retained_scanout_head_mask == 1U && mem_armed.mem.refcount == 2U);
    assert(pin_armed.retained && pin_armed.retained_head_mask == 1U && pin_armed.refs.refs == 2U);
    mem_armed.mem.refcount--;
    mock_hw_commit_clear_detach_head = -1;
    mock_hw_commit_rc = 0;
    assert(kms_commit_head(&dev, &commit) == 0);
    assert(mock_free_mem_calls == 1 && mock_pin_put_calls == 1);
    assert(mem_armed.retained_scanout && mem_armed.retained_scanout_head_mask == 1U && mem_armed.mem.refcount == 1U);
    assert(pin_armed.retained && pin_armed.retained_head_mask == 1U && pin_armed.refs.refs == 2U);

    /* Case 4: Detach confirmed during kms_hw_commit_head() followed by -EBUSY cleanup error:
     * kms_commit_head() MUST still return -EBUSY AND release head 0's retained backing. */
    dev.heads[0].hw_scanout_armed = false;
    dev.heads[0].hw_detach_pending = true;
    mock_hw_commit_clear_detach_head = 0;
    mock_hw_commit_rc = -EBUSY;
    assert(kms_commit_head(&dev, &commit) == -EBUSY);
    assert((dev.detached_heads_since_reclaim & 1U) == 0U);
    assert(mock_free_mem_calls == 2 && mock_last_freed_mem == &mem_armed);
    assert(mock_last_freed_sgt == &sgt_armed && mock_last_freed_dma_dev == &dma_dev);
    assert(mock_pin_put_calls == 2 && mock_last_put_pin == &pin_armed && pin_armed.refs.refs == 1U);
    assert(!mem_armed.retained_scanout && mem_armed.retained_scanout_head_mask == 0U && mem_armed.mem.refcount == 0U);
    assert(!pin_armed.retained && pin_armed.retained_head_mask == 0U);
    mock_hw_commit_clear_detach_head = -1;

    /* Case 5: Shared backing retained on BOTH head 0 and head 1: stopping head 0 clears ONLY
     * head 0's bit (backing stays retained); stopping head 1 releases the backing exactly once. */
    struct nv_rs_kms_mem_entry mem_shared;
    struct nv_rs_kms_prime_pin pin_shared;
    struct sg_table sgt_shared = {{ 4 }};
    memset(&mem_shared, 0, sizeof(mem_shared));
    INIT_LIST_HEAD(&mem_shared.link);
    mem_shared.mem.refcount = 1U;
    list_add_tail(&mem_shared.link, &dev.mem_list);
    memset(&pin_shared, 0, sizeof(pin_shared));
    INIT_LIST_HEAD(&pin_shared.link);
    pin_shared.refs.refs = 1U;
    dev.heads[0].hw_detach_pending = true;
    dev.heads[1].hw_detach_pending = true;
    sgt_ptr = &sgt_shared;
    kms_retain_scanout_backing(&dev, 0U, &mem_shared.mem, &pin_shared, &sgt_ptr, &dma_dev);
    kms_retain_scanout_backing(&dev, 1U, &mem_shared.mem, &pin_shared, &sgt_ptr, &dma_dev);
    assert(sgt_ptr == NULL && mem_shared.sysmem_dma_sgt == &sgt_shared);
    assert(mem_shared.retained_scanout && mem_shared.retained_scanout_head_mask == 3U && mem_shared.mem.refcount == 2U);
    assert(pin_shared.retained && pin_shared.retained_head_mask == 3U && pin_shared.refs.refs == 2U);
    mem_shared.mem.refcount--;

    /* Stop head 0 only -> bit 0 clears, bit 1 stays, zero additional releases. */
    dev.heads[0].hw_detach_pending = false;
    mock_hw_commit_rc = 0;
    assert(kms_commit_head(&dev, &commit) == 0);
    assert(mock_free_mem_calls == 2 && mock_pin_put_calls == 2);
    assert(mem_shared.retained_scanout && mem_shared.retained_scanout_head_mask == 2U && mem_shared.mem.refcount == 1U);
    assert(pin_shared.retained && pin_shared.retained_head_mask == 2U && pin_shared.refs.refs == 2U);

    /* Stop head 1 -> releases mem1/pin1 (from Case 2) and mem_shared/pin_shared once each. */
    dev.heads[1].hw_detach_pending = false;
    commit.head = 1U;
    assert(kms_commit_head(&dev, &commit) == 0);
    assert(mock_free_mem_calls == 4 && mock_pin_put_calls == 4);
    {{
        int saw_mem1 = 0, saw_mem_shared = 0;
        for (int fi = 2; fi < 4; fi++) {{
            if (mock_freed_mems[fi] == &mem1) {{
                assert(mock_freed_sgts[fi] == &sgt1 && mock_freed_dma_devs[fi] == &dma_dev);
                saw_mem1++;
            }} else if (mock_freed_mems[fi] == &mem_shared) {{
                assert(mock_freed_sgts[fi] == &sgt_shared && mock_freed_dma_devs[fi] == &dma_dev);
                saw_mem_shared++;
            }}
        }}
        assert(saw_mem1 == 1 && saw_mem_shared == 1);
    }}
    assert(!mem_shared.retained_scanout && mem_shared.retained_scanout_head_mask == 0U && mem_shared.mem.refcount == 0U);
    assert(!pin_shared.retained && pin_shared.retained_head_mask == 0U && pin_shared.refs.refs == 1U);
    assert(!mem1.retained_scanout && mem1.retained_scanout_head_mask == 0U && mem1.mem.refcount == 0U);
    assert(!pin1.retained && pin1.retained_head_mask == 0U && pin1.refs.refs == 1U);

    /* Case 6: Successful detach-and-rearm during kms_hw_commit_head() (head 0 confirms
     * detach and re-arms hw_active/hw_scanout_armed before collection, so the stopped-head
     * fallback does NOT apply): kms_commit_head() MUST consume bit 0 of
     * detached_heads_since_reclaim and release the old backing + PRIME pin exactly once. */
    struct nv_rs_kms_mem_entry mem_rearm;
    struct nv_rs_kms_prime_pin pin_rearm;
    struct sg_table sgt_rearm = {{ 5 }};
    memset(&mem_rearm, 0, sizeof(mem_rearm));
    INIT_LIST_HEAD(&mem_rearm.link);
    mem_rearm.mem.refcount = 1U;
    list_add_tail(&mem_rearm.link, &dev.mem_list);
    memset(&pin_rearm, 0, sizeof(pin_rearm));
    INIT_LIST_HEAD(&pin_rearm.link);
    pin_rearm.refs.refs = 1U;
    dev.heads[0].hw_active = false;
    dev.heads[0].hw_scanout_armed = false;
    dev.heads[0].hw_detach_pending = true;
    sgt_ptr = &sgt_rearm;
    kms_retain_scanout_backing(&dev, 0U, &mem_rearm.mem, &pin_rearm, &sgt_ptr, &dma_dev);
    assert(sgt_ptr == NULL && mem_rearm.sysmem_dma_sgt == &sgt_rearm);
    assert(mem_rearm.retained_scanout && mem_rearm.retained_scanout_head_mask == 1U && mem_rearm.mem.refcount == 2U);
    assert(pin_rearm.retained && pin_rearm.retained_head_mask == 1U && pin_rearm.refs.refs == 2U);
    mem_rearm.mem.refcount--;

    commit.head = 0U;
    commit.enable = 1U;
    mock_hw_commit_rearm_head = 0;
    mock_hw_commit_rc = 0;
    assert(kms_commit_head(&dev, &commit) == 0);
    mock_hw_commit_rearm_head = -1;
    assert(dev.heads[0].hw_active && dev.heads[0].hw_scanout_armed && !dev.heads[0].hw_detach_pending);
    assert((dev.detached_heads_since_reclaim & 1U) == 0U);
    assert(mock_free_mem_calls == 5 && mock_last_freed_mem == &mem_rearm);
    assert(mock_last_freed_sgt == &sgt_rearm && mock_last_freed_dma_dev == &dma_dev);
    assert(mock_pin_put_calls == 5 && mock_last_put_pin == &pin_rearm && pin_rearm.refs.refs == 1U);
    assert(!mem_rearm.retained_scanout && mem_rearm.retained_scanout_head_mask == 0U && mem_rearm.mem.refcount == 0U);
    assert(!pin_rearm.retained && pin_rearm.retained_head_mask == 0U);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "scanout_backing_probe"
            subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                           input=harness, text=True, check=True)
            subprocess.run([probe], cwd=tmp, check=True, timeout=15)
