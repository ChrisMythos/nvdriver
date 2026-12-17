"""Compiled-C & static tests for Ada D3 GSP HPD/DP_IRQ event subscription, DP 1.4a DSC link-loss recovery, and HDR_OUTPUT_METADATA / Colorspace / max bpc / 0x0073_0288."""

from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
ABI_H = ROOT / "kernel-open/nvidia-modeset/nv_rs_kms_abi.h"
MODESET_C = ROOT / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"
DRM_C = ROOT / "kernel-open/nvidia-drm/nvidia_rs_drm.c"
GSP_ROUTE_RS = ROOT / "src/nvidia/kernel/gsp_route.rs"


def slice_between(text: str, start_marker: str, end_marker: str) -> str:
    start = text.index(start_marker)
    end = text.index(end_marker, start)
    return text[start:end]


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


class TestAdaDisplayD3HpdHdr(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.abi_src = ABI_H.read_text()
        cls.ms_src = MODESET_C.read_text()
        cls.drm_src = DRM_C.read_text()
        cls.gsp_route_src = GSP_ROUTE_RS.read_text()

    def test_abi_and_subscription_presence(self) -> None:
        self.assertIn("#define NV_RS_KMS_ABI_VERSION      3U", self.abi_src)
        self.assertIn("#define NV_RS_KMS_OPS_ABI_VERSION  NV_RS_KMS_ABI_VERSION", self.abi_src)
        self.assertIn("u8  max_bpc;", self.abi_src)
        self.assertIn("u8  link_status_bad;", self.abi_src)
        self.assertIn("struct nv_rs_kms_hdr_metadata", self.abi_src)
        self.assertIn("int (*get_dp_link_bad_mask)(struct nv_rs_kms_device *dev,", self.abi_src)

        # GSP-RM HOTPLUG=1 and DP_IRQ=7 subscription + public 0x0073012d + 0x00730288.
        self.assertIn("#define NV0073_CMD_SYSTEM_GET_HOTPLUG_UNPLUG_STATE 0x0073012dU", self.ms_src)
        self.assertIn("#define NV0073_CMD_SPECIFIC_SET_OD_PACKET     0x00730288U", self.ms_src)
        self.assertIn("#define NV01_EVENT_KERNEL_CALLBACK_EX         0x007eU", self.ms_src)
        self.assertIn("#define NV2080_NOTIFIERS_HOTPLUG              1U", self.ms_src)
        self.assertIn("#define NV2080_NOTIFIERS_DP_IRQ               7U", self.ms_src)
        self.assertIn("#define NV2080_CMD_EVENT_SET_NOTIFICATION     0x20800301U", self.ms_src)
        self.assertIn("NV_KMS_H_EVENT_HOTPLUG", self.ms_src)
        self.assertIn("NV_KMS_H_EVENT_DP_IRQ", self.ms_src)
        self.assertIn("kms_subscribe_subdevice_event_gsp", self.ms_src)
        self.assertIn("subscribed GSP %s", self.ms_src)
        self.assertIn("event subscribe failed", self.ms_src)
        self.assertIn("HPD work gpu=", self.ms_src)
        self.assertIn("cancel_work_sync(&dev->hpd_work);", self.ms_src)
        self.assertIn("cancel_delayed_work_sync(&dev->heads[i].hdr_sdr_work);", self.ms_src)

        # GSP-RM event forwarding sets NV01_EVENT_CLIENT_RM and propagates 0x7e/Subdevice/Display errors.
        self.assertIn("FLAG_CLIENT_RM", self.gsp_route_src)
        self.assertIn("prepare_gsp_event_alloc_params", self.gsp_route_src)
        self.assertIn("should_propagate_event_alloc_error", self.gsp_route_src)

        # DRM connector property attachment & atomic check.
        self.assertIn("drm_connector_attach_hdr_output_metadata_property(&nv_conn->base);", self.drm_src)
        self.assertIn("drm_connector_attach_colorspace_property(&nv_conn->base);", self.drm_src)
        self.assertIn("drm_connector_attach_max_bpc_property(&nv_conn->base, 8, 12);", self.drm_src)
        self.assertIn(".atomic_check = nv_rs_conn_atomic_check,", self.drm_src)
        self.assertIn("drm_connector_set_link_status_property(&nv_conn->base, st);", self.drm_src)
        self.assertIn("drm_kms_helper_hotplug_event(dev);", self.drm_src)
        hotplug_cb = slice_between(
            self.drm_src,
            "static void nv_rs_drm_cb_hotplug(",
            "static void nv_rs_drm_cb_vblank(",
        )
        self.assertIn("drm_dev_enter(dev, &idx)", hotplug_cb)
        self.assertIn("drm_dev_exit(idx);", hotplug_cb)
        mc_init = slice_between(
            self.drm_src,
            "static int nv_rs_setup_kms_objects(",
            "/* =====",
        )
        reset_pos = mc_init.find("drm_mode_config_reset(dev);")
        max_bpc_pos = mc_init.find("drm_connector_attach_max_bpc_property(")
        probe_pos = mc_init.find("drm_helper_probe_single_connector_modes(")
        self.assertNotEqual(reset_pos, -1)
        self.assertNotEqual(max_bpc_pos, -1)
        self.assertNotEqual(probe_pos, -1)
        self.assertLess(reset_pos, max_bpc_pos)
        self.assertLess(max_bpc_pos, probe_pos)

    def test_compiled_c_hpd_dp_irq_dsc_recovery_and_od_packets(self) -> None:
        packet_slice = slice_between(
            self.ms_src,
            "struct nv0073_set_od_packet_params {",
            "/* Unified head disable for kms_hw_commit_head(",
        )
        verify_fn = extract_function(self.ms_src, "static noinline bool kms_dp_verify_trained_link_gsp(")
        hpd_slice = slice_between(
            self.ms_src,
            "static void kms_hdr_sdr_work_fn(struct work_struct *work)\n{",
            "static int kms_enable_vblank(",
        )

        # Extract modeset callback & helper prototypes cleanly by compiling real slices under mocks.
        c_code = rf"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;
typedef struct {{ int v; }} atomic_t;
typedef struct {{ }} spinlock_t;
typedef struct {{ bool locked; }} mutex_t;
#define __iomem
#define noinline
#define __aligned(x) __attribute__((aligned(x)))
#define BUILD_BUG_ON(cond) ((void)sizeof(char[1 - 2 * !!(cond)]))
#define EINVAL 22
#define pr_info(...) do {{ if (0) (void)printf(__VA_ARGS__); }} while (0)
#define pr_warn(...) do {{ if (0) (void)printf(__VA_ARGS__); }} while (0)
#ifndef pr_warn_ratelimited
#define pr_warn_ratelimited(...) ((void)0)
#endif
#define readl(p) ((void)(p), 0U)
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define atomic_read(a) ((a)->v)
#define atomic_set(a, val) ((a)->v = (val))
#define spin_lock_init(l) ((void)(l))
#define spin_lock_irqsave(l, f) ((void)(l), (void)(f))
#define spin_unlock_irqrestore(l, f) ((void)(l), (void)(f))
static inline void mutex_lock(mutex_t *m) {{
    assert(!m->locked);
    m->locked = true;
}}
static inline void mutex_unlock(mutex_t *m) {{
    assert(m->locked);
    m->locked = false;
}}
#define down_read(l) ((void)(l))
#define up_read(l) ((void)(l))
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define msecs_to_jiffies(ms) (ms)
#define jiffies 0UL
#define jiffies_to_msecs(j) ((unsigned int)(j))
static inline void kms_warn_if_slow(const char *op, unsigned long t0, u32 a, u32 b) {{
    (void)op; (void)t0; (void)a; (void)b;
}}

struct work_struct {{ int dummy; }};
struct delayed_work {{ struct work_struct work; }};
struct workqueue_struct {{ int dummy; }};

#define NV_RS_KMS_MAX_HEADS 4U
#define NV_KMS_H_DISP_COMMON 0x00080003U
#define NV0073_CMD_SYSTEM_GET_CONNECT_STATE 0x00730108U
#define NV0073_CMD_SYSTEM_GET_HOTPLUG_UNPLUG_STATE 0x0073012dU
#define NV0073_CMD_SPECIFIC_SET_OD_PACKET 0x00730288U
#define NV0073_OD_PKT_TX_ENABLE (1U << 0)
#define NV0073_OD_PKT_TX_SINGLE_FRAME (1U << 2)
#define NV0073_OD_PKT_TX_INFOFRAME0 (0U << 8)
#define NV0073_OD_PKT_TX_INFOFRAME1 (1U << 8)
#define NV_DPCD14_DSC_ENABLE 0x00160U
#define NV_DPCD_LINK_STATUS_BASE 0x00200U
#define NV_DPCD_LINK_STATUS_LEN 6U
#define NVDISP_CORE_HEAD_BASE 0x2000U
#define NVDISP_HEAD_SET_PROCAMP 0x0000U
#define NVDISP_HEAD_SET_CONTROL_OR 0x0004U
#define NVDISP_SOR_PROTO_DP_A 0x8U
#define NVDISP_SOR_PROTO_DP_B 0x9U
#define NV_RS_KMS_CONN_DP 1U
#define NV_RS_KMS_CONN_HDMI 2U
#define NV_RS_KMS_CONN_EDP 3U
#define NV_RS_KMS_COLORSPACE_DEFAULT 0U
#define NV_RS_KMS_COLORSPACE_BT2020_RGB 3U
#define NV_RS_KMS_COLORSPACE_BT2020_YCC 4U

struct nv_rs_kms_mode_timings {{
    u32 pixel_clock_khz, hdisplay, hsync_start, hsync_end, htotal;
    u32 vdisplay, vsync_start, vsync_end, vtotal, flags;
}};
struct nv_rs_kms_hdr_metadata {{
    u8 enabled, eotf, metadata_type, pad;
    u16 display_primaries_x[3], display_primaries_y[3];
    u16 white_point_x, white_point_y;
    u16 max_display_mastering_luminance, min_display_mastering_luminance;
    u16 max_cll, max_fall;
}};
struct nv_rs_kms_head_commit {{
    u32 head, dpy_id, connector_type, sor_index;
    u8 enable, tearing, vrr_enabled, max_bpc;
    u16 vrr_min_hz;
    u8 colorspace, hdr_changed, colorspace_changed, pad2[3];
    struct nv_rs_kms_hdr_metadata hdr;
    struct nv_rs_kms_mode_timings mode;
    void *primary_mem;
    u64 primary_dma_addr;
    u32 fb_width, fb_height, fb_pitch, fb_format;
    u64 fb_modifier;
    u32 fb_offset;
    void *cursor_mem;
    s32 cursor_x, cursor_y;
    u32 cursor_w, cursor_h;
}};
struct nv_rs_dp_dsc_plan {{ u32 dsc_enabled, link_bw, lane_count; }};
struct nv_rs_dp_link_prep {{ u32 dummy; }};
struct nv_rs_modeset_dma_buf {{ void *cpu_va; }};
struct nv_rs_kms_device;
struct nv_rs_kms_head_state {{
    struct nv_rs_kms_device *dev;
    u32 head, hw_dpy_id, hw_sor, hw_sor_proto, hw_conn_type;
    bool hw_active, hw_2heads1or, hw_detach_pending, hw_dsc_enabled;
    u8 hw_primary, hw_secondary, hw_bpc, hw_colorspace;
    u8 hw_dp_link_bw, hw_dp_lanes;
    bool hdr_sdr_transitioning;
    struct nv_rs_kms_hdr_metadata hw_hdr;
    struct nv_rs_dp_dsc_plan hw_dsc_plan;
    struct nv_rs_dp_dsc_plan pending_dsc_plan;
    struct nv_rs_dp_link_prep pending_dp_prep;
    struct nv_rs_kms_mode_timings hw_mode;
    struct delayed_work hdr_sdr_work;
}};
struct nv_rs_kms_device {{
    u32 gpu_id, h_client, num_heads;
    bool rm_disp_ready, has_physical_connectors, hw_channels_ready;
    struct {{ u32 core_channel_class; }} caps;
    void *disp_bar0;
    struct nv_rs_modeset_dma_buf core_pb;
    u32 core_put;
    atomic_t closing;
    spinlock_t hpd_work_lock;
    mutex_t commit_lock;
    u32 pending_hotplug_plug_mask, pending_hotplug_unplug_mask, pending_dp_irq_mask;
    bool pending_hotplug_query;
    u32 dp_link_bad_mask;
    u32 dsc_teardown_sink_mask, dsc_teardown_fec_mask, dsc_teardown_fec_ready_mask;
    u64 dsc_teardown_gen;
    struct work_struct hpd_work;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
}};
struct nv0073_get_connect_state_params {{
    u32 sub_device_instance, flags, display_mask, retry_time_ms;
}};

static bool readonly_probe = false;
static struct workqueue_struct fake_wq;
static struct workqueue_struct *nv_rs_kms_wq = &fake_wq;
static mutex_t nv_rs_kms_lock;
static int nv_rs_drm_cbs_rwsem = 0;
static bool nv_rs_drm_cbs_set = true;

/* Mock state */
static u8 mock_dpcd_200[6];
static u8 mock_dpcd_100[2] = {{ 0x1e, 0x04 }};
static u8 mock_dpcd_160 = 0x01;
static u32 mock_dpcd_200_nacks = 0;
static u32 mock_msleep_calls = 0;
static u32 mod_delayed_work_calls = 0;
static u32 mock_hotplug_plug = 0, mock_hotplug_unplug = 0, mock_connect_mask = 0;
static bool mock_retrain_succeeds = true;
static u32 retrain_calls = 0;
static u32 dsc_push_calls = 0;
static u32 core_update_calls = 0;
static u32 broadcast_calls = 0;
static u32 drm_hotplug_calls = 0;
static u32 last_drm_hotplug_mask = 0;
static u32 od_pkt_calls = 0;
struct recorded_od_pkt {{
    u32 dpy_id, tx_ctrl, size;
    u8 a_packet[36];
}};
static struct recorded_od_pkt recorded_od[8];
static u32 last_pb_methods[32];
static u32 last_pb_vals[32];
static u32 pb_push_idx = 0;

static void mock_drm_hotplug(u32 gpu_id, u32 dpy_mask) {{
    (void)gpu_id;
    drm_hotplug_calls++;
    last_drm_hotplug_mask = dpy_mask;
}}
static struct {{ void (*hotplug)(u32, u32); }} nv_rs_drm_cbs = {{ .hotplug = mock_drm_hotplug }};
static void nv_rs_modeset_broadcast_hotplug_event(u32 gpu_id, u32 dpy_mask) {{
    (void)gpu_id; (void)dpy_mask; broadcast_calls++;
}}
static u32 kms_rm_control(u32 h_client, u32 h_object, u32 cmd, void *params, u32 size) {{
    (void)h_client; (void)h_object;
    if (cmd == NV0073_CMD_SYSTEM_GET_HOTPLUG_UNPLUG_STATE) {{
        u32 *w = params;
        assert(size == 16U);
        w[2] = mock_hotplug_plug;
        w[3] = mock_hotplug_unplug;
        return 0U;
    }}
    if (cmd == NV0073_CMD_SYSTEM_GET_CONNECT_STATE) {{
        struct nv0073_get_connect_state_params *cs = params;
        cs->display_mask = mock_connect_mask;
        return 0U;
    }}
    if (cmd == NV0073_CMD_SPECIFIC_SET_OD_PACKET) {{
        const u8 *b = params;
        assert(size == 60U);
        if (od_pkt_calls < 8U) {{
            struct recorded_od_pkt *r = &recorded_od[od_pkt_calls];
            memcpy(&r->dpy_id, b + 4, 4);
            memcpy(&r->tx_ctrl, b + 8, 4);
            memcpy(&r->size, b + 12, 4);
            memcpy(r->a_packet, b + 21, 36);
        }}
        od_pkt_calls++;
        return 0U;
    }}
    return 0xffffffffU;
}}
static bool kms_dp_aux_transfer_gsp(struct nv_rs_kms_device *dev, u32 dpy_id,
                                    u32 addr, u8 *data, u32 len, bool is_write) {{
    (void)dev; (void)dpy_id;
    if (!is_write && addr == NV_DPCD_LINK_STATUS_BASE && len == 6U) {{
        if (mock_dpcd_200_nacks > 0U) {{
            mock_dpcd_200_nacks--;
            return false;
        }}
        memcpy(data, mock_dpcd_200, 6U);
        return true;
    }}
    if (!is_write && addr == 0x00100U && len == 2U) {{
        memcpy(data, mock_dpcd_100, 2U);
        return true;
    }}
    if (!is_write && addr == NV_DPCD14_DSC_ENABLE && len == 1U) {{
        *data = mock_dpcd_160;
        return true;
    }}
    return false;
}}
static u32 kms_dp14_norm_lanes(u8 raw) {{ u32 l = raw & 0x1fU; return l ? l : 4U; }}
static bool nvdisp_fourcc_is_10bpc(u32 fmt) {{ return fmt == 10U; }}
static void msleep(unsigned int ms) {{ (void)ms; mock_msleep_calls++; }}
static void mod_delayed_work(void *wq, struct delayed_work *d, unsigned long j) {{
    (void)wq; (void)d; (void)j;
    mod_delayed_work_calls++;
}}
static bool nvdisp_pb_make_room(void *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 n) {{
    (void)c; (void)pb; (void)put; (void)n; return true;
}}
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 m, u32 v) {{
    (void)pb; *put += 8U;
    if (pb_push_idx < 32U) {{
        last_pb_methods[pb_push_idx] = m;
        last_pb_vals[pb_push_idx] = v;
        pb_push_idx++;
    }}
}}
static void kms_hw_push_dsc_core(struct nv_rs_kms_device *d, u32 hb, const struct nv_rs_dp_dsc_plan *p) {{
    (void)d; (void)hb; (void)p; dsc_push_calls++;
}}
static void kms_hw_push_core_update(struct nv_rs_kms_device *d, u32 a, u32 b) {{
    (void)d; (void)a; (void)b; core_update_calls++;
}}
static void nvdisp_pb_kickoff(void *c, u32 p) {{ (void)c; (void)p; }}
static bool nvdisp_pb_wait_idle(void *c, u32 p) {{ (void)c; (void)p; return true; }}
static inline bool nvdisp_core_is_c9_plus(const struct nv_rs_kms_device *dev) {{
    return dev->caps.core_channel_class >= 0xc97dU;
}}
static bool kms_dp_prepare_link_gsp(struct nv_rs_kms_device *dev, u32 dpy_id, u32 sor,
                                    const struct nv_rs_kms_mode_timings *m, u64 pclk_hz,
                                    bool is_10bpc, bool two_head_one_or,
                                    struct nv_rs_dp_link_prep *prep,
                                    struct nv_rs_dp_dsc_plan *out_plan) {{
    (void)dpy_id; (void)sor; (void)m; (void)pclk_hz; (void)is_10bpc; (void)two_head_one_or; (void)prep; (void)out_plan;
    assert(!nv_rs_kms_lock.locked);
    assert(dev->commit_lock.locked);
    mutex_lock(&nv_rs_kms_lock);
    mutex_unlock(&nv_rs_kms_lock);
    return true;
}}
static bool kms_train_dp_link_prepared_gsp(struct nv_rs_kms_device *dev, u32 dpy_id, u32 sor, u32 head,
                                           u32 sor_proto, const struct nv_rs_kms_mode_timings *m,
                                           u64 pclk_hz, bool is_10bpc, bool prev_dsc,
                                           bool two_head_one_or,
                                           const struct nv_rs_dp_link_prep *prep,
                                           struct nv_rs_dp_dsc_plan *out_plan) {{
    (void)dpy_id; (void)sor; (void)head; (void)sor_proto; (void)m; (void)pclk_hz; (void)is_10bpc; (void)two_head_one_or; (void)prep;
    assert(!nv_rs_kms_lock.locked);
    assert(dev->commit_lock.locked);
    mutex_lock(&nv_rs_kms_lock);
    mutex_unlock(&nv_rs_kms_lock);
    retrain_calls++;
    if (!mock_retrain_succeeds)
        return false;
    if (prev_dsc) {{
        out_plan->dsc_enabled = 1U;
        out_plan->link_bw = 0x1eU;
        out_plan->lane_count = 4U;
        mock_dpcd_160 = 0x01U;
        mock_dpcd_200[2] = 0x77U;
        mock_dpcd_200[3] = 0x77U;
        mock_dpcd_200[4] = 0x01U;
    }}
    return true;
}}

static bool kms_dpcd_link_healthy(const u8 link_status[NV_DPCD_LINK_STATUS_LEN],
                                  u32 lane_count, bool check_dsc, u8 dsc_enable);
{verify_fn}
{packet_slice}
{hpd_slice}

int main(void) {{
    /* 1. Verify exact 60B NV0073_CTRL_SPECIFIC_SET_OD_PACKET_PARAMS layout. */
    assert(sizeof(struct nv0073_set_od_packet_params) == 60U);
    assert(offsetof(struct nv0073_set_od_packet_params, a_packet) == 21U);

    /* 2. Verify DP 10-bpc & BT.2020 HDR commitment helpers. */
    struct nv_rs_kms_device dev;
    memset(&dev, 0, sizeof(dev));
    dev.gpu_id = 0x100;
    dev.h_client = 0xc1d00001U;
    dev.num_heads = 4U;
    dev.rm_disp_ready = true;
    dev.has_physical_connectors = true;
    dev.hw_channels_ready = true;
    dev.caps.core_channel_class = 0xc77dU;
    dev.disp_bar0 = (void *)0x1;
    dev.core_pb.cpu_va = (void *)0x1;

    struct nv_rs_kms_head_commit c;
    memset(&c, 0, sizeof(c));
    c.hdr.enabled = 1U;
    c.hdr.eotf = 2U;
    c.hdr.display_primaries_x[0] = 35400U;
    c.hdr.display_primaries_y[0] = 14600U;
    c.hdr.white_point_x = 15635U;
    c.hdr.white_point_y = 16450U;
    c.hdr.max_display_mastering_luminance = 1000U;
    c.hdr.min_display_mastering_luminance = 1U;
    c.hdr.max_cll = 1000U;
    c.hdr.max_fall = 400U;
    c.colorspace = NV_RS_KMS_COLORSPACE_BT2020_RGB;
    c.max_bpc = 10U;
    assert(kms_head_commit_wants_10bpc(&c));
    c.max_bpc = 8U;
    assert(!kms_head_commit_wants_10bpc(&c));

    u32 ctrl_or = kms_head_ctrl_or_val(&dev, &c.mode, NV_RS_KMS_CONN_DP,
                                       NV_RS_KMS_COLORSPACE_BT2020_RGB, true);
    /* BPP_30_444 (0x50) | COLOR_SPACE_OVERRIDE (1<<24) | FLAG (1<<23) | EXT_PACKET_WIN_NONE (0x3f<<26). */
    assert((ctrl_or & 0xf0U) == 0x50U);
    assert((ctrl_or & ((1U << 24) | (1U << 23))) == ((1U << 24) | (1U << 23)));

    /* 3. Verify DP HDR10 SDP + VSC SDP + HDMI DRM InfoFrame packet emission via 0x0073_0288. */
    struct nv_rs_kms_head_state *hs = &dev.heads[1];
    hs->dev = &dev;
    hs->head = 1U;
    hs->hw_active = true;
    hs->hw_dpy_id = 0x200U;
    hs->hw_sor = 0U;
    hs->hw_sor_proto = NVDISP_SOR_PROTO_DP_A;
    hs->hw_conn_type = NV_RS_KMS_CONN_DP;
    hs->hw_dsc_enabled = true;
    hs->hw_dsc_plan.dsc_enabled = 1U;
    hs->hw_dsc_plan.lane_count = 4U;
    hs->hw_bpc = 10U;
    hs->hw_colorspace = NV_RS_KMS_COLORSPACE_BT2020_RGB;
    hs->hw_hdr = c.hdr;
    hs->hw_mode.pixel_clock_khz = 1182000U;

    od_pkt_calls = 0;
    kms_apply_head_color_and_hdr_gsp(&dev, hs, false);
    assert(od_pkt_calls == 2U);
    /* Packet 0: DP HDR DRM InfoFrame SDP (INFOFRAME1 = 0x101). */
    assert(recorded_od[0].dpy_id == 0x200U);
    assert(recorded_od[0].tx_ctrl == 0x101U);
    assert(recorded_od[0].size == 32U);
    assert(recorded_od[0].a_packet[0] == 0x00U && recorded_od[0].a_packet[1] == 0x87U);
    assert(recorded_od[0].a_packet[4] == 0x01U && recorded_od[0].a_packet[5] == 26U);
    assert(recorded_od[0].a_packet[6] == 2U);
    /* Packet 1: DP VSC SDP (INFOFRAME0 = 0x001, BT2020_RGB=0x06, 10bpc=0x02). */
    assert(recorded_od[1].tx_ctrl == 0x001U);
    assert(recorded_od[1].size == 23U);
    assert(recorded_od[1].a_packet[1] == 0x07U && recorded_od[1].a_packet[2] == 0x05U);
    assert(recorded_od[1].a_packet[4 + 16] == 0x06U && recorded_od[1].a_packet[4 + 17] == 0x02U);

    /* SDR transition timer switches from EVERY_FRAME (0x101) to SINGLE_FRAME (0x105). */
    c.hdr.enabled = 0U;
    mod_delayed_work_calls = 0U;
    kms_head_update_hdr_colorspace(&dev, hs, &c);
    assert(hs->hdr_sdr_transitioning);
    assert(mod_delayed_work_calls == 1U);
    od_pkt_calls = 0;
    kms_apply_head_color_and_hdr_gsp(&dev, hs, false);
    assert(recorded_od[0].tx_ctrl == 0x101U && recorded_od[0].a_packet[6] == 0U);
    od_pkt_calls = 0;
    kms_hdr_sdr_work_fn(&hs->hdr_sdr_work.work);
    assert(!hs->hdr_sdr_transitioning);
    assert(recorded_od[0].tx_ctrl == 0x105U && recorded_od[0].a_packet[6] == 0U);
    /* Closing device suppresses delayed SDR work scheduling. */
    atomic_set(&dev.closing, 1);
    hs->hw_hdr.enabled = 1U;
    mod_delayed_work_calls = 0U;
    kms_head_update_hdr_colorspace(&dev, hs, &c);
    assert(mod_delayed_work_calls == 0U);
    atomic_set(&dev.closing, 0);
    c.hdr.enabled = 1U;
    kms_head_update_hdr_colorspace(&dev, hs, &c);
    assert(!hs->hdr_sdr_transitioning);

    /* HDMI DRM InfoFrame checksum check. */
    od_pkt_calls = 0;
    kms_send_hdmi_hdr_infoframe_gsp(&dev, 0x400U, &c.hdr, false);
    assert(od_pkt_calls == 1U && recorded_od[0].size == 30U);
    u8 csum = 0;
    for (int i = 0; i < 30; i++) csum += recorded_od[0].a_packet[i];
    assert(csum == 0U);

    /* 4. Benign DP_IRQ on active head with healthy link + DSC must NOT retrain or spam hotplug. */
    hs->hw_hdr = c.hdr;
    mock_dpcd_200[2] = 0x77U;
    mock_dpcd_200[3] = 0x77U;
    mock_dpcd_200[4] = 0x01U;
    mock_dpcd_160 = 0x01U;
    retrain_calls = 0;
    drm_hotplug_calls = 0;
    dev.pending_dp_irq_mask = 0x200U;
    kms_hpd_work_fn(&dev.hpd_work);
    assert(retrain_calls == 0U);
    assert(dev.dp_link_bad_mask == 0U);
    assert(drm_hotplug_calls == 0U);

    /* 4b. DP_IRQ clearing a pre-existing dp_link_bad_mask (BAD -> GOOD) MUST emit hotplug. */
    dev.dp_link_bad_mask = 0x200U;
    drm_hotplug_calls = 0;
    dev.pending_dp_irq_mask = 0x200U;
    kms_hpd_work_fn(&dev.hpd_work);
    assert(retrain_calls == 0U);
    assert(dev.dp_link_bad_mask == 0U);
    assert(drm_hotplug_calls == 1U);

    /* 4c. DP_IRQ on an inactive connector bit MUST emit hotplug. */
    drm_hotplug_calls = 0;
    dev.pending_dp_irq_mask = 0x400U;
    kms_hpd_work_fn(&dev.hpd_work);
    assert(drm_hotplug_calls == 1U);

    /* 5. AW3225QF HDR switch drops DPCD 0x160 (DSC_ENABLE=0) + lane sync -> automatic recovery! */
    mock_dpcd_160 = 0x00U;
    mock_dpcd_200[2] = 0x11U;
    pb_push_idx = 0;
    dsc_push_calls = 0;
    core_update_calls = 0;
    od_pkt_calls = 0;
    dev.pending_dp_irq_mask = 0x200U;
    kms_hpd_work_fn(&dev.hpd_work);
    assert(retrain_calls == 1U);
    assert(dsc_push_calls == 1U);
    assert(core_update_calls == 1U);
    assert(od_pkt_calls >= 2U);
    assert(dev.dp_link_bad_mask == 0U);
    assert(mock_dpcd_160 == 0x01U);

    /* 6. Failed recovery marks dp_link_bad_mask; subsequent HPD query (0x0073_012d) recovers BAD -> GOOD. */
    mock_retrain_succeeds = false;
    mock_dpcd_160 = 0x00U;
    dev.pending_dp_irq_mask = 0x200U;
    kms_hpd_work_fn(&dev.hpd_work);
    assert((dev.dp_link_bad_mask & 0x200U) != 0U);
    u32 bad = 0;
    assert(kms_get_dp_link_bad_mask(&dev, &bad) == 0 && (bad & 0x200U) != 0U);

    mock_retrain_succeeds = true;
    mock_hotplug_plug = 0x200U;
    dev.pending_hotplug_query = true;
    kms_hpd_work_fn(&dev.hpd_work);
    assert((dev.dp_link_bad_mask & 0x200U) == 0U);
    assert(last_drm_hotplug_mask == 0x200U);

    /* 7. GET_HOTPLUG_UNPLUG_STATE 0/0 falls back to GET_CONNECT_STATE -> out_probe (no blind retrain). */
    mock_hotplug_plug = 0U;
    mock_hotplug_unplug = 0U;
    mock_connect_mask = 0x200U;
    u32 qp = 0, qu = 0, qpr = 0;
    kms_query_hotplug_unplug_state_gsp(&dev, &qp, &qu, &qpr);
    assert(qp == 0U && qu == 0U && qpr == 0x200U);
    retrain_calls = 0U;
    mock_dpcd_200[2] = 0x77U;
    mock_dpcd_200[3] = 0x77U;
    mock_dpcd_200[4] = 0x01U;
    mock_dpcd_160 = 0x01U;
    dev.pending_hotplug_query = true;
    kms_hpd_work_fn(&dev.hpd_work);
    assert(retrain_calls == 0U);

    /* 7b. Routine HPD plug bounce (force_retrain=true) on an already-healthy link must NOT retrain,
     * must clear dp_link_bad_mask, and must refresh HDR/InfoFrame metadata non-destructively. */
    dev.dp_link_bad_mask = 0x200U;
    mock_dpcd_200[0] = 0x41U;
    mock_dpcd_200[1] = 0x00U;
    mock_dpcd_200[2] = 0x77U;
    mock_dpcd_200[3] = 0x77U;
    mock_dpcd_200[4] = 0x81U;
    mock_dpcd_160 = 0x01U;
    retrain_calls = 0U;
    od_pkt_calls = 0U;
    mutex_lock(&dev.commit_lock);
    assert(!kms_dp_recover_active_head_gsp(&dev, hs, true));
    mutex_unlock(&dev.commit_lock);
    assert(retrain_calls == 0U);
    assert(dev.dp_link_bad_mask == 0U);
    assert(od_pkt_calls >= 2U);

    /* 7c. Dropped dsc_160 (or bad DPCD 0x200) on DSC head STILL retrains even with force_retrain=true. */
    mock_dpcd_160 = 0x00U;
    retrain_calls = 0U;
    mutex_lock(&dev.commit_lock);
    assert(kms_dp_recover_active_head_gsp(&dev, hs, true));
    mutex_unlock(&dev.commit_lock);
    assert(retrain_calls == 1U);
    assert(mock_dpcd_160 == 0x01U);

    /* 8. Transient DPCD 0x200 AUX NACK retries cleanly; sustained NACK still retrains on force_retrain=true. */
    mock_dpcd_200_nacks = 2U;
    mock_msleep_calls = 0U;
    retrain_calls = 0U;
    mutex_lock(&dev.commit_lock);
    assert(!kms_dp_recover_active_head_gsp(&dev, hs, false));
    mutex_unlock(&dev.commit_lock);
    assert(mock_msleep_calls == 2U);
    assert(retrain_calls == 0U);
    assert((dev.dp_link_bad_mask & 0x200U) == 0U);

    mock_dpcd_200_nacks = 10U;
    mock_msleep_calls = 0U;
    mock_retrain_succeeds = true;
    retrain_calls = 0U;
    mutex_lock(&dev.commit_lock);
    assert(kms_dp_recover_active_head_gsp(&dev, hs, true));
    mutex_unlock(&dev.commit_lock);
    assert(mock_msleep_calls == 2U);
    assert(retrain_calls == 1U);
    assert((dev.dp_link_bad_mask & 0x200U) == 0U);
    mock_dpcd_200_nacks = 0U;

    /* 9. Unplug clears stale sink DSC/FEC-ready masks without touching GPU FEC mask. */
    dev.dp_link_bad_mask = 0x200U;
    dev.dsc_teardown_sink_mask = 0x200U;
    dev.dsc_teardown_fec_mask = 0x200U;
    dev.dsc_teardown_fec_ready_mask = 0x200U;
    dev.pending_hotplug_unplug_mask = 0x200U;
    kms_hpd_work_fn(&dev.hpd_work);
    assert(dev.dp_link_bad_mask == 0U);
    assert(dev.dsc_teardown_sink_mask == 0U);
    assert(dev.dsc_teardown_fec_ready_mask == 0U);
    assert(dev.dsc_teardown_fec_mask == 0x200U);
    assert(!dev.commit_lock.locked && !nv_rs_kms_lock.locked);

    printf("ALL_D3_MODESET_CHECKS_PASSED\\n");
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "test_d3_modeset.c"
            exe = Path(tmpdir) / "test_d3_modeset"
            src.write_text(c_code)
            subprocess.run(["gcc", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)], check=True)
            out = subprocess.check_output([str(exe)], text=True)
            self.assertIn("ALL_D3_MODESET_CHECKS_PASSED", out)

    def test_compiled_drm_hdr_validation_and_atomic_check(self) -> None:
        drm_hdr_slice = slice_between(
            self.drm_src,
            "static int nv_rs_drm_colorspace_to_kms(",
            "static const struct drm_connector_helper_funcs nv_rs_conn_helper_funcs",
        )
        mc_init_tail = slice_between(
            self.drm_src,
            "\tdrm_mode_config_reset(dev);\n",
            "\tmutex_lock(&dev->mode_config.mutex);",
        )
        self.assertIn("drm_connector_attach_max_bpc_property(", mc_init_tail)
        c_code = rf"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef int32_t s32;
#define min_t(t, a, b) ((t)(a) < (t)(b) ? (t)(a) : (t)(b))
#define IS_ERR(p) ((uintptr_t)(p) >= (uintptr_t)-4095)
#define PTR_ERR(p) ((int)(long)(intptr_t)(p))

#define HDMI_STATIC_METADATA_TYPE1 0
#define NV_RS_KMS_COLORSPACE_DEFAULT     0U
#define NV_RS_KMS_COLORSPACE_BT601       1U
#define NV_RS_KMS_COLORSPACE_BT709       2U
#define NV_RS_KMS_COLORSPACE_BT2020_RGB  3U
#define NV_RS_KMS_COLORSPACE_BT2020_YCC  4U

enum drm_colorspace {{
    DRM_MODE_COLORIMETRY_DEFAULT = 0,
    DRM_MODE_COLORIMETRY_BT709_YCC = 2,
    DRM_MODE_COLORIMETRY_OPRGB = 7,
    DRM_MODE_COLORIMETRY_BT2020_RGB = 9,
    DRM_MODE_COLORIMETRY_BT2020_YCC = 10,
    DRM_MODE_COLORIMETRY_BT601_YCC = 15,
}};
struct hdr_metadata_infoframe {{
    u8 eotf, metadata_type;
    struct {{ u16 x, y; }} display_primaries[3];
    struct {{ u16 x, y; }} white_point;
    u16 max_display_mastering_luminance, min_display_mastering_luminance;
    u16 max_cll, max_fall;
}};
struct hdr_output_metadata {{
    u32 metadata_type;
    union {{ struct hdr_metadata_infoframe hdmi_metadata_type1; }};
}};
struct drm_property_blob {{
    u32 id;
    size_t length;
    void *data;
}};
struct drm_crtc {{ int dummy; }};
struct drm_crtc_state {{ int dummy; }};
struct drm_connector {{
    struct {{ u32 bpc; }} display_info;
    u32 max_bpc;
}};
struct drm_connector_state {{
    struct drm_crtc *crtc;
    enum drm_colorspace colorspace;
    u8 max_requested_bpc;
    struct drm_property_blob *hdr_output_metadata;
}};
typedef struct {{
    struct drm_connector_state *old_cs, *new_cs;
    struct drm_crtc_state *crtc_state;
    int get_crtc_calls;
}} nv_rs_drm_atomic_state_t;

struct nv_rs_kms_hdr_metadata {{
    u8 enabled, eotf, metadata_type, pad;
    u16 display_primaries_x[3], display_primaries_y[3];
    u16 white_point_x, white_point_y;
    u16 max_display_mastering_luminance, min_display_mastering_luminance;
    u16 max_cll, max_fall;
}};
struct nv_rs_kms_head_commit {{
    u8 max_bpc, colorspace, hdr_changed, colorspace_changed;
    struct nv_rs_kms_hdr_metadata hdr;
}};

static struct drm_connector_state *drm_atomic_get_new_connector_state(
    nv_rs_drm_atomic_state_t *s, struct drm_connector *c) {{ (void)c; return s->new_cs; }}
static struct drm_connector_state *drm_atomic_get_old_connector_state(
    nv_rs_drm_atomic_state_t *s, struct drm_connector *c) {{ (void)c; return s->old_cs; }}
static struct drm_crtc_state *drm_atomic_get_crtc_state(
    nv_rs_drm_atomic_state_t *s, struct drm_crtc *crtc) {{
    (void)crtc;
    s->get_crtc_calls++;
    return s->crtc_state;
}}
static bool drm_connector_atomic_hdr_metadata_equal(struct drm_connector_state *a,
                                                    struct drm_connector_state *b) {{
    if (!a->hdr_output_metadata && !b->hdr_output_metadata) return true;
    if (!a->hdr_output_metadata || !b->hdr_output_metadata) return false;
    return a->hdr_output_metadata->id == b->hdr_output_metadata->id;
}}

{drm_hdr_slice}

int main(void) {{
    struct drm_connector conn = {{ .display_info = {{ .bpc = 10U }}, .max_bpc = 12U }};
    struct drm_crtc crtc;
    struct drm_crtc_state crtc_st;
    struct hdr_output_metadata meta;
    memset(&meta, 0, sizeof(meta));
    meta.metadata_type = 0U; /* HDMI_STATIC_METADATA_TYPE1 */
    meta.hdmi_metadata_type1.eotf = 2U;
    meta.hdmi_metadata_type1.max_display_mastering_luminance = 1000U;
    meta.hdmi_metadata_type1.max_cll = 1000U;
    meta.hdmi_metadata_type1.max_fall = 400U;

    struct drm_property_blob blob = {{ .id = 42U, .length = sizeof(meta), .data = &meta }};
    struct drm_connector_state old_cs = {{ .crtc = &crtc, .colorspace = DRM_MODE_COLORIMETRY_DEFAULT, .max_requested_bpc = 12U }};
    struct drm_connector_state new_cs = {{ .crtc = &crtc, .colorspace = DRM_MODE_COLORIMETRY_BT2020_RGB, .max_requested_bpc = 12U, .hdr_output_metadata = &blob }};
    nv_rs_drm_atomic_state_t st = {{ .old_cs = &old_cs, .new_cs = &new_cs, .crtc_state = &crtc_st }};

    /* Valid HDR + BT2020_RGB pulls CRTC into atomic commit and clamps max_bpc to EDID 10. */
    assert(nv_rs_conn_atomic_check(&conn, &st) == 0);
    assert(st.get_crtc_calls == 1);

    struct nv_rs_kms_head_commit commit;
    memset(&commit, 0, sizeof(commit));
    nv_rs_fill_conn_commit_props(&conn, &old_cs, &new_cs, &commit);
    assert(commit.max_bpc == 10U);
    assert(commit.colorspace == NV_RS_KMS_COLORSPACE_BT2020_RGB);
    assert(commit.hdr_changed == 1U && commit.colorspace_changed == 1U);
    assert(commit.hdr.enabled == 1U && commit.hdr.eotf == 2U);
    assert(commit.hdr.max_display_mastering_luminance == 1000U);

    /* Invalid metadata_type or unsupported colorspace fails atomic_check with -EINVAL. */
    meta.metadata_type = 99U;
    assert(nv_rs_conn_atomic_check(&conn, &st) == -EINVAL);
    meta.metadata_type = 0U;
    new_cs.colorspace = DRM_MODE_COLORIMETRY_OPRGB;
    assert(nv_rs_conn_atomic_check(&conn, &st) == -EINVAL);

    /* Simulate drm_mode_config_reset() allocating connector->state strictly before max_bpc attach. */
    {{
        struct drm_connector_state reset_states[2];
        struct {{
            struct drm_connector base;
            struct drm_connector_state *state;
            struct {{ u32 type; }} info;
        }} conns[2];
        memset(reset_states, 0, sizeof(reset_states));
        memset(conns, 0, sizeof(conns));
        conns[0].info.type = 1U; /* DP */
        conns[1].info.type = 2U; /* HDMI */
        assert(conns[0].state == NULL && conns[1].state == NULL);
        /* drm_mode_config_reset(): */
        for (int ci = 0; ci < 2; ci++)
            conns[ci].state = &reset_states[ci];
        /* Post-reset attach loop: conn->state MUST be non-NULL (Linux 7.x requirement). */
        for (int ci = 0; ci < 2; ci++) {{
            assert(conns[ci].state != NULL);
            conns[ci].state->max_requested_bpc = 12U;
            conns[ci].base.max_bpc = 12U;
        }}
        assert(reset_states[0].max_requested_bpc == 12U);
        assert(reset_states[1].max_requested_bpc == 12U);
    }}

    printf("ALL_D3_DRM_CHECKS_PASSED\\n");
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "test_d3_drm.c"
            exe = Path(tmpdir) / "test_d3_drm"
            src.write_text(c_code)
            subprocess.run(["gcc", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)], check=True)
            out = subprocess.check_output([str(exe)], text=True)
            self.assertIn("ALL_D3_DRM_CHECKS_PASSED", out)

    def test_compiled_subdevice_event_subscription(self) -> None:
        sub_slice = slice_between(
            self.ms_src,
            "static bool kms_subscribe_subdevice_event_gsp(",
            "static bool kms_rm_alloc_disp_common(",
        )
        c_code = rf"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
#define pr_info(...) do {{ if (0) (void)printf(__VA_ARGS__); }} while (0)
#define pr_warn(...) do {{ if (0) (void)printf(__VA_ARGS__); }} while (0)
#define NV_KMS_H_SUBDEVICE 0x00080002U
#define NV01_EVENT_KERNEL_CALLBACK_EX 0x007eU
#define NV2080_NOTIFIERS_HOTPLUG 1U
#define NV2080_NOTIFIERS_DP_IRQ 7U
#define NV2080_EVENT_ACTION_REPEAT 2U
#define NV2080_CMD_EVENT_SET_NOTIFICATION 0x20800301U

struct nv_rs_kms_rm_kcb_ex {{
    void (*func)(void *arg, void *ev_data, u32 h_event, u32 data, u32 status);
    void *arg;
}};
struct nv_rs_kms_device {{ u32 gpu_id, h_client; }};

static u32 mock_alloc_rc = 0U, mock_ctrl_rc = 0U;
static u32 last_alloc_class = 0U, last_alloc_notify = 0U, last_ctrl_cmd = 0U;
static u32 last_ctrl_event = 0U, last_ctrl_action = 0U, last_ctrl_size = 0U;
static u64 last_alloc_data = 1ULL;
static u32 free_calls = 0U, last_freed = 0U;

static u32 kms_rm_alloc_sized(u32 h_root, u32 h_parent, u32 h_new, u32 h_class,
                              void *params, u32 params_size) {{
    u32 *w = params;
    (void)h_root; (void)h_parent; (void)h_new;
    assert(params_size == 24U);
    last_alloc_class = h_class;
    last_alloc_notify = w[3];
    memcpy(&last_alloc_data, &w[4], sizeof(last_alloc_data));
    return mock_alloc_rc;
}}
static u32 kms_rm_control(u32 h_client, u32 h_object, u32 cmd, void *params, u32 size) {{
    u32 *w = params;
    (void)h_client; (void)h_object;
    last_ctrl_cmd = cmd;
    last_ctrl_size = size;
    last_ctrl_event = w[0];
    last_ctrl_action = w[1];
    return mock_ctrl_rc;
}}
static void kms_rm_free(u32 h_root, u32 h_parent, u32 h_old) {{
    (void)h_root; (void)h_parent;
    free_calls++;
    last_freed = h_old;
}}
static void dummy_cb(void *a, void *e, u32 h, u32 d, u32 s) {{
    (void)a; (void)e; (void)h; (void)d; (void)s;
}}

{sub_slice}

int main(void) {{
    struct nv_rs_kms_device dev = {{ .gpu_id = 0x100U, .h_client = 0xc1d00001U }};
    struct nv_rs_kms_rm_kcb_ex cb = {{ 0 }};
    bool ok;

    /* 1. Alloc + ACTION_REPEAT succeed -> returns true with exact 24B/20B layouts. */
    ok = kms_subscribe_subdevice_event_gsp(&dev, 0x80070U, NV2080_NOTIFIERS_HOTPLUG,
                                           dummy_cb, &cb, "HOTPLUG");
    assert(ok);
    assert(last_alloc_class == NV01_EVENT_KERNEL_CALLBACK_EX);
    assert(last_alloc_notify == NV2080_NOTIFIERS_HOTPLUG);
    assert(last_alloc_data == (u64)(uintptr_t)&cb);
    assert(last_ctrl_cmd == NV2080_CMD_EVENT_SET_NOTIFICATION);
    assert(last_ctrl_size == 20U);
    assert(last_ctrl_event == NV2080_NOTIFIERS_HOTPLUG);
    assert(last_ctrl_action == NV2080_EVENT_ACTION_REPEAT);
    assert(free_calls == 0U);

    /* 2. Control rejected -> frees handle and returns false. */
    mock_ctrl_rc = 0x1eU;
    ok = kms_subscribe_subdevice_event_gsp(&dev, 0x80071U, NV2080_NOTIFIERS_DP_IRQ,
                                           dummy_cb, &cb, "DP_IRQ");
    assert(!ok);
    assert(free_calls == 1U && last_freed == 0x80071U);

    /* 3. Alloc rejected -> does not call control or free and returns false. */
    mock_ctrl_rc = 0U;
    mock_alloc_rc = 0x5dU;
    last_ctrl_cmd = 0U;
    ok = kms_subscribe_subdevice_event_gsp(&dev, 0x80070U, NV2080_NOTIFIERS_HOTPLUG,
                                           dummy_cb, &cb, "HOTPLUG");
    assert(!ok);
    assert(last_ctrl_cmd == 0U);
    assert(free_calls == 1U);

    printf("ALL_D3_SUBSCRIBE_CHECKS_PASSED\\n");
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "test_d3_sub.c"
            exe = Path(tmpdir) / "test_d3_sub"
            src.write_text(c_code)
            subprocess.run(["gcc", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)], check=True)
            out = subprocess.check_output([str(exe)], text=True)
            self.assertIn("ALL_D3_SUBSCRIBE_CHECKS_PASSED", out)

    def test_compiled_dsc_unplug_teardown(self) -> None:
        teardown_slice = slice_between(
            self.ms_src,
            "static bool kms_dp_is_dpy_connected_gsp(",
            "/* Issues NV0073_CTRL_CMD_DP_CTRL",
        )
        c_code = rf"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
#define pr_info(...) do {{ if (0) (void)printf(__VA_ARGS__); }} while (0)
#ifndef pr_warn_ratelimited
#define pr_warn_ratelimited(...) do {{ if (0) (void)printf(__VA_ARGS__); }} while (0)
#endif
#define NV_KMS_H_DISP_COMMON 0x00080003U
#define NV0073_CMD_SYSTEM_GET_CONNECT_STATE 0x00730108U
#define mutex_lock(m) ((void)(m))
#define mutex_unlock(m) ((void)(m))

static bool readonly_probe = false;
static int nv_rs_kms_lock = 0;

struct nv_rs_kms_device {{
    u32 h_client;
    u32 dsc_teardown_sink_mask, dsc_teardown_fec_mask, dsc_teardown_fec_ready_mask;
}};
struct nv0073_get_connect_state_params {{
    u32 sub_device_instance, flags, display_mask, retry_time_ms;
}};

static u32 mock_rm_status = 0U;
static u32 mock_connect_sequence[4] = {{ 0U, 0U, 0U, 0U }};
static u32 mock_connect_idx = 0U;
static u32 mock_connect_calls = 0U;
static bool mock_sink_dsc_ok = true;
static bool mock_fec_ok = true;
static bool mock_fec_ready_ok = true;
static u32 sink_dsc_calls = 0U, fec_calls = 0U, fec_ready_calls = 0U;
static u32 teardown_seq[8];
static u32 teardown_seq_len = 0U;

static u32 kms_rm_control(u32 h_client, u32 h_object, u32 cmd, void *params, u32 size) {{
    (void)h_client; (void)h_object; (void)size;
    assert(cmd == NV0073_CMD_SYSTEM_GET_CONNECT_STATE);
    mock_connect_calls++;
    if (mock_rm_status != 0U)
        return mock_rm_status;
    struct nv0073_get_connect_state_params *cs = params;
    u32 idx = mock_connect_idx < 4U ? mock_connect_idx++ : 3U;
    cs->display_mask = mock_connect_sequence[idx];
    return 0U;
}}
static bool kms_dp_set_sink_dsc_enable_gsp(struct nv_rs_kms_device *dev, u32 dpy_id, bool en) {{
    (void)dev; (void)dpy_id; (void)en;
    if (teardown_seq_len < 8U) teardown_seq[teardown_seq_len++] = 1U;
    sink_dsc_calls++;
    return mock_sink_dsc_ok;
}}
static bool kms_dp_configure_fec_gsp(struct nv_rs_kms_device *dev, u32 dpy_id, bool en) {{
    (void)dev; (void)dpy_id; (void)en;
    if (teardown_seq_len < 8U) teardown_seq[teardown_seq_len++] = 2U;
    fec_calls++;
    return mock_fec_ok;
}}
static bool kms_dp_clear_sink_fec_ready_gsp(struct nv_rs_kms_device *dev, u32 dpy_id) {{
    (void)dev; (void)dpy_id;
    if (teardown_seq_len < 8U) teardown_seq[teardown_seq_len++] = 3U;
    fec_ready_calls++;
    return mock_fec_ready_ok;
}}

{teardown_slice}

int main(void) {{
    struct nv_rs_kms_device dev;

    /* 1. Already disconnected (0x0073_0108 = 0): runs GPU FEC off, skips 0x160/0x120 AUX! */
    memset(&dev, 0, sizeof(dev));
    dev.h_client = 0xc1d00001U;
    dev.dsc_teardown_sink_mask = 0x2000U;
    dev.dsc_teardown_fec_mask = 0x2000U;
    dev.dsc_teardown_fec_ready_mask = 0x2000U;
    mock_rm_status = 0U;
    mock_connect_idx = 0U;
    mock_connect_sequence[0] = 0U;
    teardown_seq_len = 0U;
    assert(kms_dp_teardown_dsc_gsp(&dev, 0x2000U));
    assert(fec_calls == 1U);
    assert(sink_dsc_calls == 0U && fec_ready_calls == 0U);
    assert(teardown_seq_len == 1U && teardown_seq[0] == 2U);
    assert(dev.dsc_teardown_sink_mask == 0U);
    assert(dev.dsc_teardown_fec_mask == 0U);
    assert(dev.dsc_teardown_fec_ready_mask == 0U);

    /* 1b. Connected display keeps exact silicon-proven 0x160 -> GPU_FEC_OFF -> 0x120 order. */
    dev.dsc_teardown_sink_mask = 0x2000U;
    dev.dsc_teardown_fec_mask = 0x2000U;
    dev.dsc_teardown_fec_ready_mask = 0x2000U;
    mock_rm_status = 0U;
    mock_connect_idx = 0U;
    mock_connect_sequence[0] = 0x2000U;
    mock_sink_dsc_ok = true;
    mock_fec_ok = true;
    mock_fec_ready_ok = true;
    fec_calls = sink_dsc_calls = fec_ready_calls = 0U;
    teardown_seq_len = 0U;
    assert(kms_dp_teardown_dsc_gsp(&dev, 0x2000U));
    assert(teardown_seq_len == 3U);
    assert(teardown_seq[0] == 1U && teardown_seq[1] == 2U && teardown_seq[2] == 3U);
    assert(dev.dsc_teardown_sink_mask == 0U);
    assert(dev.dsc_teardown_fec_mask == 0U);
    assert(dev.dsc_teardown_fec_ready_mask == 0U);

    /* 2. Mid-AUX unplug race: connected before AUX, 0x160/0x120 fail, disconnected after AUX. */
    dev.dsc_teardown_sink_mask = 0x2000U;
    dev.dsc_teardown_fec_mask = 0x2000U;
    dev.dsc_teardown_fec_ready_mask = 0x2000U;
    mock_connect_idx = 0U;
    mock_connect_sequence[0] = 0x2000U;
    mock_connect_sequence[1] = 0U;
    mock_sink_dsc_ok = false;
    mock_fec_ready_ok = false;
    fec_calls = sink_dsc_calls = fec_ready_calls = 0U;
    assert(kms_dp_teardown_dsc_gsp(&dev, 0x2000U));
    assert(fec_calls == 1U && sink_dsc_calls == 1U && fec_ready_calls == 1U);
    assert(dev.dsc_teardown_sink_mask == 0U);
    assert(dev.dsc_teardown_fec_mask == 0U);
    assert(dev.dsc_teardown_fec_ready_mask == 0U);

    /* 3. Connected display with transient AUX NACK retains pending sink mask for retry. */
    dev.dsc_teardown_sink_mask = 0x2000U;
    dev.dsc_teardown_fec_mask = 0x2000U;
    dev.dsc_teardown_fec_ready_mask = 0x2000U;
    mock_connect_idx = 0U;
    mock_connect_sequence[0] = 0x2000U;
    mock_connect_sequence[1] = 0x2000U;
    mock_sink_dsc_ok = false;
    mock_fec_ready_ok = true;
    fec_calls = sink_dsc_calls = fec_ready_calls = 0U;
    assert(!kms_dp_teardown_dsc_gsp(&dev, 0x2000U));
    assert(dev.dsc_teardown_sink_mask == 0x2000U);
    assert(dev.dsc_teardown_fec_mask == 0U && dev.dsc_teardown_fec_ready_mask == 0U);

    /* 4. Transient RM failure on GET_CONNECT_STATE fails safe (assumes connected) and tries AUX. */
    dev.dsc_teardown_sink_mask = 0x2000U;
    dev.dsc_teardown_fec_mask = 0U;
    dev.dsc_teardown_fec_ready_mask = 0x2000U;
    mock_rm_status = 0x55U;
    mock_sink_dsc_ok = true;
    mock_fec_ready_ok = true;
    sink_dsc_calls = fec_ready_calls = 0U;
    assert(kms_dp_teardown_dsc_gsp(&dev, 0x2000U));
    assert(sink_dsc_calls == 1U && fec_ready_calls == 1U);
    assert(dev.dsc_teardown_sink_mask == 0U && dev.dsc_teardown_fec_ready_mask == 0U);

    printf("ALL_D3_UNPLUG_TEARDOWN_CHECKS_PASSED\\n");
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "test_d3_unplug.c"
            exe = Path(tmpdir) / "test_d3_unplug"
            src.write_text(c_code)
            subprocess.run(["gcc", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)], check=True)
            out = subprocess.check_output([str(exe)], text=True)
            self.assertIn("ALL_D3_UNPLUG_TEARDOWN_CHECKS_PASSED", out)

    def test_compiled_sor_flush_bimmediate_false_and_stream_order(self) -> None:
        flush_slice = slice_between(
            self.ms_src,
            "static bool kms_set_sor_flush_mode_mask_gsp(",
            "static bool kms_dp_powerdown_link_gsp(",
        )
        # Verify DSC & SST paths configure DP stream BEFORE kms_dp_flush_exit.
        train_slice = extract_function(
            self.ms_src,
            "static bool kms_train_dp_link_prepared_gsp(",
        )
        dsc_stream_pos = train_slice.index("stream_ok = kms_dp_config_stream_sst_gsp(")
        dsc_flush_exit_pos = train_slice.index("flush_ok = kms_dp_flush_exit(dev, sor, attached_flush_mask);")
        self.assertLess(dsc_stream_pos, dsc_flush_exit_pos)
        sst_stream_pos = train_slice.index("!kms_dp_config_stream_sst_gsp(")
        sst_flush_exit_pos = train_slice.index("flush_ok = kms_dp_flush_exit(dev, sor, attached_flush_mask);", dsc_flush_exit_pos + 1)
        self.assertLess(sst_stream_pos, sst_flush_exit_pos)

        c_code = rf"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
#define pr_warn(...) do {{ if (0) (void)printf(__VA_ARGS__); }} while (0)
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_KMS_H_NVDISPLAY 0x00080004U
#define NV5070_CMD_SET_SOR_FLUSH_MODE 0x50700457U

struct nv_rs_kms_device {{ u32 h_client; }};
static u32 mock_attached_mask = 0U;
static u32 flush_calls = 0U;
static u8 recorded_enable[4], recorded_bimm[4];
static u32 recorded_head_mask[4];

static u32 kms_hw_remaining_sor_mask(const struct nv_rs_kms_device *dev, u32 excl, u32 sor) {{
    (void)dev; (void)excl; (void)sor;
    return mock_attached_mask;
}}
static u32 kms_rm_control(u32 h_client, u32 h_obj, u32 cmd, void *params, u32 size) {{
    const u8 *b = params;
    (void)h_client; (void)h_obj;
    assert(cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && size == 20U);
    assert(flush_calls < 4U);
    recorded_enable[flush_calls] = b[0x08];
    recorded_bimm[flush_calls] = b[0x09];
    memcpy(&recorded_head_mask[flush_calls], b + 0x0c, 4U);
    flush_calls++;
    return 0U;
}}

{flush_slice}

int main(void) {{
    struct nv_rs_kms_device dev = {{ .h_client = 0xc1d00001U }};
    u32 mask = 0xffU;

    /* Detached SOR: flush enter/exit are no-ops. */
    mock_attached_mask = 0U;
    assert(kms_dp_flush_enter(&dev, 0U, &mask) && mask == 0U);
    assert(kms_dp_flush_exit(&dev, 0U, mask));
    assert(flush_calls == 0U);

    /* Attached SOR: both entry (headMask=0) and exit (headMask=attached) set bImmediate=0! */
    mock_attached_mask = 0x1U;
    assert(kms_dp_flush_enter(&dev, 0U, &mask) && mask == 0x1U);
    assert(kms_dp_flush_exit(&dev, 0U, mask));
    assert(flush_calls == 2U);
    assert(recorded_enable[0] == 1U && recorded_bimm[0] == 0U && recorded_head_mask[0] == 0U);
    assert(recorded_enable[1] == 0U && recorded_bimm[1] == 0U && recorded_head_mask[1] == 0x1U);

    /* Single-head wrapper also sets bImmediate=0 on flush exit. */
    assert(kms_set_sor_flush_mode_gsp(&dev, 0U, 1U, false));
    assert(flush_calls == 3U);
    assert(recorded_enable[2] == 0U && recorded_bimm[2] == 0U && recorded_head_mask[2] == 0x2U);

    printf("ALL_D3_FLUSH_CHECKS_PASSED\\n");
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "test_d3_flush.c"
            exe = Path(tmpdir) / "test_d3_flush"
            src.write_text(c_code)
            subprocess.run(["gcc", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)], check=True)
            out = subprocess.check_output([str(exe)], text=True)
            self.assertIn("ALL_D3_FLUSH_CHECKS_PASSED", out)


if __name__ == "__main__":
    unittest.main()
