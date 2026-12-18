"""Compiled-C end-to-end tests for DP 1.4a DSC link training, teardown, rollback, Core EVO3/EVO4 pushbuffer emission, and DRM 31-bit clock validation."""

from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODESET_SOURCE = ROOT / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"
DRM_SOURCE = ROOT / "kernel-open/nvidia-drm/nvidia_rs_drm.c"
MODESET_FFI_SOURCE = ROOT / "src/nvidia/kernel/modeset_ffi.rs"
DP_DSC_SOURCE = ROOT / "src/nvidia/src/gpu/dp_dsc.rs"
LE_SOURCE = ROOT / "src/nvidia/src/le.rs"

MOCK_HEADER = r"""
#include <assert.h>
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;
typedef int64_t s64;

#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))
#define noinline
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_KMS_H_DISP_COMMON 0x00000073U
#define NV_KMS_H_NVDISPLAY   0x0000c770U
static inline void pr_info(const char *fmt, ...) {{ (void)fmt; }}
#define pr_warn(...) ((void)0)
#define msleep(ms) (sleep_calls++, last_sleep_ms = (ms))

extern int nv_rs_modeset_calc_dp_sst_watermark(const u8 *dp_caps_raw, u32 dp_caps_len,
                                               u32 link_bw, u32 lanes, u64 pclk_hz,
                                               u32 hactive, u32 htotal, u32 bpc,
                                               u32 *out_tu_size, u32 *out_watermark,
                                               u32 *out_hblank_sym, u32 *out_vblank_sym);

static inline u64 div_u64(u64 dividend, u32 divisor) {
    return dividend / divisor;
}

struct nv_rs_kms_mode_timings {
    u32 pixel_clock_khz;
    u32 hdisplay;
    u32 hsync_start;
    u32 hsync_end;
    u32 htotal;
    u32 vdisplay;
    u32 vsync_start;
    u32 vsync_end;
    u32 vtotal;
    u32 flags;
};

struct nv_rs_modeset_dma_buf {
    void *cpu_va;
};

struct nv_rs_kms_device {
    u32 h_client;
    bool dp_manual_enabled;
    bool dp_uhbr_capable;
    struct {
        u32 core_channel_class;
    } caps;
    struct nv_rs_modeset_dma_buf core_pb;
    u32 core_put;
    u32 dsc_teardown_sink_mask;
    u32 dsc_teardown_fec_mask;
    u32 dsc_teardown_fec_ready_mask;
    u32 dsc_disconnected_mask;
    u32 vrr_power_off_retired_mask;
    u64 dsc_teardown_gen;
};
static int nv_rs_kms_lock;
static void mutex_lock(int *m) { (void)m; }
static void mutex_unlock(int *m) { (void)m; }

static u32 kms_hw_remaining_sor_mask(const struct nv_rs_kms_device *d, u32 ex, u32 s) {
    (void)d; (void)ex; (void)s; return 1U;
}
struct rm_event {
    u32 h_object;
    u32 cmd;
    u32 size;
    u32 arg0;
    u32 arg1;
    u32 arg2;
    u32 arg3;
    u8  payload[84];
};

static struct rm_event log_ev[128];
static u32 log_n;
static u32 sleep_calls, last_sleep_ms;
static bool readonly_probe = false;

/* Configurable mock hardware / GSP-RM behavior. */
static bool mock_caps_620_ok = true;
static bool mock_caps_580_ok = true;
static u32  mock_max_link_rate = 4; /* HBR3 */
static u32  mock_dp_vers = 0x3;     /* DP 1.2 + DP 1.4 */
static u32  mock_uhbr_mask = 0;
static bool mock_fec_supported = true;
static bool mock_dsc_supported = true;
static u32  mock_aux_defer_once = 0;
static u32  mock_aux_defer_addr = 0x00060U;
static u32  mock_aux_retry_st = 0;
static u32  mock_aux_retry_ms = 5;
static u32  mock_aux_hard_err = 0;
static u32  mock_aux_short_read_max = 0;
static u32  mock_aux_short_write_max = 0;
static bool mock_aux_ret_zero_sz = false;
static bool mock_aux_clamp_oversize = false;
static u8   mock_aux_write_buf[16];
static bool mock_aux_sink_enable_lost_reply = false;
static bool mock_aux_sink_disable_fail = false;
static bool mock_aux_fec_ready_clear_fail = false;
static bool mock_aux_0e_fail = false;
static bool mock_aux_ext_caps_fail = false;
static bool mock_flush_enter_fail = false;
static bool mock_flush_exit_fail = false;
static u32  mock_dp_ctrl_err = 0;
static u32  mock_dp_ctrl_st = 0;
static u32  mock_dp_ctrl_override_data = 0; /* 0 = echo requested data */
static u32  mock_manual_dp_st = 0;
static bool mock_dp_manual_enabled = false;
static bool mock_config_stream_fail = false;
static bool mock_fec_cfg_fail = false;
static bool mock_fec_disable_fail = false;
static bool mock_uhbr_fail = false;
/* Exact valid AW3225QF DPCD 0x60..0x6f bytes verified by Rust DpSinkDscCaps::parse_dpcd. */
static u8   mock_dpcd_60[16] = {
    0x01, 0x21, 0x02, 0x03, 0x2b, 0x04, 0x01, 0x00,
    0x00, 0x03, 0x0e, 0x06, 0x08, 0x00, 0x00, 0x00,
};
static u8   mock_dpcd_0e = 0x00;            /* TRAINING_AUX_RD_INTERVAL: bit 7 = EXTENDED_RX_CAP */
static u8   mock_dpcd_01[2] = { 0x1e, 0x84 }; /* Base HBR3 (0x1e), 4 lanes + EF */
static u8   mock_dpcd_2201[2] = { 0x1e, 0x84 }; /* Extended HBR3 (0x1e), 4 lanes + EF */
static bool mock_dpcd_uhbr_ok = false;
static bool mock_dpcd_2215_fail = false;
static u8   mock_dpcd_2206 = 0x02; /* bit 1 = 128b/132b coding supported */
static u8   mock_dpcd_2215 = 0x00; /* bit 0=UHBR10, bit 1=UHBR20, bit 2=UHBR13.5 */
static u8   mock_dpcd_90 = 0x01;
static u8   mock_sink_dsc_enable = 0x00;
static u8   mock_sink_fec_ready = 0x00;
static bool mock_gpu_fec_enabled = false;

static void reset_mock(void) {
    memset(log_ev, 0, sizeof(log_ev));
    log_n = 0;
    sleep_calls = 0;
    last_sleep_ms = 0;
    mock_caps_620_ok = true;
    mock_caps_580_ok = true;
    mock_max_link_rate = 4;
    mock_dp_vers = 0x3;
    mock_uhbr_mask = 0;
    mock_fec_supported = true;
    mock_dsc_supported = true;
    mock_aux_defer_once = 0;
    mock_aux_defer_addr = 0x00060U;
    mock_aux_retry_st = 0;
    mock_aux_retry_ms = 5;
    mock_aux_hard_err = 0;
    mock_aux_short_read_max = 0;
    mock_aux_short_write_max = 0;
    mock_aux_ret_zero_sz = false;
    mock_aux_clamp_oversize = false;
    memset(mock_aux_write_buf, 0, sizeof(mock_aux_write_buf));
    mock_aux_sink_enable_lost_reply = false;
    mock_aux_sink_disable_fail = false;
    mock_aux_fec_ready_clear_fail = false;
    mock_aux_0e_fail = false;
    mock_aux_ext_caps_fail = false;
    mock_flush_enter_fail = false;
    mock_flush_exit_fail = false;
    mock_dp_ctrl_err = 0;
    mock_dp_ctrl_st = 0;
    mock_dp_ctrl_override_data = 0;
    mock_manual_dp_st = 0;
    mock_dp_manual_enabled = false;
    mock_config_stream_fail = false;
    mock_fec_cfg_fail = false;
    mock_fec_disable_fail = false;
    mock_uhbr_fail = false;
    mock_dpcd_0e = 0x00;
    mock_dpcd_01[0] = 0x1e;
    mock_dpcd_01[1] = 0x84;
    mock_dpcd_2201[0] = 0x1e;
    mock_dpcd_2201[1] = 0x84;
    mock_dpcd_uhbr_ok = false;
    mock_dpcd_2215_fail = false;
    mock_dpcd_2206 = 0x02;
    mock_dpcd_2215 = 0x00;
    mock_dpcd_90 = 0x01;
    mock_sink_dsc_enable = 0x00;
    mock_sink_fec_ready = 0x00;
    mock_gpu_fec_enabled = false;
}

static void reset_dev_masks(struct nv_rs_kms_device *dev) {
    dev->dp_manual_enabled = false;
    dev->dp_uhbr_capable = false;
    dev->dsc_teardown_sink_mask = 0;
    dev->dsc_teardown_fec_mask = 0;
    dev->dsc_teardown_fec_ready_mask = 0;
}

static u32 kms_rm_control(u32 h_client, u32 h_object, u32 cmd, void *params, u32 size) {
    u8 *p = (u8 *)params;
    assert(h_client != 0);
    assert(log_n < ARRAY_SIZE(log_ev));
    struct rm_event *ev = &log_ev[log_n++];
    ev->h_object = h_object;
    ev->cmd = cmd;
    ev->size = size;
    if (size <= sizeof(ev->payload))
        memcpy(ev->payload, p, size);

    if (cmd == 0x00731369U) { /* DP_GET_CAPS */
        if (size == 64U && !mock_caps_620_ok)
            return 0x2cU; /* NV_ERR_INVALID_PARAM_STRUCT */
        if (size == 60U && !mock_caps_580_ok)
            return 0x2cU;
        u32 dsc_off = (size >= 64U) ? 0x24U : 0x20U;
        u32 fmt = 0x3U, lbuf = 5U, rbuf = 6U, prec = 1U, slices = 4U, ldepth = 13U;
        memcpy(p + 0x08, &mock_max_link_rate, 4);
        memcpy(p + 0x0c, &mock_dp_vers, 4);
        memcpy(p + 0x10, &mock_uhbr_mask, 4);
        p[0x19] = mock_fec_supported ? 1U : 0U;
        p[dsc_off] = mock_dsc_supported ? 1U : 0U;
        memcpy(p + dsc_off + 0x04, &fmt, 4);
        memcpy(p + dsc_off + 0x08, &lbuf, 4);
        memcpy(p + dsc_off + 0x0c, &rbuf, 4);
        memcpy(p + dsc_off + 0x10, &prec, 4);
        memcpy(p + dsc_off + 0x14, &slices, 4);
        memcpy(p + dsc_off + 0x18, &ldepth, 4);
        return 0U;
    }
    if (cmd == 0x00731341U) { /* DP_AUXCH_CTRL */
        u32 aux_cmd = 0, addr = 0, sz_in = 0;
        assert(size == 48U);
        memcpy(&aux_cmd, p + 0x0c, 4);
        memcpy(&addr, p + 0x10, 4);
        memcpy(&sz_in, p + 0x24, 4);
        ev->arg0 = aux_cmd;
        ev->arg1 = addr;
        ev->arg2 = sz_in;
        if (mock_aux_hard_err != 0U)
            return mock_aux_hard_err;
        if (mock_aux_defer_once > 0 && addr == mock_aux_defer_addr) {
            u32 reply = 0x2U, retry = mock_aux_retry_ms, sz_out = 0U;
            u32 st = mock_aux_retry_st;
            mock_aux_defer_once--;
            memcpy(p + 0x24, &sz_out, 4);
            memcpy(p + 0x28, &reply, 4);
            memcpy(p + 0x2c, &retry, 4);
            return st;
        }
        u32 nbytes = sz_in + 1U;
        u32 reply = 0U;
        if (mock_aux_ret_zero_sz) {
            u32 sz_out = 0U;
            memcpy(p + 0x24, &sz_out, 4);
            memcpy(p + 0x28, &reply, 4);
            return 0U;
        }
        if (aux_cmd == 0x09U) { /* Native READ */
            if (addr == 0x0000eU) {
                assert(nbytes == 1U);
                if (mock_aux_0e_fail)
                    return 0x1fU;
                p[0x14] = mock_dpcd_0e;
            } else if (addr == 0x00001U) {
                assert(nbytes == 2U);
                memcpy(p + 0x14, mock_dpcd_01, 2);
            } else if (addr == 0x02201U) {
                assert(nbytes == 2U);
                if (mock_aux_ext_caps_fail)
                    return 0x1fU;
                memcpy(p + 0x14, mock_dpcd_2201, 2);
            } else if (addr >= 0x00060U && addr < 0x00070U) {
                u32 off = addr - 0x00060U;
                assert(off + nbytes <= 16U);
                if (mock_aux_short_read_max > 0U && nbytes > mock_aux_short_read_max)
                    nbytes = mock_aux_short_read_max;
                memcpy(p + 0x14, mock_dpcd_60 + off, nbytes);
            } else if (addr == 0x00090U) {
                assert(nbytes == 1U);
                p[0x14] = mock_dpcd_90;
            } else if (addr == 0x02206U || addr == 0x00006U) {
                assert(nbytes == 1U);
                if (!mock_dpcd_uhbr_ok)
                    return 0x1fU;
                p[0x14] = mock_dpcd_2206;
            } else if (addr == 0x02215U) {
                assert(nbytes == 1U);
                if (!mock_dpcd_uhbr_ok || mock_dpcd_2215_fail)
                    return 0x1fU;
                p[0x14] = mock_dpcd_2215;
            } else if (addr == 0x00160U) {
                assert(nbytes == 1U);
                p[0x14] = mock_sink_dsc_enable;
            } else if (addr == 0x00120U) {
                assert(nbytes == 1U);
                p[0x14] = mock_sink_fec_ready;
            } else if (addr == 0x00200U) {
                static const u8 healthy_200[6] = { 0x01U, 0x00U, 0x77U, 0x77U, 0x81U, 0x00U };
                assert(nbytes == 6U);
                memcpy(p + 0x14, healthy_200, 6U);
            } else {
                return 0x1fU;
            }
        } else if (aux_cmd == 0x08U) { /* Native WRITE */
            ev->arg3 = p[0x14];
            if (addr >= 0x00300U && addr < 0x00310U) {
                u32 off = addr - 0x00300U;
                assert(off + nbytes <= 16U);
                if (mock_aux_short_write_max > 0U && nbytes > mock_aux_short_write_max)
                    nbytes = mock_aux_short_write_max;
                memcpy(mock_aux_write_buf + off, p + 0x14, nbytes);
            } else if (addr == 0x00160U) {
                assert(nbytes == 1U);
                if (p[0x14] == 0x01U && mock_aux_sink_enable_lost_reply) {
                    /* Sink received DSC_ENABLE=1, but RM reply was lost! */
                    mock_sink_dsc_enable = 0x01U;
                    return 0x1fU;
                }
                if (p[0x14] == 0x00U && mock_aux_sink_disable_fail) {
                    u32 fail_reply = 0x3U, sz_out = 0U;
                    memcpy(p + 0x24, &sz_out, 4);
                    memcpy(p + 0x28, &fail_reply, 4);
                    return 0U;
                }
                mock_sink_dsc_enable = p[0x14];
            } else if (addr == 0x00120U) {
                assert(nbytes == 1U);
                if (p[0x14] == 0x00U && mock_aux_fec_ready_clear_fail) {
                    u32 fail_reply = 0x3U, sz_out = 0U;
                    memcpy(p + 0x24, &sz_out, 4);
                    memcpy(p + 0x28, &fail_reply, 4);
                    return 0U;
                }
                mock_sink_fec_ready = p[0x14];
            } else if (addr == 0x00600U) {
                assert(nbytes == 1U);
            } else {
                return 0x1fU;
            }
        } else {
            return 0x1fU;
        }
        if (mock_aux_clamp_oversize)
            nbytes += 4U;
        memcpy(p + 0x24, &nbytes, 4);
        memcpy(p + 0x28, &reply, 4);
        return 0U;
    }
    if (cmd == 0x00731343U) { /* DP_CTRL */
        u32 dp_cmd = 0, dp_data = 0;
        assert(size == 28U);
        memcpy(&dp_cmd, p + 0x08, 4);
        memcpy(&dp_data, p + 0x0c, 4);
        ev->arg0 = dp_cmd;
        ev->arg1 = dp_data;
        if ((dp_cmd & (1U << 15)) != 0U)
            mock_sink_fec_ready = 0x01U; /* RM writes DPCD 0x120 FEC_READY before LT */
        if (mock_dp_ctrl_override_data != 0U)
            memcpy(p + 0x0c, &mock_dp_ctrl_override_data, 4);
        memcpy(p + 0x10, &mock_dp_ctrl_err, 4);
        return mock_dp_ctrl_st;
    }
    if (cmd == 0x0073137aU) { /* DP_CONFIGURE_FEC */
        u32 fec_dpy = 0U;
        assert(h_object == NV_KMS_H_DISP_COMMON);
        assert(size == 12U);
        memcpy(&fec_dpy, p + 0x04, 4);
        assert(fec_dpy == 0x2000U);
        ev->arg0 = p[0x08];
        ev->arg1 = fec_dpy;
        if (p[0x08] != 0U && mock_fec_cfg_fail) {
            /* Simulate lost RM reply after GPU FEC was enabled! */
            mock_gpu_fec_enabled = true;
            return 0x1fU;
        }
        if (p[0x08] == 0U && mock_fec_disable_fail)
            return 0x1fU;
        mock_gpu_fec_enabled = (p[0x08] != 0U);
        return 0U;
    }
    if (cmd == 0x00731365U) { /* DP_SET_MANUAL_DISPLAYPORT */
        assert(size == 4U);
        memcpy(&ev->arg0, p, 4);
        if (mock_manual_dp_st == 0U)
            mock_dp_manual_enabled = true;
        return mock_manual_dp_st;
    }
    if (cmd == 0x00731362U) { /* DP_CONFIG_STREAM */
        assert(size == 84U);
        if (!mock_dp_manual_enabled)
            return 0x16U; /* NV_ERR_ILLEGAL_ACTION when DP_SET_MANUAL_DISPLAYPORT was not called */
        memcpy(&ev->arg0, p + 0x0c, 4); /* dpLink */
        memcpy(&ev->arg1, p + 0x48, 4); /* tuSize */
        memcpy(&ev->arg2, p + 0x4c, 4); /* waterMark */
        memcpy(&ev->arg3, p + 0x1c, 4); /* vBlankSym */
        return mock_config_stream_fail ? 0x1fU : 0U;
    }
    if (cmd == 0x00731383U) { /* DP2X_LINK_TRAINING_CTRL */
        u32 lt_cmd = 0U, lt_data = 0U;
        assert(size == 24U);
        memcpy(&lt_cmd, p + 0x08, 4);
        memcpy(&lt_data, p + 0x0c, 4);
        ev->arg0 = lt_cmd;
        ev->arg1 = lt_data;
        if (mock_uhbr_fail) {
            u32 err = 1U;
            memcpy(p + 0x14, &err, 4);
            return 0x1fU;
        }
        memset(p + 0x14, 0, 4); /* err = 0 */
        return 0U;
    }
    if (cmd == 0x0073138fU) { /* DP_NOTIFY_LT */
        assert(size == 12U);
        ev->arg0 = p[0x08];
        return 0U;
    }
    if (cmd == 0x50700457U) { /* SET_SOR_FLUSH_MODE */
        assert(size == 20U);
        ev->arg0 = p[0x08]; /* enable */
        ev->arg1 = p[0x09]; /* bImmediate */
        if (p[0x08] != 0U && mock_flush_enter_fail)
            return 0x1fU;
        if (p[0x08] == 0U && mock_flush_exit_fail)
            return 0x1fU;
        return 0U;
    }
    return 0U;
}

static struct {
    u32 method;
    u32 data;
} pb_log[64];
static u32 pb_n;

static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put,
                            u32 method_byte_off, u32 data) {
    (void)pb;
    assert(pb_n < ARRAY_SIZE(pb_log));
    pb_log[pb_n].method = method_byte_off;
    pb_log[pb_n].data = data;
    pb_n++;
    *put += 8U;
}
"""

MOCK_PLANNER = r"""
static int mock_plan_calls;
static u8  mock_last_plan_bw;
static u8  mock_last_plan_lanes;

/* Deterministic stub mirroring Rust nv_rs_modeset_plan_dp_dsc() link-limit & budget checks
 * with distinct HBR3 (0x50500000|i) vs HBR2 (0x52500000|i) PPS payloads so fallback tests
 * verify Core receives the replanned PPS as well as the replanned watermark. */
int nv_rs_modeset_plan_dp_dsc(const u8 *dp_caps_raw, u32 dp_caps_len,
                              const u8 *sink_dpcd_60, u32 sink_dpcd_60_len,
                              const void *mode_ptr, void *out_plan_ptr) {
    const struct nv_rs_dp_dsc_mode *m = (const struct nv_rs_dp_dsc_mode *)mode_ptr;
    struct nv_rs_dp_dsc_plan *out = (struct nv_rs_dp_dsc_plan *)out_plan_ptr;
    u32 dsc_off = (dp_caps_len >= 64U) ? 0x24U : 0x20U;
    u32 gpu_rate_enum = 0U, gpu_bw = 0U, eff_bw, lanes;
    u64 fec_cap_mbps, min_dsc_mbps;

    mock_plan_calls++;
    if (!dp_caps_raw || !sink_dpcd_60 || !m || !out || sink_dpcd_60_len < 16U)
        return -22;
    mock_last_plan_bw = m->sink_max_link_bw;
    mock_last_plan_lanes = m->sink_max_lanes;
    if (dp_caps_len < 60U || dp_caps_raw[dsc_off] == 0 || dp_caps_raw[0x19] == 0)
        return -95;
    if ((sink_dpcd_60[0] & 1U) == 0 || (m->sink_fec_cap & 1U) == 0)
        return -95;
    if (m->core_class < 0xc57dU)
        return -95;

    memcpy(&gpu_rate_enum, dp_caps_raw + 0x08, 4);
    switch (gpu_rate_enum & 0x7U) {
    case 1U: gpu_bw = 0x06U; break;
    case 2U: gpu_bw = 0x0aU; break;
    case 3U: gpu_bw = 0x14U; break;
    case 4U: gpu_bw = 0x1eU; break;
    default: return -95;
    }
    if (m->sink_max_link_bw != 0x06U && m->sink_max_link_bw != 0x0aU &&
        m->sink_max_link_bw != 0x14U && m->sink_max_link_bw != 0x1eU)
        return -95;
    lanes = m->sink_max_lanes & 0x1fU;
    if (lanes == 8U)
        lanes = 4U;
    if (lanes != 1U && lanes != 2U && lanes != 4U)
        return -95;

    eff_bw = (m->sink_max_link_bw < gpu_bw) ? m->sink_max_link_bw : gpu_bw;
    /* Check minimum 8 bpp DSC bandwidth fits within ~97% FEC link capacity. */
    fec_cap_mbps = ((u64)eff_bw * 216ULL * (u64)lanes * 97ULL) / 100ULL;
    min_dsc_mbps = (m->pclk_hz * 8ULL + 999999ULL) / 1000000ULL;
    if (min_dsc_mbps > fec_cap_mbps)
        return -34;

    memset(out, 0, sizeof(*out));
    out->dsc_enabled = 1U;
    out->dual_mode = m->dual_mode ? 1U : 0U;
    out->bpp_x16 = (m->pclk_hz > 2000000000ULL) ? 170U :
                   ((eff_bw == 0x14U && lanes == 4U) ? 208U : 288U);
    out->slice_count = 4U;
    out->slice_width = m->hactive / 4U;
    out->slice_height = m->vactive;
    out->slice_count_mask = (1U << 3);
    out->link_bw = eff_bw;
    out->lane_count = lanes;
    out->tu_size = 64U;
    out->watermark = (eff_bw == 0x14U) ? 26U : 20U;
    out->hblank_sym = 24U;
    out->vblank_sym = (lanes == 2U) ? 600U : 1208U;
    out->dsc_ctrl_val = (m->bpc == 10U) ? 0x00000231U : 0x000000b1U;
    out->dsc_pps_ctrl_val = (m->core_class >= 0xc97dU) ? 0x000000fbU : 0x0000007dU;
    out->dsc_pps_head_val = 0x007f1000U;
    for (u32 i = 0; i < 32U; i++)
        out->pps[i] = ((eff_bw == 0x14U) ? 0x52500000U : 0x50500000U) | i;
    return 0;
}
"""

TEST_MAIN = r"""
int c_test_main(void) {
    /* 0. Verify C/Rust FFI struct ABI sizes & offsets. */
    assert(sizeof(struct nv_rs_dp_dsc_mode) == 40U);
    assert(sizeof(struct nv_rs_dp_dsc_plan) == 192U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, pclk_hz) == 0U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, core_class) == 8U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, hactive) == 12U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, htotal) == 16U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, vactive) == 20U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, bpc) == 24U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, override_bpp_x16) == 28U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, sink_fec_cap) == 32U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, dual_mode) == 33U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, sink_max_link_bw) == 34U);
    assert(offsetof(struct nv_rs_dp_dsc_mode, sink_max_lanes) == 35U);
    assert(offsetof(struct nv_rs_dp_dsc_plan, pps) == 64U);

    struct nv_rs_kms_device dev;
    struct nv_rs_dp_dsc_plan plan;
    struct nv_rs_kms_mode_timings m_27gl850 = {
        .pixel_clock_khz = 568720U, .hdisplay = 2560U, .htotal = 2640U, .vdisplay = 1440U, .vtotal = 1496U
    };
    struct nv_rs_kms_mode_timings m_4k60 = {
        .pixel_clock_khz = 533250U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
    };
    struct nv_rs_kms_mode_timings m_1ghz = {
        .pixel_clock_khz = 1000000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
    };
    struct nv_rs_kms_mode_timings m_4k240 = {
        .pixel_clock_khz = 2331750U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2429U
    };
    struct nv_rs_kms_mode_timings m_4k144 = {
        .pixel_clock_khz = 1269000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
    };

    memset(&dev, 0, sizeof(dev));
    dev.h_client = 0xc1d00000U;
    dev.caps.core_channel_class = 0xc77dU;

    /* 1. Pure uncompressed bypass (<= 25,764 Mbps on 4L HBR3 with 0.6% downspread):
     * 27GL850 1440p144 leaves dp_manual_enabled=false and uses RM automatic watermarks. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_plan_calls = 0;
    assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_27gl850, 568720000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U);
    assert(mock_plan_calls == 0);
    assert(!dev.dp_manual_enabled && !mock_dp_manual_enabled);
    /* Sequence: DP_GET_CAPS(64B) -> AUX 0x0E -> AUX 0x01 -> scrub 0x160/0x120 -> FLUSH(1) -> NOTIFY_LT(1) -> DP_CTRL(HBR2) -> NOTIFY_LT(0) -> FLUSH(0) -> verify 0x200. */
    assert(log_n == 11U);
    assert(log_ev[0].cmd == NV0073_CMD_DP_GET_CAPS && log_ev[0].size == 64U);
    assert(log_ev[1].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[1].arg0 == 0x09U && log_ev[1].arg1 == 0x0eU && log_ev[1].arg2 == 0U);
    assert(log_ev[2].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[2].arg0 == 0x09U && log_ev[2].arg1 == 0x01U && log_ev[2].arg2 == 1U);
    assert(log_ev[3].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[3].arg0 == 0x09U && log_ev[3].arg1 == 0x160U);
    assert(log_ev[4].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[4].arg0 == 0x09U && log_ev[4].arg1 == 0x120U);
    assert(log_ev[5].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[5].arg0 == 1U);
    assert(log_ev[6].cmd == NV0073_CMD_DP_NOTIFY_LT && log_ev[6].arg0 == 1U);
    assert(log_ev[7].cmd == NV0073_CMD_DP_CTRL && log_ev[7].arg0 == 0x83U && log_ev[7].arg1 == 0x1404U);
    assert(log_ev[8].cmd == NV0073_CMD_DP_NOTIFY_LT && log_ev[8].arg0 == 0U);
    assert(log_ev[9].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[9].arg0 == 0U && log_ev[9].arg1 == 0U);
    assert(log_ev[10].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[10].arg0 == 0x09U && log_ev[10].arg1 == 0x200U);

    /* Uncompressed Core DSC push on Ada (C77D): emits only CONTROL=0 & PPS_CTRL=0. */
    pb_n = 0;
    dev.core_put = 0;
    kms_hw_push_dsc_core(&dev, 0x2000U, &plan);
    assert(pb_n == 2U);
    assert(pb_log[0].method == 0x22d4U && pb_log[0].data == 0U);
    assert(pb_log[1].method == 0x22d8U && pb_log[1].data == 0U);

    /* 2. Dell AW3225QF 4K@240Hz 10bpc on Ada C77D (DP_B, with 1 AUX NV_ERR_BUSY_RETRY + 7ms retryTimeMs!). */
    reset_mock();
    reset_dev_masks(&dev);
    mock_aux_defer_once = 1;
    mock_aux_retry_st = NV_ERR_BUSY_RETRY;
    mock_aux_retry_ms = 7U;
    mock_plan_calls = 0;
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                 &m_4k240, 2331750000ULL, true, false, &plan));
    assert(plan.dsc_enabled == 1U);
    assert(plan.bpp_x16 == 170U);
    assert(plan.slice_count == 4U);
    assert(plan.link_bw == 0x1eU && plan.lane_count == 4U);
    assert(plan.tu_size == 64U && plan.watermark == 20U);
    assert(plan.dsc_ctrl_val == 0x00000231U);
    assert(plan.dsc_pps_ctrl_val == 0x0000007dU);
    assert(plan.dsc_pps_head_val == 0x007f1000U);
    assert(mock_sink_dsc_enable == 0x01U && mock_sink_fec_ready == 0x01U);
    assert(dev.dp_manual_enabled && mock_dp_manual_enabled);
    assert(dev.dsc_teardown_sink_mask == 0x2000U);
    assert(dev.dsc_teardown_fec_mask == 0x2000U);
    assert(dev.dsc_teardown_fec_ready_mask == 0x2000U);
    assert(mock_plan_calls == 1);
    assert(sleep_calls == 1U && last_sleep_ms == 7U);
    /* Exact 18 calls:
     * 0:CAPS, 1:AUX 0x0E, 2:AUX 0x01, 3:AUX 0x60(BUSY_RETRY 7ms), 4:AUX 0x60(ACK),
     * 5:AUX 0x90, 6:DP_SET_MANUAL_DISPLAYPORT, 7:scrub 0x160(R), 8:FLUSH(1), 9:NOTIFY_LT(1),
     * 10:DP_CTRL(0x8083, 0x1e04), 11:NOTIFY_LT(0), 12:FEC(1), 13:AUX WRITE 0x160=1,
     * 14:DP_CONFIG_STREAM(DP_B), 15:FLUSH(0), 16:verify 0x200(R), 17:verify 0x160(R). */
    assert(log_n == 18U);
    assert(log_ev[0].cmd == NV0073_CMD_DP_GET_CAPS && log_ev[0].size == 64U);
    assert(log_ev[1].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[1].arg1 == 0x0eU);
    assert(log_ev[2].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[2].arg1 == 0x01U);
    assert(log_ev[3].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[3].arg1 == 0x60U);
    assert(log_ev[4].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[4].arg1 == 0x60U);
    assert(log_ev[5].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[5].arg1 == 0x90U);
    assert(log_ev[6].cmd == NV0073_CMD_DP_SET_MANUAL_DISPLAYPORT && log_ev[6].size == 4U);
    assert(log_ev[7].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[7].arg0 == 0x09U && log_ev[7].arg1 == 0x160U);
    assert(log_ev[8].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[8].arg0 == 1U);
    assert(log_ev[9].cmd == NV0073_CMD_DP_NOTIFY_LT && log_ev[9].arg0 == 1U);
    assert(log_ev[10].cmd == NV0073_CMD_DP_CTRL && log_ev[10].arg0 == 0x8083U && log_ev[10].arg1 == 0x1e04U);
    assert(log_ev[11].cmd == NV0073_CMD_DP_NOTIFY_LT && log_ev[11].arg0 == 0U);
    assert(log_ev[12].cmd == NV0073_CMD_DP_CONFIGURE_FEC && log_ev[12].arg0 == 1U);
    assert(log_ev[13].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[13].arg0 == 0x08U && log_ev[13].arg1 == 0x160U && log_ev[13].arg3 == 1U);
    assert(log_ev[14].cmd == NV0073_CMD_DP_CONFIG_STREAM && log_ev[14].arg0 == 1U && log_ev[14].arg1 == 64U && log_ev[14].arg2 == 20U && log_ev[14].arg3 == 1208U);
    assert(log_ev[14].payload[0x10] == 1U && log_ev[14].payload[0x11] == 0U && log_ev[14].payload[0x44] == 1U);
    assert(log_ev[15].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[15].arg0 == 0U && log_ev[15].arg1 == 0U);
    assert(log_ev[16].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[16].arg0 == 0x09U && log_ev[16].arg1 == 0x200U);
    assert(log_ev[17].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[17].arg0 == 0x09U && log_ev[17].arg1 == 0x160U);

    /* AUX retries & short-read/write chunk loop (ctrl0073dp.h:113):
     * NV_ERR_TIMEOUT_RETRY (0x66) honors retryTimeMs=9; plain NV_ERR_TIMEOUT (0x65)
     * retries (stock dp_evoadapter.cpp:1152-1164); terminal error 0x1f stops on attempt 1. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_aux_defer_once = 1;
    mock_aux_retry_st = NV_ERR_TIMEOUT_RETRY;
    mock_aux_retry_ms = 9U;
    u8 aux_buf[16];
    assert(kms_dp_aux_transfer_gsp(&dev, 0x2000U, 0x00060U, aux_buf, 16U, false));
    assert(sleep_calls == 1U && last_sleep_ms == 9U && log_n == 2U);

    reset_mock();
    mock_aux_defer_once = 1;
    mock_aux_retry_st = NV_ERR_TIMEOUT;
    mock_aux_retry_ms = 0U;
    assert(kms_dp_aux_transfer_gsp(&dev, 0x2000U, 0x00060U, aux_buf, 16U, false));
    assert(log_n == 2U && sleep_calls == 0U);

    reset_mock();
    mock_aux_hard_err = 0x1fU;
    assert(!kms_dp_aux_transfer_gsp(&dev, 0x2000U, 0x00060U, aux_buf, 16U, false));
    assert(log_n == 1U && sleep_calls == 0U);

    /* Short-read chunking: 16B read split into 4+4+4+4 bytes advances cur_addr & reassembles. */
    reset_mock();
    memset(aux_buf, 0, sizeof(aux_buf));
    mock_aux_short_read_max = 4U;
    assert(kms_dp_aux_transfer_gsp(&dev, 0x2000U, 0x00060U, aux_buf, 16U, false));
    assert(log_n == 4U);
    assert(log_ev[0].arg1 == 0x60U && log_ev[0].arg2 == 15U);
    assert(log_ev[1].arg1 == 0x64U && log_ev[1].arg2 == 11U);
    assert(log_ev[2].arg1 == 0x68U && log_ev[2].arg2 == 7U);
    assert(log_ev[3].arg1 == 0x6cU && log_ev[3].arg2 == 3U);
    assert(memcmp(aux_buf, mock_dpcd_60, 16U) == 0);

    /* Short-read 5B chunks + mid-chunk NV_ERR_BUSY_RETRY on 0x65. */
    reset_mock();
    memset(aux_buf, 0, sizeof(aux_buf));
    mock_aux_short_read_max = 5U;
    mock_aux_defer_once = 1U;
    mock_aux_defer_addr = 0x00065U;
    mock_aux_retry_st = NV_ERR_BUSY_RETRY;
    mock_aux_retry_ms = 4U;
    assert(kms_dp_aux_transfer_gsp(&dev, 0x2000U, 0x00060U, aux_buf, 16U, false));
    assert(log_n == 5U && sleep_calls == 1U && last_sleep_ms == 4U);
    assert(log_ev[0].arg1 == 0x60U && log_ev[1].arg1 == 0x65U && log_ev[2].arg1 == 0x65U);
    assert(log_ev[3].arg1 == 0x6aU && log_ev[4].arg1 == 0x6fU);
    assert(memcmp(aux_buf, mock_dpcd_60, 16U) == 0);

    /* Oversized sz_out is clamped to chunk without overwriting trailing caller bytes. */
    reset_mock();
    {
        u8 guarded[6] = { 0, 0, 0, 0, 0xa5U, 0x5aU };
        mock_aux_clamp_oversize = true;
        assert(kms_dp_aux_transfer_gsp(&dev, 0x2000U, 0x00060U, guarded, 4U, false));
        assert(memcmp(guarded, mock_dpcd_60, 4U) == 0);
        assert(guarded[4] == 0xa5U && guarded[5] == 0x5aU);
    }

    /* Zero-byte ACK (sz_out == 0) exhausts 5 retries and returns false. */
    reset_mock();
    mock_aux_ret_zero_sz = true;
    assert(!kms_dp_aux_transfer_gsp(&dev, 0x2000U, 0x00060U, aux_buf, 4U, false));
    assert(log_n == 5U);

    /* Short-write chunking: 4-byte write split into 2+2 bytes advances cur_addr & payload. */
    reset_mock();
    {
        u8 wr_data[4] = { 0x11U, 0x22U, 0x33U, 0x44U };
        mock_aux_short_write_max = 2U;
        assert(kms_dp_aux_transfer_gsp(&dev, 0x2000U, 0x00300U, wr_data, 4U, true));
        assert(log_n == 2U);
        assert(log_ev[0].arg1 == 0x300U && log_ev[0].arg2 == 3U);
        assert(log_ev[1].arg1 == 0x302U && log_ev[1].arg2 == 1U);
        assert(memcmp(mock_aux_write_buf, wr_data, 4U) == 0);
    }

    /* Verify Core DSC push on Ada head 1 (hbase=0x2400): 35 push1 calls = 280 bytes. */
    pb_n = 0;
    dev.core_put = 0;
    kms_hw_push_dsc_core(&dev, 0x2400U, &plan);
    assert(pb_n == 35U && dev.core_put == 280U);
    assert(pb_log[0].method == 0x26d4U && pb_log[0].data == 0x00000231U);
    assert(pb_log[1].method == 0x26d8U && pb_log[1].data == 0x0000007dU);
    for (u32 i = 0; i < 32U; i++) {
        assert(pb_log[2U + i].method == 0x26e0U + i * 4U);
        assert(pb_log[2U + i].data == (0x50500000U | i));
    }
    assert(pb_log[34].method == 0x26dcU && pb_log[34].data == 0x007f1000U);

    /* 3. R580 60-byte DP_GET_CAPS fallback when 64-byte fails (4K@144Hz 8bpc). */
    reset_mock();
    reset_dev_masks(&dev);
    mock_caps_620_ok = false;
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_4k144, 1269000000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 1U && plan.dsc_ctrl_val == 0x000000b1U);
    assert(log_ev[0].cmd == NV0073_CMD_DP_GET_CAPS && log_ev[0].size == 64U);
    assert(log_ev[1].cmd == NV0073_CMD_DP_GET_CAPS && log_ev[1].size == 60U);
    assert(dev.dp_manual_enabled);

    /* 4. Switch from DSC -> uncompressed (4K@60Hz): tears down DPCD 0x160, GPU FEC, and DPCD 0x120 first,
     * reuses cached dp_manual_enabled without re-sending 0x00731365, and issues uncompressed DP_CONFIG_STREAM. */
    reset_mock();
    mock_dp_manual_enabled = dev.dp_manual_enabled;
    mock_sink_dsc_enable = 0x01U;
    mock_sink_fec_ready = 0x01U;
    kms_dp_mark_dsc_cleanup(&dev, 0x2000U, 0x2000U, 0x2000U);
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                 &m_4k60, 533250000ULL, false, true /* prev_dsc */, &plan));
    assert(plan.dsc_enabled == 0U);
    assert(mock_sink_dsc_enable == 0x00U && mock_sink_fec_ready == 0x00U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U);
    /* 0:CAPS, 1:AUX 0x0E, 2:AUX 0x01, 3:AUX W 0x160=0, 4:FEC(0), 5:AUX W 0x120=0, 6:FLUSH(1), 7:NOTIFY_LT(1), 8:DP_CTRL, 9:NOTIFY_LT(0), 10:DP_CONFIG_STREAM, 11:FLUSH(0), 12:verify 0x200 */
    assert(log_n == 13U);
    assert(log_ev[3].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[3].arg0 == 0x08U && log_ev[3].arg1 == 0x160U && log_ev[3].arg3 == 0U);
    assert(log_ev[4].cmd == NV0073_CMD_DP_CONFIGURE_FEC && log_ev[4].arg0 == 0U);
    assert(log_ev[5].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[5].arg0 == 0x08U && log_ev[5].arg1 == 0x120U && log_ev[5].arg3 == 0U);
    assert(log_ev[6].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[6].arg0 == 1U);
    assert(log_ev[7].cmd == NV0073_CMD_DP_NOTIFY_LT && log_ev[7].arg0 == 1U);
    assert(log_ev[8].cmd == NV0073_CMD_DP_CTRL && log_ev[8].arg0 == 0x83U);
    assert(log_ev[9].cmd == NV0073_CMD_DP_NOTIFY_LT && log_ev[9].arg0 == 0U);
    assert(log_ev[10].cmd == NV0073_CMD_DP_CONFIG_STREAM && log_ev[10].arg0 == 1U && log_ev[10].arg1 == 64U);
    assert(log_ev[11].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[11].arg0 == 0U);
    assert(log_ev[12].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[12].arg0 == 0x09U && log_ev[12].arg1 == 0x200U);

    /* 5. Abort DSC setup immediately when SOR flush entry fails (no DP_CTRL or flush exit). */
    reset_mock();
    reset_dev_masks(&dev);
    mock_flush_enter_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U && kms_dp_pending_dsc_mask(&dev) == 0U);
    /* 0:CAPS, 1:AUX 0x0E, 2:AUX 0x01, 3:AUX 0x60, 4:AUX 0x90, 5:DP_SET_MANUAL_DISPLAYPORT, 6:scrub 0x160(R), 7:FLUSH(1 -> fail). */
    assert(log_n == 8U);
    assert(log_ev[5].cmd == NV0073_CMD_DP_SET_MANUAL_DISPLAYPORT);
    assert(log_ev[7].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[7].arg0 == 1U);

    /* 6. Rollback when DP_CTRL returns ERR_ENABLE_FEC (0x80): flush exits and DPCD 0x120 cleared. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dp_ctrl_err = NV0073_DP_ERR_ENABLE_FEC;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U);
    assert(mock_sink_dsc_enable == 0x00U && mock_sink_fec_ready == 0x00U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U);
    /* 0:CAPS, 1:0x0E, 2:0x01, 3:0x60, 4:0x90, 5:MANUAL, 6:0x160(R), 7:FLUSH(1), 8:NOTIFY_LT(1), 9:DP_CTRL, 10:DP_CTRL(fb), 11:NOTIFY_LT(0), 12:FLUSH(0), 13:AUX W 0x120=0 */
    assert(log_n == 14U);
    assert(log_ev[12].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[12].arg0 == 0U);
    assert(log_ev[13].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[13].arg0 == 0x08U && log_ev[13].arg1 == 0x120U && log_ev[13].arg3 == 0U);

    /* 7. Failed rollback on DP_CONFIG_STREAM preserves pending sink teardown bit & retries cleanly. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_config_stream_fail = true;
    mock_aux_sink_disable_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U);
    assert(mock_sink_dsc_enable == 0x01U && mock_sink_fec_ready == 0x00U);
    assert(dev.dsc_teardown_sink_mask == 0x2000U);
    assert(dev.dsc_teardown_fec_mask == 0U && dev.dsc_teardown_fec_ready_mask == 0U);

    reset_mock();
    mock_dp_manual_enabled = dev.dp_manual_enabled;
    mock_sink_dsc_enable = 0x01U;
    mock_aux_sink_disable_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                  &m_4k60, 533250000ULL, false, false, &plan));
    assert(dev.dsc_teardown_sink_mask == 0x2000U);

    reset_mock();
    mock_dp_manual_enabled = dev.dp_manual_enabled;
    mock_sink_dsc_enable = 0x01U;
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                 &m_4k60, 533250000ULL, false, false, &plan));
    assert(mock_sink_dsc_enable == 0x00U && kms_dp_pending_dsc_mask(&dev) == 0U);
    /* 0:CAPS, 1:0x0E, 2:0x01, 3:AUX W 0x160=0, 4:FLUSH(1), 5:NOTIFY_LT(1), 6:DP_CTRL, 7:NOTIFY_LT(0), 8:DP_CONFIG_STREAM, 9:FLUSH(0), 10:verify 0x200 */
    assert(log_n == 11U);
    assert(log_ev[3].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[3].arg0 == 0x08U && log_ev[3].arg1 == 0x160U && log_ev[3].arg3 == 0U);
    assert(log_ev[4].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[4].arg0 == 1U);
    assert(log_ev[8].cmd == NV0073_CMD_DP_CONFIG_STREAM);
    assert(log_ev[9].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[9].arg0 == 0U);

    /* 8. Extended Receiver Caps (DPCD 0x0000E bit 7 -> 0x02201..0x02202) vs base block.
     * Sink advertises HBR2 in base 0x00001 and HBR3 in extended 0x02201: 1 GHz 8bpc (24 Gbps)
     * must use extended HBR3 uncompressed (25.764 Gbps), NOT force HBR2 DSC! */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dpcd_0e = 0x80U;         /* EXTENDED_RECEIVER_CAPABILITY_FIELD_PRESENT */
    mock_dpcd_01[0] = 0x14U;      /* Base block: HBR2 */
    mock_dpcd_01[1] = 0x84U;
    mock_dpcd_2201[0] = 0x1eU;    /* Extended block: HBR3 */
    mock_dpcd_2201[1] = 0x84U;
    mock_plan_calls = 0;
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_1ghz, 1000000000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U && mock_plan_calls == 0);
    assert(!dev.dp_manual_enabled);
    assert(log_n == 11U);
    assert(log_ev[1].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[1].arg1 == 0x0eU);
    assert(log_ev[2].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[2].arg1 == 0x2201U);
    assert(log_ev[7].cmd == NV0073_CMD_DP_CTRL && log_ev[7].arg1 == 0x1e04U);

    /* 8b. Extended Receiver Caps read failure must abort link training (NOT fall back to
     * base caps OR assume 4-lane source defaults and issue an unsupported 4L DP_CTRL!). */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dpcd_0e = 0x80U;
    mock_dpcd_01[0] = 0x1eU;
    mock_dpcd_01[1] = 0x82U; /* 2-lane HBR3 sink (12,960 Mbps uncompressed) */
    mock_aux_ext_caps_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_4k60, 533250000ULL, true, false, &plan));
    assert(plan.dsc_enabled == 0U);
    /* Must have queried DP_GET_CAPS, 0x0000E, and 0x02201 only — NO base 0x00001, NO FLUSH, NO DP_CTRL! */
    assert(log_n == 3U);
    assert(log_ev[0].cmd == NV0073_CMD_DP_GET_CAPS);
    assert(log_ev[1].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[1].arg1 == 0x0eU);
    assert(log_ev[2].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[2].arg1 == 0x2201U);

    /* Sink that does NOT advertise extended caps (0x0000E[7]==0) still uses base-only path cleanly. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dpcd_0e = 0x00U;
    mock_dpcd_01[0] = 0x1eU;
    mock_dpcd_01[1] = 0x82U;
    mock_aux_ext_caps_fail = true;
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_4k60, 533250000ULL, true, false, &plan));
    assert(plan.dsc_enabled == 1U && plan.link_bw == 0x1eU && plan.lane_count == 2U);

    /* 8c. Sink DSC enable write with lost RM reply still arms & rolls back DPCD 0x160=0! */
    reset_mock();
    reset_dev_masks(&dev);
    mock_aux_sink_enable_lost_reply = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U);
    assert(!mock_gpu_fec_enabled && mock_sink_dsc_enable == 0x00U && mock_sink_fec_ready == 0x00U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U);

    /* 8d. Failed GPU FEC enable (lost RM reply) still rolls back DP_CONFIGURE_FEC(0) & DPCD 0x120=0! */
    reset_mock();
    reset_dev_masks(&dev);
    mock_fec_cfg_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U);
    assert(!mock_gpu_fec_enabled && mock_sink_dsc_enable == 0x00U && mock_sink_fec_ready == 0x00U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U);
    /* 0:CAPS, 1:0x0E, 2:0x01, 3:0x60, 4:0x90, 5:MANUAL, 6:scrub 0x160(R), 7:FLUSH(1), 8:NOTIFY_LT(1), 9:DP_CTRL, 10:NOTIFY_LT(0), 11:FEC(1 -> fail),
     * 12:FLUSH(0), 13:FEC(0 rollback), 14:AUX W 0x120=0 */
    assert(log_n == 15U);
    assert(log_ev[11].cmd == NV0073_CMD_DP_CONFIGURE_FEC && log_ev[11].arg0 == 1U);
    assert(log_ev[12].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[12].arg0 == 0U);
    assert(log_ev[13].cmd == NV0073_CMD_DP_CONFIGURE_FEC && log_ev[13].arg0 == 0U);
    assert(log_ev[14].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[14].arg0 == 0x08U &&
           log_ev[14].arg1 == 0x120U && log_ev[14].arg3 == 0U);

    /* 8e. Failed DPCD 0x0000E presence read must NOT fall back to base 0x00001 HBR2 caps:
     * a non-DSC sink with HBR2 base & HBR3 extended must train 1 GHz 8bpc (24 Gbps) uncompressed! */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dsc_supported = false;
    mock_dpcd_01[0] = 0x14U; /* Base block: HBR2 */
    mock_dpcd_01[1] = 0x84U;
    mock_dpcd_2201[0] = 0x1eU;
    mock_dpcd_2201[1] = 0x84U;
    mock_aux_0e_fail = true;
    {
        u8 rx_out[2] = { 0, 0 };
        assert(kms_dp_read_rx_link_caps_gsp(&dev, 0x2000U, rx_out) == KMS_DP_RX_CAPS_UNAVAILABLE);
        assert(log_n == 1U && log_ev[0].arg1 == 0x0eU);
    }
    reset_mock();
    reset_dev_masks(&dev);
    mock_dsc_supported = false;
    mock_dpcd_01[0] = 0x14U;
    mock_dpcd_01[1] = 0x84U;
    mock_aux_0e_fail = true;
    mock_plan_calls = 0;
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_1ghz, 1000000000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U && mock_plan_calls == 0);
    /* 0:CAPS, 1:AUX 0x0E(fail) -> NO 0x00001 read!, 2:scrub 0x160, 3:scrub 0x120, 4:FLUSH(1), 5:NOTIFY_LT(1), 6:DP_CTRL(0x1e04), 7:NOTIFY_LT(0), 8:FLUSH(0), 9:verify 0x200 */
    assert(log_n == 10U);
    assert(log_ev[1].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[1].arg1 == 0x0eU);
    assert(log_ev[4].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[4].arg0 == 1U);
    assert(log_ev[6].cmd == NV0073_CMD_DP_CTRL && log_ev[6].arg1 == 0x1e04U);

    /* 8f. Host AUX cap read unavailable or unusable preserves merge-base uncompressed RM DP_CTRL
     * path while rejecting DSC-required modes cleanly. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_aux_hard_err = 0x1fU;
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_4k60, 533250000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U);
    assert(log_ev[6].cmd == NV0073_CMD_DP_CTRL && log_ev[6].arg1 == 0x1404U);
    reset_mock();
    reset_dev_masks(&dev);
    mock_aux_hard_err = 0x1fU;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    reset_mock();
    reset_dev_masks(&dev);
    mock_dpcd_01[0] = 0x00U;
    mock_dpcd_01[1] = 0x00U;
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_4k60, 533250000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 0U);
    assert(log_ev[7].cmd == NV0073_CMD_DP_CTRL && log_ev[7].arg1 == 0x1404U);
    reset_mock();
    reset_dev_masks(&dev);
    mock_dpcd_01[0] = 0x00U;
    mock_dpcd_01[1] = 0x00U;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_4k240, 2331750000ULL, false, false, &plan));

    /* With 0x0000E bit 7 clear (or GPU capped to HBR2), 1 GHz 8bpc selects HBR2 DSC. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_max_link_rate = 3U; /* HBR2 GPU */
    mock_plan_calls = 0;
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_1ghz, 1000000000ULL, false, false, &plan));
    assert(plan.dsc_enabled == 1U && plan.link_bw == 0x14U && plan.lane_count == 4U);
    assert(mock_plan_calls == 1);

    /* 9. 2-lane HBR3 sink triggers 2-lane DSC for 4K@60Hz 10bpc (15,998 > 12,882 Mbps). */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dpcd_01[0] = 0x1e;
    mock_dpcd_01[1] = 0x82; /* 2 lanes */
    mock_plan_calls = 0;
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_4k60, 533250000ULL, true, false, &plan));
    assert(plan.dsc_enabled == 1U && plan.link_bw == 0x1eU && plan.lane_count == 2U);
    assert(mock_last_plan_lanes == 2U);
    assert(log_ev[9].cmd == NV0073_CMD_DP_CTRL && log_ev[9].arg1 == 0x1e02U);

    /* 10. DP_CTRL fallback to HBR2 replans BOTH PPS and watermark (verify Core receives HBR2 PPS!). */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dp_ctrl_override_data = 0x1404U; /* RM trained 4L HBR2 instead of requested 4L HBR3 */
    mock_plan_calls = 0;
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_4k144, 1269000000ULL, false, false, &plan));
    assert(mock_plan_calls == 2); /* Initial HBR3 plan + replan for trained HBR2 */
    assert(mock_last_plan_bw == 0x14U && mock_last_plan_lanes == 4U);
    assert(plan.dsc_enabled == 1U && plan.link_bw == 0x14U && plan.lane_count == 4U);
    assert(plan.watermark == 26U);
    assert(plan.pps[0] == 0x52500000U && plan.pps[31] == 0x5250001fU);
    assert(log_ev[13].cmd == NV0073_CMD_DP_CONFIG_STREAM && log_ev[13].arg2 == 26U);
    pb_n = 0;
    dev.core_put = 0;
    kms_hw_push_dsc_core(&dev, 0x2000U, &plan);
    assert(pb_n == 35U);
    for (u32 i = 0; i < 32U; i++) {
        assert(pb_log[2U + i].method == 0x22e0U + i * 4U);
        assert(pb_log[2U + i].data == (0x52500000U | i)); /* HBR2 PPS, NOT HBR3 0x50500000! */
    }

    /* 11. DP_CTRL fallback to unfeasible HBR2 for 4K@240Hz aborts AND clears Sink DPCD 0x120 FEC_READY;
     * if 0x120 clear fails, dsc_teardown_fec_ready_mask stays pending and retries before link reuse! */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dp_ctrl_override_data = 0x1404U;
    mock_plan_calls = 0;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    assert(mock_plan_calls == 2);
    assert(plan.dsc_enabled == 0U && mock_sink_dsc_enable == 0U && mock_sink_fec_ready == 0U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U);
    /* 0:CAPS, 1:0x0E, 2:0x01, 3:0x60, 4:0x90, 5:MANUAL, 6:0x160(R), 7:FLUSH(1), 8:NOTIFY_LT(1), 9:DP_CTRL, 10:NOTIFY_LT(0), 11:FLUSH(0), 12:AUX W 0x120=0 */
    assert(log_n == 13U);
    assert(log_ev[11].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[11].arg0 == 0U);
    assert(log_ev[12].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[12].arg0 == 0x08U && log_ev[12].arg1 == 0x120U && log_ev[12].arg3 == 0U);

    reset_mock();
    reset_dev_masks(&dev);
    mock_dp_ctrl_override_data = 0x1404U;
    mock_aux_fec_ready_clear_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    assert(mock_sink_fec_ready == 0x01U);
    assert(dev.dsc_teardown_fec_ready_mask == 0x2000U);
    assert(dev.dsc_teardown_sink_mask == 0U && dev.dsc_teardown_fec_mask == 0U);

    /* Uncompressed commit refuses to reuse link until 0x120 clear succeeds, then succeeds cleanly. */
    reset_mock();
    mock_dp_manual_enabled = dev.dp_manual_enabled;
    mock_sink_fec_ready = 0x01U;
    mock_aux_fec_ready_clear_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_4k60, 533250000ULL, false, false, &plan));
    assert(dev.dsc_teardown_fec_ready_mask == 0x2000U);

    reset_mock();
    mock_dp_manual_enabled = dev.dp_manual_enabled;
    mock_sink_fec_ready = 0x01U;
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_4k60, 533250000ULL, false, false, &plan));
    assert(mock_sink_fec_ready == 0x00U && kms_dp_pending_dsc_mask(&dev) == 0U);
    assert(log_ev[3].cmd == NV0073_CMD_DP_AUXCH_CTRL && log_ev[3].arg0 == 0x08U && log_ev[3].arg1 == 0x120U && log_ev[3].arg3 == 0U);
    assert(log_ev[8].cmd == NV0073_CMD_DP_CONFIG_STREAM);

    /* 12. Blackwell C97D Core DSC push (head 1 -> hbase=0x2800, PPS_CTRL=0xfb). */
    reset_mock();
    reset_dev_masks(&dev);
    dev.caps.core_channel_class = 0xc97dU;
    assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 1U, NVDISP_SOR_PROTO_DP_A,
                                 &m_4k240, 2331750000ULL, true, false, &plan));
    assert(plan.dsc_pps_ctrl_val == 0x000000fbU);
    pb_n = 0;
    dev.core_put = 0;
    kms_hw_push_dsc_core(&dev, 0x2800U, &plan);
    assert(pb_n == 35U);
    assert(pb_log[0].method == 0x2ad4U);
    assert(pb_log[1].method == 0x2ad8U && pb_log[1].data == 0x000000fbU);
    assert(pb_log[34].method == 0x2adcU && pb_log[34].data == 0x007f1000U);

    /* 13. Volta C37D: rejects DP 1.4a DSC and emits 0 Core DSC methods. */
    reset_mock();
    reset_dev_masks(&dev);
    dev.caps.core_channel_class = 0xc37dU;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_4k240, 2331750000ULL, false, false, &plan));
    pb_n = 0;
    kms_hw_push_dsc_core(&dev, 0x2000U, &plan);
    assert(pb_n == 0U);

    /* 14. DP_SET_MANUAL_DISPLAYPORT failure aborts DSC before FLUSH(1) or DP_CTRL. */
    dev.caps.core_channel_class = 0xc77dU;
    reset_mock();
    reset_dev_masks(&dev);
    mock_manual_dp_st = 0x16U;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                  &m_4k240, 2331750000ULL, true, false, &plan));
    assert(!dev.dp_manual_enabled && plan.dsc_enabled == 0U && log_n == 6U);
    assert(log_ev[5].cmd == NV0073_CMD_DP_SET_MANUAL_DISPLAYPORT);

    /* 15. Pure uncompressed sessions leave dp_manual_enabled=false and skip 0x00731365 /
     * 0x00731362; once manual mode is latched by DSC, narrow/NULL SST modes fail cleanly
     * instead of returning true without configuring DP_CONFIG_STREAM. */
    reset_mock();
    reset_dev_masks(&dev);
    assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                 &m_27gl850, 568720000ULL, false, false, &plan));
    assert(!dev.dp_manual_enabled && !mock_dp_manual_enabled && log_n == 11U);

    /* Arm manual mode (as after a DSC modeset) and verify narrow/NULL SST modes are rejected. */
    reset_mock();
    dev.dp_manual_enabled = true;
    mock_dp_manual_enabled = true;
    {
        struct nv_rs_kms_mode_timings m_narrow = {
            .pixel_clock_khz = 148500U, .hdisplay = 32U, .htotal = 64U, .vdisplay = 480U, .vtotal = 500U
        };
        assert(!kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                      &m_narrow, 148500000ULL, false, false, &plan));
        assert(log_n == 3U); /* Aborted before FLUSH(1) / DP_CTRL / DP_CONFIG_STREAM */
        reset_mock();
        mock_dp_manual_enabled = true;
        assert(!kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                      NULL, 148500000ULL, false, false, &plan));
        assert(log_n == 3U);
    }

    /* 16. Uncompressed DP_CONFIG_STREAM failure when manual mode is active fails link training. */
    reset_mock();
    dev.dp_manual_enabled = true;
    mock_dp_manual_enabled = true;
    mock_config_stream_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_27gl850, 568720000ULL, false, false, &plan));
    assert(dev.dp_manual_enabled && log_n == 11U);
    assert(log_ev[9].cmd == NV0073_CMD_DP_CONFIG_STREAM);

    /* 17. Uncompressed DP_CTRL fallback to insufficient 2L HBR (0x0a02) fails watermark calc (-34)
     * without issuing DP_CONFIG_STREAM! */
    reset_mock();
    dev.dp_manual_enabled = true;
    mock_dp_manual_enabled = true;
    mock_dp_ctrl_override_data = 0x0a02U;
    assert(!kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_27gl850, 568720000ULL, false, false, &plan));
    assert(log_n == 11U && log_ev[10].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE);

    /* 18. Uncompressed DP_CTRL trained rate override (HBR2 -> HBR3) passes exact trained
     * watermarks (incl. hBlankSym at +0x18) from nv_rs_modeset_calc_dp_sst_watermark to DP_CONFIG_STREAM. */
    reset_mock();
    dev.dp_manual_enabled = true;
    mock_dp_manual_enabled = true;
    mock_dp_ctrl_override_data = 0x1e04U;
    {
        u32 exp_tu = 0U, exp_wm = 0U, exp_hb = 0U, exp_vb = 0U, logged_hb = 0U;
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x1eU, 4U, 533250000ULL,
                                                   3840U, 4000U, 8U,
                                                   &exp_tu, &exp_wm, &exp_hb, &exp_vb) == 0);
        assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_4k60, 533250000ULL, false, false, &plan));
        assert(log_n == 12U);
        assert(log_ev[9].cmd == NV0073_CMD_DP_CONFIG_STREAM);
        memcpy(&logged_hb, log_ev[9].payload + 0x18, sizeof(logged_hb));
        assert(log_ev[9].arg1 == exp_tu && log_ev[9].arg2 == exp_wm &&
               logged_hb == exp_hb && log_ev[9].arg3 == exp_vb);
    }

    /* 19. 0.6% downspread margin: 716.667 MHz 8bpc (17,201 Mbps) exceeds 4L HBR2*0.994 (17,176 Mbps)
     * and therefore enables DSC on a 4L HBR2 GPU/sink instead of marginal uncompressed HBR2. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_max_link_rate = 3U; /* HBR2 */
    mock_dpcd_01[0] = 0x14U;
    {
        struct nv_rs_kms_mode_timings m_edge = {
            .pixel_clock_khz = 716667U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
        };
        assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_edge, 716667000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 1U && plan.link_bw == 0x14U);
    }

    /* 20. DSC FLUSH(0) failure after DP_CONFIG_STREAM (b36807ca disableFlush order) still
     * returns false and rolls back 0x160=0, GPU FEC=0, and 0x120=0. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_flush_exit_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 1U, 1U, NVDISP_SOR_PROTO_DP_B,
                                  &m_4k240, 2331750000ULL, true, false, &plan));
    assert(plan.dsc_enabled == 0U && !mock_gpu_fec_enabled);
    assert(mock_sink_dsc_enable == 0x00U && mock_sink_fec_ready == 0x00U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U);
    {
        int idx_stream = -1, idx_flush0 = -1, idx_rb_160 = -1;
        for (u32 i = 0U; i < log_n; i++) {
            if (log_ev[i].cmd == NV0073_CMD_DP_CONFIG_STREAM)
                idx_stream = (int)i;
            if (log_ev[i].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[i].arg0 == 0U)
                idx_flush0 = (int)i;
            if (log_ev[i].cmd == NV0073_CMD_DP_AUXCH_CTRL &&
                log_ev[i].arg0 == 0x08U && log_ev[i].arg1 == 0x00160U &&
                log_ev[i].arg3 == 0U)
                idx_rb_160 = (int)i;
        }
        assert(idx_stream >= 0 && idx_flush0 > idx_stream && idx_rb_160 > idx_flush0);
    }

    /* 20b. Margin-band mode (25,800 Mbps, between 25,764 and 25,920) on DP 2.1 UHBR link
     * tries UHBR10 x4 through all four ordered stages instead of skipping to DSC, while
     * once dp_manual_enabled is latched, UHBR is skipped so DP_CONFIG_STREAM is programmed. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dp_vers = 0x7U;
    mock_uhbr_mask = 0x1U;
    mock_plan_calls = 0;
    {
        static const u32 exp_stages[4] = { 0x3U, 0x5U, 0x7U, 0x9U };
        struct nv_rs_kms_mode_timings m_uhbr_margin = {
            .pixel_clock_khz = 1075000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
        };
        assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_uhbr_margin, 1075000000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 0U && mock_plan_calls == 0);
        {
            u32 uhbr_n = 0U;
            for (u32 i = 0U; i < log_n; i++) {
                if (log_ev[i].cmd == NV0073_CMD_DP2X_LINK_TRAINING_CTRL) {
                    assert(uhbr_n < 4U);
                    assert(log_ev[i].arg0 == exp_stages[uhbr_n]);
                    assert(log_ev[i].arg1 == ((0x0aU << 4) | 4U)); /* UHBR10 x4 */
                    uhbr_n++;
                }
            }
            assert(uhbr_n == 4U);
        }

        /* Major C3Z5Q: When output A fails UHBR on a DP 2.1 UHBR-capable GPU, DSC MUST
         * refuse latching device-wide manual mode (0x00731365) so output B (1,269 MHz RGB8,
         * 30.456 Gbps, no DP 1.4 FEC) still trains UHBR10 x4 independently of A's history! */
        reset_mock();
        reset_dev_masks(&dev);
        mock_dp_vers = 0x7U;
        mock_uhbr_mask = 0x1U;
        mock_uhbr_fail = true;
        mock_plan_calls = 0;
        /* Above nominal HBR3 (30.456 Gbps > 25.92 Gbps): UHBR fails, refuses latching manual mode! */
        assert(!kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                      &m_4k144, 1269000000ULL, false, false, &plan));
        assert(!dev.dp_manual_enabled && !mock_dp_manual_enabled && dev.dp_uhbr_capable);
        assert(plan.dsc_enabled == 0U && mock_plan_calls == 0);
        for (u32 i = 0U; i < log_n; i++)
            assert(log_ev[i].cmd != NV0073_CMD_DP_SET_MANUAL_DISPLAYPORT);

        /* Margin-band mode (25.8 Gbps <= nominal 25.92 Gbps) when UHBR fails falls through to
         * RM-managed uncompressed HBR3 x4 without latching manual DP mode! */
        reset_mock();
        reset_dev_masks(&dev);
        mock_dp_vers = 0x7U;
        mock_uhbr_mask = 0x1U;
        mock_uhbr_fail = true;
        mock_plan_calls = 0;
        assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_uhbr_margin, 1075000000ULL, false, false, &plan));
        assert(!dev.dp_manual_enabled && !mock_dp_manual_enabled && plan.dsc_enabled == 0U);
        for (u32 i = 0U; i < log_n; i++)
            assert(log_ev[i].cmd != NV0073_CMD_DP_SET_MANUAL_DISPLAYPORT);

        /* Output B (0x0800, no DP 1.4 FEC) now trains 1,269 MHz RGB8 via UHBR10 x4 cleanly! */
        reset_mock();
        mock_dp_vers = 0x7U;
        mock_uhbr_mask = 0x1U;
        mock_fec_supported = false;
        mock_dpcd_90 = 0x00U;
        mock_plan_calls = 0;
        assert(kms_train_dp_link_gsp(&dev, 0x0800U, 1U, 1U, NVDISP_SOR_PROTO_DP_A,
                                     &m_4k144, 1269000000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 0U && !dev.dp_manual_enabled && mock_plan_calls == 0);
        {
            u32 uhbr_n = 0U;
            for (u32 i = 0U; i < log_n; i++) {
                if (log_ev[i].cmd == NV0073_CMD_DP2X_LINK_TRAINING_CTRL)
                    uhbr_n++;
            }
            assert(uhbr_n == 4U);
        }

        /* Defense-in-depth: if manual mode were already latched, UHBR is still bypassed. */
        reset_mock();
        dev.dp_manual_enabled = true;
        mock_dp_manual_enabled = true;
        mock_dp_vers = 0x7U;
        mock_uhbr_mask = 0x1U;
        mock_plan_calls = 0;
        assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_uhbr_margin, 1075000000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 1U && mock_plan_calls > 0);
        {
            bool saw_stream = false;
            for (u32 i = 0U; i < log_n; i++) {
                assert(log_ev[i].cmd != NV0073_CMD_DP2X_LINK_TRAINING_CTRL);
                if (log_ev[i].cmd == NV0073_CMD_DP_CONFIG_STREAM)
                    saw_stream = true;
            }
            assert(saw_stream);
        }

        /* Major C5Pjk: 2-lane UHBR sink encodes 2 lanes (0x0a<<4 | 2 = 0xa2) in DP2X training
         * and rejects 30.456 Gbps (> 19.34 Gbps 2L UHBR10) while accepting 19.2 Gbps! */
        reset_mock();
        reset_dev_masks(&dev);
        mock_dp_vers = 0x7U;
        mock_uhbr_mask = 0x1U;
        mock_dpcd_01[0] = 0x1eU;
        mock_dpcd_01[1] = 0x82U; /* 2 lanes */
        assert(!kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                      &m_4k144, 1269000000ULL, false, false, &plan));
        {
            struct nv_rs_kms_mode_timings m_2l_uhbr10 = {
                .pixel_clock_khz = 800000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
            };
            reset_mock();
            reset_dev_masks(&dev);
            mock_dp_vers = 0x7U;
            mock_uhbr_mask = 0x1U;
            mock_dpcd_01[0] = 0x1eU;
            mock_dpcd_01[1] = 0x82U; /* 2 lanes */
            assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                         &m_2l_uhbr10, 800000000ULL, false, false, &plan));
            u32 uhbr_2l = 0U;
            for (u32 i = 0U; i < log_n; i++) {
                if (log_ev[i].cmd == NV0073_CMD_DP2X_LINK_TRAINING_CTRL) {
                    u32 dp2x_data = 0U;
                    memcpy(&dp2x_data, log_ev[i].payload + 0x0c, 4);
                    assert(dp2x_data == 0xa2U);
                    uhbr_2l++;
                }
            }
            assert(uhbr_2l == 4U);
        }
    }

    /* 20c. In manual mode, when RBR fits raw bitrate but fails HBlank watermark precheck
     * (1920/1928 @ 148.5 MHz needs 11 HBlank px at RBR, 8 at HBR), step up to HBR (0x0a04). */
    reset_mock();
    reset_dev_masks(&dev);
    dev.dp_manual_enabled = true;
    mock_dp_manual_enabled = true;
    {
        struct nv_rs_kms_mode_timings m_tight_hb = {
            .pixel_clock_khz = 148500U, .hdisplay = 1920U, .htotal = 1928U, .vdisplay = 1080U, .vtotal = 1125U
        };
        u32 exp_tu = 0U, exp_wm = 0U, exp_hb = 0U, exp_vb = 0U;
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x06U, 4U, 148500000ULL,
                                                   1920U, 1928U, 8U,
                                                   &exp_tu, &exp_wm, &exp_hb, &exp_vb) == -34);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x0aU, 4U, 148500000ULL,
                                                   1920U, 1928U, 8U,
                                                   &exp_tu, &exp_wm, &exp_hb, &exp_vb) == 0);
        assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_tight_hb, 148500000ULL, false, false, &plan));
        assert(log_n == 12U);
        assert(log_ev[7].cmd == NV0073_CMD_DP_CTRL && (log_ev[7].arg1 & 0xff1fU) == 0x0a04U);
        assert(log_ev[9].cmd == NV0073_CMD_DP_CONFIG_STREAM &&
               log_ev[9].arg1 == exp_tu && log_ev[9].arg2 == exp_wm);
    }

    /* 20d. Bit-exact bps comparison (0.6% margin): 214.700 MHz RGB8 (5,152,800,000 bps)
     * fits 4L RBR*0.994 (5,152,896,000 bps) uncompressed even without DSC, while 214.705 MHz
     * (5,152,920,000 bps) exceeds 4L RBR capacity and is rejected when DSC is unsupported. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_dsc_supported = false;
    mock_max_link_rate = 1U; /* RBR */
    mock_dpcd_01[0] = 0x06U;
    mock_dpcd_01[1] = 0x84U;
    {
        struct nv_rs_kms_mode_timings m_rbr_fit = {
            .pixel_clock_khz = 214700U, .hdisplay = 1920U, .htotal = 2200U, .vdisplay = 1080U, .vtotal = 1125U
        };
        struct nv_rs_kms_mode_timings m_rbr_over = {
            .pixel_clock_khz = 214705U, .hdisplay = 1920U, .htotal = 2200U, .vdisplay = 1080U, .vtotal = 1125U
        };
        assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_rbr_fit, 214700000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 0U && log_ev[7].cmd == NV0073_CMD_DP_CTRL &&
               (log_ev[7].arg1 & 0xff1fU) == 0x0604U);

        /* In auto mode (!dp_manual_enabled), 214.705 MHz (<= nominal 5.184 Gbps) falls through
         * to RM-managed uncompressed RBR x4 when DSC is unsupported, while 216.001 MHz (> nominal)
         * and manual-mode 214.705 MHz are rejected cleanly! */
        reset_mock();
        mock_dsc_supported = false;
        mock_max_link_rate = 1U;
        mock_dpcd_01[0] = 0x06U;
        mock_dpcd_01[1] = 0x84U;
        assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_rbr_over, 214705000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 0U && !dev.dp_manual_enabled);

        reset_mock();
        mock_dsc_supported = false;
        mock_max_link_rate = 1U;
        mock_dpcd_01[0] = 0x06U;
        mock_dpcd_01[1] = 0x84U;
        {
            struct nv_rs_kms_mode_timings m_rbr_above_nom = {
                .pixel_clock_khz = 216001U, .hdisplay = 1920U, .htotal = 2200U, .vdisplay = 1080U, .vtotal = 1125U
            };
            assert(!kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                          &m_rbr_above_nom, 216001000ULL, false, false, &plan));
        }

        reset_mock();
        dev.dp_manual_enabled = true;
        mock_dp_manual_enabled = true;
        mock_dsc_supported = false;
        mock_max_link_rate = 1U;
        mock_dpcd_01[0] = 0x06U;
        mock_dpcd_01[1] = 0x84U;
        assert(!kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                      &m_rbr_over, 214705000ULL, false, false, &plan));

        /* Exact RBR*0.994 boundary (214.704 MHz = 5,152,896,000 bps): matches dp_dsc.rs
         * strict `<` limit (214.703 MHz fits RBR in manual mode, whereas 214.704 MHz steps
         * up to HBR on HBR-capable links and uses DSC on RBR-max DSC links). */
        struct nv_rs_kms_mode_timings m_rbr_exact_below = {
            .pixel_clock_khz = 214703U, .hdisplay = 1920U, .htotal = 2400U, .vdisplay = 1080U, .vtotal = 1125U
        };
        struct nv_rs_kms_mode_timings m_rbr_exact_eq = {
            .pixel_clock_khz = 214704U, .hdisplay = 1920U, .htotal = 2400U, .vdisplay = 1080U, .vtotal = 1125U
        };
        reset_mock();
        reset_dev_masks(&dev);
        dev.dp_manual_enabled = true;
        mock_dp_manual_enabled = true;
        mock_max_link_rate = 2U; /* HBR */
        mock_dpcd_01[0] = 0x0aU;
        mock_dpcd_01[1] = 0x84U;
        assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_rbr_exact_below, 214703000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 0U && log_ev[7].cmd == NV0073_CMD_DP_CTRL &&
               (log_ev[7].arg1 & 0xff1fU) == 0x0604U);

        reset_mock();
        dev.dp_manual_enabled = true;
        mock_dp_manual_enabled = true;
        mock_max_link_rate = 2U; /* HBR */
        mock_dpcd_01[0] = 0x0aU;
        mock_dpcd_01[1] = 0x84U;
        assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_rbr_exact_eq, 214704000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 0U && log_ev[7].cmd == NV0073_CMD_DP_CTRL &&
               (log_ev[7].arg1 & 0xff1fU) == 0x0a04U);

        reset_mock();
        reset_dev_masks(&dev);
        mock_dsc_supported = true;
        mock_max_link_rate = 1U; /* RBR max (auto mode) */
        mock_dpcd_01[0] = 0x06U;
        mock_dpcd_01[1] = 0x84U;
        assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_rbr_exact_eq, 214704000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 1U && plan.link_bw == 0x06U);

        /* Matching RBR-only exact-capacity case with manual mode already latched:
         * must still route to DSC and submit DP_CONFIG_STREAM instead of failing in SST loop. */
        reset_mock();
        reset_dev_masks(&dev);
        dev.dp_manual_enabled = true;
        mock_dp_manual_enabled = true;
        mock_dsc_supported = true;
        mock_max_link_rate = 1U; /* RBR max (manual mode) */
        mock_dpcd_01[0] = 0x06U;
        mock_dpcd_01[1] = 0x84U;
        assert(kms_train_dp_link_gsp(&dev, 0x2000U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_rbr_exact_eq, 214704000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 1U && plan.link_bw == 0x06U);
        {
            bool saw_stream = false;
            for (u32 i = 0U; i < log_n; i++) {
                if (log_ev[i].cmd == NV0073_CMD_DP_CONFIG_STREAM)
                    saw_stream = true;
            }
            assert(saw_stream);
        }
    }

    /* 20f. Legacy RM-managed uncompressed fallback when AUX DPCD 0x0000e is unreadable and
     * dp_manual_enabled=false: 1,078,000 kHz RGB8 (25,872 Mbps <= nominal 25,920 Mbps) still
     * issues DP_CTRL HBR3 x4 instead of being diverted into DSC with unverified sink caps. */
    reset_mock();
    reset_dev_masks(&dev);
    mock_max_link_rate = 4U; /* HBR3 */
    mock_uhbr_mask = 0U;
    mock_aux_0e_fail = true;
    {
        struct nv_rs_kms_mode_timings m_hbr3_legacy = {
            .pixel_clock_khz = 1078000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
        };
        assert(kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                     &m_hbr3_legacy, 1078000000ULL, false, false, &plan));
        assert(plan.dsc_enabled == 0U && log_ev[6].cmd == NV0073_CMD_DP_CTRL &&
               (log_ev[6].arg1 & 0xff1fU) == 0x1e04U);
    }

    /* 20e. In manual DP mode, SET_SOR_FLUSH_MODE(true) failure MUST abort before DP_CTRL
     * or SET_SOR_FLUSH_MODE(false). */
    reset_mock();
    reset_dev_masks(&dev);
    dev.dp_manual_enabled = true;
    mock_dp_manual_enabled = true;
    mock_flush_enter_fail = true;
    assert(!kms_train_dp_link_gsp(&dev, 0x0800U, 0U, 0U, NVDISP_SOR_PROTO_DP_A,
                                  &m_27gl850, 568720000ULL, false, false, &plan));
    assert(log_n == 6U && log_ev[5].cmd == NV5070_CMD_SET_SOR_FLUSH_MODE && log_ev[5].arg0 == 1U);
    for (u32 i = 0U; i < log_n; i++)
        assert(log_ev[i].cmd != NV0073_CMD_DP_CTRL);

    /* 21. Direct Rust FFI edge-case coverage for nv_rs_modeset_calc_dp_sst_watermark(). */
    {
        u32 tu = 0U, wm = 0U, hb = 0U, vb = 0U;
        u8 caps60[60], caps64[64];
        memset(caps60, 0, sizeof(caps60));
        memset(caps64, 0, sizeof(caps64));

        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 148500000ULL, 1920U, 2200U, 8U,
                                                   NULL, &wm, &hb, &vb) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 148500000ULL, 1920U, 2200U, 8U,
                                                   &tu, NULL, &hb, &vb) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 148500000ULL, 1920U, 2200U, 8U,
                                                   &tu, &wm, NULL, &vb) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 148500000ULL, 1920U, 2200U, 8U,
                                                   &tu, &wm, &hb, NULL) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 148500000ULL, 1920U, 2200U, 7U,
                                                   &tu, &wm, &hb, &vb) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x05U, 4U, 148500000ULL, 1920U, 2200U, 8U,
                                                   &tu, &wm, &hb, &vb) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 3U, 148500000ULL, 1920U, 2200U, 8U,
                                                   &tu, &wm, &hb, &vb) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 0ULL, 1920U, 2200U, 8U,
                                                   &tu, &wm, &hb, &vb) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 148500000ULL, 60U, 2200U, 8U,
                                                   &tu, &wm, &hb, &vb) == -22);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 148500000ULL, 1920U, 1920U, 8U,
                                                   &tu, &wm, &hb, &vb) == -22);

        /* 60B and 64B DP_GET_CAPS: caps[0x16] toggles increased watermark floor (20 -> 22). */
        assert(nv_rs_modeset_calc_dp_sst_watermark(caps60, sizeof(caps60), 0x1eU, 4U, 148500000ULL,
                                                   1920U, 2200U, 8U, &tu, &wm, &hb, &vb) == 0);
        assert(tu == 64U && wm == 20U);
        caps60[0x16] = 1U;
        assert(nv_rs_modeset_calc_dp_sst_watermark(caps60, sizeof(caps60), 0x1eU, 4U, 148500000ULL,
                                                   1920U, 2200U, 8U, &tu, &wm, &hb, &vb) == 0);
        assert(tu == 64U && wm == 22U);
        caps64[0x16] = 1U;
        assert(nv_rs_modeset_calc_dp_sst_watermark(caps64, sizeof(caps64), 0x1eU, 4U, 148500000ULL,
                                                   1920U, 2200U, 8U, &tu, &wm, &hb, &vb) == 0);
        assert(tu == 64U && wm == 22U);
        /* Short caps (< 60B) safely ignore caps[0x16] and fall back to floor 20. */
        assert(nv_rs_modeset_calc_dp_sst_watermark(caps60, 16U, 0x1eU, 4U, 148500000ULL,
                                                   1920U, 2200U, 8U, &tu, &wm, &hb, &vb) == 0);
        assert(tu == 64U && wm == 20U);

        /* 6, 10, 12 bpc valid calls and -34 (-ERANGE) bandwidth failure. */
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x06U, 4U, 148500000ULL, 1920U, 2200U, 6U,
                                                   &tu, &wm, &hb, &vb) == 0 && tu == 64U);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x14U, 4U, 148500000ULL, 1920U, 2200U, 10U,
                                                   &tu, &wm, &hb, &vb) == 0 && tu == 64U);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x1eU, 4U, 148500000ULL, 1920U, 2200U, 12U,
                                                   &tu, &wm, &hb, &vb) == 0 && tu == 64U);
        assert(nv_rs_modeset_calc_dp_sst_watermark(NULL, 0U, 0x1eU, 4U, 1188000000ULL, 3840U, 4000U, 8U,
                                                   &tu, &wm, &hb, &vb) == -34);
    }

    /* Fix #3 (PRRT_kwDOV-kH5s7DiPl6): Assigned SOR with UHBR10-only (19.34 Gbps on 2 lanes)
     * MUST reject a 2-lane 30.456 Gbps mode in kms_dp_prepare_link_gsp() BEFORE the caller
     * detaches an outgoing head, while nominal SST fallback still succeeds when it fits! */
    {
        struct nv_rs_dp_link_prep prep;
        struct nv_rs_dp_dsc_plan plan;
        struct nv_rs_kms_mode_timings uhbr_mode = {
            .pixel_clock_khz = 1269000U, .hdisplay = 3840U, .htotal = 4000U,
            .vdisplay = 2160U, .vtotal = 2222U,
        };
        struct nv_rs_kms_mode_timings sst_margin_mode = {
            .pixel_clock_khz = 538000U, .hdisplay = 2560U, .htotal = 2720U,
            .vdisplay = 1440U, .vtotal = 1481U,
        };
        reset_mock();
        dev.caps.core_channel_class = 0xc97dU;
        dev.dp_manual_enabled = false;
        dev.dp_uhbr_capable = false;
        mock_dp_vers = 0x4U;
        mock_uhbr_mask = 0x1U; /* UHBR10 only: 19.34 Gbps on 2 lanes */
        mock_dpcd_01[0] = 0x1e; /* HBR3 */
        mock_dpcd_01[1] = 0x82; /* 2 lanes -> nominal SST = 12.96 Gbps, 0.6% margin = 12.882 Gbps */
        memset(&prep, 0, sizeof(prep));
        memset(&plan, 0, sizeof(plan));
        assert(!kms_dp_prepare_link_gsp(&dev, 0x100U, 0U, &uhbr_mode,
                                        1269000000ULL, false, false, &prep, &plan));
        assert(dev.dp_uhbr_capable);
        assert(!prep.try_uhbr);

        /* Nominal SST fallback (12.912 Gbps: exceeds 0.6% margin 12.882 Gbps, fits nominal 12.96 Gbps)
         * still succeeds on the same UHBR10-only 2-lane SOR AND even when assigned SOR has uhbr_mask==0! */
        memset(&prep, 0, sizeof(prep));
        memset(&plan, 0, sizeof(plan));
        assert(kms_dp_prepare_link_gsp(&dev, 0x100U, 0U, &sst_margin_mode,
                                       538000000ULL, false, false, &prep, &plan));
        assert(prep.use_sst);

        mock_uhbr_mask = 0x0U; /* Assigned SOR has no UHBR on a dp_uhbr_capable GPU */
        memset(&prep, 0, sizeof(prep));
        memset(&plan, 0, sizeof(plan));
        assert(kms_dp_prepare_link_gsp(&dev, 0x100U, 0U, &sst_margin_mode,
                                       538000000ULL, false, false, &prep, &plan));
        assert(prep.use_sst && !prep.try_uhbr);

        /* Assigned SOR supporting UHBR20 (0x4 -> 38.685 Gbps on 2 lanes) accepts 30.456 Gbps
         * when sink UHBR coding-cap or rates-register (0x02215) DPCD AUX read fails (fallback to SOR mask)! */
        mock_uhbr_mask = 0x4U;
        mock_dpcd_uhbr_ok = false;
        memset(&prep, 0, sizeof(prep));
        memset(&plan, 0, sizeof(plan));
        assert(kms_dp_prepare_link_gsp(&dev, 0x100U, 0U, &uhbr_mode,
                                       1269000000ULL, false, false, &prep, &plan));
        assert(prep.try_uhbr && prep.eff_uhbr_mask == 0x4U);

        /* Keep 128b/132b coding available (0x02206) and fail ONLY the UHBR rates read (0x02215),
         * verifying that 0x02215 was actually requested over AUX before falling back to SOR mask. */
        mock_dpcd_uhbr_ok = true;
        mock_dpcd_2206 = 0x02U;
        mock_dpcd_2215_fail = true;
        log_n = 0;
        memset(&prep, 0, sizeof(prep));
        memset(&plan, 0, sizeof(plan));
        assert(kms_dp_prepare_link_gsp(&dev, 0x100U, 0U, &uhbr_mode,
                                       1269000000ULL, false, false, &prep, &plan));
        assert(prep.try_uhbr && prep.eff_uhbr_mask == 0x4U);
        {
            bool saw_2206 = false, saw_2215 = false;
            for (u32 i = 0; i < log_n; i++) {
                if (log_ev[i].cmd == 0x00731341U && log_ev[i].arg0 == 0x09U) {
                    if (log_ev[i].arg1 == 0x02206U)
                        saw_2206 = true;
                    if (log_ev[i].arg1 == 0x02215U)
                        saw_2215 = true;
                }
            }
            assert(saw_2206 && saw_2215);
        }
        mock_dpcd_2215_fail = false;

        /* Successful AUX read reporting zero UHBR rates (0x02215 == 0) MUST reject the
         * 30.456 Gbps mode with eff_uhbr_mask == 0 instead of falling back to SOR mask. */
        mock_dpcd_uhbr_ok = true;
        mock_dpcd_2206 = 0x02U;
        mock_dpcd_2215 = 0x00U;
        mock_uhbr_mask = 0x4U;
        memset(&prep, 0, sizeof(prep));
        memset(&plan, 0, sizeof(plan));
        assert(!kms_dp_prepare_link_gsp(&dev, 0x100U, 0U, &uhbr_mode,
                                        1269000000ULL, false, false, &prep, &plan));
        assert(!prep.try_uhbr && prep.eff_uhbr_mask == 0U);

        /* Round-4 Finding 3 (PRRT_kwDOV-kH5s7DiqsN): Sink-vs-SOR UHBR intersection!
         * (a) SOR advertises UHBR20 (0x4) only, sink advertises UHBR13.5 only (DPCD 0x2215=0x04 -> 0x2):
         *     intersection == 0 -> 2-lane 24 Gbps mode rejected in prepare BEFORE SOR detach! */
        {
            struct nv_rs_kms_mode_timings uhbr_24g_mode = {
                .pixel_clock_khz = 1000000U, .hdisplay = 3840U, .htotal = 4000U,
                .vdisplay = 2160U, .vtotal = 2222U,
            };
            mock_dpcd_uhbr_ok = true;
            mock_dpcd_2206 = 0x02U; /* 128b/132b supported */
            mock_dpcd_2215 = 0x04U; /* UHBR13.5 only (mask 0x2) */
            mock_uhbr_mask = 0x4U;  /* SOR UHBR20 only */
            memset(&prep, 0, sizeof(prep));
            memset(&plan, 0, sizeof(plan));
            assert(!kms_dp_prepare_link_gsp(&dev, 0x100U, 0U, &uhbr_24g_mode,
                                            1000000000ULL, false, false, &prep, &plan));
            assert(!prep.try_uhbr && prep.eff_uhbr_mask == 0U);

            /* Nominal SST fallback still succeeds even when eff_uhbr_mask == 0! */
            memset(&prep, 0, sizeof(prep));
            memset(&plan, 0, sizeof(plan));
            assert(kms_dp_prepare_link_gsp(&dev, 0x100U, 0U, &sst_margin_mode,
                                           538000000ULL, false, false, &prep, &plan));
            assert(prep.use_sst && !prep.try_uhbr);

            /* (b) SOR advertises UHBR13.5|UHBR20 (0x6), sink advertises UHBR13.5 only (0x2):
             *     - 2-lane 30.456 Gbps (needs UHBR20) MUST reject in prepare!
             *     - 2-lane 24 Gbps (fits UHBR13.5) passes prepare with eff_uhbr_mask==0x2,
             *       and training passes UHBR13.5 (NOT UHBR20) to RM! */
            mock_uhbr_mask = 0x6U;
            memset(&prep, 0, sizeof(prep));
            memset(&plan, 0, sizeof(plan));
            assert(!kms_dp_prepare_link_gsp(&dev, 0x100U, 0U, &uhbr_mode,
                                            1269000000ULL, false, false, &prep, &plan));
            assert(!prep.try_uhbr && prep.eff_uhbr_mask == 0x2U);

            memset(&prep, 0, sizeof(prep));
            memset(&plan, 0, sizeof(plan));
            assert(kms_dp_prepare_link_gsp(&dev, 0x100U, 0U, &uhbr_24g_mode,
                                           1000000000ULL, false, false, &prep, &plan));
            assert(prep.try_uhbr && prep.eff_uhbr_mask == 0x2U);
            /* Verify training receives eff_uhbr_mask (0x2, UHBR13.5 only) rather than
             * raw SOR uhbr_mask (0x6, UHBR13.5|UHBR20):
             * 1) Even when UHBR13.5 fails training, it MUST NOT fall through to UHBR20 (0x0c)!
             * 2) When UHBR13.5 succeeds, it trains at bw_code 0x0b (UHBR13.5) only! */
            mock_uhbr_fail = true;
            log_n = 0;
            assert(!kms_train_dp_link_prepared_gsp(&dev, 0x100U, 0U, 0U,
                                                   NVDISP_SOR_PROTO_DP_A, &uhbr_24g_mode,
                                                   1000000000ULL, false, false, false, &prep, &plan));
            {
                bool saw_uhbr135 = false, saw_uhbr20 = false;
                for (u32 i = 0; i < log_n; i++) {
                    if (log_ev[i].cmd == 0x00731383U) {
                        u32 data = 0;
                        memcpy(&data, log_ev[i].payload + 0x0c, 4);
                        if (((data >> 4) & 0xfU) == 0x0bU) /* UHBR13.5 */
                            saw_uhbr135 = true;
                        if (((data >> 4) & 0xfU) == 0x0cU) /* UHBR20 */
                            saw_uhbr20 = true;
                    }
                }
                assert(saw_uhbr135 && !saw_uhbr20);
            }
            mock_uhbr_fail = false;
            log_n = 0;
            assert(kms_train_dp_link_prepared_gsp(&dev, 0x100U, 0U, 0U,
                                                  NVDISP_SOR_PROTO_DP_A, &uhbr_24g_mode,
                                                  1000000000ULL, false, false, false, &prep, &plan));
            {
                bool saw_uhbr135 = false, saw_uhbr20 = false;
                for (u32 i = 0; i < log_n; i++) {
                    if (log_ev[i].cmd == 0x00731383U) {
                        u32 data = 0;
                        memcpy(&data, log_ev[i].payload + 0x0c, 4);
                        if (((data >> 4) & 0xfU) == 0x0bU) /* UHBR13.5 */
                            saw_uhbr135 = true;
                        if (((data >> 4) & 0xfU) == 0x0cU) /* UHBR20 */
                            saw_uhbr20 = true;
                    }
                }
                assert(saw_uhbr135 && !saw_uhbr20);
            }
        }
    }

    return 0;
}
"""

DRM_CLOCK_TEST_HEADER = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;
#define DRM_FORMAT_ABGR16161616F 0x48344241U
#define DRM_FORMAT_XBGR16161616F 0x48344258U

struct drm_device { int dummy; };
struct drm_format_info { u32 format; };
struct drm_framebuffer { const struct drm_format_info *format; };
struct drm_plane_state { struct drm_framebuffer *fb; };
struct drm_plane { struct drm_plane_state *state; };
struct drm_crtc { struct drm_device *dev; struct drm_plane *primary; };
struct drm_color_ctm { u64 matrix[9]; };
struct drm_property_blob { size_t length; void *data; };
struct drm_connector_state { struct drm_crtc *crtc; };
struct drm_connector { struct drm_device *dev; struct drm_connector_state *state; };
struct drm_display_mode {
    int hdisplay, hsync_start, hsync_end, htotal;
    int vdisplay, vsync_start, vsync_end, vtotal;
    int clock;
    u32 flags;
};
enum drm_mode_status { MODE_OK = 0, MODE_CLOCK_HIGH = 1, MODE_CLOCK_LOW = 2, MODE_BAD_HVALUE = 3 };
#define NV_RS_HAVE_DRM_CONN_MODE_VALID_CONST 1
struct drm_crtc_state {
    bool enable;
    bool active;
    bool async_flip;
    bool needs_modeset;
    bool color_mgmt_changed;
    struct drm_property_blob *degamma_lut;
    struct drm_property_blob *ctm;
    struct drm_property_blob *gamma_lut;
    struct drm_display_mode adjusted_mode;
};
static int nv_rs_drm_validate_color_mgmt(u64 a, u64 b, u64 c) { (void)a; (void)b; (void)c; return 0; }
static int nv_rs_drm_ctm_to_csc(const u64 *m, s32 *o) { (void)m; (void)o; return 0; }
typedef struct drm_crtc_state nv_rs_drm_atomic_state_t;

struct nv_rs_kms_device { int dummy; };
struct nv_rs_kms_mode_timings {
    u32 pixel_clock_khz;
    u32 hdisplay, hsync_start, hsync_end, htotal;
    u32 vdisplay, vsync_start, vsync_end, vtotal;
    u32 flags;
};
struct nv_rs_kms_gpu_caps {
    u8  display_present;
    u32 max_heads;
    u32 core_channel_class;
    u32 max_single_head_pclk_khz;
};
struct nv_rs_kms_connector_info {
    u32 dpy_id, type, sor_index;
};
#define READ_ONCE(x) (x)
#define NV_RS_CRTC_MAX_PENDING_FLIP_FBS 4U
struct nv_rs_drm_connector {
    struct drm_connector base;
    struct nv_rs_kms_connector_info info;
};
struct nv_rs_drm_device {
    struct nv_rs_kms_gpu_caps caps;
    struct nv_rs_kms_device *kms_dev;
    u32 num_connectors;
    struct nv_rs_drm_connector connectors[2];
};
struct nv_rs_kms_ops {
    int (*validate_mode)(struct nv_rs_kms_device *dev, u32 dpy_id,
                         u32 connector_type, u32 sor_index,
                         const struct nv_rs_kms_mode_timings *mode,
                         u32 fb_format);
};

static struct nv_rs_kms_ops nv_kms;
static struct nv_rs_drm_device mock_nv_dev;
static bool readonly_probe = false;
struct nv_rs_retiring_fb { int dummy; };
struct nv_rs_drm_crtc {
    struct drm_crtc base;
    u32 head;
    u32 pending_flip_old_fb_count;
    bool disable_pending;
    bool ilut_dirty;
};
struct nv_rs_crtc_state {
    struct nv_rs_retiring_fb *retire_node_p;
    struct nv_rs_retiring_fb *retire_node_c;
};
static struct nv_rs_crtc_state mock_nv_crtc_state;
#define GFP_KERNEL 0
static void *kzalloc(size_t sz, int gfp) { (void)gfp; return calloc(1, sz); }
static struct nv_rs_crtc_state *to_nv_crtc_state(struct drm_crtc_state *s) {
    (void)s;
    return &mock_nv_crtc_state;
}
static struct drm_plane_state *mock_new_ps;
static struct drm_plane_state *mock_old_ps;
static u32 mock_validate_calls;
static u32 mock_validate_last_dpy;
static u32 mock_validate_last_fmt;
static u32 mock_validate_last_clk;
static int mock_validate_rc;

static int mock_validate_mode(struct nv_rs_kms_device *dev, u32 dpy_id,
                              u32 connector_type, u32 sor_index,
                              const struct nv_rs_kms_mode_timings *mode,
                              u32 fb_format) {
    (void)dev; (void)connector_type; (void)sor_index;
    mock_validate_calls++;
    mock_validate_last_dpy = dpy_id;
    mock_validate_last_fmt = fb_format;
    mock_validate_last_clk = mode ? mode->pixel_clock_khz : 0U;
    return mock_validate_rc;
}

static struct nv_rs_drm_device *to_nv_drm_dev(struct drm_device *dev) {
    (void)dev;
    return &mock_nv_dev;
}
static struct nv_rs_drm_crtc mock_nv_crtc;
static struct nv_rs_drm_crtc *to_nv_crtc(struct drm_crtc *c) {
    (void)c;
    return &mock_nv_crtc;
}
static struct nv_rs_drm_connector *to_nv_conn(struct drm_connector *c) {
    return (struct nv_rs_drm_connector *)((char *)c - offsetof(struct nv_rs_drm_connector, base));
}
static struct drm_crtc_state *drm_atomic_get_new_crtc_state(nv_rs_drm_atomic_state_t *s,
                                                            struct drm_crtc *c) {
    (void)c;
    return s;
}
static struct drm_connector_state *drm_atomic_get_new_connector_state(nv_rs_drm_atomic_state_t *s,
                                                                      struct drm_connector *c) {
    (void)s;
    return c->state;
}
static struct drm_plane_state *drm_atomic_get_new_plane_state(nv_rs_drm_atomic_state_t *s,
                                                              struct drm_plane *p) {
    (void)s; (void)p;
    return mock_new_ps;
}
static bool nv_rs_async_flip_fb_programmable(struct nv_rs_drm_device *nv_dev,
                                             struct drm_plane_state *ps) {
    (void)nv_dev; (void)ps;
    return true;
}
static struct drm_plane_state *drm_atomic_get_old_plane_state(nv_rs_drm_atomic_state_t *s,
                                                              struct drm_plane *p) {
    (void)s; (void)p;
    return mock_old_ps;
}
static bool drm_atomic_crtc_needs_modeset(const struct drm_crtc_state *s) {
    return s->needs_modeset;
}
"""

DRM_CLOCK_TEST_MAIN = r"""
int main(void) {
    struct drm_device ddev = {0};
    struct drm_crtc crtc = { .dev = &ddev };
    struct drm_crtc_state st = {
        .enable = true,
        .active = true,
        .adjusted_mode = { .hdisplay = 3840, .vdisplay = 2160, .clock = 2331750 },
    };

    /* Ada (C77D < C97D): 2,331,750 kHz exceeds 31-bit single-head limit -> -EINVAL. */
    mock_nv_dev.caps.display_present = 1;
    mock_nv_dev.caps.core_channel_class = 0xc77dU;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == -EINVAL);

    /* Exact 31-bit boundary: 2,147,483 kHz passes, 2,147,484 kHz fails. */
    st.adjusted_mode.clock = 2147483;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == 0);
    st.adjusted_mode.clock = 2147484;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == -EINVAL);

    /* 4K@144Hz (1,269,000 kHz) passes on Ada C77D. */
    st.adjusted_mode.clock = 1269000;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == 0);

    /* Blackwell C97D & CA7D program high clock bits -> 2,331,750 kHz passes. */
    st.adjusted_mode.clock = 2331750;
    mock_nv_dev.caps.core_channel_class = 0xc97dU;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == 0);
    mock_nv_dev.caps.core_channel_class = 0xca7dU;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == 0);

    /* Headless (display_present == 0) does not reject high clock. */
    mock_nv_dev.caps.display_present = 0;
    mock_nv_dev.caps.core_channel_class = 0xc77dU;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == 0);

    /* Negative or zero clock rejected cleanly. */
    mock_nv_dev.caps.display_present = 1;
    st.adjusted_mode.clock = 0;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == -EINVAL);
    st.adjusted_mode.clock = -1;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == -EINVAL);

    /* FP16 <-> integer async_flip transitions rejected on C57D..C87D, allowed on C97D+. */
    {
        struct drm_format_info fmt_xrgb = { .format = 0x34325258U };
        struct drm_format_info fmt_fp16 = { .format = DRM_FORMAT_ABGR16161616F };
        struct drm_framebuffer fb_int = { .format = &fmt_xrgb };
        struct drm_framebuffer fb_fp = { .format = &fmt_fp16 };
        struct drm_plane_state old_ps = { .fb = &fb_int };
        struct drm_plane_state new_ps = { .fb = &fb_fp };
        struct drm_plane pri = { .state = &old_ps };
        crtc.primary = &pri;
        mock_old_ps = &old_ps;
        mock_new_ps = &new_ps;
        st.adjusted_mode.clock = 148500;
        st.async_flip = true;
        mock_nv_dev.caps.display_present = 1;
        mock_nv_dev.caps.core_channel_class = 0xc77dU;
        assert(nv_rs_crtc_atomic_check(&crtc, &st) == -EINVAL);
        /* Same-class FP16 -> FP16 async flip allowed on C77D. */
        old_ps.fb = &fb_fp;
        assert(nv_rs_crtc_atomic_check(&crtc, &st) == 0);
        /* Integer -> FP16 async flip allowed on Blackwell C97D. */
        old_ps.fb = &fb_int;
        mock_nv_dev.caps.core_channel_class = 0xc97dU;
        assert(nv_rs_crtc_atomic_check(&crtc, &st) == 0);
        /* Synchronous flip (async_flip=false) integer -> FP16 allowed on C77D. */
        mock_nv_dev.caps.core_channel_class = 0xc77dU;
        st.async_flip = false;
        assert(nv_rs_crtc_atomic_check(&crtc, &st) == 0);
        crtc.primary = NULL;
        mock_old_ps = NULL;
        mock_new_ps = NULL;
    }

    /* Connector mode_valid mirrors pre-C97D 31-bit filter so 4K@240Hz is pruned
     * before atomic modeset, letting userspace auto-select 4K@120Hz DSC. */
    struct nv_rs_drm_connector nv_conn;
    memset(&nv_conn, 0, sizeof(nv_conn));
    nv_conn.base.dev = &ddev;
    nv_conn.info.dpy_id = 0x2000U;
    nv_conn.info.type = 3U;
    nv_conn.info.sor_index = 1U;
    struct drm_display_mode m = { .hdisplay = 3840, .htotal = 4000, .vdisplay = 2160, .vtotal = 2222, .clock = 2331750 };
    mock_nv_dev.caps.display_present = 1;
    mock_nv_dev.caps.core_channel_class = 0xc77dU;
    assert(nv_rs_conn_mode_valid(&nv_conn.base, &m) == MODE_CLOCK_HIGH);
    m.clock = 2147484;
    assert(nv_rs_conn_mode_valid(&nv_conn.base, &m) == MODE_CLOCK_HIGH);
    m.clock = 2147483;
    assert(nv_rs_conn_mode_valid(&nv_conn.base, &m) == MODE_OK);
    m.clock = 1188000; /* 4K@120Hz DSC */
    assert(nv_rs_conn_mode_valid(&nv_conn.base, &m) == MODE_OK);
    m.clock = 2331750;
    mock_nv_dev.caps.core_channel_class = 0xc97dU;
    assert(nv_rs_conn_mode_valid(&nv_conn.base, &m) == MODE_OK);
    mock_nv_dev.caps.display_present = 0;
    mock_nv_dev.caps.core_channel_class = 0xc77dU;
    assert(nv_rs_conn_mode_valid(&nv_conn.base, &m) == MODE_OK);
    mock_nv_dev.caps.display_present = 1;
    assert(nv_rs_conn_mode_valid(&nv_conn.base, NULL) == MODE_CLOCK_LOW);
    m.clock = 0;
    assert(nv_rs_conn_mode_valid(&nv_conn.base, &m) == MODE_CLOCK_LOW);

    /* Major C4IM5: Both mode_valid and atomic_check delegate link/DSC feasibility to
     * nv_kms.validate_mode, while steady-state page flips skip RM/AUX round-trips! */
    struct nv_rs_kms_device dummy_kms = {0};
    struct drm_connector_state cs = { .crtc = &crtc };
    struct drm_format_info fmt8 = { .format = 0x34325258U };
    struct drm_format_info fmt10 = { .format = 0x30335258U };
    struct drm_framebuffer fb8 = { .format = &fmt8 };
    struct drm_framebuffer fb10 = { .format = &fmt10 };
    struct drm_plane_state ps8 = { .fb = &fb8 };
    struct drm_plane_state ps10 = { .fb = &fb10 };
    struct drm_plane prim = { .state = &ps8 };
    crtc.primary = &prim;
    mock_nv_dev.kms_dev = &dummy_kms;
    mock_nv_dev.num_connectors = 1U;
    mock_nv_dev.connectors[0] = nv_conn;
    mock_nv_dev.connectors[0].base.state = &cs;
    nv_kms.validate_mode = mock_validate_mode;

    /* mode_valid rejects unavailable DSC with MODE_CLOCK_HIGH */
    mock_validate_calls = 0U;
    mock_validate_rc = -EINVAL;
    m.clock = 1188000;
    assert(nv_rs_conn_mode_valid(&nv_conn.base, &m) == MODE_CLOCK_HIGH);
    assert(mock_validate_calls == 1U && mock_validate_last_dpy == 0x2000U && mock_validate_last_clk == 1188000U);

    /* atomic_check rejects on modeset with -EINVAL */
    mock_validate_calls = 0U;
    mock_old_ps = &ps8;
    mock_new_ps = &ps8;
    st.needs_modeset = true;
    st.adjusted_mode = m;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == -EINVAL);
    assert(mock_validate_calls == 1U && mock_validate_last_dpy == 0x2000U && mock_validate_last_fmt == 0x34325258U);

    /* Steady-state page flip (needs_modeset=false, same format) skips validate_mode */
    mock_validate_calls = 0U;
    st.needs_modeset = false;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == 0);
    assert(mock_validate_calls == 0U);

    /* 8bpc -> 10bpc format switch triggers validate_mode even without needs_modeset! */
    mock_new_ps = &ps10;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == -EINVAL);
    assert(mock_validate_calls == 1U && mock_validate_last_fmt == 0x30335258U);
    free(mock_nv_crtc_state.retire_node_p);
    free(mock_nv_crtc_state.retire_node_c);
    mock_nv_crtc_state.retire_node_p = NULL;
    mock_nv_crtc_state.retire_node_c = NULL;

    /* Active CRTC without a primary FB is rejected in atomic_check (Finding 2). */
    struct drm_plane_state ps_nofb = { .fb = NULL };
    mock_validate_calls = 0U;
    mock_validate_rc = 0;
    mock_new_ps = &ps_nofb;
    assert(nv_rs_crtc_atomic_check(&crtc, &st) == -EINVAL);
    assert(mock_validate_calls == 0U);
    return 0;
}
"""

DISABLE_ORDER_HEADER = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef uint8_t u8;
typedef int8_t s8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

#define __iomem
#define WRITE_ONCE(x, v) ((x) = (v))
#define pr_warn_ratelimited(...) ((void)0)
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_UDISP_CHANNEL_STRIDE 0x1000U
#define NVDISP_WIN_ARMED_BAR0_BASE 0x10800U
#define NVDISP_CORE_HEAD_BASE 0x2000U
struct nv_rs_kms_mode_timings { u32 dummy; };
struct nv_rs_kms_memory { bool is_vidmem; u64 vram_offset; u32 rm_ctxdma_handle; };
struct nv_rs_dp_dsc_plan { u32 dsc_enabled; };
struct nv_rs_kms_hdr_metadata { u8 enabled, eotf; u8 pad[42]; };
struct nv_rs_modeset_dma_buf { void *cpu_va; };
struct nv_rs_kms_vrr_cleanup { bool vrr_pending; bool power_off_pending; u32 head; };
struct nv_rs_kms_head_state {
    bool hw_active;
    bool hw_2heads1or;
    bool hw_vrr_lockout4;
    u8   hw_primary;
    u8   hw_secondary;
    bool hw_detach_pending;
    bool hw_detach_power_off_pending;
    bool hw_switch_pending;
    bool hw_scanout_armed;
    bool hw_win_blanked;
    bool hw_disable_cleanup_pending;
    bool hw_modeset_retry;
    bool hw_win_owned;
    bool hw_disable_pending;
    bool hw_ilut_armed;
    bool hw_ilut_dirty;
    bool hw_crc_disarm_pending;
    bool hw_win_latch_pending;
    bool hw_cur_latch_pending;
    bool hdr_sdr_transitioning;
    u8   hw_bpc;
    u8   hw_colorspace;
    u32  hw_conn_type;
    u32  hw_pending_cleanup_dpy_mask;
    u32  hw_dpy_id;
    u32  hw_sor;
    u32  hw_secondary_sor;
    u32  hw_sor_proto;
    bool hw_sor_claimed;
    bool hw_dsc_enabled;
    u8   hw_dp_link_bw;
    u8   hw_dp_lanes;
    struct nv_rs_dp_dsc_plan hw_dsc_plan;
    bool hw_vrr_enabled;
    bool hw_vrr_dirty;
    u16  hw_vrr_min_hz;
    bool lut_ready;
    u64  hw_cursor_handle_id;
    u32  hw_cursor_w;
    u32  hw_fb_format;
    struct nv_rs_kms_mode_timings hw_mode;
    struct nv_rs_kms_hdr_metadata hw_hdr;
    bool crc_notifier_ready;
};
struct nv_rs_kms_device {
    bool hw_channels_ready;
    u32 num_heads;
    struct { u32 core_channel_class; u32 window_channel_class; u32 max_sors; } caps;
    void __iomem *disp_bar0;
    struct nv_rs_modeset_dma_buf core_pb;
    u32 core_put;
    struct nv_rs_modeset_dma_buf win_pb[NV_RS_KMS_MAX_HEADS];
    u32 win_put[NV_RS_KMS_MAX_HEADS];
    bool win_ready[NV_RS_KMS_MAX_HEADS];
    bool hw_win_owned[NV_RS_KMS_MAX_HEADS];
    bool hw_win_ilut_armed[NV_RS_KMS_MAX_HEADS];
    s8   hw_vblank_api_head[NV_RS_KMS_MAX_HEADS];
    u32 dsc_teardown_sink_mask;
    u32 dsc_teardown_fec_mask;
    u32 dsc_teardown_fec_ready_mask;
    u32 dsc_disconnected_mask;
    u32 vrr_power_off_retired_mask;
    u32 dsc_pending_power_off_mask;
    u32 unquiesced_dpy_mask;
    u32 unconfirmed_scanout_mask;
    u32 dp_link_bad_mask;
    u64 dsc_teardown_gen;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
    u32 detached_heads_since_reclaim;
};
struct nv_rs_kms_head_commit {
    u32 head;
    u32 enable;
    u8  keep_power;
    u32 dpy_id;
    u32 fb_format;
    u8 max_bpc, colorspace, hdr_changed, colorspace_changed;
    struct nv_rs_kms_hdr_metadata hdr;
    struct nv_rs_kms_memory *cursor_mem;
    u32 cursor_w;
    struct nv_rs_kms_mode_timings mode;
};

#define NVDISP_HEAD_SET_PROCAMP       0x0000U
#define NVDISP_HEAD_SET_CONTROL       0x0008U
#define NVDISP_HEAD_SET_LOCK_OFFSET   0x0040U
#define NVDISP_HEAD_SET_LOCK_CHAIN    0x0044U
#define NVDISP_HEAD_SET_TILE_POSITION 0x02d0U
#define NVDISP_HEAD_SET_DSC_CONTROL   0x02d4U
#define NVDISP_HEAD_SET_DSC_PPS_CTRL  0x02d8U
#define NVDISP_HEAD_SET_STALL_LOCK    0x0034U
#define NVDISP_HEAD_SET_DISPLAY_RATE  0x01a8U
#define NVDISP_CORE_ARMED_BAR0_OFF    0x08000U
#define NVDISP_SOR_PROTO_DP_A         0x8U
#define NVDISP_SOR_PROTO_DP_B         0x9U
#define NVDISP_HEAD_SET_RG_MERGE      0x0360U
#define NVDISP_RG_MERGE_MODE_DISABLE  0U

#define NVDISP_CORE_SOR_SET_CTRL_BASE 0x0300U
#define NVDISP_CORE_WIN_SET_CTRL_BASE 0x1000U
#define NVDISP_HEAD_SET_CTX_CURSOR0   0x0088U
#define NVDISP_HEAD_SET_CTX_CURSOR1   0x008cU
#define NVDISP_HEAD_SET_OFF_CURSOR0   0x0090U
#define NVDISP_HEAD_SET_OFF_CURSOR1   0x0094U
#define NVDISP_HEAD_SET_STORAGE_CURSOR 0x0098U
#define NVDISP_HEAD_SET_CTRL_CURSOR   0x009cU
#define NVDISP_HEAD_SET_CTRL_CURSOR_COMP 0x00a0U
#define NVDISP_HEAD_SET_CUR_ADDR_HI   0x0170U
#define NVDISP_HEAD_SET_CUR_ADDR_LO   0x0178U
#define NVDISP_HEAD_SET_CRC_CONTROL   0x0184U
#define NVDISP_HEAD_SET_CONTEXT_DMA_CRC 0x0180U
#define NVDISP_HEAD_SET_DISPLAY_ID0   0x0020U
#define NVDISP_HEAD_SET_CTX_OLUT      0x0288U
#define NVDISP_HEAD_SET_OFF_OLUT      0x028cU
#define NVDISP_HEAD_SET_SURF_HI_OLUT  0x0158U
#define NVDISP_HEAD_SET_SURF_LO_OLUT  0x015cU
#define NVDISP_HEAD_SET_CTX_DMA_OLUT  0x0288U
#define NVDISP_HEAD_SET_OFFSET_OLUT   0x028cU
#define NVDISP_CORE_UPDATE            0x0200U
#define NVDISP_WIN_UPDATE             0x0200U
#define NVDISP_WIN_SET_CTX_DMA_ISO0   0x0240U
#define NVDISP_WIN_SET_OFFSET_ISO0    0x0260U
#define NVDISP_WIN_SET_CONTROL        0x0308U
#define NVDISP_WIN_SET_INTERLOCK_FLAGS 0x0370U
#define NVDISP_WIN_SET_WIN_INTERLOCK_FLAGS 0x0374U
#define NVDISP_WIN_PRESENT_MIN_INTERVAL_1 0x00000001U
#define NVDISP_WIN_PRESENT_BEGIN_NON_TEARING (0x0U << 4)
#define NVDISP_WIN_PRESENT_BEGIN_IMMEDIATE (0x1U << 4)
#define NVDISP_WIN_UPDATE_RELEASE_ELV_TRUE 0x00000001U
#define NVDISP_WIN_SET_COMP_CONTROL 0x02ecU
#define NVDISP_WIN_SET_COMP_CONST_ALPHA 0x02f0U
#define NVDISP_WIN_SET_COMP_FACTOR_SELECT 0x02f4U
#define NVDISP_WIN_COMP_CTRL_DEPTH_1 0x00000010U
#define NVDISP_WIN_COMP_BYPASS_BIT 0x00010000U
#define NVDISP_WIN_COMP_CONST_ALPHA_OPAQUE 0x000000ffU
#define NVDISP_WIN_COMP_FACTOR_OPAQUE 0x00000022U
#define NVDISP_WIN_SET_CTX_ILUT 0x0444U
#define NVDISP_WIN_SET_OFF_ILUT 0x0448U
#define NVDISP_WIN_ARMED_BAR0_BASE 0x10800U
#define NV_UDISP_CHANNEL_STRIDE 0x1000U
#define NVDISP_WIN_SET_SURF_HI_ISO0   0x0658U
#define NVDISP_WIN_SET_SURF_LO_ISO0   0x0670U
static inline __attribute__((unused)) u32 readl(const void *p) { (void)p; return 0U; }
static inline __attribute__((unused)) void writel(u32 v, void *p) { (void)v; (void)p; }
static inline void usleep_range(unsigned int a, unsigned int b) { (void)a; (void)b; }

#define KMS_VRR_STEP_RM  (1U << 0)
#define KMS_VRR_STEP_AUX (1U << 1)
#define KMS_VRR_STEP_ALL (KMS_VRR_STEP_RM | KMS_VRR_STEP_AUX)
static bool kms_vrr_has_free_cleanup_slot(struct nv_rs_kms_device *d, u32 id) { (void)d; (void)id; return true; }
static void kms_vrr_clear_elv_block_gsp(struct nv_rs_kms_device *d, u32 id) { (void)d; (void)id; }
static void kms_hw_push_vrr_core(struct nv_rs_kms_device *d, u32 hb, bool en, u16 hz) { (void)d; (void)hb; (void)en; (void)hz; }
static inline u8 kms_vrr_teardown_rm_and_dp_steps(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, u8 w) { (void)d; (void)id; (void)p; (void)m; (void)w; return 0U; }
static inline bool kms_vrr_record_pending_cleanup_steps(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, bool po, u32 h, u8 st) { (void)d; (void)id; (void)p; (void)m; (void)po; (void)h; (void)st; return true; }
static inline void kms_vrr_clear_power_off_retired(struct nv_rs_kms_device *d, u32 id) { (void)d; (void)id; }
static bool kms_vrr_record_pending_power_off(struct nv_rs_kms_device *d, u32 id, u32 h) { (void)d; (void)id; (void)h; return true; }
static struct nv_rs_kms_vrr_cleanup *kms_vrr_find_pending_cleanup(struct nv_rs_kms_device *d, u32 id) { (void)d; (void)id; return NULL; }
static bool kms_vrr_drain_slot(struct nv_rs_kms_device *d, struct nv_rs_kms_vrr_cleanup *s, bool a) { (void)d; (void)s; (void)a; return true; }
static int kms_vrr_dpy_head_ownership(const struct nv_rs_kms_device *d, u32 id) { (void)d; (void)id; return 0; }
static bool kms_vrr_drain_head_cleanups(struct nv_rs_kms_device *d, u32 h, u32 skip) { (void)d; (void)h; (void)skip; return true; }

static bool mock_make_room_ok = true;
static bool mock_idle_ok = false;
static bool mock_teardown_ok = true;
static u32  make_room_calls = 0;
static u32  teardown_calls = 0;
static u32  pwr_off_calls = 0;
static u32  kickoff_calls = 0;
static bool saw_cursor_disable_push = false;
static bool cursor_disable_before_kickoff = false;

static bool nvdisp_fourcc_is_10bpc(u32 f) { return f == 10U; }
static bool kms_head_commit_wants_10bpc(const struct nv_rs_kms_head_commit *c) { return nvdisp_fourcc_is_10bpc(c->fb_format); }
static inline __attribute__((unused)) u32 kms_head_ctrl_or_val(const struct nv_rs_kms_device *d, const struct nv_rs_kms_mode_timings *m, u32 ct, u8 cs, bool b10) { (void)d;(void)m;(void)ct;(void)cs;(void)b10; return 1U; }
static inline __attribute__((unused)) void kms_head_update_hdr_colorspace(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) { (void)d;(void)hs;(void)c; }
static inline __attribute__((unused)) void kms_apply_head_color_and_hdr_gsp(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, bool f) { (void)d;(void)hs;(void)f; }
static bool nvdisp_pb_make_room(void *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 n) {
    (void)c; (void)pb; (void)put; (void)n;
    make_room_calls++;
    return mock_make_room_ok;
}
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 m, u32 d) {
    (void)pb; *put += 8U;
    if ((m & 0x3ffU) == NVDISP_HEAD_SET_CTRL_CURSOR && d == 0xcfU)
        saw_cursor_disable_push = true;
}
static inline __attribute__((unused)) u32 nvdisp_cursor_ctrl_disabled(const struct nv_rs_kms_device *dev) { (void)dev; return 0xcfU; }
static void kms_audio_disable_head(struct nv_rs_kms_device *dev, struct nv_rs_kms_head_state *hs, bool pre_modeset) {
    (void)dev; (void)hs; (void)pre_modeset;
}
static void nvdisp_pb_kickoff(void *c, u32 put) {
    (void)c; (void)put;
    if (saw_cursor_disable_push)
        cursor_disable_before_kickoff = true;
    kickoff_calls++;
}
static bool nvdisp_pb_wait_idle(void *c, u32 put) { (void)c; (void)put; return mock_idle_ok; }
static bool nvdisp_poll_armed_eq(void *r, u32 m, u32 e);
static bool kms_hw_disarm_crc_sync(struct nv_rs_kms_device *d, u32 h, u32 hb, void *cc) {
    (void)d; (void)h; (void)hb; (void)cc; return true;
}
static inline __attribute__((unused)) void kms_hw_push_cursor_core(struct nv_rs_kms_device *d, u32 hb, const struct nv_rs_kms_head_commit *c) {
    if (!c || !c->cursor_mem)
        nvdisp_pb_push1(&d->core_pb, &d->core_put,
                        hb + NVDISP_HEAD_SET_CTRL_CURSOR,
                        nvdisp_cursor_ctrl_disabled(d));
}
static inline __attribute__((unused)) void kms_hw_push_core_update(struct nv_rs_kms_device *d, u32 f, u32 w) {
    (void)d; (void)f; (void)w;
}
static inline __attribute__((unused)) bool kms_dp_set_sink_power_state_gsp(struct nv_rs_kms_device *d, u32 id, bool d0) {
    (void)d; (void)id; (void)d0; return true;
}
static inline __attribute__((unused)) bool kms_dp_powerdown_link_gsp(struct nv_rs_kms_device *d, u32 id) {
    (void)d; (void)id; return true;
}
static bool kms_dp_teardown_dsc_gsp(struct nv_rs_kms_device *dev, u32 dpy_id) {
    teardown_calls++;
    if (!mock_teardown_ok && (dev->dsc_teardown_sink_mask & dpy_id) != 0U) {
        /* Simulate GPU FEC & 0x120 succeeding while sink 0x160 stays pending. */
        dev->dsc_teardown_fec_mask &= ~dpy_id;
        dev->dsc_teardown_fec_ready_mask &= ~dpy_id;
        return false;
    }
    dev->dsc_teardown_sink_mask &= ~dpy_id;
    dev->dsc_teardown_fec_mask &= ~dpy_id;
    dev->dsc_teardown_fec_ready_mask &= ~dpy_id;
    return true;
}
static int kms_set_monitor_power_gsp(struct nv_rs_kms_device *dev, u32 dpy_id, bool on) {
    (void)dev; (void)dpy_id;
    if (!on) pwr_off_calls++;
    return 0;
}
static inline bool kms_monitor_power_off_settled(int rc) {
    return rc == 0 || rc == -EOPNOTSUPP || rc == -EINVAL;
}
static int nv_rs_kms_lock;
static void mutex_lock(int *m) { (void)m; }
static void mutex_unlock(int *m) { (void)m; }
"""


def extract_block(source: str, start_marker: str, end_marker: str) -> str:
    start = source.index(start_marker)
    end = source.index(end_marker, start) + len(end_marker)
    return source[start:end]


def extract_function(source: str, signature: str) -> str:
    start = source.index(signature)
    return source[start:source.index("\n}", start) + 2]


def detach_head_core(source):
    signature = "static bool kms_hw_detach_head_core(struct nv_rs_kms_device *dev, u32 head)\n{"
    return (
        "#ifndef NVDISP_CORE_SOR_SET_CTRL_BASE\n"
        "#define NVDISP_CORE_SOR_SET_CTRL_BASE 0x0300U\n"
        "#endif\n"
        + extract_function(source, signature)
    )


CLOSE_CHANNEL_FIELDS = r"""
    void __iomem *disp_bar0, *disp_fe;
    struct nv_rs_modeset_dma_buf core_pb, notify_pb, win_pb[NV_RS_KMS_MAX_HEADS];
    u32 core_put, win_put[NV_RS_KMS_MAX_HEADS];
    bool rm_disp_ready, core_ch_ready, has_parked_vram;
    bool win_ready[NV_RS_KMS_MAX_HEADS], cursor_ready[NV_RS_KMS_MAX_HEADS];
"""


def close_dependencies(source):
    # Both close probes use a software display without an FE mapping or
    # allocated GSP channels. Unexpected MMIO writes or DMA parking must fail.
    return r"""
#define NV_UDISP_CHANNEL_STRIDE 0x1000U
#define NV_KMS_H_CORE_CH 0x00080020U
#define NV_KMS_H_WIN_CH_BASE 0x00080030U
#define NV_KMS_H_CURSOR_CH_BASE 0x00080040U
#define detach_pushbuf true
#define atomic_read(p) (*(p))
#define atomic64_read(p) (*(p))
#define nv_rs_irq_stats_dump() ((void)0)
#define nv_rs_modeset_dma_park(...) abort()
#define nv_rs_modeset_gsp_detach_pushbuf(...) (abort(), 0U)
#define writel(...) abort()
#define udelay(us) ((void)(us))
#define usleep_range(lo, hi) ((void)(lo), (void)(hi))
#ifndef pr_warn_ratelimited
#define pr_warn_ratelimited pr_info
#endif
static void pr_info(const char *fmt, ...) { (void)fmt; }
static u32 readl(const void *p) { return *(const u32 *)p; }
static u32 released_client;
static void nv_rs_modeset_dma_release_client(u32 gpu, u32 client) {
    assert(gpu == 0x10U);
    released_client = client;
}
""" + "\n".join((
        extract_function(source, "static void kms_dma_release("),
        extract_function(source, "static void kms_retained_session_release("),
        extract_function(source, "static void kms_retire_retained_sessions("),
    ))


class ModesetDpDscTests(unittest.TestCase):
    def test_dp14_dsc_link_training_teardown_rollback_and_core_push(self):
        source = MODESET_SOURCE.read_text()

        defines = "\n".join(
            line for line in source.splitlines()
            if not line.rstrip().endswith("\\")
            and not line.lstrip().startswith("NV0073_DP_ERR_")
            and line.startswith((
                "#define NV0073_CMD_DP",
                "#define NV0073_DP_",
                "#define NV_ERR_BUSY_RETRY",
                "#define NV_ERR_TIMEOUT",
                "#define NV_DPCD_MAX_",
                "#define NV_DPCD_MAIN_LINK_CODING_CAP",
                "#define NV_DPCD_LINK_",
                "#define NV_DPCD_SET_",
                "#define NV_DPCD14_",
                "#define NV_DPCD20_",
                "#define KMS_DP_RX_CAPS_",
                "#define NV5070_CMD_SET_SOR_FLUSH_MODE",
                "#define NVDISP_HEAD_SET_DSC_",
                "#define NVDISP_HEAD_DSC_",
                "#define NVDISP_SOR_PROTO_",
            ))
        )
        defines += "\n#define NV0073_DP_ERR_FATAL_MASK (NV0073_DP_ERR_CLOCK_RECOVERY | NV0073_DP_ERR_CHANNEL_EQUALIZATION | NV0073_DP_ERR_LINK_STATUS_DISCONN | NV0073_DP_ERR_INVALID_PARAMETER | NV0073_DP_ERR_LINK_TRAINING)\n"
        structs = (
            extract_block(
                source,
                "struct nv_rs_dp_dsc_mode {",
                "\tu32 pps[32];\n};",
            )
            + "\n"
            + extract_block(
                source,
                "struct nv_rs_dp_link_prep {",
                "\tu32 vb;\n};",
            )
        )
        funcs = [
            extract_function(source, "static bool kms_set_sor_flush_mode_mask_gsp("),
            extract_function(source, "static bool kms_set_sor_flush_mode_gsp("),
            extract_function(source, "static bool kms_dp_flush_enter("),
            extract_function(source, "static bool kms_dp_flush_exit("),
            extract_function(source, "static bool kms_dp2x_uhbr_has_rate("),
            extract_function(source, "static bool kms_train_dp2x_uhbr_gsp("),
            extract_function(source, "static bool kms_query_dp_caps_gsp("),
            extract_function(source, "static bool kms_dp_aux_transfer_gsp("),
            extract_function(source, "static bool kms_dp_configure_fec_gsp("),
            extract_function(source, "static bool kms_dp_set_sink_dsc_enable_gsp("),
            extract_function(source, "static bool kms_dp_clear_sink_fec_ready_gsp("),
            extract_function(source, "static noinline bool kms_dp_set_sink_power_state_gsp("),
            extract_function(source, "static noinline bool kms_dp_notify_lt_gsp("),
            extract_function(source, "static noinline bool kms_dp_ctrl_train_gsp("),
            extract_function(source, "static bool kms_dpcd_link_healthy(const u8 link_status[NV_DPCD_LINK_STATUS_LEN],\n\t\t\t\t  u32 lane_count, bool check_dsc, u8 dsc_enable)\n{"),
            extract_function(source, "static noinline bool kms_dp_verify_trained_link_gsp("),
            extract_function(source, "static noinline void kms_dp_scrub_stale_dsc_fec_gsp("),
            extract_function(source, "static int kms_dp_read_rx_link_caps_gsp("),
            extract_function(source, "static int kms_dp_read_rx_uhbr_mask_gsp("),
            extract_function(source, "static bool kms_enable_dp_manual_mode_gsp("),
            extract_function(source, "static bool kms_dp_config_stream_sst_gsp("),
            extract_function(source, "static u32 kms_dp14_norm_link_bw("),
            extract_function(source, "static u32 kms_dp14_norm_lanes("),
            extract_function(source, "static u64 kms_dp14_uncomp_cap_mbps("),
            extract_function(source, "static u64 kms_dp14_uncomp_cap_bps_margin("),
            extract_function(source, "static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *dev, u32 sink_bits,\n\t\t\t\t    u32 fec_bits, u32 fec_ready_bits)\n{"),
            extract_function(source, "static u32 kms_dp_pending_dsc_mask_locked(const struct nv_rs_kms_device *dev)\n{"),
            extract_function(source, "static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *dev)\n{"),
            extract_function(source, "static void kms_dp_clear_disconnected(struct nv_rs_kms_device *dev, u32 dpy_id)\n{"),
            "static bool kms_dp_is_dpy_connected_gsp(struct nv_rs_kms_device *d, u32 dpy) { (void)d; (void)dpy; return true; }",
            extract_function(source, "static bool kms_dp_teardown_dsc_gsp(struct nv_rs_kms_device *dev, u32 dpy_id)\n{"),
            extract_function(source, "static bool kms_dp_sst_rate_fits("),
            extract_function(source, "static bool kms_dp_select_sst_rate("),
            extract_function(source, "static bool kms_dp_prepare_link_gsp("),
            extract_function(source, "static bool kms_train_dp_link_prepared_gsp("),
            """static bool kms_train_dp_link_gsp(struct nv_rs_kms_device *dev, u32 dpy_id,
                                  u32 sor, u32 head, u32 sor_proto,
                                  const struct nv_rs_kms_mode_timings *mode,
                                  u64 pclk_hz, bool is_10bpc,
                                  bool prev_dsc_enabled,
                                  struct nv_rs_dp_dsc_plan *out_plan)
{
    struct nv_rs_dp_link_prep prep;

    if (!kms_dp_prepare_link_gsp(dev, dpy_id, sor, mode, pclk_hz, is_10bpc,
                                 false, &prep, out_plan))
        return false;
    return kms_train_dp_link_prepared_gsp(dev, dpy_id, sor, head, sor_proto,
                                          mode, pclk_hz, is_10bpc,
                                          prev_dsc_enabled, false, &prep, out_plan);
}""",
            extract_function(source, "static void kms_hw_push_dsc_core("),
        ]

        ffi_source = MODESET_FFI_SOURCE.read_text()
        calc_wm_fn = extract_block(
            ffi_source,
            "#[unsafe(no_mangle)]\n#[inline(never)]\npub unsafe extern \"C\" fn nv_rs_modeset_calc_dp_sst_watermark(",
            "Err(_) => -34, // -ERANGE\n    }\n}",
        )
        rust_probe = f"""#![allow(dead_code)]
mod le;
pub mod gpu {{
    pub mod dp_dsc;
}}
mod nv_rs_core {{
    pub use crate::gpu;
}}
use core::slice;

unsafe extern "C" {{
    fn c_test_main() -> i32;
}}

{calc_wm_fn}

fn main() {{
    std::process::exit(unsafe {{ c_test_main() }});
}}
"""
        program = "\n\n".join([MOCK_HEADER, defines, structs, MOCK_PLANNER, *funcs, TEST_MAIN])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "le.rs").symlink_to(LE_SOURCE)
            (tmp_path / "gpu").mkdir()
            (tmp_path / "gpu/dp_dsc.rs").symlink_to(DP_DSC_SOURCE)
            (tmp_path / "probe.rs").write_text(rust_probe)
            probe_obj = tmp_path / "probe.o"
            probe = tmp_path / "dp_dsc_probe"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-fPIC", "-c", "-x", "c", "-", "-o", probe_obj],
                input=program,
                text=True,
                check=True,
            )
            subprocess.run(
                [
                    "rustc",
                    "--edition=2024",
                    tmp_path / "probe.rs",
                    "-C",
                    f"link-arg={probe_obj}",
                    "-o",
                    probe,
                ],
                cwd=ROOT,
                check=True,
            )
            subprocess.run([probe], cwd=tmp, check=True, timeout=15)

    def test_drm_atomic_check_31bit_single_head_pclk_limit(self):
        drm_source = DRM_SOURCE.read_text()
        timings_helper = extract_function(drm_source, "static void nv_rs_drm_mode_to_kms_timings(")
        max_pclk_helper = extract_function(drm_source, "static u32 nv_rs_drm_max_single_head_pclk_khz(")
        supports_2h1or_helper = extract_function(drm_source, "static bool nv_rs_drm_supports_2heads1or(")
        validate_timings_helper = extract_function(drm_source, "static int nv_rs_drm_validate_mode_timings(")
        fp16_helper = extract_function(drm_source, "static bool nv_rs_drm_fourcc_is_fp16(")
        atomic_check = extract_function(drm_source, "static int nv_rs_crtc_atomic_check(")
        mode_valid_typedef = extract_block(
            drm_source,
            "#ifdef NV_RS_HAVE_DRM_CONN_MODE_VALID_CONST",
            "#endif\n#else\ntypedef struct drm_display_mode nv_rs_drm_mode_valid_t;\n#endif",
        )
        conn_mode_valid = extract_function(drm_source, "static enum drm_mode_status nv_rs_conn_mode_valid(")
        program = "\n\n".join(
            [
                DRM_CLOCK_TEST_HEADER,
                timings_helper,
                max_pclk_helper,
                supports_2h1or_helper,
                validate_timings_helper,
                fp16_helper,
                atomic_check,
                mode_valid_typedef,
                conn_mode_valid,
                DRM_CLOCK_TEST_MAIN,
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "drm_clock_probe"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                input=program,
                text=True,
                check=True,
            )
            subprocess.run([probe], cwd=tmp, check=True)

    def test_head_disable_preserves_detach_before_dsc_teardown_and_forces_reattach(self):
        source = MODESET_SOURCE.read_text()
        mark_fn = extract_function(
            source, "static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *dev, u32 sink_bits,\n\t\t\t\t    u32 fec_bits, u32 fec_ready_bits)\n{"
        )
        pending_fn = "\n".join(
            [
                extract_function(source, "static u32 kms_dp_pending_dsc_mask_locked(const struct nv_rs_kms_device *dev)\n{"),
                extract_function(source, "static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *dev)\n{"),
                extract_function(source, "static bool kms_dp_is_disconnected(const struct nv_rs_kms_device *dev, u32 dpy_id)\n{"),
                extract_function(source, "static bool kms_dp_has_pending_power_off(const struct nv_rs_kms_device *dev, u32 dpy_id)\n{"),
                extract_function(source, "static void kms_dp_set_pending_power_off(struct nv_rs_kms_device *dev, u32 dpy_id,\n\t\t\t\t\t bool bump_gen)\n{"),
                extract_function(source, "static void kms_dp_clear_pending_power_off(struct nv_rs_kms_device *dev, u32 dpy_id)\n{"),
            ]
        )
        needs_quiesce_fn = extract_function(
            source, "static bool kms_head_needs_quiesce(const struct nv_rs_kms_head_state *hs)\n{"
        )
        poll_armed_fn = extract_function(source, "static bool nvdisp_poll_armed_eq(")
        pctl_fn = extract_function(source, "static inline u32 nvdisp_win_present_control(")
        c9_fn = extract_function(source, "static inline bool nvdisp_core_is_c9_plus(")
        win_upd_fn = "\n".join(
            [
                extract_function(source, "static void kms_hw_push_win_update_fliplock("),
                extract_function(source, "static void kms_hw_push_win_update("),
            ]
        )
        blank_win_fn = extract_function(source, "static bool kms_hw_blank_window_sync(")
        rem_sor_fn = extract_function(source, "static u32 kms_hw_remaining_sor_mask_proto(")
        has_olut_fn = extract_function(source, "static inline bool kms_head_has_olut(")
        detach_hw_fn = extract_function(source, "static void kms_hw_push_detach_hw_head_core(")
        detach_sors_fn = extract_function(source, "static void kms_hw_push_detach_sors_core(")
        wait_detach_fn = extract_function(source, "static bool kms_hw_wait_detach_core_armed(")
        drain_fn = extract_function(source, "static bool kms_dp_drain_head_pending_mask(")
        quiesce_one_fn = extract_function(
            source, "static bool kms_hw_quiesce_one_head("
        )
        quiesce_enable_fn = extract_function(
            source, "static bool kms_hw_quiesce_heads_for_enable(struct nv_rs_kms_device *dev,\n\t\t\t\t\t    u32 head, u32 new_dpy_id)\n{"
        )
        disable_commit_fn = extract_function(source, "static int kms_hw_disable_head_commit(")
        commit_fn = extract_function(source, "static int kms_hw_commit_head(")
        needs_modeset_stmt = extract_block(
            commit_fn,
            "\tu8 target_bpc = kms_head_commit_wants_10bpc(commit) ? 10U : 8U;",
            "!hs->hw_vrr_lockout4);",
        )
        harness = f"""
{DISABLE_ORDER_HEADER}
{mark_fn}
{pending_fn}
{needs_quiesce_fn}
{poll_armed_fn}
{c9_fn}
{pctl_fn}
{win_upd_fn}
{blank_win_fn}
{rem_sor_fn}
{has_olut_fn}
{detach_hw_fn}
{detach_sors_fn}
{wait_detach_fn}
{detach_head_core(source)}
{drain_fn}
{quiesce_one_fn.replace("static bool kms_hw_quiesce_one_head(", "static inline bool kms_hw_quiesce_one_head(")}
{quiesce_enable_fn.replace("static bool kms_hw_quiesce_heads_for_enable(", "static inline bool kms_hw_quiesce_heads_for_enable(")}
{disable_commit_fn}
static int run_disable(struct nv_rs_kms_device *dev, struct nv_rs_kms_head_state *hs,
                       const struct nv_rs_kms_head_commit *commit) {{
    (void)hs;
    return kms_hw_disable_head_commit(dev, commit->head,
                                      NVDISP_CORE_HEAD_BASE + commit->head * 0x400U,
                                      dev->disp_bar0, NULL, commit->keep_power != 0U,
                                      NULL, NULL, NULL);
}}
static bool eval_needs_modeset(const struct nv_rs_kms_head_state *hs,
                               const struct nv_rs_kms_head_commit *commit) {{
    bool want_vrr = false;
    bool needs_modeset;
{needs_modeset_stmt}
    return needs_modeset;
}}
int main(void) {{
    struct nv_rs_kms_device dev;
    u32 dummy_bar0 = 0, dummy_pb = 0;
    struct nv_rs_kms_head_commit dis_commit = {{ .head = 0U, .enable = 0 }};
    struct nv_rs_kms_head_commit re_commit = {{
        .head = 0U, .enable = 1, .dpy_id = 0x2000U, .fb_format = 10U, .mode = {{ .dummy = 42U }}
    }};
    memset(&dev, 0, sizeof(dev));
    dev.hw_channels_ready = true;
    dev.num_heads = 4U;
    dev.caps.core_channel_class = 0xc77dU;
    dev.disp_bar0 = &dummy_bar0;
    dev.core_pb.cpu_va = &dummy_pb;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    dev.heads[0].hw_fb_format = 10U;
    dev.heads[0].hw_bpc = 10U;
    dev.heads[0].hw_mode.dummy = 42U;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_dsc_plan.dsc_enabled = 1U;
    kms_dp_mark_dsc_cleanup(&dev, 0x2000U, 0x2000U, 0x2000U);

    /* Before disable timeout, identical enable skips full modeset. */
    assert(!eval_needs_modeset(&dev.heads[0], &re_commit));

    /* 1. Core idle wait times out on DSC head: return -EBUSY without tearing down DSC/FEC
     * or powering off monitor, preserve link identity for disable retry, and set hw_detach_pending. */
    mock_make_room_ok = true;
    mock_idle_ok = false;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == -EBUSY);
    assert(kickoff_calls == 1U && make_room_calls == 1U);
    assert(teardown_calls == 0U && pwr_off_calls == 0U);
    assert(dev.heads[0].hw_detach_pending && !dev.heads[0].hw_disable_cleanup_pending);
    assert(dev.heads[0].hw_dsc_enabled && dev.heads[0].hw_dpy_id == 0x2000U);
    assert(eval_needs_modeset(&dev.heads[0], &re_commit));

    /* 2. Core detach succeeds, but DSC teardown fails: return -EBUSY, mark confirmed-detach
     * cleanup pending, keep hw_dpy_id & pending sink mask intact, skip monitor power-off. */
    mock_idle_ok = true;
    mock_teardown_ok = false;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == -EBUSY);
    assert(kickoff_calls == 2U && make_room_calls == 2U && teardown_calls == 1U && pwr_off_calls == 0U);
    assert(!dev.heads[0].hw_active && !dev.heads[0].hw_detach_pending && dev.heads[0].hw_disable_cleanup_pending);
    assert(!dev.heads[0].hw_dsc_enabled && dev.heads[0].hw_dpy_id == 0x2000U);
    assert(dev.dsc_teardown_sink_mask == 0x2000U);
    assert(dev.dsc_teardown_fec_mask == 0U && dev.dsc_teardown_fec_ready_mask == 0U);
    assert(eval_needs_modeset(&dev.heads[0], &re_commit));

    /* 3. Cleanup-only retry resumes sink teardown & monitor power-off WITHOUT reserving Core
     * ring space or submitting another Core detach (even when Core ring is full!). */
    mock_make_room_ok = false;
    mock_teardown_ok = true;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == 0);
    assert(kickoff_calls == 2U && make_room_calls == 2U && teardown_calls == 2U && pwr_off_calls == 1U);
    assert(!dev.heads[0].hw_active && !dev.heads[0].hw_detach_pending && !dev.heads[0].hw_disable_cleanup_pending);
    assert(!dev.heads[0].hw_dsc_enabled && dev.heads[0].hw_dpy_id == 0U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U);

    /* 4. Uncompressed head whose Core detach times out STILL attempts monitor power-off fallback
     * while setting hw_detach_pending and returning -EBUSY. */
    mock_make_room_ok = true;
    mock_idle_ok = false;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = 0x0800U;
    dev.heads[0].hw_dsc_enabled = false;
    dev.heads[0].hw_detach_pending = false;
    dev.heads[0].hw_disable_cleanup_pending = false;
    dev.heads[0].hw_fb_format = 10U;
    dev.heads[0].hw_bpc = 10U;
    dev.heads[0].hw_mode.dummy = 42U;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == -EBUSY);
    assert(kickoff_calls == 3U && teardown_calls == 2U && pwr_off_calls == 2U);
    assert(dev.heads[0].hw_detach_pending && !dev.heads[0].hw_disable_cleanup_pending);

    /* 4b. Uncompressed head (Core never started compressed scanout) with leftover pending DSC
     * cleanup from a failed DSC setup attempt: disable timeout STILL finishes leftover cleanup
     * and preserves monitor power-off fallback instead of letting pending_dsc_mask suppress it! */
    dev.heads[0].hw_active = false;
    dev.heads[0].hw_dpy_id = 0x2000U;
    dev.heads[0].hw_dsc_enabled = false;
    dev.heads[0].hw_detach_pending = false;
    dev.heads[0].hw_disable_cleanup_pending = false;
    dev.dsc_teardown_sink_mask = 0x2000U;
    mock_idle_ok = false;
    mock_teardown_ok = true;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == -EBUSY);
    assert(kickoff_calls == 4U && teardown_calls == 3U && pwr_off_calls == 3U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U && dev.heads[0].hw_detach_pending);

    /* 5. Enable takeover (different display) & uncompressed switch (same display) require Core
     * detach confirmation first before any link control mutation. */
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_detach_pending = true;
    dev.dsc_teardown_sink_mask = 0U;
    dev.dsc_teardown_fec_mask = 0U;
    dev.dsc_teardown_fec_ready_mask = 0U;
    mock_idle_ok = false;
    assert(!kms_hw_quiesce_heads_for_enable(&dev, 0U, 0x0800U));
    assert(kickoff_calls == 5U && dev.heads[0].hw_detach_pending && dev.heads[0].hw_dsc_enabled);
    mock_idle_ok = true;
    assert(kms_hw_quiesce_heads_for_enable(&dev, 0U, 0x0800U));
    assert(kickoff_calls == 6U && !dev.heads[0].hw_active && !dev.heads[0].hw_detach_pending);
    assert(!dev.heads[0].hw_dsc_enabled && (kms_dp_pending_dsc_mask(&dev) & 0x2000U) == 0x2000U);

    /* Active compressed scanout switching to uncompressed on the SAME display detaches first too. */
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_detach_pending = false;
    dev.dsc_teardown_sink_mask = 0U;
    dev.dsc_teardown_fec_mask = 0U;
    dev.dsc_teardown_fec_ready_mask = 0U;
    mock_idle_ok = false;
    assert(!kms_hw_quiesce_heads_for_enable(&dev, 0U, 0x2000U));
    assert(kickoff_calls == 7U && dev.heads[0].hw_detach_pending && dev.heads[0].hw_dsc_enabled);
    mock_idle_ok = true;
    assert(kms_hw_quiesce_heads_for_enable(&dev, 0U, 0x2000U));
    assert(kickoff_calls == 8U && !dev.heads[0].hw_active && !dev.heads[0].hw_detach_pending);
    assert(!dev.heads[0].hw_dsc_enabled && (kms_dp_pending_dsc_mask(&dev) & 0x2000U) == 0x2000U);

    /* Another head still holding hw_detach_pending on commit->dpy_id is also quiesced before enable,
     * while retaining hw_dpy_id + hw_disable_cleanup_pending until the enabling head completes
     * link cleanup or takes Core ownership! */
    dev.heads[1].hw_active = true;
    dev.heads[1].hw_dpy_id = 0x2000U;
    dev.heads[1].hw_dsc_enabled = true;
    dev.heads[1].hw_detach_pending = true;
    assert(kms_hw_quiesce_heads_for_enable(&dev, 0U, 0x2000U));
    assert(kickoff_calls == 9U && !dev.heads[1].hw_active && !dev.heads[1].hw_detach_pending);
    assert(!dev.heads[1].hw_dsc_enabled && dev.heads[1].hw_dpy_id == 0x2000U &&
           dev.heads[1].hw_disable_cleanup_pending);
    /* If head 0 fails before cleanup or taking ownership, head 1's disable STILL retries cleanup-only! */
    {{
        struct nv_rs_kms_head_commit dis1 = {{ .head = 1U, .enable = 0 }};
        u32 ko1 = kickoff_calls, td1 = teardown_calls, pwr1 = pwr_off_calls;
        dev.dsc_teardown_sink_mask = 0x2000U;
        mock_teardown_ok = true;
        assert(run_disable(&dev, &dev.heads[1], &dis1) == 0);
        assert(kickoff_calls == ko1 && teardown_calls == td1 + 1U && pwr_off_calls == pwr1 + 1U);
        assert(dev.heads[1].hw_dpy_id == 0U && !dev.heads[1].hw_disable_cleanup_pending);
    }}

    /* Failed first DSC enable (hw_active=false, hw_dpy_id=0) whose rollback failed leaves
     * 0x2000 in hw_pending_cleanup_dpy_mask; even if another display (0x0800) later runs
     * on the same head, head disable still retains and retries 0x2000 without touching Core! */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    dev.heads[0].hw_pending_cleanup_dpy_mask = 0x2000U;
    dev.dsc_teardown_sink_mask = 0x2000U;
    u32 ko_before = kickoff_calls, td_before = teardown_calls, pwr_before = pwr_off_calls;
    mock_teardown_ok = false;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == -EBUSY);
    assert(kickoff_calls == ko_before && teardown_calls == td_before + 1U && pwr_off_calls == pwr_before);
    assert(dev.heads[0].hw_pending_cleanup_dpy_mask == 0x2000U && !dev.heads[0].hw_active);
    mock_teardown_ok = true;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == 0);
    assert(kickoff_calls == ko_before && teardown_calls == td_before + 2U && pwr_off_calls == pwr_before);
    assert(dev.heads[0].hw_pending_cleanup_dpy_mask == 0U && kms_dp_pending_dsc_mask(&dev) == 0U);

    /* Confirmed disconnect before DSC head disable skips absent-sink AUX writes while still
     * marking/clearing source-side FEC and letting head disable finish without -EBUSY.
     * Also verifies NVDISP_HEAD_SET_CTRL_CURSOR disable is emitted before kickoff with CRC off. */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    dev.dsc_teardown_sink_mask = 0U;
    dev.dsc_teardown_fec_mask = 0U;
    dev.dsc_teardown_fec_ready_mask = 0U;
    dev.dsc_disconnected_mask = 0x2000U;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].crc_notifier_ready = false;
    saw_cursor_disable_push = false;
    cursor_disable_before_kickoff = false;
    mock_idle_ok = true;
    mock_teardown_ok = false; /* sink=0 and fec_ready=0 so FEC succeeds even when sink would fail! */
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == 0);
    assert(cursor_disable_before_kickoff);
    assert(dev.dsc_teardown_sink_mask == 0U && dev.dsc_teardown_fec_ready_mask == 0U);
    assert(kms_dp_pending_dsc_mask(&dev) == 0U && !dev.heads[0].hw_active);

    /* Display A (0x2000) in hw_pending_cleanup_dpy_mask survives Display B (0x0800) running
     * on the same head; disabling Display B powers off Display B immediately even if A's AUX
     * teardown still fails (-EBUSY), and retry drains A without double powering off B! */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    dev.dsc_disconnected_mask = 0U;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = 0x0800U;
    dev.heads[0].hw_pending_cleanup_dpy_mask = 0x2000U;
    dev.dsc_teardown_sink_mask = 0x2000U;
    u32 pwr_b = pwr_off_calls;
    mock_teardown_ok = false;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == -EBUSY);
    assert(pwr_off_calls == pwr_b + 1U); /* B powered off immediately! */
    assert(dev.heads[0].hw_dpy_id == 0U && dev.heads[0].hw_pending_cleanup_dpy_mask == 0x2000U);
    mock_teardown_ok = true;
    assert(run_disable(&dev, &dev.heads[0], &dis_commit) == 0);
    assert(pwr_off_calls == pwr_b + 1U); /* Retry did NOT double power off B! */
    assert(dev.heads[0].hw_pending_cleanup_dpy_mask == 0U && kms_dp_pending_dsc_mask(&dev) == 0U);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "disable_order_probe"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            subprocess.run([probe], cwd=tmp, check=True)

    def test_close_device_quiesces_core_before_dsc_teardown(self):
        source = MODESET_SOURCE.read_text()
        mark_fn = extract_function(
            source, "static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *dev, u32 sink_bits,\n\t\t\t\t    u32 fec_bits, u32 fec_ready_bits)\n{"
        )
        pending_fn = "\n".join(
            [
                extract_function(source, "static u32 kms_dp_pending_dsc_mask_locked(const struct nv_rs_kms_device *dev)\n{"),
                extract_function(source, "static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *dev)\n{"),
            ]
        )
        needs_quiesce_fn = extract_function(
            source, "static bool kms_head_needs_quiesce(const struct nv_rs_kms_head_state *hs)\n{"
        )
        poll_armed_fn = extract_function(source, "static bool nvdisp_poll_armed_eq(")
        c9_fn = extract_function(source, "static inline bool nvdisp_core_is_c9_plus(")
        pctl_fn = extract_function(source, "static inline u32 nvdisp_win_present_control(")
        win_upd_fn = "\n".join(
            [
                extract_function(source, "static void kms_hw_push_win_update_fliplock("),
                extract_function(source, "static void kms_hw_push_win_update("),
            ]
        )
        blank_win_fn = extract_function(source, "static bool kms_hw_blank_window_sync(")
        rem_sor_fn = extract_function(source, "static u32 kms_hw_remaining_sor_mask_proto(")
        has_olut_fn = extract_function(source, "static inline bool kms_head_has_olut(")
        detach_hw_fn = extract_function(source, "static void kms_hw_push_detach_hw_head_core(")
        detach_sors_fn = extract_function(source, "static void kms_hw_push_detach_sors_core(")
        core_upd_fn = extract_function(source, "static void kms_hw_push_core_update(")
        wait_detach_fn = extract_function(source, "static bool kms_hw_wait_detach_core_armed(")
        retain_block = extract_block(
            source,
            "#define NV_RS_KMS_MAX_RETAINED_DSC 32U",
            "nv_rs_retained_dsc_cleanups[NV_RS_KMS_MAX_RETAINED_DSC];",
        )
        retain_masks_fn = extract_function(source, "static void kms_dp_retain_masks_locked(")
        retain_fn = extract_function(source, "static void kms_dp_retain_pending_cleanups(")
        clear_pwr_fn = extract_function(source, "static void kms_dp_clear_pending_power_off(")
        vrr_helpers_fn = "\n".join(
            [
                extract_function(source, "static bool kms_vrr_is_power_off_retired("),
                extract_function(source, "static void kms_vrr_clear_power_off_retired("),
                extract_function(source, "static bool kms_vrr_slot_in_use("),
                extract_function(source, "static int kms_vrr_dpy_head_ownership(const struct nv_rs_kms_device *dev,\n\t\t\t\t      u32 dpy_id)\n{"),
                extract_function(source, "static struct nv_rs_kms_vrr_cleanup *\nkms_vrr_find_pending_cleanup("),
                extract_function(source, "static struct nv_rs_kms_vrr_cleanup *\nkms_vrr_alloc_cleanup_slot("),
                extract_function(source, "static u32 kms_vrr_count_free_cleanup_slots("),
                extract_function(source, "static u32 kms_vrr_count_reserved_head_slots("),
                extract_function(source, "static void kms_vrr_clear_slot_keep_park("),
                extract_function(source, "static bool kms_vrr_record_pending_power_off(struct nv_rs_kms_device *dev,\n\t\t\t\t\t     u32 dpy_id, u32 head)\n{"),
                extract_function(source, "static bool kms_vrr_drain_slot(struct nv_rs_kms_device *dev,\n\t\t\t       struct nv_rs_kms_vrr_cleanup *slot,\n\t\t\t       bool allow_power_off)\n{"),
                extract_function(source, "static void kms_vrr_drain_all_pending_cleanups(struct nv_rs_kms_device *dev,\n\t\t\t\t\t       u32 skip_dpy_id,\n\t\t\t\t\t       bool allow_power_off)\n{"),
                extract_function(source, "static bool kms_vrr_retain_slot_locked("),
                extract_function(source, "static void kms_vrr_retain_pending_cleanups(struct nv_rs_kms_device *dev,\n\t\t\t\t\t    u32 exclude_mask)\n{"),
            ]
        )
        close_locked_fn = extract_function(source, "static void kms_close_device_locked(struct nv_rs_kms_device *dev)\n{")
        close_fn = extract_function(source, "static void kms_close_device(")
        harness = f"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef int8_t s8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int64_t s64;

#define __iomem
#define __user
#define WRITE_ONCE(x, v) ((x) = (v))
#define READ_ONCE(x) (x)
#define U64_MAX (~0ULL)
#define pr_warn(...) ((void)0)
#define NV_RS_KMS_MAX_HEADS   4U
#define NVDISP_WIN_ARMED_BAR0_BASE 0x10800U
#define NV_KMS_H_DEVICE       0x00080001U
#define NV_KMS_H_NVDISPLAY    0x00080004U
#define NVDISP_CORE_SOR_SET_CTRL_BASE 0x0300U
#define NVDISP_CORE_HEAD_BASE 0x2000U
#define NVDISP_CORE_WIN_SET_CTRL_BASE 0x1000U
#define NVDISP_HEAD_SET_CTRL_CURSOR   0x009cU
#ifndef pr_warn_ratelimited
#define pr_warn_ratelimited(...) ((void)0)
#endif
#define NVDISP_HEAD_SET_CRC_CONTROL   0x0184U
#define NVDISP_HEAD_SET_CONTEXT_DMA_CRC 0x0180U
#define NVDISP_HEAD_SET_DISPLAY_ID0   0x0020U
#define NVDISP_HEAD_SET_SURF_HI_OLUT  0x0158U
#define NVDISP_HEAD_SET_SURF_LO_OLUT  0x015cU
#define NVDISP_HEAD_SET_CTX_DMA_OLUT  0x0288U
#define NVDISP_HEAD_SET_OFFSET_OLUT   0x028cU
#define NVDISP_CORE_UPDATE            0x0200U
#define NVDISP_WIN_UPDATE             0x0200U
#define NVDISP_WIN_SET_CTX_DMA_ISO0   0x0240U
#define NVDISP_WIN_SET_OFFSET_ISO0    0x0260U
#define NVDISP_WIN_SET_CONTROL        0x0308U
#define NVDISP_WIN_SET_INTERLOCK_FLAGS 0x0370U
#define NVDISP_WIN_SET_WIN_INTERLOCK_FLAGS 0x0374U
#define NVDISP_WIN_PRESENT_MIN_INTERVAL_1 0x00000001U
#define NVDISP_WIN_PRESENT_BEGIN_NON_TEARING (0x0U << 4)
#define NVDISP_WIN_PRESENT_BEGIN_IMMEDIATE (0x1U << 4)
#define NVDISP_WIN_UPDATE_RELEASE_ELV_TRUE 0x00000001U
#define NVDISP_WIN_SET_COMP_CONTROL 0x02ecU
#define NVDISP_WIN_SET_COMP_CONST_ALPHA 0x02f0U
#define NVDISP_WIN_SET_COMP_FACTOR_SELECT 0x02f4U
#define NVDISP_WIN_COMP_CTRL_DEPTH_1 0x00000010U
#define NVDISP_WIN_COMP_BYPASS_BIT 0x00010000U
#define NVDISP_WIN_COMP_CONST_ALPHA_OPAQUE 0x000000ffU
#define NVDISP_WIN_COMP_FACTOR_OPAQUE 0x00000022U
#define NVDISP_WIN_SET_CTX_ILUT 0x0444U
#define NVDISP_WIN_SET_OFF_ILUT 0x0448U
#define NVDISP_WIN_SET_SURF_HI_ISO0   0x0658U
#define NVDISP_WIN_SET_SURF_LO_ISO0   0x0670U
#define NVDISP_HEAD_SET_CONTROL       0x0008U
#define NVDISP_HEAD_SET_STALL_LOCK    0x0034U
#define NVDISP_HEAD_SET_LOCK_OFFSET   0x0040U
#define NVDISP_HEAD_SET_LOCK_CHAIN    0x0044U
#define NVDISP_HEAD_SET_DISPLAY_RATE  0x01a8U
#define NVDISP_HEAD_SET_TILE_POSITION 0x02d0U
#define NVDISP_HEAD_SET_DSC_CONTROL   0x02d4U
#define NVDISP_HEAD_SET_DSC_PPS_CTRL  0x02d8U
#define NVDISP_HEAD_SET_RG_MERGE      0x0360U
#define NVDISP_RG_MERGE_MODE_DISABLE  0U
#define NVDISP_CORE_SET_INTERLOCK_FLAGS     0x0214U
#define NVDISP_CORE_SET_WIN_INTERLOCK_FLAGS 0x0218U
#define NVDISP_CORE_UPDATE_RELEASE_ELV_TRUE 0x00000001U
#define NVDISP_CORE_ARMED_BAR0_OFF    0x08000U
#define NVDISP_SOR_PROTO_DP_A         0x8U
#define NVDISP_SOR_PROTO_DP_B         0x9U
#define NV_UDISP_CHANNEL_STRIDE 0x1000U

struct list_head {{ struct list_head *next, *prev; }};
#define LIST_HEAD(name) struct list_head name = {{ &(name), &(name) }}
static inline void INIT_LIST_HEAD(struct list_head *l) {{ l->next = l; l->prev = l; }}
static inline bool list_empty(const struct list_head *l) {{ return l->next == l; }}
static inline void list_add_tail(struct list_head *n, struct list_head *h) {{
    struct list_head *p = h->prev;
    n->next = h; n->prev = p; p->next = n; h->prev = n;
}}
static inline void list_del_init(struct list_head *e) {{
    if (e->next && e->prev) {{ e->next->prev = e->prev; e->prev->next = e->next; }}
    INIT_LIST_HEAD(e);
}}
static inline void list_del(struct list_head *e) {{ list_del_init(e); }}
static inline void list_splice_init(struct list_head *list, struct list_head *head) {{
    if (!list_empty(list)) {{
        struct list_head *first = list->next, *last = list->prev, *at = head->next;
        first->prev = head; head->next = first; last->next = at; at->prev = last;
        INIT_LIST_HEAD(list);
    }}
}}
static inline void list_splice_tail(struct list_head *list, struct list_head *head) {{
    if (!list_empty(list)) {{
        struct list_head *first = list->next, *last = list->prev, *at = head->prev;
        first->prev = at; at->next = first; last->next = head; head->prev = last;
        INIT_LIST_HEAD(list);
    }}
}}
static inline void list_move_tail(struct list_head *list, struct list_head *head) {{
    list_del(list);
    list_add_tail(list, head);
}}
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define list_first_entry(ptr, type, member) container_of((ptr)->next, type, member)
#define list_for_each_entry(pos, head, member) \\
    for (pos = container_of((head)->next, __typeof__(*pos), member); \\
         &pos->member != (head); \\
         pos = container_of(pos->member.next, __typeof__(*pos), member))
#define list_for_each_entry_safe(pos, n, head, member) \\
    for (pos = container_of((head)->next, __typeof__(*pos), member), \\
         n = container_of(pos->member.next, __typeof__(*pos), member); \\
         &pos->member != (head); \\
         pos = n, n = container_of(n->member.next, __typeof__(*n), member))

#define NV_RS_KMS_MAX_CONNECTORS 16U
#define NV_RS_KMS_MAX_RETAINED_VRR 32U
#define KMS_VRR_STEP_RM  (1U << 0)
#define KMS_VRR_STEP_AUX (1U << 1)
#define KMS_VRR_STEP_ALL (KMS_VRR_STEP_RM | KMS_VRR_STEP_AUX)
struct nv_rs_modeset_parked_vram {{ u32 gpu_id; u32 h_client; u64 token; struct list_head link; }};
struct nv_rs_modeset_parked_root {{ u32 gpu_id; u32 h_client; struct list_head link; }};
struct nv_rs_modeset_retained_mem {{ u32 unused; }};
struct nv_rs_kms_memory {{ u64 vram_token; }};
struct nv_rs_kms_mem_entry {{ struct list_head link; struct nv_rs_kms_memory mem; struct nv_rs_modeset_parked_vram *vram_park; bool retained_scanout; }};
struct nv_rs_kms_prime_pin {{ struct list_head link; }};
static void kms_retire_retained_devices(u32 gpu_id, bool filter_gpu) {{ (void)gpu_id; (void)filter_gpu; }}
struct nv_rs_modeset_dma_buf {{ void *cpu_va; void *os_handle; }};
static inline void kms_warn_if_slow(const char *o, unsigned long t, u32 a, u32 b) {{ (void)o; (void)t; (void)a; (void)b; }}
struct nv_rs_kms_device;
static inline bool kms_wait_rg_scan_locked_gsp(struct nv_rs_kms_device *d, u32 h) {{ (void)d; (void)h; return true; }}
struct nv_rs_kms_mode_timings {{ u32 pixel_clock_khz; }};
struct nv_rs_modeset_parked_vrr {{
    u32 gpu_id; u32 h_client; u32 head; u32 vrr_head; u32 dpy_id; u32 sor_proto;
    u8 vrr_pending; u8 power_off_pending; u8 has_vrr_head; u8 vrr_steps;
    u32 dsc_sink_mask; u32 dsc_fec_mask; u32 dsc_fec_ready_mask; u32 dsc_power_off_mask;
    struct nv_rs_kms_mode_timings mode;
    struct list_head link;
}};
struct nv_rs_kms_vrr_cleanup {{
    bool vrr_pending;
    bool power_off_pending;
    bool has_vrr_head;
    u8 vrr_steps;
    u32 vrr_head;
    u32 head;
    u32 dpy_id;
    u32 sor_proto;
    struct nv_rs_kms_mode_timings mode;
    struct nv_rs_modeset_parked_vrr *park;
}};
struct nv_rs_kms_retained_vrr_cleanup {{
    bool active;
    u32 gpu_id;
    struct nv_rs_kms_vrr_cleanup entry;
}};
static struct nv_rs_kms_retained_vrr_cleanup nv_rs_retained_vrr_cleanups[NV_RS_KMS_MAX_RETAINED_VRR];
struct nv_rs_kms_retained_luts {{
    struct list_head link;
    u32 gpu_id;
    u32 h_client;
    struct nv_rs_modeset_dma_buf bufs[NV_RS_KMS_MAX_HEADS];
    u64 vram_tokens[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_modeset_parked_vram *vram_parks[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_modeset_parked_root *root_park;
    struct list_head retained_vram_list;
}};
struct nv_rs_kms_retained_session {{
    struct list_head link;
    struct list_head retiring_link;
    bool retiring;
    bool root_confirmed;
    u64 seq;
    u32 gpu_id;
    u32 h_client;
    u32 unconfirmed_scanout_mask;
    u32 unquiesced_sink_mask;
    u32 unquiesced_fec_mask;
    u32 unquiesced_fec_ready_mask;
    u32 unquiesced_power_off_mask;
    u32 unquiesced_vrr_count;
    struct nv_rs_kms_vrr_cleanup unquiesced_vrr[NV_RS_KMS_MAX_CONNECTORS];
    struct nv_rs_modeset_parked_vrr *dsc_park;
    struct nv_rs_modeset_dma_buf core_pb;
    struct nv_rs_modeset_dma_buf win_pb[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_modeset_dma_buf notify_pb;
    struct nv_rs_modeset_dma_buf crc_notifier_buf[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_modeset_retained_mem *exit_park;
    struct list_head retained_mem_list;
    struct list_head retained_prime_pins;
}};
struct nv_rs_kms_head_state {{
    int vblank_enabled, hw_vblank_seq;
    u64 vblank_seq, flip_seq;
    int vblank_irq_slot;
    int vblank_work;
    bool hw_active;
    bool hw_2heads1or;
    bool hw_vrr_lockout4;
    u8   hw_primary;
    u8   hw_secondary;
    bool hw_win_owned;
    bool hw_ilut_armed;
    bool hw_ilut_dirty;
    bool hw_win_latch_pending;
    bool hw_disable_pending;
    bool hw_detach_pending;
    bool hw_detach_power_off_pending;
    bool hw_switch_pending;
    bool hw_scanout_armed;
    bool hw_win_blanked;
    bool hw_disable_cleanup_pending;
    bool hw_vrr_enabled;
    bool hw_vrr_dirty;
    struct nv_rs_kms_mode_timings hw_mode;
    u32  hw_pending_cleanup_dpy_mask;
    u32  hw_dpy_id;
    u32  hw_sor;
    u32  hw_secondary_sor;
    u32  hw_sor_proto;
    bool hw_sor_claimed;
    bool hw_dsc_enabled;
    u8   hw_dp_link_bw;
    u8   hw_dp_lanes;
    bool crc_notifier_ready;
    bool hw_crc_disarm_pending;
    u32  crc_notifier_ctxdma;
    struct nv_rs_modeset_dma_buf crc_notifier_buf;
    struct nv_rs_kms_memory *lut_mem;
    bool lut_ready;
    u32 lut_ctxdma;
    void *lut_bar1_va;
    struct nv_rs_modeset_dma_buf lut_buf;
    u64 lut_vram_token;
    struct nv_rs_modeset_parked_vram *lut_vram_park;
    bool lut_rm_retained;
    void *lut_shadow;
    int hdr_sdr_work;
}};
struct nv_rs_kms_head_commit {{ u32 dummy; }};
struct nv_rs_kms_device {{
    struct list_head link;
    struct list_head closing_link;
    u64 retire_seq;
    bool retiring;
    u32 refcount;
    u32 gpu_id;
    u32 h_client;
    bool rm_open;
    bool hw_channels_ready;
    bool pci_removed;
    bool hw_retired;
    bool hw_quiescing;
    bool hw_teardown_unconfirmed;
    int teardown_lock;
    bool deferred_free_closing;
    int deferred_free_work;
    void *default_lut;
    struct {{ u32 core_channel_class, window_channel_class, cursor_channel_class, disp_class, max_sors; }} caps;
{CLOSE_CHANNEL_FIELDS}
    bool hw_win_owned[NV_RS_KMS_MAX_HEADS];
    bool hw_win_ilut_armed[NV_RS_KMS_MAX_HEADS];
    s8   hw_vblank_api_head[NV_RS_KMS_MAX_HEADS];
    u32 dsc_teardown_sink_mask;
    u32 dsc_teardown_fec_mask;
    u32 dsc_teardown_fec_ready_mask;
    u32 dsc_disconnected_mask;
    u32 vrr_power_off_retired_mask;
    u32 dsc_pending_power_off_mask;
    u32 unquiesced_dpy_mask;
    u32 unconfirmed_scanout_mask;
    u64 dsc_teardown_gen;
    struct nv_rs_modeset_parked_vrr *dsc_park;
    struct nv_rs_modeset_parked_root *root_park;
    struct nv_rs_kms_retained_session *session_retention;
    struct nv_rs_modeset_retained_mem *exit_park;
    struct nv_rs_kms_retained_luts *lut_retention;
    struct nv_rs_kms_vrr_cleanup vrr_pending_cleanups[NV_RS_KMS_MAX_CONNECTORS];
    int hotplug_irq_slot;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
    struct list_head mem_list;
    struct list_head retained_vram_list;
    int retained_mem_lock;
    struct list_head retained_mem_list;
    struct list_head deferred_free_list;
    struct list_head retained_prime_pins;
    u32 detached_heads_since_reclaim;
    int fb_slot_ida;
    int scanout_bind_lock;
    int commit_lock;
}};
static inline void kms_release_retained_mem_list(struct list_head *list) {{ (void)list; }}
static void kms_audio_disable_head(struct nv_rs_kms_device *dev, struct nv_rs_kms_head_state *hs, bool pre_modeset) {{
    (void)dev; (void)hs; (void)pre_modeset;
}}

enum close_ev {{
    EV_CORE_DETACH = 1,
    EV_IOUNMAP,
    EV_RM_FREE_NVDISP,
    EV_DSC_TEARDOWN,
    EV_PWR_OFF,
    EV_RM_FREE_CLIENT,
}};

static enum close_ev ev_log[32];
static u32 ev_arg[32];
static u32 ev_n;
static bool mock_idle_ok = true;
static u32 mock_free_nvdisp_st = 0U;
static u32 mock_free_root_st = 0U;
static bool readonly_probe = false;
static bool mock_teardown_ok = true;
static int mock_power_off_rc = 0;
static u32 pwr_off_calls = 0U;
static u32 pwr_off_last_dpy = 0U;
static bool pwr_off_last_on = true;
static u32 dma_free_calls = 0U;
static u32 retained_mem_freed = 0U;
static u32 retained_prime_freed = 0U;

static void log_ev_push(enum close_ev e, u32 arg) {{
    assert(ev_n < 32U);
    ev_log[ev_n] = e;
    ev_arg[ev_n] = arg;
    ev_n++;
}}

static int nv_rs_kms_open_lock;
static int nv_rs_kms_lock;
static int nv_rs_kms_closing_lock;
static inline bool kms_rm_free_status_confirmed(u32 st) {{ return st == 0U || st == 0x57U || st == 0x23U; }}
static inline void nv_rs_modeset_vram_park_rec(struct nv_rs_modeset_parked_vram *r, u32 g, u32 c, u64 t) {{ (void)g; (void)c; (void)t; free(r); }}
static inline void nv_rs_modeset_root_park_rec(struct nv_rs_modeset_parked_root *r, u32 g, u32 c) {{ (void)g; (void)c; free(r); }}
static inline bool kms_park_vram_slot(struct nv_rs_modeset_parked_vram **p, u32 g, u32 c, u64 *t) {{
    if (*t != 0ULL) {{ nv_rs_modeset_vram_park_rec(*p, g, c, *t); *p = NULL; *t = 0ULL; return true; }}
    free(*p); *p = NULL; return false;
}}
static LIST_HEAD(nv_rs_kms_devices);
static LIST_HEAD(nv_rs_kms_closing_devices);
static LIST_HEAD(nv_rs_kms_retained_devices);
static LIST_HEAD(nv_rs_retained_session_list);
static LIST_HEAD(nv_rs_retained_lut_list);
static LIST_HEAD(nv_rs_kms_retiring_sessions);
static int nv_rs_kms_close_wq;
static void kvfree(void *p) {{ free(p); }}
static void nv_rs_modeset_vram_free(u32 g, u64 t) {{ (void)g; (void)t; }}
static void kms_destroy_mem_entry_sync(struct nv_rs_kms_mem_entry *e) {{ (void)e; }}
static void kms_release_lut_vidmem_entry(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *h, struct nv_rs_kms_memory *m, bool f) {{ (void)d; (void)h; (void)m; (void)f; }}
static inline u8 kms_vrr_teardown_rm_and_dp_steps(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, u8 w) {{ (void)d; (void)id; (void)p; (void)m; (void)w; return 0U; }}
static bool kms_vrr_record_pending_cleanup(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, bool po, u32 h) {{ (void)d; (void)id; (void)p; (void)m; (void)po; (void)h; return true; }}
static void kms_free_vrr_park_slots(struct nv_rs_kms_device *d) {{
    for (u32 i = 0; i < NV_RS_KMS_MAX_CONNECTORS; i++) {{
        free(d->vrr_pending_cleanups[i].park);
        d->vrr_pending_cleanups[i].park = NULL;
    }}
    free(d->dsc_park);
    d->dsc_park = NULL;
    free(d->root_park);
    d->root_park = NULL;
}}
static inline void kms_vrr_clear_elv_block_gsp(struct nv_rs_kms_device *d, u32 id) {{ (void)d; (void)id; }}
static inline u32 nv_rs_drm_vrr_display_rate_word(u32 e, u16 h) {{ (void)e; (void)h; return 0U; }}
static inline void kms_hw_push_vrr_core(struct nv_rs_kms_device *d, u32 hb, bool en, uint16_t hz) {{ (void)d; (void)hb; (void)en; (void)hz; }}
static inline bool kms_dp_set_sink_power_state_gsp(struct nv_rs_kms_device *d, u32 id, bool d0) {{ (void)d; (void)id; (void)d0; return true; }}
static inline bool kms_dp_powerdown_link_gsp(struct nv_rs_kms_device *d, u32 id) {{ (void)d; (void)id; return true; }}
static void kms_retire_retained_luts(void) {{}}
static void kms_release_retained_luts_for_root(u32 g, u32 c) {{ (void)g; (void)c; }}
static u64 nv_rs_retire_seq_gen = 0ULL;
static u64 atomic64_inc_return(u64 *v) {{ return ++(*v); }}
static inline void list_splice_tail_init(struct list_head *list, struct list_head *head) {{
    if (!list_empty(list)) {{
        struct list_head *first = list->next, *last = list->prev, *at = head->prev;
        first->prev = at; at->next = first; last->next = head; head->prev = last;
        INIT_LIST_HEAD(list);
    }}
}}
static void mutex_lock(int *m) {{ assert(*m == 0); *m = 1; }}
static void mutex_unlock(int *m) {{ assert(*m == 1); *m = 0; }}
static void mutex_destroy(int *m) {{ assert(*m == 0); }}
static void ida_destroy(int *i) {{ (void)i; }}
#define spin_lock_irqsave(l, f) do {{ (void)(l); (f) = 0; }} while (0)
#define spin_unlock_irqrestore(l, f) do {{ (void)(l); (void)(f); }} while (0)
static void wake_up_all(int *wq) {{ (void)wq; }}
static void atomic_set(int *v, int val) {{ *v = val; }}
static void nv_rs_modeset_unregister_irq_callback(u32 slot) {{ (void)slot; }}
static void cancel_delayed_work_sync(int *w) {{ (void)w; }}
static void kms_cancel_vblank_waiters(struct nv_rs_kms_device *d, void *f, u32 h, bool a) {{
    (void)d; (void)f; (void)h; (void)a;
}}
static void kms_stop_vblanks_and_irqs(struct nv_rs_kms_device *d) {{
    u32 i;
    for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {{
        atomic_set(&d->heads[i].vblank_enabled, 0);
        if (d->heads[i].vblank_irq_slot >= 0) {{
            nv_rs_modeset_unregister_irq_callback((u32)d->heads[i].vblank_irq_slot);
            d->heads[i].vblank_irq_slot = -1;
        }}
        cancel_delayed_work_sync(&d->heads[i].vblank_work);
    }}
    if (d->hotplug_irq_slot >= 0) {{
        nv_rs_modeset_unregister_irq_callback((u32)d->hotplug_irq_slot);
        d->hotplug_irq_slot = -1;
    }}
    kms_cancel_vblank_waiters(d, NULL, 0, true);
}}
static int kms_free_memory_entry(struct nv_rs_kms_device *d, struct nv_rs_kms_mem_entry *e) {{
    (void)d;
    assert(!e->retained_scanout);
    return 0;
}}
static void kms_release_retained_scanout_lists(u32 gpu_id, struct list_head *m, struct list_head *p) {{
    struct nv_rs_kms_mem_entry *e, *et;
    struct nv_rs_kms_prime_pin *pp, *pt;
    (void)gpu_id;
    list_for_each_entry_safe(e, et, m, link) {{
        list_del_init(&e->link);
        retained_mem_freed++;
    }}
    list_for_each_entry_safe(pp, pt, p, link) {{
        list_del_init(&pp->link);
        retained_prime_freed++;
    }}
}}
static void iounmap(void __iomem *p) {{ (void)p; log_ev_push(EV_IOUNMAP, 0U); }}
static void nv_rs_modeset_dma_free(struct nv_rs_modeset_dma_buf *b) {{
    assert(b && b->os_handle != NULL);
    dma_free_calls++;
    memset(b, 0, sizeof(*b));
}}
static void nv_rs_modeset_close_gpu(u32 g, void *p) {{ (void)g; (void)p; }}
static void kfree(void *p) {{ free(p); }}
static int kms_set_monitor_power_gsp(struct nv_rs_kms_device *d, u32 dpy, bool on) {{
    (void)d;
    if (!on)
        log_ev_push(EV_PWR_OFF, dpy);
    pwr_off_calls++;
    pwr_off_last_dpy = dpy;
    pwr_off_last_on = on;
    return mock_power_off_rc;
}}
static inline bool kms_monitor_power_off_settled(int rc) {{
    return rc == 0 || rc == -EOPNOTSUPP || rc == -EINVAL;
}}
static bool nvdisp_pb_make_room(void *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 n) {{
    (void)c; (void)pb; (void)put; (void)n; return true;
}}
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 m, u32 d) {{
    (void)pb; (void)m; (void)d; *put += 8U;
}}
static u32 nvdisp_cursor_ctrl_disabled(const struct nv_rs_kms_device *d) {{ (void)d; return 0xcfU; }}
static inline __attribute__((unused)) void kms_hw_push_cursor_core(struct nv_rs_kms_device *d, u32 hb, const struct nv_rs_kms_head_commit *c) {{
    (void)c;
    nvdisp_pb_push1(&d->core_pb, &d->core_put, hb + NVDISP_HEAD_SET_CTRL_CURSOR,
                    nvdisp_cursor_ctrl_disabled(d));
}}
static void nvdisp_pb_kickoff(void *c, u32 put) {{ (void)c; (void)put; }}
static bool nvdisp_pb_wait_idle(void *c, u32 put) {{
    (void)c; (void)put;
    log_ev_push(EV_CORE_DETACH, mock_idle_ok ? 1U : 0U);
    return mock_idle_ok;
}}
static u32 kms_rm_free_status(u32 root, u32 parent, u32 old) {{
    (void)root; (void)parent;
    if (old == NV_KMS_H_NVDISPLAY) {{
        log_ev_push(EV_RM_FREE_NVDISP, old);
        return mock_free_nvdisp_st;
    }}
    log_ev_push(EV_RM_FREE_CLIENT, old);
    return mock_free_root_st;
}}
static bool kms_dp_teardown_dsc_gsp(struct nv_rs_kms_device *dev, u32 dpy_id) {{
    log_ev_push(EV_DSC_TEARDOWN, dpy_id);
    if (!mock_teardown_ok)
        return false;
    dev->dsc_teardown_sink_mask &= ~dpy_id;
    dev->dsc_teardown_fec_mask &= ~dpy_id;
    dev->dsc_teardown_fec_ready_mask &= ~dpy_id;
    return true;
}}

{mark_fn}
{pending_fn}
{clear_pwr_fn}
{needs_quiesce_fn}
{retain_block}
{retain_masks_fn}
{retain_fn}
{vrr_helpers_fn}
{close_dependencies(source)}
{poll_armed_fn}
{c9_fn}
{pctl_fn}
{win_upd_fn}
{blank_win_fn}
{rem_sor_fn}
{has_olut_fn}
{detach_hw_fn}
{detach_sors_fn}
{core_upd_fn}
{wait_detach_fn}
{detach_head_core(source)}
{close_locked_fn}
{close_fn}

static struct nv_rs_kms_device *make_dev(u32 *bar0, u32 *pb) {{
    struct nv_rs_kms_device *d = calloc(1, sizeof(*d));
    assert(d != NULL);
    INIT_LIST_HEAD(&d->link);
    INIT_LIST_HEAD(&d->closing_link);
    INIT_LIST_HEAD(&d->mem_list);
    INIT_LIST_HEAD(&d->retained_vram_list);
    INIT_LIST_HEAD(&d->retained_mem_list);
    INIT_LIST_HEAD(&d->deferred_free_list);
    INIT_LIST_HEAD(&d->retained_prime_pins);
    d->session_retention = calloc(1, sizeof(*d->session_retention));
    assert(d->session_retention != NULL);
    d->session_retention->dsc_park = calloc(1, sizeof(*d->session_retention->dsc_park));
    assert(d->session_retention->dsc_park != NULL);
    d->dsc_park = calloc(1, sizeof(*d->dsc_park));
    assert(d->dsc_park != NULL);
    d->refcount = 1U;
    d->gpu_id = 0x10U;
    d->h_client = 0xc1d00000U;
    d->hw_channels_ready = true;
    d->caps.core_channel_class = 0xc77dU;
    d->caps.disp_class = 0xc770U;
    d->disp_bar0 = bar0;
    d->core_pb.cpu_va = pb;
    d->hotplug_irq_slot = -1;
    for (u32 i = 0; i < NV_RS_KMS_MAX_HEADS; i++)
        d->heads[i].vblank_irq_slot = -1;
    return d;
}}

int main(void) {{
    static u32 bar0[0x60000 / sizeof(u32)];
    u32 pb = 0;

    /* Case 1: Active DSC head on final close detaches Core -> iounmap -> frees NvDisplay ->
     * tears down DSC/FEC via NV_KMS_H_DISP_COMMON -> frees h_client. */
    ev_n = 0;
    mock_idle_ok = true;
    mock_free_nvdisp_st = 0U;
    mock_free_root_st = 0U;
    mock_teardown_ok = true;
    struct nv_rs_kms_device *d1 = make_dev(bar0, &pb);
    d1->heads[0].hw_active = true;
    d1->heads[0].hw_dsc_enabled = true;
    d1->heads[0].hw_dpy_id = 0x2000U;
    kms_close_device(d1);
    assert(ev_n == 5U);
    assert(ev_log[0] == EV_CORE_DETACH && ev_arg[0] == 1U);
    assert(ev_log[1] == EV_IOUNMAP);
    assert(ev_log[2] == EV_RM_FREE_NVDISP);
    assert(ev_log[3] == EV_DSC_TEARDOWN && ev_arg[3] == 0x2000U);
    assert(ev_log[4] == EV_RM_FREE_CLIENT);

    /* Case 2 (PRRT_kwDOV-kH5s7FCGV_): Stalled Core (wait_idle fails) STILL frees NvDisplay to
     * quiesce Core/Window channels inside RM before running DSC/FEC teardown, then powers off
     * the quiesced display BEFORE freeing h_client! */
    ev_n = 0;
    mock_idle_ok = false;
    mock_free_nvdisp_st = 0U;
    mock_free_root_st = 0U;
    mock_power_off_rc = 0;
    struct nv_rs_kms_device *d2 = make_dev(bar0, &pb);
    d2->heads[0].hw_active = true;
    d2->heads[0].hw_detach_pending = true;
    d2->heads[0].hw_dsc_enabled = true;
    d2->heads[0].hw_dpy_id = 0x2000U;
    kms_close_device(d2);
    assert(ev_n == 6U);
    assert(ev_log[0] == EV_CORE_DETACH && ev_arg[0] == 0U);
    assert(ev_log[1] == EV_IOUNMAP);
    assert(ev_log[2] == EV_RM_FREE_NVDISP);
    assert(ev_log[3] == EV_DSC_TEARDOWN && ev_arg[3] == 0x2000U);
    assert(ev_log[4] == EV_PWR_OFF && ev_arg[4] == 0x2000U);
    assert(ev_log[5] == EV_RM_FREE_CLIENT);

    /* Case 3: Stalled Core AND failed NvDisplay free must SKIP DSC/FEC teardown for the
     * unquiesced display (0x2000) while still tearing down any already-detached display (0x0800);
     * when root FREE succeeds, 0x2000 becomes safe and is published to nv_rs_retained_dsc_cleanups. */
    ev_n = 0;
    mock_idle_ok = false;
    mock_free_nvdisp_st = 0x1fU;
    mock_free_root_st = 0U;
    memset(nv_rs_retained_dsc_cleanups, 0, sizeof(nv_rs_retained_dsc_cleanups));
    struct nv_rs_kms_device *d3 = make_dev(bar0, &pb);
    d3->heads[0].hw_active = true;
    d3->heads[0].hw_detach_pending = true;
    d3->heads[0].hw_dsc_enabled = true;
    d3->heads[0].hw_dpy_id = 0x2000U;
    d3->dsc_teardown_sink_mask = 0x0800U;
    kms_close_device(d3);
    assert(ev_n == 5U);
    assert(ev_log[0] == EV_CORE_DETACH && ev_arg[0] == 0U);
    assert(ev_log[1] == EV_IOUNMAP);
    assert(ev_log[2] == EV_RM_FREE_NVDISP);
    assert(ev_log[3] == EV_DSC_TEARDOWN && ev_arg[3] == 0x0800U);
    assert(ev_log[4] == EV_RM_FREE_CLIENT);
    assert(nv_rs_retained_dsc_cleanups[0].active &&
           nv_rs_retained_dsc_cleanups[0].sink_mask == 0x2000U);

    /* Case 4 (Major C3Z44 + Minor C4IMv + PRRT_kwDOV-kH5s7FAtm0): Stalled Core + failed NvDisplay
     * free + FAILED root FREE (0x56):
     * - Already-quiesced display 0x0800 (failed teardown) IS published to retained DSC + power-off cleanups.
     * - Unquiesced display 0x2000's power-off is transferred into a VRR cleanup slot (clearing its
     *   dsc_pending_power_off_mask bit) and stays gated inside the retained session while root FREE fails,
     *   and core_pb stays pinned!
     * - Once RM later confirms root FREE (0x57), kms_retire_retained_sessions() frees core_pb,
     *   promotes 0x2000's DSC mask to nv_rs_retained_dsc_cleanups AND promotes 0x2000's power-off
     *   slot to nv_rs_retained_vrr_cleanups! */
    ev_n = 0;
    dma_free_calls = 0U;
    mock_idle_ok = false;
    mock_free_nvdisp_st = 0x1fU;
    mock_free_root_st = 0x56U;
    mock_teardown_ok = false;
    mock_power_off_rc = 0;
    memset(nv_rs_retained_dsc_cleanups, 0, sizeof(nv_rs_retained_dsc_cleanups));
    memset(nv_rs_retained_vrr_cleanups, 0, sizeof(nv_rs_retained_vrr_cleanups));
    struct nv_rs_kms_device *d4 = make_dev(bar0, &pb);
    struct nv_rs_kms_mem_entry scanout_mem = {{ .retained_scanout = true }};
    struct nv_rs_kms_prime_pin scanout_prime = {{0}};
    INIT_LIST_HEAD(&scanout_mem.link);
    INIT_LIST_HEAD(&scanout_prime.link);
    list_add_tail(&scanout_mem.link, &d4->mem_list);
    list_add_tail(&scanout_prime.link, &d4->retained_prime_pins);
    retained_mem_freed = 0U;
    retained_prime_freed = 0U;
    d4->core_pb.os_handle = (void *)0xdead0001ULL;
    d4->heads[0].hw_active = true;
    d4->heads[0].hw_detach_pending = true;
    d4->heads[0].hw_dsc_enabled = true;
    d4->heads[0].hw_dpy_id = 0x2000U;
    d4->dsc_teardown_sink_mask = 0x0800U;
    d4->dsc_pending_power_off_mask = 0x0800U | 0x2000U;
    kms_close_device(d4);
    assert(dma_free_calls == 0U && released_client == 0U &&
           retained_mem_freed == 0U && retained_prime_freed == 0U);
    assert(!list_empty(&nv_rs_retained_session_list));
    {{
        struct nv_rs_kms_retained_session *s4 =
            list_first_entry(&nv_rs_retained_session_list, struct nv_rs_kms_retained_session, link);
        assert(s4->unquiesced_vrr_count == 1U &&
               s4->unquiesced_vrr[0].dpy_id == 0x2000U &&
               s4->unquiesced_vrr[0].power_off_pending &&
               !s4->unquiesced_vrr[0].vrr_pending);
        assert((s4->unquiesced_power_off_mask & 0x2000U) == 0U);
    }}
    assert(!nv_rs_retained_vrr_cleanups[0].active);
    assert(nv_rs_retained_dsc_cleanups[0].active &&
           nv_rs_retained_dsc_cleanups[0].sink_mask == 0x0800U &&
           nv_rs_retained_dsc_cleanups[0].power_off_mask == 0x0800U); /* 0x2000 NOT published yet! */

    /* Retry while root FREE still fails: DMA and scanout backing stay pinned and 0x2000 stays gated. */
    kms_retire_retained_sessions(0x10U, true);
    assert(dma_free_calls == 0U && released_client == 0U && !list_empty(&nv_rs_retained_session_list));
    assert(!nv_rs_retained_vrr_cleanups[0].active);
    assert(nv_rs_retained_dsc_cleanups[0].sink_mask == 0x0800U &&
           nv_rs_retained_dsc_cleanups[0].power_off_mask == 0x0800U);

    /* Once RM confirms teardown (0x57), core_pb frees and 0x2000 DSC + VRR power-off become eligible! */
    mock_free_root_st = 0x57U;
    kms_retire_retained_sessions(0x10U, true);
    assert(dma_free_calls == 1U && retained_mem_freed == 1U && retained_prime_freed == 1U &&
           list_empty(&nv_rs_retained_session_list));
    assert(released_client == 0xc1d00000U);
    assert(nv_rs_retained_dsc_cleanups[0].sink_mask == (0x0800U | 0x2000U));
    assert(nv_rs_retained_dsc_cleanups[0].power_off_mask == 0x0800U);
    assert(nv_rs_retained_vrr_cleanups[0].active &&
           nv_rs_retained_vrr_cleanups[0].entry.dpy_id == 0x2000U &&
           nv_rs_retained_vrr_cleanups[0].entry.power_off_pending &&
           !nv_rs_retained_vrr_cleanups[0].entry.vrr_pending);

    /* Case 4b (PRRT_kwDOV-kH5s7FAtm0 fallback): When all 16 VRR cleanup slots are occupied,
     * unquiesced 0x2000 power-off falls back to dsc_pending_power_off_mask, stays gated while
     * root FREE fails, and promotes into nv_rs_retained_dsc_cleanups[0].power_off_mask on confirm! */
    ev_n = 0;
    dma_free_calls = 0U;
    released_client = 0U;
    mock_idle_ok = false;
    mock_free_nvdisp_st = 0x1fU;
    mock_free_root_st = 0x56U;
    mock_teardown_ok = false;
    mock_power_off_rc = 0;
    memset(nv_rs_retained_dsc_cleanups, 0, sizeof(nv_rs_retained_dsc_cleanups));
    memset(nv_rs_retained_vrr_cleanups, 0, sizeof(nv_rs_retained_vrr_cleanups));
    struct nv_rs_kms_device *d4b = make_dev(bar0, &pb);
    for (u32 si = 0U; si < NV_RS_KMS_MAX_CONNECTORS; si++) {{
        d4b->vrr_pending_cleanups[si].vrr_pending = true;
        d4b->vrr_pending_cleanups[si].dpy_id = (1U << (16U + si));
    }}
    d4b->core_pb.os_handle = (void *)0xdead0002ULL;
    d4b->heads[0].hw_active = true;
    d4b->heads[0].hw_detach_pending = true;
    d4b->heads[0].hw_dsc_enabled = true;
    d4b->heads[0].hw_dpy_id = 0x2000U;
    d4b->dsc_teardown_sink_mask = 0x0800U;
    d4b->dsc_pending_power_off_mask = 0x0800U;
    kms_close_device(d4b);
    assert(dma_free_calls == 0U && !list_empty(&nv_rs_retained_session_list));
    assert(nv_rs_retained_dsc_cleanups[0].active &&
           nv_rs_retained_dsc_cleanups[0].sink_mask == 0x0800U &&
           nv_rs_retained_dsc_cleanups[0].power_off_mask == 0x0800U);
    mock_free_root_st = 0x57U;
    kms_retire_retained_sessions(0x10U, true);
    assert(dma_free_calls == 1U && list_empty(&nv_rs_retained_session_list));
    assert(nv_rs_retained_dsc_cleanups[0].sink_mask == (0x0800U | 0x2000U));
    assert(nv_rs_retained_dsc_cleanups[0].power_off_mask == (0x0800U | 0x2000U));

    /* Case 5 (Minor C4IM9 + C4IMv + C5Pjq + C5tMd): Seed BOTH DSC cleanup and pending OFF
     * for 0x4000; close runs DSC teardown FIRST (succeeds), THEN attempts exactly one OFF to
     * 0x4000, and when OFF fails, retains ONLY the OFF bit (sink_mask == 0)! */
    ev_n = 0;
    pwr_off_calls = 0U;
    pwr_off_last_dpy = 0U;
    pwr_off_last_on = true;
    mock_idle_ok = true;
    mock_free_nvdisp_st = 0U;
    mock_free_root_st = 0U;
    mock_teardown_ok = true;
    mock_power_off_rc = -5;
    memset(nv_rs_retained_dsc_cleanups, 0, sizeof(nv_rs_retained_dsc_cleanups));
    struct nv_rs_kms_device *d5 = make_dev(bar0, &pb);
    d5->dsc_teardown_sink_mask = 0x4000U;
    d5->dsc_pending_power_off_mask = 0x4000U;
    kms_close_device(d5);
    assert(pwr_off_calls == 1U && pwr_off_last_dpy == 0x4000U && !pwr_off_last_on);
    {{
        int td_idx = -1, pwr_idx = -1;
        for (u32 ei = 0U; ei < ev_n; ei++) {{
            if (ev_log[ei] == EV_DSC_TEARDOWN && ev_arg[ei] == 0x4000U)
                td_idx = (int)ei;
            if (ev_log[ei] == EV_PWR_OFF && ev_arg[ei] == 0x4000U)
                pwr_idx = (int)ei;
        }}
        assert(td_idx >= 0 && pwr_idx > td_idx);
    }}
    assert(nv_rs_retained_dsc_cleanups[0].active &&
           nv_rs_retained_dsc_cleanups[0].sink_mask == 0U &&
           nv_rs_retained_dsc_cleanups[0].power_off_mask == 0x4000U);

    /* Case 6: Parked scanout VRAM token with failed root FREE retains the session even with no
     * pushbuffer or unquiesced sink, releasing parked VRAM only after confirmed root FREE; a
     * device with parked VRAM whose root FREE succeeds immediately releases it on close. */
    released_client = 0U;
    mock_idle_ok = true;
    mock_free_nvdisp_st = 0U;
    mock_free_root_st = 0x56U;
    memset(nv_rs_retained_dsc_cleanups, 0, sizeof(nv_rs_retained_dsc_cleanups));
    struct nv_rs_kms_device *d6 = make_dev(bar0, &pb);
    d6->has_parked_vram = true;
    kms_close_device(d6);
    assert(released_client == 0U && !list_empty(&nv_rs_retained_session_list));
    mock_free_root_st = 0U;
    kms_retire_retained_sessions(0x10U, true);
    assert(released_client == 0xc1d00000U && list_empty(&nv_rs_retained_session_list));

    released_client = 0U;
    struct nv_rs_kms_device *d7 = make_dev(bar0, &pb);
    d7->has_parked_vram = true;
    kms_close_device(d7);
    assert(released_client == 0xc1d00000U && list_empty(&nv_rs_retained_session_list));
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "close_quiesce_probe"
            subprocess.run(
                ["cc", "-std=gnu11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            subprocess.run([probe], cwd=tmp, check=True)

    def test_disconnect_probe_generation_guards_new_dsc_cleanup(self):
        source = MODESET_SOURCE.read_text()
        nv0073_macros = "\n".join(
            line
            for line in source.splitlines()
            if line.startswith("#define NV0073_CMD_SYSTEM_GET_")
            or line.startswith("#define NV0073_CMD_SPECIFIC_GET_")
            or line.startswith("#define NV_KMS_H_DISP_COMMON ")
        )
        mark_fn = extract_function(
            source, "static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *dev, u32 sink_bits,\n\t\t\t\t    u32 fec_bits, u32 fec_ready_bits)\n{"
        )
        pending_fn = "\n".join(
            [
                extract_function(source, "static u32 kms_dp_pending_dsc_mask_locked(const struct nv_rs_kms_device *dev)\n{"),
                extract_function(source, "static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *dev)\n{"),
            ]
        )
        query_fn = extract_function(source, "static int kms_query_connectors(")
        harness = f"""
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <time.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

#define U32_MAX 0xffffffffU
#define BIT(n) (1U << (n))
#define min(a, b) ((a) < (b) ? (a) : (b))
#define min_t(t, a, b) ((t)(a) < (t)(b) ? (t)(a) : (t)(b))
#define msleep(ms) ((void)(ms))
#define pr_warn(...) ((void)0)
#define READ_ONCE(x) (x)
#define NV_RS_KMS_MAX_HEADS 4U

{nv0073_macros}
#define NV_RS_KMS_CONN_DP                   1U

struct nv0073_get_supported_params {{ u32 sub_device_instance, display_mask, display_mask_ddc; }};
struct nv0073_get_connect_state_params {{ u32 sub_device_instance, flags, display_mask, retry_time_ms; }};
struct nv0073_specific_get_type_params {{ u32 sub_device_instance, display_id, display_type; }};
struct nv0073_connector_entry {{ u32 index, type, location; }};
struct nv0073_specific_get_connector_data_params {{
    u32 sub_device_instance, display_id, flags, ddc_partners, count;
    struct nv0073_connector_entry data[4];
    u32 platform;
}};
struct nv_rs_kms_connector_info {{
    u32 dpy_id, physical_index, sor_index, possible_heads, type;
    u8 display_type, connected, internal, dp_msa_timing_par_ignored, max_bpc, link_status_bad;
}};
#ifndef NV_RS_KMS_CONN_EDP
#define NV_RS_KMS_CONN_EDP 3U
#endif
#define NV_RS_KMS_DP_MSA_FALSE   0U
#define NV_RS_KMS_DP_MSA_TRUE    1U
#define NV_RS_KMS_DP_MSA_UNKNOWN 2U
struct nv_rs_kms_device {{
    u32 gpu_id;
    u32 h_client;
    bool rm_open;
    bool rm_disp_ready;
    bool has_physical_connectors;
    bool connector_probe_ok;
    u32 num_heads;
    struct {{ u32 max_sors; }} caps;
    struct {{ int vblank_irq_slot; }} heads[NV_RS_KMS_MAX_HEADS];
    u32 dsc_teardown_sink_mask;
    u32 dsc_teardown_fec_mask;
    u32 dsc_teardown_fec_ready_mask;
    u32 dsc_disconnected_mask;
    u32 vrr_aux_retired_mask;
    u32 vrr_power_off_retired_mask;
    u32 dsc_pending_power_off_mask;
    u32 unquiesced_dpy_mask;
    u32 unconfirmed_scanout_mask;
    u32 dp_link_bad_mask;
    u64 dsc_teardown_gen;
    pthread_mutex_t conn_probe_lock;
}};
static bool kms_dp_auxch_xfer_1byte(struct nv_rs_kms_device *d, u32 id, u32 a, bool w, u8 *v) {{
    (void)d; (void)id; (void)a; (void)w; if (v) *v = 0U; return false;
}}

static pthread_mutex_t nv_rs_kms_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t *tracked_probe_lock = NULL;
static pthread_mutex_t bar_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t bar_cv = PTHREAD_COND_INITIALIZER;
static u32 conn_probe_waiters = 0U;
static void test_mutex_lock(pthread_mutex_t *m) {{
    if (m == tracked_probe_lock) {{
        if (pthread_mutex_trylock(m) == 0)
            return;
        pthread_mutex_lock(&bar_mtx);
        conn_probe_waiters++;
        pthread_cond_broadcast(&bar_cv);
        pthread_mutex_unlock(&bar_mtx);
        pthread_mutex_lock(m);
        pthread_mutex_lock(&bar_mtx);
        conn_probe_waiters--;
        pthread_mutex_unlock(&bar_mtx);
        return;
    }}
    pthread_mutex_lock(m);
}}
#define mutex_lock(m) test_mutex_lock(m)
#define mutex_unlock(m) pthread_mutex_unlock(m)
static u32 kms_virtual_connector_count(const struct nv_rs_kms_device *dev) {{ (void)dev; return 0U; }}
static u32 kms_map_nv0073_connector_type(u32 t, u32 dt, u8 *internal) {{
    (void)t; (void)dt; *internal = 0U; return NV_RS_KMS_CONN_DP;
}}

{mark_fn}
{pending_fn}

static struct nv_rs_kms_device *active_dev;
static u32 mock_supported_mask = 0x2000U;
static u32 mock_connected_mask = 0x0000U;
static bool mock_interleave_arm_cleanup = false;

/* Pthread barriers for both reversed completion order and reversed sample order (C3Z5C). */
static int bar_mode = 0; /* 1 = pause first GET_CONNECT_STATE, 2 = pause first GET_SUPPORTED */
static bool first_paused = false;
static bool allow_first = false;
static u32 conn_sample_seq = 0U;
static u32 first_sample_val = 0U;
static u32 second_sample_val = 0U;

static u32 kms_rm_control(u32 h_client, u32 h_object, u32 cmd, void *params, u32 size) {{
    (void)h_client; (void)h_object; (void)size;
    /* Independently verify production wire opcodes (0x00730107 GET_SUPPORTED, 0x00730108 GET_CONNECT_STATE). */
    if (cmd == 0x00730107U) {{
        ((struct nv0073_get_supported_params *)params)->display_mask = mock_supported_mask;
        pthread_mutex_lock(&bar_mtx);
        if (bar_mode == 2 && !first_paused) {{
            first_paused = true;
            pthread_cond_broadcast(&bar_cv);
            while (!allow_first)
                pthread_cond_wait(&bar_cv, &bar_mtx);
        }}
        pthread_mutex_unlock(&bar_mtx);
        return 0U;
    }}
    if (cmd == 0x00730108U) {{
        u32 sampled;
        pthread_mutex_lock(&bar_mtx);
        if (bar_mode == 1 && !first_paused) {{
            sampled = first_sample_val;
            conn_sample_seq++;
            first_paused = true;
            pthread_cond_broadcast(&bar_cv);
            while (!allow_first)
                pthread_cond_wait(&bar_cv, &bar_mtx);
        }} else if (bar_mode == 1 || bar_mode == 2) {{
            sampled = (conn_sample_seq == 0U) ? first_sample_val : second_sample_val;
            conn_sample_seq++;
        }} else {{
            sampled = mock_connected_mask;
        }}
        pthread_mutex_unlock(&bar_mtx);
        ((struct nv0073_get_connect_state_params *)params)->display_mask = sampled;
        if (mock_interleave_arm_cleanup && active_dev) {{
            mock_interleave_arm_cleanup = false;
            active_dev->dsc_disconnected_mask &= ~0x2000U;
            kms_dp_mark_dsc_cleanup(active_dev, 0x2000U, 0U, 0x2000U);
        }}
        return 0U;
    }}
    assert(cmd != NV0073_CMD_SYSTEM_GET_SUPPORTED && cmd != NV0073_CMD_SYSTEM_GET_CONNECT_STATE);
    return 0U;
}}

{query_fn}

static void *probe_thread_fn(void *arg) {{
    struct nv_rs_kms_connector_info conns[4];
    u32 count = 0U;
    assert(kms_query_connectors((struct nv_rs_kms_device *)arg, conns, 4U, &count) == 0 && count == 1U);
    return NULL;
}}

int main(void) {{
    struct nv_rs_kms_device dev;
    struct nv_rs_kms_connector_info conns[4];
    u32 count = 0U;

    memset(&dev, 0, sizeof(dev));
    pthread_mutex_init(&dev.conn_probe_lock, NULL);
    dev.h_client = 0xc1d00000U;
    dev.rm_disp_ready = true;
    dev.num_heads = 4U;
    dev.caps.max_sors = 4U;
    active_dev = &dev;

    /* 1. Minor C3Z5J + Arch Trivial: Disconnect retires absent-sink DPCD bits (sink + fec_ready)
     * AND stale deferred power-off while PRESERVING source-side dsc_teardown_fec_mask! */
    kms_dp_mark_dsc_cleanup(&dev, 0x2000U, 0x2000U, 0x2000U);
    dev.dsc_pending_power_off_mask = 0x2000U;
    mock_connected_mask = 0x0000U;
    mock_interleave_arm_cleanup = false;
    assert(kms_query_connectors(&dev, conns, 4U, &count) == 0 && count == 1U);
    assert(dev.dsc_teardown_sink_mask == 0U && dev.dsc_teardown_fec_ready_mask == 0U);
    assert(dev.dsc_pending_power_off_mask == 0U);
    assert(dev.dsc_teardown_fec_mask == 0x2000U && kms_dp_pending_dsc_mask(&dev) == 0x2000U);
    assert(dev.dsc_disconnected_mask == 0x2000U);

    /* 2. Concurrent DSC cleanup armed AFTER probe_gen snapshot (during GET_CONNECT_STATE) must survive! */
    mock_connected_mask = 0x0000U;
    mock_interleave_arm_cleanup = true;
    assert(kms_query_connectors(&dev, conns, 4U, &count) == 0 && count == 1U);
    assert(dev.dsc_teardown_sink_mask == 0x2000U);
    assert(dev.dsc_teardown_fec_ready_mask == 0x2000U);
    assert(dev.dsc_teardown_fec_mask == 0x2000U);

    /* 3. Next non-interleaved disconnect probe retires sink + fec_ready while keeping GPU FEC bit. */
    mock_interleave_arm_cleanup = false;
    assert(kms_query_connectors(&dev, conns, 4U, &count) == 0 && count == 1U);
    assert(dev.dsc_teardown_sink_mask == 0U && dev.dsc_teardown_fec_ready_mask == 0U);
    assert(dev.dsc_teardown_fec_mask == 0x2000U && dev.dsc_disconnected_mask == 0x2000U);

    /* 4. Minor C3Z5C + C4INL (reversed completion attempt with deterministic contention proof):
     * Thread A holds conn_probe_lock and pauses inside GET_CONNECT_STATE (disconnected=0x0000);
     * Thread B enters concurrently and visibly blocks on conn_probe_lock (conn_probe_waiters >= 1)
     * BEFORE Thread A is released, proving serialization under contention! */
    pthread_t ta, tb;
    tracked_probe_lock = &dev.conn_probe_lock;
    bar_mode = 1; first_paused = false; allow_first = false; conn_sample_seq = 0U;
    conn_probe_waiters = 0U;
    first_sample_val = 0x0000U; second_sample_val = 0x2000U;
    assert(pthread_create(&ta, NULL, probe_thread_fn, &dev) == 0);
    pthread_mutex_lock(&bar_mtx);
    while (!first_paused)
        pthread_cond_wait(&bar_cv, &bar_mtx);
    pthread_mutex_unlock(&bar_mtx);
    assert(pthread_create(&tb, NULL, probe_thread_fn, &dev) == 0);
    {{
        struct timespec dl;
        clock_gettime(CLOCK_REALTIME, &dl);
        dl.tv_sec += 2;
        pthread_mutex_lock(&bar_mtx);
        while (conn_probe_waiters == 0U) {{
            int wr = pthread_cond_timedwait(&bar_cv, &bar_mtx, &dl);
            assert(wr == 0 || conn_probe_waiters > 0U);
        }}
        assert(conn_probe_waiters >= 1U && conn_sample_seq == 1U);
        allow_first = true;
        pthread_cond_broadcast(&bar_cv);
        pthread_mutex_unlock(&bar_mtx);
    }}
    assert(pthread_join(ta, NULL) == 0 && pthread_join(tb, NULL) == 0);
    assert(conn_sample_seq == 2U && dev.dsc_disconnected_mask == 0U);
    tracked_probe_lock = NULL;

    /* 5. Minor C3Z5C (reversed sample order): Thread A enters kms_query_connectors FIRST and pauses
     * BEFORE conn_probe_lock (after GET_SUPPORTED); Thread B runs to completion and samples connected (0x2000);
     * monitor unplugs before A enters RM -> A samples disconnected (0x0000) and MUST publish the newer RM sample! */
    bar_mode = 2; first_paused = false; allow_first = false; conn_sample_seq = 0U;
    first_sample_val = 0x2000U; second_sample_val = 0x0000U;
    assert(pthread_create(&ta, NULL, probe_thread_fn, &dev) == 0);
    pthread_mutex_lock(&bar_mtx);
    while (!first_paused)
        pthread_cond_wait(&bar_cv, &bar_mtx);
    pthread_mutex_unlock(&bar_mtx);
    assert(pthread_create(&tb, NULL, probe_thread_fn, &dev) == 0);
    assert(pthread_join(tb, NULL) == 0);
    assert(conn_sample_seq == 1U && dev.dsc_disconnected_mask == 0U); /* B sampled connected first */
    pthread_mutex_lock(&bar_mtx);
    allow_first = true;
    pthread_cond_broadcast(&bar_cv);
    pthread_mutex_unlock(&bar_mtx);
    assert(pthread_join(ta, NULL) == 0);
    assert(conn_sample_seq == 2U && dev.dsc_disconnected_mask == 0x2000U); /* A's newer RM disconnect wins! */

    /* 6. Physical connector discovery refuses handoff (-EOPNOTSUPP) if any head lacks a HW vblank IRQ slot. */
    bar_mode = 0;
    dev.rm_open = true;
    dev.heads[0].vblank_irq_slot = 10;
    dev.heads[1].vblank_irq_slot = -1;
    dev.heads[2].vblank_irq_slot = 12;
    dev.heads[3].vblank_irq_slot = 13;
    count = 99U;
    assert(kms_query_connectors(&dev, conns, 4U, &count) == -EOPNOTSUPP && count == 0U);
    dev.heads[1].vblank_irq_slot = 11;
    assert(kms_query_connectors(&dev, conns, 4U, &count) == 0 && count == 1U);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "disconnect_gen_probe"
            subprocess.run(
                ["cc", "-std=gnu11", "-Wall", "-Werror", "-pthread", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            subprocess.run([probe], cwd=tmp, check=True, timeout=15)

    def test_open_device_waits_for_final_close_dsc_teardown(self):
        source = MODESET_SOURCE.read_text()
        retain_block = extract_block(
            source,
            "#define NV_RS_KMS_MAX_RETAINED_DSC 32U",
            "nv_rs_retained_dsc_cleanups[NV_RS_KMS_MAX_RETAINED_DSC];",
        )
        dma_release_fn = extract_function(source, "static void kms_dma_release(")
        map_bar0_fn = extract_function(source, "static void kms_map_disp_bar0(")
        retained_release_fn = extract_function(source, "static void kms_retained_session_release(")
        release_stopped_fn = extract_function(source, "static bool kms_release_stopped_retained_sessions(")
        retain_masks_fn = extract_function(source, "static void kms_dp_retain_masks_locked(")
        retain_fn = extract_function(source, "static void kms_dp_retain_pending_cleanups(")
        has_retiring_locked_fn = extract_function(source, "static bool kms_has_retiring_session_locked(")
        has_retiring_fn = extract_function(source, "static bool kms_has_retiring_session(")
        has_unquiesced_fn = extract_function(source, "static bool kms_has_unquiesced_retained_session_locked(")
        adopt_fn = extract_function(source, "static void kms_dp_adopt_retained_cleanups_locked(")
        cancel_pwr_fn = extract_function(source, "static void kms_dp_cancel_pending_power_off_locked(")
        vrr_slot_in_use_fn = extract_function(source, "static bool kms_vrr_slot_in_use(")
        vrr_find_fn = extract_function(source, "static struct nv_rs_kms_vrr_cleanup *\nkms_vrr_find_pending_cleanup(")
        vrr_clear_keep_fn = extract_function(source, "static void kms_vrr_clear_slot_keep_park(")
        vrr_cancel_fn = extract_function(source, "static void kms_vrr_cancel_pending_power_off(")
        sess_free_empty_fn = extract_function(source, "static void kms_retained_session_free_if_empty_locked(")
        vrr_cancel_locked_fn = extract_function(source, "static void kms_vrr_cancel_pending_power_off_locked(")
        free_vrr_parks_fn = extract_function(source, "static void kms_free_vrr_park_slots(")
        has_closing_fn = extract_function(source, "static bool kms_has_closing_device(")
        open_fn = extract_function(source, "static int kms_open_device(")
        close_locked_fn = extract_function(source, "static void kms_close_device_locked(struct nv_rs_kms_device *dev)\n{")
        close_fn = extract_function(source, "static void kms_close_device(struct nv_rs_kms_device *dev)\n{")
        set_dpy_attr_fn = extract_function(source, "static long nv_rs_modeset_set_dpy_attribute(")
        harness = f"""
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef uint8_t u8;
typedef int8_t s8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int64_t s64;

#define __iomem
#define __user
#define WRITE_ONCE(x, v) ((x) = (v))
#define READ_ONCE(x) (x)
#define U64_MAX (~0ULL)
#define pr_warn(...) ((void)0)
#define GFP_KERNEL 0
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_KMS_H_DEVICE 0x00080001U
#define NV_KMS_H_NVDISPLAY 0x00080004U
#define NV_UDISP_NVDISP_CORE_BASE 0x680000ULL

struct list_head {{ struct list_head *next, *prev; }};
#define LIST_HEAD(name) struct list_head name = {{ &(name), &(name) }}
static inline void INIT_LIST_HEAD(struct list_head *l) {{ l->next = l; l->prev = l; }}
static inline bool list_empty(const struct list_head *l) {{ return l->next == l; }}
static inline void list_add_tail(struct list_head *n, struct list_head *h) {{
    struct list_head *p = h->prev;
    n->next = h; n->prev = p; p->next = n; h->prev = n;
}}
static inline void list_del_init(struct list_head *e) {{
    if (e->next && e->prev) {{ e->next->prev = e->prev; e->prev->next = e->next; }}
    INIT_LIST_HEAD(e);
}}
static inline void list_del(struct list_head *e) {{ list_del_init(e); }}
static inline void list_splice_init(struct list_head *list, struct list_head *head) {{
    if (!list_empty(list)) {{
        struct list_head *first = list->next, *last = list->prev, *at = head->next;
        first->prev = head; head->next = first; last->next = at; at->prev = last;
        INIT_LIST_HEAD(list);
    }}
}}
static inline void list_splice_tail(struct list_head *list, struct list_head *head) {{
    if (!list_empty(list)) {{
        struct list_head *first = list->next, *last = list->prev, *at = head->prev;
        first->prev = at; at->next = first; last->next = head; head->prev = last;
        INIT_LIST_HEAD(list);
    }}
}}
static inline void list_move_tail(struct list_head *list, struct list_head *head) {{
    list_del(list);
    list_add_tail(list, head);
}}
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define container_of_var(ptr, var, member) ((typeof(var))((char *)(ptr) - ((char *)&(var)->member - (char *)(var))))
#define list_for_each_entry(pos, head, member) \\
    for (pos = (typeof(pos))((char *)((head)->next) - ((char *)&((typeof(pos))0)->member - (char *)0)); \\
         &pos->member != (head); \\
         pos = (typeof(pos))((char *)(pos->member.next) - ((char *)&((typeof(pos))0)->member - (char *)0)))
#define list_for_each_entry_safe(pos, n, head, member) \\
    for (pos = (typeof(pos))((char *)((head)->next) - ((char *)&((typeof(pos))0)->member - (char *)0)), \\
         n = (typeof(pos))((char *)(pos->member.next) - ((char *)&((typeof(pos))0)->member - (char *)0)); \\
         &pos->member != (head); \\
         pos = n, n = (typeof(pos))((char *)(pos->member.next) - ((char *)&((typeof(pos))0)->member - (char *)0)))

typedef pthread_mutex_t mutex_t;
typedef pthread_mutex_t spinlock_t;
typedef struct {{ pthread_mutex_t m; pthread_cond_t c; }} wq_t;
#define mutex_lock(m) pthread_mutex_lock(m)
#define mutex_unlock(m) pthread_mutex_unlock(m)
#define mutex_init(m) pthread_mutex_init(m, NULL)
#define mutex_destroy(m) pthread_mutex_destroy(m)
#define ida_init(i) ((void)(i))
#define ida_destroy(i) ((void)(i))
#define spin_lock_init(l) pthread_mutex_init(l, NULL)
#define spin_lock_irqsave(l, f) do {{ (void)(f); pthread_mutex_lock(l); }} while (0)
#define spin_unlock_irqrestore(l, f) do {{ (void)(f); pthread_mutex_unlock(l); }} while (0)
static bool open_wait_entered = false;
static bool mock_teardown_return = true;
#define wait_event(wq, cond) do {{ \\
    pthread_mutex_lock(&(wq).m); \\
    while (!(cond)) {{ \\
        open_wait_entered = true; \\
        pthread_cond_broadcast(&(wq).c); \\
        pthread_cond_wait(&(wq).c, &(wq).m); \\
    }} \\
    pthread_mutex_unlock(&(wq).m); \\
}} while (0)
#define wake_up_all(wq) do {{ \\
    pthread_mutex_lock(&(wq)->m); \\
    pthread_cond_broadcast(&(wq)->c); \\
    pthread_mutex_unlock(&(wq)->m); \\
}} while (0)

#define NV_RS_KMS_MAX_CONNECTORS 16U
struct nv_rs_modeset_parked_vram {{ u32 gpu_id; u32 h_client; u64 token; struct list_head link; }};
struct nv_rs_modeset_parked_root {{ u32 gpu_id; u32 h_client; struct list_head link; }};
struct nv_rs_kms_memory {{ u64 vram_token; }};
struct nv_rs_kms_mem_entry {{ struct list_head link; struct nv_rs_kms_memory mem; struct nv_rs_modeset_parked_vram *vram_park; bool retained_scanout; }};
struct nv_rs_kms_prime_pin {{ struct list_head link; }};
static void kms_retire_retained_devices(u32 gpu_id, bool filter_gpu) {{ (void)gpu_id; (void)filter_gpu; }}
static bool kms_release_stopped_retained_devices(u32 gpu_id) {{ (void)gpu_id; return true; }}
struct nv_rs_modeset_dma_buf {{ void *cpu_va; void *os_handle; }};
struct nv_rs_modeset_retained_mem {{ u32 unused; }};
static inline void kms_warn_if_slow(const char *o, unsigned long t, u32 a, u32 b) {{ (void)o; (void)t; (void)a; (void)b; }}
struct nv_rs_kms_device;
static inline bool kms_wait_rg_scan_locked_gsp(struct nv_rs_kms_device *d, u32 h) {{ (void)d; (void)h; return true; }}
struct nv_rs_kms_mode_timings {{ u32 pixel_clock_khz; }};
struct nv_rs_modeset_parked_vrr {{
    u32 gpu_id; u32 h_client; u32 head; u32 vrr_head; u32 dpy_id; u32 sor_proto;
    u8 vrr_pending; u8 power_off_pending; u8 has_vrr_head; u8 pad;
    struct nv_rs_kms_mode_timings mode;
    struct list_head link;
}};
struct nv_rs_kms_vrr_cleanup {{
    bool vrr_pending;
    bool power_off_pending;
    bool has_vrr_head;
    u32 vrr_head;
    u32 head;
    u32 dpy_id;
    u32 sor_proto;
    struct nv_rs_kms_mode_timings mode;
    struct nv_rs_modeset_parked_vrr *park;
}};
struct nv_rs_kms_retained_session {{
    struct list_head link;
    struct list_head retiring_link;
    bool retiring;
    bool root_confirmed;
    u64 seq;
    u32 gpu_id;
    u32 h_client;
    u32 unconfirmed_scanout_mask;
    u32 unquiesced_sink_mask;
    u32 unquiesced_fec_mask;
    u32 unquiesced_fec_ready_mask;
    u32 unquiesced_power_off_mask;
    u32 unquiesced_vrr_count;
    struct nv_rs_kms_vrr_cleanup unquiesced_vrr[NV_RS_KMS_MAX_CONNECTORS];
    struct nv_rs_modeset_parked_vrr *dsc_park;
    struct nv_rs_modeset_dma_buf core_pb;
    struct nv_rs_modeset_dma_buf win_pb[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_modeset_dma_buf notify_pb;
    struct nv_rs_modeset_dma_buf crc_notifier_buf[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_modeset_retained_mem *exit_park;
    struct list_head retained_mem_list;
    struct list_head retained_prime_pins;
}};
struct nv_rs_kms_gpu_caps {{
    u32 gpu_id, max_heads, max_sors, max_windows, generic_page_kind, page_kind_generation, sector_layout;
    u32 core_channel_class, window_channel_class, cursor_channel_class, disp_class;
    u8 display_present;
    u64 bar0_phys, bar0_size;
}};
struct nv_rs_kms_retained_luts {{
    struct list_head link;
    u32 gpu_id;
    u32 h_client;
    struct nv_rs_modeset_dma_buf bufs[NV_RS_KMS_MAX_HEADS];
    u64 vram_tokens[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_modeset_parked_vram *vram_parks[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_modeset_parked_root *root_park;
    struct list_head retained_vram_list;
}};
struct nv_rs_kms_head_state {{
    struct nv_rs_kms_device *dev;
    u32 head;
    int vblank_enabled, vblank_waiters_count, hw_vblank_seq, vblank_irq_slot;
    u32 vblank_seq, flip_seq;
    spinlock_t vblank_work_lock;
    mutex_t vblank_deliver_lock;
    int vblank_work;
    struct list_head vblank_waiters;
    bool hw_active, hw_disable_pending, hw_detach_pending, hw_detach_power_off_pending, hw_switch_pending, hw_disable_cleanup_pending, hw_dsc_enabled, crc_notifier_ready;
    bool hw_vrr_enabled, hw_vrr_dirty;
    bool hw_2heads1or;
    u8   hw_primary, hw_secondary;
    u32  hw_sor_proto, hw_secondary_sor;
    struct nv_rs_kms_mode_timings hw_mode;
    u32 hw_dpy_id, hw_pending_cleanup_dpy_mask, crc_notifier_ctxdma;
    struct nv_rs_modeset_dma_buf crc_notifier_buf;
    struct nv_rs_kms_memory *lut_mem;
    bool lut_ready;
    u32 lut_ctxdma;
    void *lut_bar1_va;
    struct nv_rs_modeset_dma_buf lut_buf;
    u64 lut_vram_token;
    struct nv_rs_modeset_parked_vram *lut_vram_park;
    bool lut_rm_retained;
    void *lut_shadow;
    int hdr_sdr_work;
}};
struct nv_rs_kms_device {{
    struct list_head link;
    struct list_head closing_link;
    u64 retire_seq;
    bool retiring;
    u32 refcount, gpu_id, h_client, num_heads;
    bool rm_open, is_placeholder, has_physical_connectors, hw_channels_ready;
    bool pci_removed, hw_retired, hw_quiescing, hw_teardown_unconfirmed;
    int closing;
    pthread_mutex_t hpd_work_lock;
    int hpd_work;
    u32 fb_slot_next;
    mutex_t teardown_lock;
    struct list_head deferred_free_list;
    int deferred_free_work;
    u32 deferred_free_backoff_ms;
    bool deferred_free_closing;
    void *default_lut;
    struct nv_rs_kms_gpu_caps caps;
{CLOSE_CHANNEL_FIELDS}
    bool hw_win_owned[NV_RS_KMS_MAX_HEADS];
    bool hw_win_ilut_armed[NV_RS_KMS_MAX_HEADS];
    s8   hw_vblank_api_head[NV_RS_KMS_MAX_HEADS];
    u32 dsc_teardown_sink_mask, dsc_teardown_fec_mask, dsc_teardown_fec_ready_mask;
    u32 dsc_disconnected_mask, vrr_power_off_retired_mask, dsc_pending_power_off_mask, unquiesced_dpy_mask;
    u32 unconfirmed_scanout_mask;
    u64 dsc_teardown_gen;
    struct nv_rs_modeset_parked_vrr *dsc_park;
    struct nv_rs_modeset_parked_root *root_park;
    mutex_t conn_probe_lock;
    struct nv_rs_kms_retained_session *session_retention;
    struct nv_rs_modeset_retained_mem *exit_park;
    struct nv_rs_kms_retained_luts *lut_retention;
    struct nv_rs_kms_vrr_cleanup vrr_pending_cleanups[NV_RS_KMS_MAX_CONNECTORS];
    int hotplug_irq_slot;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
    struct list_head mem_list;
    struct list_head retained_vram_list;
    spinlock_t retained_mem_lock;
    struct list_head retained_mem_list;
    struct list_head retained_prime_pins;
    u32 detached_heads_since_reclaim;
    int fb_slot_ida;
    mutex_t scanout_bind_lock;
    mutex_t commit_lock;
}};
static inline void kms_release_retained_mem_list(struct list_head *list) {{ (void)list; }}

static mutex_t nv_rs_kms_open_lock = PTHREAD_MUTEX_INITIALIZER;
static mutex_t nv_rs_kms_lock = PTHREAD_MUTEX_INITIALIZER;
static spinlock_t nv_rs_kms_closing_lock = PTHREAD_MUTEX_INITIALIZER;
static LIST_HEAD(nv_rs_kms_devices);
static LIST_HEAD(nv_rs_kms_closing_devices);
static LIST_HEAD(nv_rs_kms_retained_devices);
static LIST_HEAD(nv_rs_retained_session_list);
static LIST_HEAD(nv_rs_retained_lut_list);
static LIST_HEAD(nv_rs_kms_retiring_sessions);
static void kvfree(void *p) {{ free(p); }}
static void nv_rs_modeset_vram_free(u32 g, u64 t) {{ (void)g; (void)t; }}
static void kms_destroy_mem_entry_sync(struct nv_rs_kms_mem_entry *e) {{ (void)e; }}
static void kms_release_lut_vidmem_entry(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *h, struct nv_rs_kms_memory *m, bool f) {{ (void)d; (void)h; (void)m; (void)f; }}
static bool nvdisp_pb_wait_idle(void *c, u32 put) {{ (void)c; (void)put; return true; }}
static void kms_init_head_luts(struct nv_rs_kms_device *d) {{ (void)d; }}
static void kms_vrr_adopt_retained_cleanups_locked(struct nv_rs_kms_device *d) {{ (void)d; }}
static bool kms_vrr_record_pending_cleanup(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, bool po, u32 h) {{ (void)d; (void)id; (void)p; (void)m; (void)po; (void)h; return true; }}
static bool kms_vrr_record_pending_power_off(struct nv_rs_kms_device *d, u32 id, u32 h) {{ (void)d; (void)id; (void)h; return true; }}
static void kms_vrr_drain_all_pending_cleanups(struct nv_rs_kms_device *d, u32 s, bool a) {{ (void)d; (void)s; (void)a; }}
static bool kms_vrr_retain_slot_locked(u32 g, struct nv_rs_kms_vrr_cleanup *s) {{ (void)g; (void)s; return true; }}
static void kms_vrr_retain_pending_cleanups(struct nv_rs_kms_device *d, u32 m) {{ (void)d; (void)m; }}
static void kms_retire_retained_luts(void) {{}}
static void kms_release_retained_luts_for_root(u32 g, u32 c) {{ (void)g; (void)c; }}
static wq_t nv_rs_kms_close_wq = {{ PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER }};
static void mock_mutex_lock(mutex_t *m) {{
    if (m == &nv_rs_kms_open_lock) {{
        if (pthread_mutex_trylock(m) == 0)
            return;
        pthread_mutex_lock(&nv_rs_kms_close_wq.m);
        open_wait_entered = true;
        pthread_cond_broadcast(&nv_rs_kms_close_wq.c);
        pthread_mutex_unlock(&nv_rs_kms_close_wq.m);
    }}
    pthread_mutex_lock(m);
}}
#undef mutex_lock
#define mutex_lock(m) mock_mutex_lock(m)
static atomic_uint_fast64_t nv_rs_retire_seq_gen = 0;
static int virtual_heads = 2;
static bool readonly_probe = false;
static inline bool kms_rm_free_status_confirmed(u32 st) {{ return st == 0U || st == 0x57U || st == 0x23U; }}
static inline bool nv_rs_modeset_has_unquiesced_parked(u32 g) {{ (void)g; return false; }}
static inline void nv_rs_modeset_take_settled_cleanups(u32 g, u32 *s, u32 *f, u32 *fr, u32 *po) {{
    (void)g;
    if (s) *s = 0U;
    if (f) *f = 0U;
    if (fr) *fr = 0U;
    if (po) *po = 0U;
}}
static inline void list_splice_tail_init(struct list_head *list, struct list_head *head) {{
    if (!list_empty(list)) {{
        struct list_head *first = list->next, *last = list->prev, *at = head->prev;
        first->prev = at; at->next = first; last->next = head; head->prev = last;
        INIT_LIST_HEAD(list);
    }}
}}
static inline void nv_rs_modeset_vram_park_rec(struct nv_rs_modeset_parked_vram *r, u32 g, u32 c, u64 t) {{ (void)g; (void)c; (void)t; free(r); }}
static inline void nv_rs_modeset_root_park_rec(struct nv_rs_modeset_parked_root *r, u32 g, u32 c) {{ (void)g; (void)c; free(r); }}
static inline bool kms_vrr_is_power_off_retired(const struct nv_rs_kms_device *d, u32 id) {{ return ((d->dsc_disconnected_mask | d->vrr_power_off_retired_mask) & id) != 0U; }}
static inline bool kms_park_vram_slot(struct nv_rs_modeset_parked_vram **p, u32 g, u32 c, u64 *t) {{
    if (*t != 0ULL) {{ nv_rs_modeset_vram_park_rec(*p, g, c, *t); *p = NULL; *t = 0ULL; return true; }}
    free(*p); *p = NULL; return false;
}}
static inline bool nv_rs_modeset_vrr_has_unquiesced(u32 g) {{ (void)g; return false; }}
static u32 core_vrr_cancel_calls = 0U;
static u32 core_vrr_cancel_last_gpu = 0U;
static u32 core_vrr_cancel_last_dpy = 0U;
static void nv_rs_modeset_vrr_cancel_power_off(u32 g, u32 dpy) {{
    core_vrr_cancel_calls++;
    core_vrr_cancel_last_gpu = g;
    core_vrr_cancel_last_dpy = dpy;
}}
#define NV_RS_KMS_MAX_RETAINED_VRR 32U
struct nv_rs_kms_retained_vrr_cleanup {{
    bool active;
    u32 gpu_id;
    struct nv_rs_kms_vrr_cleanup entry;
}};
static struct nv_rs_kms_retained_vrr_cleanup nv_rs_retained_vrr_cleanups[NV_RS_KMS_MAX_RETAINED_VRR];
static inline void kms_vrr_reclaim_parked_locked(struct nv_rs_kms_device *d, u32 g) {{ (void)d; (void)g; }}

static void *kzalloc(size_t sz, int gfp) {{ (void)gfp; return calloc(1, sz); }}
static void kfree(void *p) {{ free(p); }}
static void atomic_set(int *v, int x) {{ *v = x; }}
static void atomic64_set(int *v, int x) {{ *v = x; }}
static u64 atomic64_inc_return(atomic_uint_fast64_t *v) {{ return (u64)atomic_fetch_add(v, 1) + 1ULL; }}
#define INIT_WORK(w, fn) ((void)(w), (void)(fn))
#define INIT_DELAYED_WORK(w, fn) ((void)(w), (void)(fn))
#define kms_vblank_work_fn NULL
#define kms_deferred_free_work_fn NULL
#define kms_hpd_work_fn NULL
#define kms_hdr_sdr_work_fn NULL
#define kms_hotplug_irq_trampoline NULL
#define kms_vblank_irq_trampoline NULL
static void kms_init_default_lut(struct nv_rs_kms_device *d) {{ (void)d; }}
static void *ioremap(u64 phys, size_t sz) {{ (void)phys; (void)sz; return NULL; }}
static void iounmap(void *p) {{ (void)p; }}
static u8 mock_display_present = 0U;
static int nv_rs_modeset_query_gpu_caps(u32 g, struct nv_rs_kms_gpu_caps *c) {{ (void)g; memset(c, 0, sizeof(*c)); c->max_heads = 2; c->display_present = mock_display_present; return 0; }}
static int nv_rs_modeset_open_gpu(u32 g, void *p) {{ (void)g; (void)p; return 0; }}
static void nv_rs_modeset_close_gpu(u32 g, void *p) {{ (void)g; (void)p; }}
static bool mock_init_rm_ok = true;
static int mock_fail_vblank_head = -1;
static int mock_irq_next_slot = 10;
static u32 mock_irq_unreg_calls = 0U;
static bool mock_irq_slot_live[64];
static u32 mock_irq_live_count = 0U;
static u32 mock_irq_reg_slots[64];
static u32 mock_irq_reg_count = 0U;
static u32 mock_irq_unreg_slots[64];
static void kms_init_rm_display_session(struct nv_rs_kms_device *d) {{
    if (mock_init_rm_ok)
        d->h_client = 0xc1d00001U;
    /* Production leaves has_physical_connectors == false until kms_query_connectors() runs after open. */
}}
static int nv_rs_modeset_register_irq_callback(int t, u32 g, u32 h, int z, unsigned long f, unsigned long a) {{
    (void)g; (void)z; (void)f; (void)a;
    if (mock_fail_vblank_head >= 0) {{
        int slot;
        if (t == 2 && (int)h == mock_fail_vblank_head)
            return -22;
        slot = mock_irq_next_slot++;
        assert(slot >= 0 && slot < 64 && !mock_irq_slot_live[slot]);
        mock_irq_slot_live[slot] = true;
        mock_irq_live_count++;
        assert(mock_irq_reg_count < 64U);
        mock_irq_reg_slots[mock_irq_reg_count++] = (u32)slot;
        return slot;
    }}
    return -1;
}}
static void nv_rs_modeset_unregister_irq_callback(u32 s) {{
    assert(s < 64U && mock_irq_slot_live[s]);
    mock_irq_slot_live[s] = false;
    mock_irq_live_count--;
    assert(mock_irq_unreg_calls < 64U);
    mock_irq_unreg_slots[mock_irq_unreg_calls++] = s;
}}
static void cancel_delayed_work_sync(int *w) {{ (void)w; }}
static void kms_cancel_vblank_waiters(struct nv_rs_kms_device *d, void *f, u32 h, bool a) {{ (void)d;(void)f;(void)h;(void)a; }}
static void kms_stop_vblanks_and_irqs(struct nv_rs_kms_device *d) {{
    u32 i;
    for (i = 0; i < NV_RS_KMS_MAX_HEADS; i++) {{
        atomic_set(&d->heads[i].vblank_enabled, 0);
        if (d->heads[i].vblank_irq_slot >= 0) {{
            nv_rs_modeset_unregister_irq_callback((u32)d->heads[i].vblank_irq_slot);
            d->heads[i].vblank_irq_slot = -1;
        }}
        cancel_delayed_work_sync(&d->heads[i].vblank_work);
    }}
    if (d->hotplug_irq_slot >= 0) {{
        nv_rs_modeset_unregister_irq_callback((u32)d->hotplug_irq_slot);
        d->hotplug_irq_slot = -1;
    }}
    kms_cancel_vblank_waiters(d, NULL, 0, true);
}}
static int kms_free_memory_entry(struct nv_rs_kms_device *d, struct nv_rs_kms_mem_entry *e) {{ (void)d;(void)e; return 0; }}
static void kms_release_retained_scanout_lists(u32 g, struct list_head *m, struct list_head *p) {{ (void)g;(void)m;(void)p; }}
static void nv_rs_modeset_dma_free(struct nv_rs_modeset_dma_buf *b) {{ b->os_handle = NULL; }}
static int mock_pwr_set_rc = 0;
static u32 pwr_set_calls = 0U;
static u32 pwr_set_last_dpy = 0U;
static bool pwr_set_last_on = false;
static int kms_set_monitor_power_gsp(struct nv_rs_kms_device *d, u32 dpy, bool on) {{
    (void)d;
    pwr_set_calls++;
    pwr_set_last_dpy = dpy;
    pwr_set_last_on = on;
    return mock_pwr_set_rc;
}}
static inline bool kms_monitor_power_off_settled(int rc) {{
    return rc == 0 || rc == -EOPNOTSUPP || rc == -EINVAL;
}}
static mutex_t nv_rs_modeset_owner_lock = PTHREAD_MUTEX_INITIALIZER;
struct nv_rs_kms_ioctl_params {{ u64 address; u32 size; }};
struct nv_rs_nvkms_attr_valid_values {{ u32 flags; s64 min_or_mask; s64 max_val; }};
struct nv_rs_kms_device_slot {{ u32 rm_device_id; struct nv_rs_kms_device *kms_dev; }};
struct nv_rs_modeset_file {{ mutex_t lock; struct nv_rs_kms_device_slot slot; }};
static unsigned long copy_from_user(void *dst, const void *src, unsigned long n) {{ memcpy(dst, src, n); return 0UL; }}
static unsigned long copy_to_user(void *dst, const void *src, unsigned long n) {{ memcpy(dst, src, n); return 0UL; }}
static int nv_rs_nvkms_validate_set_dpy_attribute(u64 a, u32 s, u32 d, u32 h, u32 dpy) {{ (void)a;(void)s;(void)d;(void)h;(void)dpy; return 0; }}
static bool nv_rs_modeset_find_conn_type(struct nv_rs_modeset_file *f, u32 d, u32 h, u32 dpy, u32 *rm, u32 *ct) {{ (void)f;(void)d;(void)h;(void)dpy; if (rm) *rm = 0U; if (ct) *ct = 1U; return true; }}
static int nv_rs_nvkms_dpy_attr_valid(u32 attr, struct nv_rs_nvkms_attr_valid_values *vv) {{ (void)attr; vv->flags = 2U; vv->min_or_mask = 0; vv->max_val = 3; return 0; }}
static struct nv_rs_kms_device_slot *nv_rs_modeset_find_device_locked(struct nv_rs_modeset_file *f, u32 h) {{ (void)h; return &f->slot; }}
static bool nv_rs_modeset_is_owner_locked(struct nv_rs_modeset_file *f, struct nv_rs_kms_device_slot *s) {{ (void)f;(void)s; return true; }}
static bool nv_rs_nvkms_perm_has(u64 f, u32 r, u32 p) {{ (void)f;(void)r;(void)p; return false; }}
static int nv_rs_nvkms_dpy_attr_set(u32 r, u32 dpy, u32 attr, s64 val) {{ (void)r;(void)dpy;(void)attr;(void)val; return 0; }}
static u32 kms_dp_pending_dsc_mask_locked(const struct nv_rs_kms_device *d) {{ return d->dsc_teardown_sink_mask; }}
static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *d) {{ return d->dsc_teardown_sink_mask; }}
static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *d, u32 s, u32 f, u32 r) {{ d->dsc_teardown_sink_mask |= s | f | r; }}
static bool kms_head_needs_quiesce(const struct nv_rs_kms_head_state *h) {{ return h->hw_dsc_enabled || h->hw_detach_pending; }}
static void kms_audio_disable_head(struct nv_rs_kms_device *dev, struct nv_rs_kms_head_state *hs, bool pre_modeset) {{
    (void)dev; (void)hs; (void)pre_modeset;
}}
static bool kms_hw_detach_head_core(struct nv_rs_kms_device *d, u32 h) {{ (void)d; (void)h; return true; }}
static u32 mock_free_client_st = 0U;
static u32 mock_pause_free_client = 0U;
static bool entered_retire_free = false;
static bool allow_retire_free_finish = false;
static pthread_mutex_t sync_m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t sync_c = PTHREAD_COND_INITIALIZER;

static u32 kms_rm_free_status(u32 r, u32 p, u32 o) {{
    (void)r; (void)p;
    if (mock_pause_free_client != 0U && o == mock_pause_free_client) {{
        pthread_mutex_lock(&sync_m);
        entered_retire_free = true;
        pthread_cond_broadcast(&sync_c);
        while (!allow_retire_free_finish)
            pthread_cond_wait(&sync_c, &sync_m);
        pthread_mutex_unlock(&sync_m);
    }}
    return mock_free_client_st;
}}

static bool entered_teardown = false;
static bool allow_teardown_finish = false;
static bool teardown_finished = false;
static bool new_open_finished = false;

static bool kms_dp_teardown_dsc_gsp(struct nv_rs_kms_device *dev, u32 dpy_id) {{
    pthread_mutex_lock(&sync_m);
    entered_teardown = true;
    pthread_cond_broadcast(&sync_c);
    while (!allow_teardown_finish)
        pthread_cond_wait(&sync_c, &sync_m);
    teardown_finished = true;
    pthread_mutex_unlock(&sync_m);
    if (!mock_teardown_return)
        return false;
    dev->dsc_teardown_sink_mask &= ~dpy_id;
    dev->dsc_teardown_fec_mask &= ~dpy_id;
    dev->dsc_teardown_fec_ready_mask &= ~dpy_id;
    return true;
}}

{retain_block}
{retain_masks_fn}
{retain_fn}
{close_dependencies(source)}
{has_retiring_locked_fn}
{has_retiring_fn}
{has_unquiesced_fn}
{adopt_fn}
{cancel_pwr_fn}
{vrr_slot_in_use_fn}
{vrr_find_fn}
{vrr_clear_keep_fn}
{vrr_cancel_fn}
{sess_free_empty_fn}
{vrr_cancel_locked_fn}
{free_vrr_parks_fn}
{has_closing_fn}
#define nv_rs_modeset_dma_gpu_stop_confirmed(gpu) false
#define nv_rs_modeset_dma_reclaim(gpu) ((void)(gpu))
{extract_function(source, "static bool kms_release_stopped_retained_sessions(")}
{extract_function(source, "static void kms_map_disp_bar0(")}
static bool kms_gpu_close_in_progress(u32 gpu_id) {{ return kms_has_closing_device(gpu_id); }}
static void kms_close_device_locked(struct nv_rs_kms_device *dev);
{open_fn}
{close_locked_fn}
{close_fn}
{set_dpy_attr_fn}

static void *closer_thread(void *arg) {{
    kms_close_device((struct nv_rs_kms_device *)arg);
    return NULL;
}}

struct opener_arg {{
    u32 gpu;
    struct nv_rs_kms_device *out;
    int rc;
    atomic_bool done;
}};

static void *opener_fn(void *p) {{
    struct opener_arg *a = (struct opener_arg *)p;
    a->rc = kms_open_device(a->gpu, &a->out);
    pthread_mutex_lock(&sync_m);
    assert(teardown_finished); /* New open MUST NOT complete before old DSC teardown! */
    new_open_finished = true;
    pthread_mutex_unlock(&sync_m);
    atomic_store(&a->done, true);
    return NULL;
}}

int main(void) {{
    struct nv_rs_kms_device *old_dev = NULL, *new_dev = NULL, *other_dev = NULL, *other_ref = NULL;
    pthread_t th;

    assert(kms_open_device(0x20U, &other_dev) == 0 && other_dev != NULL);
    assert(kms_open_device(0x10U, &old_dev) == 0 && old_dev != NULL);
    old_dev->h_client = 0xc1d00001U;
    old_dev->dsc_teardown_sink_mask = 0x2000U;

    assert(pthread_create(&th, NULL, closer_thread, old_dev) == 0);
    pthread_mutex_lock(&sync_m);
    while (!entered_teardown)
        pthread_cond_wait(&sync_c, &sync_m);
    pthread_mutex_unlock(&sync_m);

    /* Spawn same-GPU opener for gpu 0x10 while closer is paused inside DSC teardown,
     * and wait until opener actually enters wait_event BEFORE fast-path opening live gpu 0x20!
     * That verifies live gpu 0x20 opens never block behind gpu 0x10's closing teardown or waiter! */
    pthread_t open_th;
    struct opener_arg oa = {{ .gpu = 0x10U, .out = NULL, .rc = -1, .done = false }};
    pthread_mutex_lock(&nv_rs_kms_close_wq.m);
    open_wait_entered = false;
    pthread_mutex_unlock(&nv_rs_kms_close_wq.m);
    mock_teardown_return = false; /* Simulate failed sink teardown preserved across close! */
    assert(pthread_create(&open_th, NULL, opener_fn, &oa) == 0);

    struct timespec dl;
    clock_gettime(CLOCK_REALTIME, &dl);
    dl.tv_sec += 5;
    pthread_mutex_lock(&nv_rs_kms_close_wq.m);
    while (!open_wait_entered) {{
        int wr = pthread_cond_timedwait(&nv_rs_kms_close_wq.c, &nv_rs_kms_close_wq.m, &dl);
        assert(wr == 0 || open_wait_entered);
    }}
    pthread_mutex_unlock(&nv_rs_kms_close_wq.m);
    assert(!atomic_load(&oa.done));

    /* Final close serializes fresh opens with nv_rs_kms_open_lock. Taking
     * another reference to a live, unrelated GPU must still make progress. */
    assert(pthread_mutex_trylock(&nv_rs_kms_open_lock) == EBUSY);
    assert(kms_open_device(0x20U, &other_ref) == 0);
    assert(other_ref == other_dev && other_dev->refcount == 2U);
    assert(!atomic_load(&oa.done));

    pthread_mutex_lock(&sync_m);
    assert(!new_open_finished);
    allow_teardown_finish = true;
    pthread_cond_broadcast(&sync_c);
    pthread_mutex_unlock(&sync_m);

    assert(pthread_join(th, NULL) == 0);
    assert(pthread_join(open_th, NULL) == 0);
    assert(oa.rc == 0 && oa.out != NULL && new_open_finished && atomic_load(&oa.done));
    new_dev = oa.out;
    /* Major C1i8b: failed DSC sink teardown across final close MUST remain pending on reopen! */
    assert(new_dev->dsc_teardown_sink_mask == 0x2000U);
    /* Major C21bc: if a subsequent reopen fails RM root alloc (h_client == 0) and closes,
     * the retained sink-disable cleanup MUST NOT be lost before the next healthy open! */
    mock_teardown_return = false;
    kms_close_device(new_dev);
    mock_init_rm_ok = false;
    struct nv_rs_kms_device *no_rm_dev = NULL;
    assert(kms_open_device(0x10U, &no_rm_dev) == 0 && no_rm_dev != NULL && no_rm_dev->h_client == 0U);
    assert(no_rm_dev->dsc_teardown_sink_mask == 0U);
    kms_close_device(no_rm_dev);
    mock_init_rm_ok = true;
    struct nv_rs_kms_device *healthy_dev = NULL;
    assert(kms_open_device(0x10U, &healthy_dev) == 0 && healthy_dev != NULL && healthy_dev->h_client != 0U);
    assert(healthy_dev->dsc_teardown_sink_mask == 0x2000U);
    healthy_dev->dsc_teardown_sink_mask = 0U;
    mock_teardown_return = true;
    kms_close_device(healthy_dev);
    kms_close_device(other_ref);
    kms_close_device(other_dev);

    /* Major C4IMm + Minor C4IMm + Minor C4IMv:
     * 1) Unretired unquiesced session for GPU 0x10 causes kms_open_device(0x10) to return -EBUSY
     *    instead of publishing a new device before RM confirms root teardown.
     * 2) While GPU 0x10's retirement is blocked inside kms_rm_free_status, opening unrelated GPU 0x20
     *    AND fast-path opening already-live GPU 0x30 complete IMMEDIATELY without blocking!
     * 3) Once root FREE succeeds, GPU 0x10 opens cleanly and adopts BOTH DSC + power-off masks!
     * 4) Late mask delivery while a live device exists delivers directly into the live device! */
    {{
        struct nv_rs_kms_device *live30 = NULL, *live30_b = NULL, *dev20 = NULL, *dev10 = NULL;
        assert(kms_open_device(0x30U, &live30) == 0 && live30 != NULL);

        struct nv_rs_kms_retained_session *rs = calloc(1, sizeof(*rs));
        assert(rs != NULL);
        INIT_LIST_HEAD(&rs->link);
        INIT_LIST_HEAD(&rs->retained_mem_list);
        rs->gpu_id = 0x10U;
        rs->h_client = 0xc1d09999U;
        rs->unquiesced_sink_mask = 0x2000U;
        rs->unquiesced_power_off_mask = 0x2000U;
        mutex_lock(&nv_rs_kms_lock);
        list_add_tail(&rs->link, &nv_rs_retained_session_list);
        mutex_unlock(&nv_rs_kms_lock);

        /* Root FREE still failing -> kms_open_device(0x10) returns -EBUSY! */
        mock_free_client_st = 0x56U;
        mock_pause_free_client = 0U;
        assert(kms_open_device(0x10U, &dev10) == -EBUSY && dev10 == NULL);

        /* Now pause GPU 0x10 inside kms_rm_free_status during kms_open_device(0x10):
         * unrelated GPU 0x20 AND already-live GPU 0x30 fast-path MUST NOT block! */
        mock_free_client_st = 0U;
        mock_pause_free_client = 0xc1d09999U;
        entered_retire_free = false;
        allow_retire_free_finish = false;
        teardown_finished = true;
        struct opener_arg oa10 = {{ .gpu = 0x10U, .out = NULL, .rc = -1, .done = false }};
        pthread_t th10;
        assert(pthread_create(&th10, NULL, opener_fn, &oa10) == 0);
        pthread_mutex_lock(&sync_m);
        while (!entered_retire_free)
            pthread_cond_wait(&sync_c, &sync_m);
        pthread_mutex_unlock(&sync_m);
        assert(!atomic_load(&oa10.done));

        /* Unrelated GPU 0x20 first-open + live GPU 0x30 fast-path open succeed immediately! */
        assert(kms_open_device(0x20U, &dev20) == 0 && dev20 != NULL);
        assert(kms_open_device(0x30U, &live30_b) == 0 && live30_b == live30 && live30->refcount == 2U);
        assert(!atomic_load(&oa10.done));

        /* Release GPU 0x10 retirement -> opens cleanly and adopts DSC + power-off masks! */
        pthread_mutex_lock(&sync_m);
        allow_retire_free_finish = true;
        pthread_cond_broadcast(&sync_c);
        pthread_mutex_unlock(&sync_m);
        assert(pthread_join(th10, NULL) == 0);
        assert(oa10.rc == 0 && oa10.out != NULL);
        assert(released_client == 0xc1d09999U);
        dev10 = oa10.out;
        assert(dev10->dsc_teardown_sink_mask == 0x2000U);
        assert(dev10->dsc_pending_power_off_mask == 0x2000U);
        assert(dev10->heads[0].hw_pending_cleanup_dpy_mask == 0x2000U);

        /* Direct delivery into an already-live device (e.g. retirement completing while live)! */
        mutex_lock(&nv_rs_kms_lock);
        kms_dp_retain_masks_locked(0x30U, 0x0800U, 0x0800U, 0x0800U, 0x0800U, NULL);
        mutex_unlock(&nv_rs_kms_lock);
        assert(live30->dsc_teardown_sink_mask == 0x0800U);
        assert(live30->dsc_pending_power_off_mask == 0x0800U);
        assert(live30->heads[0].hw_pending_cleanup_dpy_mask == 0x0800U);

        /* Minor C5Pi8 + C5tMj: Exercise authorized DPMS ON through nv_rs_modeset_set_dpy_attribute()!
         * 1) Failed RM ON (-EIO) leaves dsc_pending_power_off_mask & hw_pending_cleanup_dpy_mask set!
         * 2) Successful ON clears dsc_pending_power_off_mask while keeping outstanding DSC cleanup intact!
         * 3) Successful ON with no DSC cleanup pending clears both dsc_pending_power_off_mask & head bit! */
        {{
            struct nv_rs_modeset_file mf;
            struct {{ u32 dev_h, disp_h, dpy_id, attr; s64 val; u32 out_pad[2]; }} dpms_req;
            struct nv_rs_kms_ioctl_params ip;

            memset(&mf, 0, sizeof(mf));
            pthread_mutex_init(&mf.lock, NULL);
            mf.slot.rm_device_id = 0U;
            mf.slot.kms_dev = live30;
            memset(&dpms_req, 0, sizeof(dpms_req));
            dpms_req.dev_h = 1U;
            dpms_req.disp_h = 1U;
            dpms_req.dpy_id = 0x0800U;
            dpms_req.attr = 29U; /* NV_KMS_DPY_ATTRIBUTE_DPMS */
            dpms_req.val = 0;    /* DPMS ON */
            ip.address = (u64)(uintptr_t)&dpms_req;
            ip.size = 32U;

            pwr_set_calls = 0U;
            pwr_set_last_dpy = 0U;
            pwr_set_last_on = false;
            mock_pwr_set_rc = -EIO;
            assert(nv_rs_modeset_set_dpy_attribute(&mf, &ip) == -EIO);
            assert(pwr_set_calls == 1U && pwr_set_last_dpy == 0x0800U && pwr_set_last_on);
            assert(live30->dsc_pending_power_off_mask == 0x0800U);
            assert(live30->dsc_teardown_sink_mask == 0x0800U);
            assert(live30->heads[0].hw_pending_cleanup_dpy_mask == 0x0800U);

            mock_pwr_set_rc = 0;
            assert(nv_rs_modeset_set_dpy_attribute(&mf, &ip) == 0);
            assert(pwr_set_calls == 2U && pwr_set_last_dpy == 0x0800U && pwr_set_last_on);
            assert(live30->dsc_pending_power_off_mask == 0U);
            assert(live30->dsc_teardown_sink_mask == 0x0800U);
            assert(live30->heads[0].hw_pending_cleanup_dpy_mask == 0x0800U); /* DSC still pending! */

            live30->dsc_teardown_sink_mask = 0U;
            live30->dsc_teardown_fec_mask = 0U;
            live30->dsc_teardown_fec_ready_mask = 0U;
            live30->dsc_pending_power_off_mask = 0x0800U;
            live30->heads[0].hw_pending_cleanup_dpy_mask = 0x0800U;
            assert(nv_rs_modeset_set_dpy_attribute(&mf, &ip) == 0);
            assert(pwr_set_calls == 3U && pwr_set_last_dpy == 0x0800U && pwr_set_last_on);
            assert(live30->dsc_pending_power_off_mask == 0U);
            assert(live30->heads[0].hw_pending_cleanup_dpy_mask == 0U); /* Cleared when DSC == 0! */

            /* PR #1233 r3 Finding 3: explicit DPMS-on MUST cancel deferred VRR power-off
             * in BOTH device and retained/core queues while preserving unfinished VRR teardown! */
            live30->vrr_pending_cleanups[0].vrr_pending = true;
            live30->vrr_pending_cleanups[0].power_off_pending = true;
            live30->vrr_pending_cleanups[0].has_vrr_head = true;
            live30->vrr_pending_cleanups[0].vrr_head = 1U;
            live30->vrr_pending_cleanups[0].head = 0U;
            live30->vrr_pending_cleanups[0].dpy_id = 0x0800U;
            assert(live30->vrr_pending_cleanups[0].park != NULL);
            struct nv_rs_modeset_parked_vrr *saved_dev_park = live30->vrr_pending_cleanups[0].park;

            /* Also queue a retained power-off-only record for 0x0800U and an unrelated 0x0400U! */
            memset(nv_rs_retained_vrr_cleanups, 0, sizeof(nv_rs_retained_vrr_cleanups));
            nv_rs_retained_vrr_cleanups[0].active = true;
            nv_rs_retained_vrr_cleanups[0].gpu_id = 0x30U;
            nv_rs_retained_vrr_cleanups[0].entry.dpy_id = 0x0800U;
            nv_rs_retained_vrr_cleanups[0].entry.power_off_pending = true;
            nv_rs_retained_vrr_cleanups[0].entry.park = calloc(1, sizeof(struct nv_rs_modeset_parked_vrr));
            nv_rs_retained_vrr_cleanups[1].active = true;
            nv_rs_retained_vrr_cleanups[1].gpu_id = 0x30U;
            nv_rs_retained_vrr_cleanups[1].entry.dpy_id = 0x0400U;
            nv_rs_retained_vrr_cleanups[1].entry.power_off_pending = true;
            nv_rs_retained_vrr_cleanups[1].entry.park = calloc(1, sizeof(struct nv_rs_modeset_parked_vrr));

            /* Failed DPMS-on (-EIO) must NOT cancel VRR power-off! */
            core_vrr_cancel_calls = 0U;
            mock_pwr_set_rc = -EIO;
            assert(nv_rs_modeset_set_dpy_attribute(&mf, &ip) == -EIO);
            assert(live30->vrr_pending_cleanups[0].power_off_pending &&
                   live30->vrr_pending_cleanups[0].vrr_pending);
            assert(nv_rs_retained_vrr_cleanups[0].active &&
                   nv_rs_retained_vrr_cleanups[0].entry.power_off_pending);
            assert(core_vrr_cancel_calls == 0U);

            /* Successful DPMS-on clears power_off_pending on 0x0800U across queues, preserves
             * unfinished vrr_pending on device slot, drops power-off-only retained record, and
             * leaves unrelated 0x0400U untouched! */
            mock_pwr_set_rc = 0;
            assert(nv_rs_modeset_set_dpy_attribute(&mf, &ip) == 0);
            assert(!live30->vrr_pending_cleanups[0].power_off_pending);
            assert(live30->vrr_pending_cleanups[0].vrr_pending &&
                   live30->vrr_pending_cleanups[0].has_vrr_head &&
                   live30->vrr_pending_cleanups[0].vrr_head == 1U);
            assert(live30->vrr_pending_cleanups[0].park == saved_dev_park);
            assert(!nv_rs_retained_vrr_cleanups[0].active);
            assert(nv_rs_retained_vrr_cleanups[1].active &&
                   nv_rs_retained_vrr_cleanups[1].entry.power_off_pending);
            assert(core_vrr_cancel_calls == 1U &&
                   core_vrr_cancel_last_gpu == 0x30U &&
                   core_vrr_cancel_last_dpy == 0x0800U);

            /* Power-off-only device slot is dropped cleanly while keeping its reserved park! */
            live30->vrr_pending_cleanups[0].vrr_pending = false;
            live30->vrr_pending_cleanups[0].power_off_pending = true;
            assert(nv_rs_modeset_set_dpy_attribute(&mf, &ip) == 0);
            assert(!live30->vrr_pending_cleanups[0].power_off_pending &&
                   !live30->vrr_pending_cleanups[0].vrr_pending &&
                   live30->vrr_pending_cleanups[0].dpy_id == 0U);
            assert(live30->vrr_pending_cleanups[0].park == saved_dev_park);
            free(nv_rs_retained_vrr_cleanups[1].entry.park);
            memset(nv_rs_retained_vrr_cleanups, 0, sizeof(nv_rs_retained_vrr_cleanups));
        }}

        mock_pause_free_client = 0U;
        dev10->dsc_teardown_sink_mask = 0U;
        dev10->dsc_pending_power_off_mask = 0U;
        kms_close_device(dev10);
        kms_close_device(dev20);
        kms_close_device(live30_b);
        kms_close_device(live30);
    }}

    /* Round-4/5 Finding 1 (PRRT_kwDOV-kH5s7DiqsH / PRRT_kwDOV-kH5s7Di89n): Physical display GPU
     * open MUST refuse to publish when vblank IRQ registration fails for any head (even while
     * has_physical_connectors is still false before kms_query_connectors()), and unregister
     * already-registered slots! */
    {{
        struct nv_rs_kms_device *phys_dev = NULL;

        mock_init_rm_ok = true;
        mock_display_present = 1U;
        mock_fail_vblank_head = 1; /* hotplug + head 0 succeed; head 1 fails */
        mock_irq_next_slot = 10;
        mock_irq_unreg_calls = 0U;
        mock_irq_reg_count = 0U;
        mock_irq_live_count = 0U;
        memset(mock_irq_slot_live, 0, sizeof(mock_irq_slot_live));
        assert(kms_open_device(0x40U, &phys_dev) == -EOPNOTSUPP);
        assert(phys_dev == NULL);
        assert(mock_irq_reg_count == 2U);
        assert(mock_irq_unreg_calls == 2U && mock_irq_live_count == 0U); /* head 0 + hotplug slots cleanly unregistered once each */
        assert(!mock_irq_slot_live[mock_irq_reg_slots[0]] && !mock_irq_slot_live[mock_irq_reg_slots[1]]);
        assert(list_empty(&nv_rs_kms_devices));

        /* Fresh open retries registration cleanly and publishes once all heads succeed! */
        mock_fail_vblank_head = 99; /* none fail */
        mock_irq_unreg_calls = 0U;
        mock_irq_reg_count = 0U;
        assert(kms_open_device(0x40U, &phys_dev) == 0 && phys_dev != NULL);
        assert(!phys_dev->has_physical_connectors); /* matches production discovery order */
        assert(phys_dev->hotplug_irq_slot >= 0);
        assert(phys_dev->heads[0].vblank_irq_slot >= 0 && phys_dev->heads[1].vblank_irq_slot >= 0);
        assert(mock_irq_reg_count == 3U && mock_irq_live_count == 3U);
        kms_close_device(phys_dev);
        assert(mock_irq_unreg_calls == 3U && mock_irq_live_count == 0U);

        /* Headless/virtual GPU (display_present == 0) still opens cleanly even without HW vblank IRQ. */
        mock_display_present = 0U;
        mock_fail_vblank_head = 1;
        mock_irq_unreg_calls = 0U;
        mock_irq_reg_count = 0U;
        assert(kms_open_device(0x41U, &phys_dev) == 0 && phys_dev != NULL);
        assert(phys_dev->heads[1].vblank_irq_slot < 0);
        assert(mock_irq_reg_count == 2U && mock_irq_live_count == 2U);
        kms_close_device(phys_dev);
        assert(mock_irq_unreg_calls == 2U && mock_irq_live_count == 0U);
        mock_fail_vblank_head = -1;
    }}
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "open_close_sync_probe"
            subprocess.run(
                ["cc", "-std=gnu11", "-Wall", "-Werror", "-pthread", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            subprocess.run([probe], cwd=tmp, check=True, timeout=15)

    def test_rebind_preserves_old_head_cleanup_until_handoff(self):
        source = MODESET_SOURCE.read_text()
        mark_fn = extract_function(
            source, "static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *dev, u32 sink_bits,\n\t\t\t\t    u32 fec_bits, u32 fec_ready_bits)\n{"
        )
        pending_fn = "\n".join(
            [
                extract_function(source, "static u32 kms_dp_pending_dsc_mask_locked(const struct nv_rs_kms_device *dev)\n{"),
                extract_function(source, "static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *dev)\n{"),
                extract_function(source, "static bool kms_dp_is_disconnected(const struct nv_rs_kms_device *dev, u32 dpy_id)\n{"),
                extract_function(source, "static void kms_dp_clear_disconnected(struct nv_rs_kms_device *dev, u32 dpy_id)\n{"),
                extract_function(source, "static bool kms_dp_has_pending_power_off(const struct nv_rs_kms_device *dev, u32 dpy_id)\n{"),
                extract_function(source, "static void kms_dp_set_pending_power_off(struct nv_rs_kms_device *dev, u32 dpy_id,\n\t\t\t\t\t bool bump_gen)\n{"),
                extract_function(source, "static void kms_dp_clear_pending_power_off(struct nv_rs_kms_device *dev, u32 dpy_id)\n{"),
            ]
        )
        cancel_pwr_fn = extract_function(source, "static void kms_dp_cancel_pending_power_off_locked(")
        needs_quiesce_fn = extract_function(
            source, "static bool kms_head_needs_quiesce(const struct nv_rs_kms_head_state *hs)\n{"
        )
        c9_plus_fn = extract_function(source, "static inline bool nvdisp_core_is_c9_plus(")
        cursor_disabled_fn = extract_function(source, "static u32 nvdisp_cursor_ctrl_disabled(")
        iso0_fn = extract_function(source, "static void kms_hw_push_window_iso0(")
        poll_armed_fn = extract_function(source, "static bool nvdisp_poll_armed_eq(")
        core_upd_fn = extract_function(source, "static void kms_hw_push_core_update(")
        win_upd_fn = "\n".join(
            [
                extract_function(source, "static void kms_hw_push_win_update_fliplock("),
                extract_function(source, "static void kms_hw_push_win_update("),
            ]
        )
        blank_win_fn = extract_function(source, "static bool kms_hw_blank_window_sync(")
        rem_sor_fn = "\n".join(
            [
                extract_function(source, "static u32 kms_hw_remaining_sor_mask_proto("),
                extract_function(source, "static u32 kms_hw_remaining_sor_mask(const struct nv_rs_kms_device *dev,\n\t\t\t\t     u32 exclude_api_head, u32 sor_idx)\n{"),
            ]
        )
        has_olut_fn = extract_function(source, "static inline bool kms_head_has_olut(")
        detach_hw_fn = extract_function(source, "static void kms_hw_push_detach_hw_head_core(")
        detach_sors_fn = extract_function(source, "static void kms_hw_push_detach_sors_core(")
        wait_detach_fn = extract_function(source, "static bool kms_hw_wait_detach_core_armed(")
        h2_fn = "\n\n".join(
            [
                extract_function(source, "static u32 kms_max_single_head_pclk_khz("),
                extract_function(source, "static bool kms_supports_2heads1or("),
                extract_function(source, "static bool kms_mode_needs_2heads1or("),
                extract_function(source, "static bool kms_mode_valid_2heads1or("),
                extract_function(source, "static int kms_alloc_hw_heads_for_commit("),
                extract_function(source, "static inline u32 kms_hw_head_set_control_2h1or("),
                extract_function(source, "static noinline void kms_hw_push_vrr_core_section("),
                source[source.index("struct kms_head_section_cfg {"):source.index("\n};", source.index("struct kms_head_section_cfg {")) + 3],
                extract_function(source, "static noinline void kms_hw_push_head_section_core("),
            ]
        )
        drain_fn = extract_function(source, "static bool kms_dp_drain_head_pending_mask(")
        rollback_fn = extract_function(source, "static void kms_dp_record_rollback_cleanup(")
        quiesce_one_fn = extract_function(
            source, "static bool kms_hw_quiesce_one_head("
        )
        quiesce_enable_fn = extract_function(
            source, "static bool kms_hw_quiesce_heads_for_enable(struct nv_rs_kms_device *dev,\n\t\t\t\t\t    u32 head, u32 new_dpy_id)\n{"
        )
        disable_commit_fn = extract_function(source, "static int kms_hw_disable_head_commit(")
        present_ctrl_fn = extract_function(source, "static inline u32 nvdisp_win_present_control(")
        sor_claimant_fn = extract_function(
            source, "static bool kms_sor_has_other_claimant("
        )
        quiesce_sor_fn = extract_function(
            source, "static bool kms_hw_quiesce_sor_heads(struct nv_rs_kms_device *dev,\n\t\t\t\t     u32 head, u32 sor)\n{"
        )
        hw_vblank_seq_fn = extract_function(source, "static u64 kms_head_hw_vblank_seq(")
        vblank_tramp_fn = extract_function(source, "static void kms_vblank_irq_trampoline(")
        commit_fn = extract_function(source, "static int kms_hw_commit_head(")
        harness = f"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef int8_t s8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;
typedef int64_t s64;

#define __iomem
#define noinline
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define max_t(type, a, b) ((type)(a) > (type)(b) ? (type)(a) : (type)(b))
#define jiffies 0UL
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_RS_KMS_CONN_HDMI 2U
#define NV_RS_KMS_CONN_DP   3U
#define NV_RS_KMS_CONN_EDP  4U
#define NVDISP_SOR_PROTO_HDMI_FRL 5U
#define NVDISP_SOR_PROTO_DP_A 8U
#define NVDISP_SOR_PROTO_DP_B 9U
#define NV_UDISP_CHANNEL_STRIDE 0x1000U
#define NVDISP_WIN_ARMED_BAR0_BASE 0x10800U
#define NVDISP_CORE_HEAD_BASE 0x2000U
#define NVDISP_CORE_WIN_SET_CTRL_BASE 0x1000U
#define NVDISP_CORE_WIN_FMT_BOUNDS_OFF 0x04U
#define NVDISP_CORE_WIN_MAX_SCALE_OFF 0x0cU
#define NVDISP_CORE_WIN_USAGE_BOUNDS_OFF 0x10U
#define NVDISP_CORE_SOR_SET_CTRL_BASE 0x0300U
#define NVDISP_CORE_UPDATE 0x0200U
#define NVDISP_SCALE_FACTOR_1X_XY 0x00100010U
#define NVDISP_HEAD_SET_CONTROL_OR 0x0000U
#define NVDISP_HEAD_SET_CONTROL 0x0004U
#define NVDISP_HEAD_SET_OUTPUT_SCALER 0x0008U
#define NVDISP_HEAD_SET_PCLK_CFG 0x000cU
#define NVDISP_HEAD_SET_DISPLAY_ID0 0x0020U
#define NVDISP_HEAD_SET_PCLK_FREQ 0x0024U
#define NVDISP_HEAD_SET_PCLK_FREQ_HI 0x0028U
#define NVDISP_HEAD_SET_PCLK_MAX 0x002cU
#define NVDISP_HEAD_SET_PCLK_MAX_HI 0x0030U
#define NVDISP_HEAD_SET_MAX_OUT_SCALE 0x0034U
#define NVDISP_HEAD_SET_USAGE_BOUNDS 0x0038U
#define NVDISP_HEAD_SET_RASTER_SIZE 0x003cU
#define NVDISP_HEAD_SET_RASTER_SYNC 0x0040U
#define NVDISP_HEAD_SET_RASTER_BLK_END 0x0044U
#define NVDISP_HEAD_SET_RASTER_BLK_ST 0x0048U
#define NVDISP_HEAD_SET_MIN_FRAME_IDLE 0x004cU
#define NVDISP_HEAD_SET_HBLANK_DELAY 0x0050U
#define NVDISP_HEAD_SET_VP_POINT_IN 0x0054U
#define NVDISP_HEAD_SET_VP_SIZE_IN 0x0058U
#define NVDISP_HEAD_SET_VP_OUT_ADJUST 0x005cU
#define NVDISP_HEAD_SET_VP_SIZE_OUT 0x0060U
#define NVDISP_HEAD_SET_CONTEXT_DMA_CRC 0x0180U
#define NVDISP_HEAD_SET_CRC_CONTROL 0x0184U
#define NVDISP_HEAD_SET_CTRL_CURSOR 0x009cU
#define NVDISP_HEAD_SET_SURF_HI_OLUT 0x0158U
#define NVDISP_HEAD_SET_SURF_LO_OLUT 0x015cU
#define NVDISP_HEAD_SET_CTX_DMA_OLUT 0x0288U
#define NVDISP_HEAD_SET_OFFSET_OLUT 0x028cU
#define NVDISP_HEAD_SET_STALL_LOCK 0x0034U
#define NVDISP_HEAD_SET_DISPLAY_RATE 0x01a8U
#define NVDISP_HEAD_SET_LOCK_OFFSET 0x0040U
#define NVDISP_HEAD_SET_LOCK_CHAIN 0x0044U
#define NVDISP_HEAD_SET_TILE_POSITION 0x02d0U
#define NVDISP_HEAD_SET_DSC_CONTROL 0x02d4U
#define NVDISP_HEAD_SET_DSC_PPS_CTRL 0x02d8U
#define NVDISP_HEAD_SET_RG_MERGE 0x0360U
#define NVDISP_RG_MERGE_MODE_DISABLE 0U
#define NVDISP_RG_MERGE_MODE_SETUP 1U
#define NVDISP_RG_MERGE_MODE_MASTER 2U
#define NVDISP_RG_MERGE_MODE_SLAVE 3U
#define NVDISP_WIN_SET_POINT_IN 0x0290U
#define NVDISP_WIN_SET_SIZE 0x0100U
#define NVDISP_WIN_SET_STORAGE 0x0104U
#define NVDISP_WIN_SET_PARAMS 0x0108U
#define NVDISP_WIN_SET_PLANAR_STRG0 0x010cU
#define NVDISP_WIN_SET_SURF_HI_ISO0 0x0110U
#define NVDISP_WIN_SET_SURF_LO_ISO0 0x0114U
#define NVDISP_WIN_SET_CTX_DMA_ISO0 0x0118U
#define NVDISP_WIN_SET_OFFSET_ISO0 0x011cU
#define NVDISP_WIN_SET_CROPPED_SIZE_IN 0x0120U
#define NVDISP_WIN_SET_SIZE_OUT 0x0124U
#define NVDISP_WIN_SET_CONTROL 0x0308U
#define NVDISP_WIN_PRESENT_MIN_INTERVAL_1 0x00000001U
#define NVDISP_WIN_PRESENT_BEGIN_NON_TEARING (0x0U << 4)
#define NVDISP_WIN_PRESENT_BEGIN_IMMEDIATE (0x1U << 4)
#define NVDISP_WIN_PRESENT_CTRL_NON_TEARING 0x00000001U
#define NVDISP_WIN_PRESENT_CTRL_IMMEDIATE   (1U << 4)
#define NVDISP_WIN_SET_COMP_CONTROL 0x02ecU
#define NVDISP_WIN_SET_COMP_CONST_ALPHA 0x02f0U
#define NVDISP_WIN_SET_COMP_FACTOR_SELECT 0x02f4U
#define NVDISP_WIN_COMP_CTRL_DEPTH_1 0x00000010U
#define NVDISP_WIN_COMP_BYPASS_BIT 0x00010000U
#define NVDISP_WIN_COMP_CONST_ALPHA_OPAQUE 0x000000ffU
#define NVDISP_WIN_COMP_FACTOR_OPAQUE 0x00000022U
#define NVDISP_WIN_SET_ILUT_CONTROL 0x0440U
#define NVDISP_WIN_SET_CTX_ILUT 0x0444U
#define NVDISP_WIN_SET_OFF_ILUT 0x0448U
#define NVDISP_HEAD_SET_OLUT_CONTROL 0x0280U
#define NVDISP_HEAD_SET_OLUT_FP_NORM_SCALE 0x0284U
#define NVDISP_HEAD_SET_CTX_OLUT 0x0288U
#define NVDISP_HEAD_SET_OFF_OLUT 0x028cU
#define NVDISP_LUT_DIRECT10_CTRL ((1029U << 8) | 0x00000008U)
#define NVDISP_OLUT_FP_NORM_SCALE_DEFAULT 0xffffffffU
#define NVDISP_LUT_OLUT_BYTE_OFFSET 0x2100U
#define NVDISP_CORE_ARMED_BAR0_OFF 0x08000U
#define NVDISP_CORE_SET_INTERLOCK_FLAGS 0x0218U
#define NVDISP_CORE_SET_WIN_INTERLOCK_FLAGS 0x021cU
#define NVDISP_CORE_UPDATE_RELEASE_ELV_TRUE 0x00000001U
#define NVDISP_WIN_SET_INTERLOCK_FLAGS 0x0370U
#define NVDISP_WIN_SET_WIN_INTERLOCK_FLAGS 0x0374U
#define NVDISP_WIN_UPDATE_RELEASE_ELV_TRUE 0x00000001U
#define NVDISP_WIN_UPDATE 0x0200U
#ifndef ETIMEDOUT
#define ETIMEDOUT 110
#endif
#define pr_warn(...) ((void)0)
#define pr_warn_ratelimited pr_warn
static bool readonly_probe = false;
static inline u64 div_u64(u64 n, u32 d) {{ return n / d; }}
static inline __attribute__((unused)) u32 readl(const void *p) {{ (void)p; return 0U; }}
static inline __attribute__((unused)) void writel(u32 v, void *p) {{ (void)v; (void)p; }}
static inline void usleep_range(unsigned int a, unsigned int b) {{ (void)a; (void)b; }}
typedef struct {{ int counter; }} atomic_t;
typedef struct {{ int64_t counter; }} atomic64_t;
static inline int atomic_read(const atomic_t *v) {{ return v->counter; }}
static inline void atomic_set(atomic_t *v, int i) {{ v->counter = i; }}
static inline int64_t atomic64_read(const atomic64_t *v) {{ return v->counter; }}
static inline void atomic64_inc(atomic64_t *v) {{ v->counter++; }}
static inline int64_t atomic64_cmpxchg(atomic64_t *v, int64_t old, int64_t nw) {{
    int64_t cur = v->counter;
    if (cur == old)
        v->counter = nw;
    return cur;
}}
#define smp_mb__after_atomic() ((void)0)
static void *nv_rs_kms_wq = NULL;
static inline bool mod_delayed_work(void *wq, void *dw, unsigned long delay) {{
    (void)wq; (void)dw; (void)delay; return true;
}}
static u64 mock_hw_vblank_capture_seq = 0ULL;
static u64 nv_rs_modeset_hw_vblank_seq(u32 gpu_id, u32 head) {{
    (void)gpu_id; (void)head;
    return mock_hw_vblank_capture_seq;
}}

static inline void kms_warn_if_slow(const char *o, unsigned long t, u32 a, u32 b) {{ (void)o; (void)t; (void)a; (void)b; }}
struct nv_rs_kms_device;
static inline bool kms_wait_rg_scan_locked_gsp(struct nv_rs_kms_device *d, u32 h) {{ (void)d; (void)h; return true; }}
struct nv_rs_kms_mode_timings {{
    u32 pixel_clock_khz, hdisplay, hsync_start, hsync_end, htotal;
    u32 vdisplay, vsync_start, vsync_end, vtotal, flags;
}};
struct nv_rs_kms_memory {{ u64 handle_id; u8 block_linear, is_vidmem; u64 vram_offset; u32 rm_ctxdma_handle; }};
struct nv_rs_dp_dsc_plan {{ u32 dsc_enabled, link_bw, lane_count; }};
struct nv_rs_dp_link_prep {{ u32 dummy; }};
struct nv_rs_kms_hdr_metadata {{ u8 enabled, eotf; u8 pad[42]; }};
struct nv_rs_modeset_dma_buf {{ void *cpu_va; }};
#define NV_RS_KMS_ELD_MAX_BYTES 96U
#define min_t(type, a, b) ((type)(a) < (type)(b) ? (type)(a) : (type)(b))
#define NVDISP_WIN_PRESENT_CTRL_NON_TEARING 0x00000001U
#define NVDISP_WIN_PRESENT_CTRL_IMMEDIATE   (1U << 4)
#ifndef NVDISP_HEAD_SET_PROCAMP
#define NVDISP_HEAD_SET_PROCAMP             0x0000U
#endif
struct nv_rs_kms_vrr_cleanup {{ bool vrr_pending; bool power_off_pending; u32 head; }};
struct nv_rs_kms_head_state {{
    bool hw_active, hw_2heads1or, hw_vrr_lockout4, hw_detach_pending, hw_detach_power_off_pending, hw_switch_pending, hw_scanout_armed, hw_win_blanked, hw_sor_claimed, hw_disable_cleanup_pending, hw_dsc_enabled, crc_notifier_ready, hw_audio_active, hw_audio_failed;
    u8 hw_primary, hw_secondary, hw_dp_link_bw, hw_dp_lanes;
    u32 hw_secondary_sor;
    bool hw_modeset_retry, hw_disable_pending, hw_crc_disarm_pending, hw_win_owned;
    bool hw_ilut_armed, hw_ilut_dirty, hw_win_latch_pending, hw_cur_latch_pending;
    bool hw_vrr_enabled, hw_vrr_dirty, lut_ready, color_programmed, hw_win_color_dirty, color_degamma_en, hdr_sdr_transitioning;
    u8 hw_bpc, hw_colorspace;
    u16 hw_vrr_min_hz;
    u32 hw_conn_type;
    u32 hw_dpy_id, hw_pending_cleanup_dpy_mask, hw_sor, hw_sor_proto, hw_cursor_w, hw_fb_format, crc_notifier_ctxdma, lut_ctxdma;
    u32 hw_latch_win_hi, hw_latch_win_lo, hw_latch_win_ctx, hw_latch_win_off;
    int vblank_irq_slot;
    u32 hw_audio_dpy_id, hw_audio_cleanup_mask, hw_audio_cleanup_dpy_id;
    u8 hw_audio_eld[NV_RS_KMS_ELD_MAX_BYTES], hw_audio_eld_len, hw_audio_max_freq;
    u64 hw_cursor_handle_id;
    atomic64_t hw_vblank_seq;
    atomic_t hw_vblank_seen, vblank_enabled, vblank_waiters_count;
    int vblank_work;
    struct nv_rs_kms_mode_timings hw_mode;
    struct nv_rs_kms_hdr_metadata hw_hdr;
    struct nv_rs_dp_dsc_plan hw_dsc_plan, pending_dsc_plan;
    struct nv_rs_dp_link_prep pending_dp_prep;
}};
struct nv_rs_kms_gpu_caps {{ u32 core_channel_class, window_channel_class, cursor_channel_class, max_sors, max_heads, max_single_head_pclk_khz; u8 display_present; }};
struct nv_rs_kms_device {{
    u32 gpu_id, num_heads;
    bool rm_open, rm_disp_ready, connector_probe_ok, has_physical_connectors, hw_channels_ready;
    bool hw_teardown_unconfirmed, hw_quiescing, pci_removed;
    struct nv_rs_kms_memory *default_lut;
    struct nv_rs_kms_gpu_caps caps;
    void __iomem *disp_bar0;
    struct nv_rs_modeset_dma_buf core_pb, win_pb[NV_RS_KMS_MAX_HEADS];
    u32 core_put, win_put[NV_RS_KMS_MAX_HEADS];
    bool win_ready[NV_RS_KMS_MAX_HEADS], cursor_ready[NV_RS_KMS_MAX_HEADS];
    bool hw_win_owned[NV_RS_KMS_MAX_HEADS], hw_win_ilut_armed[NV_RS_KMS_MAX_HEADS];
    s8 hw_vblank_api_head[NV_RS_KMS_MAX_HEADS];
    u32 dsc_teardown_sink_mask, dsc_teardown_fec_mask, dsc_teardown_fec_ready_mask, dsc_disconnected_mask, vrr_power_off_retired_mask, dsc_pending_power_off_mask, dp_link_bad_mask;
    u64 dsc_teardown_gen;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
    u32 detached_heads_since_reclaim;
}};
struct nv_rs_kms_head_commit {{
    u32 head, enable, dpy_id, connector_type, sor_index, fb_width, fb_height, fb_pitch, fb_format, fb_offset;
    u64 fb_modifier, primary_dma_addr, hw_vblank_seq;
    u8 keep_power, vrr_capable, tearing, vrr_enabled, primary_submitted, cursor_submitted;
    u8 max_bpc, colorspace, hdr_changed, colorspace_changed;
    u16 vrr_min_hz;
    struct nv_rs_kms_mode_timings mode;
    struct nv_rs_kms_hdr_metadata hdr;
    struct nv_rs_kms_memory *primary_mem, *cursor_mem;
    s32 cursor_x, cursor_y;
    u32 cursor_w, cursor_h;
    u8 audio_eld[NV_RS_KMS_ELD_MAX_BYTES], audio_eld_len, audio_max_freq;
}};

static bool mock_make_room_ok = true;
static bool mock_idle_ok = true;
static bool mock_dp_prepare_ok = true;
static bool mock_link_train_ok = true;
static bool mock_hdmi_frl_ok = true;
static bool mock_link_train_dsc = false;
static bool mock_teardown_ok = true;
static int mock_power_off_rc = 0;
static int mock_validate_mode_rc = 0;
static u32 detach_kickoff_calls = 0, link_train_calls = 0, pwr_on_calls = 0, teardown_calls = 0;
static u32 pwr_off_dpy_log[16];
static u32 pwr_off_log_n = 0;
static int nv_rs_kms_lock;
static void mutex_lock(int *m) {{ (void)m; }}
static void mutex_unlock(int *m) {{ (void)m; }}

static int kms_validate_mode_locked(struct nv_rs_kms_device *dev, u32 dpy_id,
                                    u32 connector_type, u32 sor_index,
                                    const struct nv_rs_kms_mode_timings *mode,
                                    u32 fb_format) {{
    u64 pclk_hz;
    (void)dpy_id; (void)connector_type; (void)sor_index; (void)fb_format;
    if (!dev || !mode || mode->pixel_clock_khz == 0U ||
        mode->hdisplay == 0U || mode->vdisplay == 0U)
        return -EINVAL;
    pclk_hz = (u64)mode->pixel_clock_khz * 1000ULL;
    if (dev->caps.core_channel_class != 0U &&
        dev->caps.core_channel_class < 0xc97dU && pclk_hz > 0x7fffffffULL)
        return -EINVAL;
    return mock_validate_mode_rc;
}}

static __attribute__((unused)) bool nvdisp_fourcc_is_10bpc(u32 f) {{ return f == 10U; }}
static bool kms_head_commit_wants_10bpc(const struct nv_rs_kms_head_commit *c) {{ return nvdisp_fourcc_is_10bpc(c->fb_format); }}
static u32 kms_head_ctrl_or_val(const struct nv_rs_kms_device *d, const struct nv_rs_kms_mode_timings *m, u32 ct, u8 cs, bool b10) {{ (void)d;(void)m;(void)ct;(void)cs;(void)b10; return 1U; }}
static void kms_head_update_hdr_colorspace(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) {{ (void)d;(void)hs;(void)c; }}
static void kms_apply_head_color_and_hdr_gsp(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, bool f) {{ (void)d;(void)hs;(void)f; }}
static u32 nvdisp_fourcc_to_hw_fmt(u32 c, u32 f) {{ (void)c; (void)f; return 0xcfU; }}
static bool nvdisp_pb_make_room(void *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 n) {{
    (void)c; (void)pb; (void)put; (void)n; return mock_make_room_ok;
}}
static inline bool nvdisp_pb_has_room(void *c, u32 put, u32 n, bool *wrap) {{
    (void)c; (void)put; (void)n; if (wrap) *wrap = false; return mock_make_room_ok;
}}
static inline void nvdisp_pb_apply_wrap(void *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, bool wrap) {{
    (void)c; (void)pb; (void)put; (void)wrap;
}}
#define KMS_VRR_STEP_RM  (1U << 0)
#define KMS_VRR_STEP_AUX (1U << 1)
#define KMS_VRR_STEP_ALL (KMS_VRR_STEP_RM | KMS_VRR_STEP_AUX)
static bool kms_vrr_has_free_cleanup_slot(struct nv_rs_kms_device *d, u32 id) {{ (void)d; (void)id; return true; }}
static bool kms_vrr_has_cleanup_slots_for_commit(struct nv_rs_kms_device *d, u32 o, bool no, u32 i, bool ni) {{ (void)d; (void)o; (void)no; (void)i; (void)ni; return true; }}
static inline void kms_vrr_clear_elv_block_gsp(struct nv_rs_kms_device *d, u32 id) {{ (void)d; (void)id; }}
static inline u32 nv_rs_drm_vrr_display_rate_word(u32 e, u16 h) {{ (void)e; (void)h; return 0U; }}
static inline void kms_hw_push_vrr_core(struct nv_rs_kms_device *d, u32 hb, bool en, uint16_t hz) {{ (void)d; (void)hb; (void)en; (void)hz; }}
static inline bool kms_dp_set_sink_power_state_gsp(struct nv_rs_kms_device *d, u32 id, bool d0) {{
    (void)d;
    if (!d0) {{
        if (mock_power_off_rc != 0)
            return false;
        if (pwr_off_log_n < 16U)
            pwr_off_dpy_log[pwr_off_log_n++] = id;
    }}
    return true;
}}
static inline bool kms_dp_powerdown_link_gsp(struct nv_rs_kms_device *d, u32 id) {{ (void)d; (void)id; return true; }}
static inline u8 kms_vrr_teardown_rm_and_dp_steps(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, u8 w) {{ (void)d; (void)id; (void)p; (void)m; (void)w; return 0U; }}
static inline bool kms_vrr_record_pending_cleanup_steps(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, bool po, u32 h, u8 st) {{ (void)d; (void)id; (void)p; (void)m; (void)po; (void)h; (void)st; return true; }}
static inline bool kms_vrr_record_pending_cleanup(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, bool po, u32 h) {{ (void)d; (void)id; (void)p; (void)m; (void)po; (void)h; return true; }}
static inline void kms_vrr_clear_power_off_retired(struct nv_rs_kms_device *d, u32 id) {{ (void)d; (void)id; }}
static bool kms_vrr_record_pending_power_off(struct nv_rs_kms_device *d, u32 id, u32 h) {{ (void)d; (void)id; (void)h; return true; }}
static struct nv_rs_kms_vrr_cleanup *kms_vrr_find_pending_cleanup(struct nv_rs_kms_device *d, u32 id) {{ (void)d; (void)id; return NULL; }}
static bool kms_vrr_drain_slot(struct nv_rs_kms_device *d, struct nv_rs_kms_vrr_cleanup *s, bool a) {{ (void)d; (void)s; (void)a; return true; }}
static int kms_vrr_dpy_head_ownership(const struct nv_rs_kms_device *d, u32 id) {{ (void)d; (void)id; return 0; }}
static bool kms_vrr_drain_head_cleanups(struct nv_rs_kms_device *d, u32 h, u32 skip) {{ (void)d; (void)h; (void)skip; return true; }}
static int kms_vrr_drain_dpy_vrr_only(struct nv_rs_kms_device *d, u32 id) {{ (void)d; (void)id; return 0; }}
static int kms_vrr_setup_rm_and_dp(struct nv_rs_kms_device *d, u32 id, u32 p, bool dr, bool wa, const struct nv_rs_kms_mode_timings *m, const struct nv_rs_kms_mode_timings *pm, u16 hz, u16 phz, bool *rb) {{ (void)d; (void)id; (void)p; (void)dr; (void)wa; (void)m; (void)pm; (void)hz; (void)phz; if (rb) *rb = false; return 0; }}
static bool kms_head_lut_backed(const struct nv_rs_kms_head_state *hs) {{ (void)hs; return false; }}
static inline __attribute__((unused)) void kms_hw_push_olut_core(struct nv_rs_kms_device *d, u32 hb, const struct nv_rs_kms_head_state *hs) {{ (void)d; (void)hb; (void)hs; }}
static void kms_hw_push_win_color(struct nv_rs_kms_device *d, u32 h, const struct nv_rs_kms_head_state *hs) {{ (void)d; (void)h; (void)hs; }}
static void kms_vrr_cancel_pending_power_off(struct nv_rs_kms_device *d, u32 id) {{ (void)d; (void)id; }}
static void kms_vrr_retry_head_power_off_only(struct nv_rs_kms_device *d, u32 h, u32 skip) {{ (void)d; (void)h; (void)skip; }}
static int kms_hw_apply_vrr_transition(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, u32 hb, const struct nv_rs_kms_head_commit *c, bool wv, bool cc, bool *os, bool *ot) {{ (void)d; (void)hs; (void)hb; (void)c; (void)wv; (void)cc; (void)os; (void)ot; return 0; }}
static u32 mock_sor_proto = NVDISP_SOR_PROTO_DP_A;
static bool mock_sor_confirmed = true;
static u32 mock_assigned_sor = 0xffffffffU;
static u32 sor_ctrl_writes = 0U;
static u32 core_update_pushes = 0U;
static u32 win_kickoff_calls = 0U;
static u32 last_win_kickoff_put = 0U;
static u32 last_win_ctrl_val = 0xffffffffU;
static u32 last_win_ctrl_put = 0U;
static u32 last_win_update_val = 0xffffffffU;
static u32 last_win_update_put = 0U;
static u32 last_win_ctx_dma_val = 0xffffffffU;
static u32 last_win_ctx_dma_put = 0U;
static u32 last_win_offset_val = 0xffffffffU;
static u32 last_win_offset_put = 0U;
static u32 last_win_surf_hi_val = 0xffffffffU;
static u32 last_win_surf_hi_put = 0U;
static u32 last_win_surf_lo_val = 0xffffffffU;
static u32 last_win_surf_lo_put = 0U;
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 m, u32 d) {{
    bool is_win = (pb->cpu_va != NULL && *(u32 *)pb->cpu_va == 1U);
    *put += 8U;
    if (is_win) {{
        if (m == NVDISP_WIN_SET_CONTROL) {{
            last_win_ctrl_val = d;
            last_win_ctrl_put = *put;
        }} else if (m == NVDISP_WIN_UPDATE) {{
            last_win_update_val = d;
            last_win_update_put = *put;
        }} else if (m == NVDISP_WIN_SET_CTX_DMA_ISO0) {{
            last_win_ctx_dma_val = d;
            last_win_ctx_dma_put = *put;
        }} else if (m == NVDISP_WIN_SET_OFFSET_ISO0) {{
            last_win_offset_val = d;
            last_win_offset_put = *put;
        }} else if (m == NVDISP_WIN_SET_SURF_HI_ISO0) {{
            last_win_surf_hi_val = d;
            last_win_surf_hi_put = *put;
        }} else if (m == NVDISP_WIN_SET_SURF_LO_ISO0) {{
            last_win_surf_lo_val = d;
            last_win_surf_lo_put = *put;
        }}
    }} else {{
        if (m == NVDISP_CORE_UPDATE)
            core_update_pushes++;
        if (m >= NVDISP_CORE_SOR_SET_CTRL_BASE && m < NVDISP_CORE_SOR_SET_CTRL_BASE + 4U * 0x20U) {{
            (void)d;
            sor_ctrl_writes++;
        }}
    }}
}}
static void nvdisp_pb_kickoff(void *c, u32 put) {{
    if (c != NULL && *(const u8 *)c == 0x57U) {{
        win_kickoff_calls++;
        last_win_kickoff_put = put;
    }} else {{
        detach_kickoff_calls++;
    }}
}}
static bool nvdisp_pb_wait_idle(void *c, u32 put) {{ (void)c; (void)put; return mock_idle_ok; }}
static u32 kms_assign_sor_mode_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 fb, bool w2h, u32 excl, u32 *os2, bool *out_confirmed) {{
    (void)d; (void)dpy; (void)w2h; (void)excl;
    if (os2)
        *os2 = 0xffU;
    if (out_confirmed)
        *out_confirmed = mock_sor_confirmed;
    return (mock_sor_confirmed && mock_assigned_sor != 0xffffffffU) ? mock_assigned_sor : fb;
}}
static u32 kms_query_or_protocol_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 ct, u64 hz) {{
    (void)d; (void)dpy; (void)ct; (void)hz; return mock_sor_proto;
}}
static void kms_enable_hdmi_gsp(struct nv_rs_kms_device *d, u32 dpy, bool on) {{ (void)d; (void)dpy; (void)on; }}
static bool kms_train_hdmi_frl_gsp(struct nv_rs_kms_device *d, u32 dpy, u64 hz) {{ (void)d; (void)dpy; (void)hz; return mock_hdmi_frl_ok; }}
static inline __attribute__((unused)) void kms_hw_push_dsc_core(struct nv_rs_kms_device *d, u32 hbase, const struct nv_rs_dp_dsc_plan *p) {{ (void)d; (void)hbase; (void)p; }}
static inline __attribute__((unused)) void kms_hw_push_cursor_core(struct nv_rs_kms_device *d, u32 hbase, const struct nv_rs_kms_head_commit *c) {{ (void)d; (void)hbase; (void)c; }}
static bool kms_hw_cursor_imm_move(struct nv_rs_kms_device *d, u32 head, s32 x, s32 y, bool rel) {{ (void)d; (void)head; (void)x; (void)y; (void)rel; return true; }}
static int kms_hw_disable_head(struct nv_rs_kms_device *d, u32 h, u32 hb, void *cc, void *wc) {{ (void)d; (void)h; (void)hb; (void)cc; (void)wc; return 0; }}
static bool kms_uses_fp16_pipe(const struct nv_rs_kms_device *d) {{ (void)d; return false; }}
static bool kms_hw_disarm_crc_sync(struct nv_rs_kms_device *d, u32 h, u32 hb, void *cc) {{ (void)d; (void)h; (void)hb; (void)cc; return true; }}
static bool kms_hw_attach_window_owner(struct nv_rs_kms_device *d, u32 h, void *cc) {{ (void)d; (void)h; (void)cc; return true; }}
{core_upd_fn}
{win_upd_fn}
static void kms_record_cur_latch_locked(const struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) {{ (void)d; (void)hs; (void)c; }}
static bool nvdisp_fourcc_is_fp16(u32 f) {{ (void)f; return false; }}
{present_ctrl_fn}
static void kms_audio_disable_head(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, bool pre_modeset) {{ (void)d; (void)hs; (void)pre_modeset; }}
static void kms_audio_enable_head(struct nv_rs_kms_device *d, u32 head, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) {{ (void)d; (void)head; (void)hs; (void)c; }}
static void kms_audio_sync_live_head(struct nv_rs_kms_device *d, u32 head, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) {{ (void)d; (void)head; (void)hs; (void)c; }}
static int kms_set_monitor_power_gsp(struct nv_rs_kms_device *d, u32 dpy, bool on) {{
    (void)d;
    if (on) {{
        pwr_on_calls++;
    }} else {{
        if (mock_power_off_rc != 0)
            return mock_power_off_rc;
        if (pwr_off_log_n < 16U)
            pwr_off_dpy_log[pwr_off_log_n++] = dpy;
    }}
    return 0;
}}
static inline bool kms_monitor_power_off_settled(int rc) {{
    return rc == 0 || rc == -EOPNOTSUPP || rc == -EINVAL;
}}
static bool kms_dp_teardown_dsc_gsp(struct nv_rs_kms_device *dev, u32 dpy_id) {{
    teardown_calls++;
    if (!mock_teardown_ok &&
        ((dev->dsc_teardown_sink_mask | dev->dsc_teardown_fec_mask) & dpy_id) != 0U)
        return false;
    dev->dsc_teardown_sink_mask &= ~dpy_id;
    dev->dsc_teardown_fec_mask &= ~dpy_id;
    dev->dsc_teardown_fec_ready_mask &= ~dpy_id;
    return true;
}}
static bool kms_dp_prepare_link_gsp(struct nv_rs_kms_device *dev, u32 dpy_id, u32 sor,
                                    const struct nv_rs_kms_mode_timings *m, u64 pclk_hz,
                                    bool is_10bpc, bool two_head_one_or,
                                    struct nv_rs_dp_link_prep *prep,
                                    struct nv_rs_dp_dsc_plan *out_plan) {{
    (void)dev; (void)dpy_id; (void)sor; (void)m; (void)pclk_hz; (void)is_10bpc; (void)two_head_one_or;
    if (prep)
        memset(prep, 0, sizeof(*prep));
    if (out_plan)
        memset(out_plan, 0, sizeof(*out_plan));
    return mock_dp_prepare_ok;
}}
static bool kms_train_dp_link_prepared_gsp(struct nv_rs_kms_device *dev, u32 dpy_id, u32 sor, u32 head,
                                           u32 proto, const struct nv_rs_kms_mode_timings *m, u64 pclk_hz,
                                           bool is_10bpc, bool prev_dsc, bool two_head_one_or,
                                           const struct nv_rs_dp_link_prep *prep,
                                           struct nv_rs_dp_dsc_plan *out_plan) {{
    (void)sor; (void)head; (void)proto; (void)m; (void)pclk_hz; (void)is_10bpc; (void)prev_dsc; (void)two_head_one_or; (void)prep;
    link_train_calls++;
    memset(out_plan, 0, sizeof(*out_plan));
    if (!mock_link_train_ok)
        return false;
    if (mock_link_train_dsc) {{
        out_plan->dsc_enabled = 1U;
        dev->dsc_teardown_sink_mask |= dpy_id;
    }} else {{
        dev->dsc_teardown_sink_mask &= ~dpy_id;
    }}
    return true;
}}

{mark_fn}
{pending_fn}
{cancel_pwr_fn}
{needs_quiesce_fn}
{c9_plus_fn}
{cursor_disabled_fn.replace("static u32 nvdisp_cursor_ctrl_disabled(", "static inline __attribute__((unused)) u32 nvdisp_cursor_ctrl_disabled(")}
{iso0_fn}
{poll_armed_fn}
{blank_win_fn}
{rem_sor_fn}
{has_olut_fn}
{detach_hw_fn}
{detach_sors_fn}
{wait_detach_fn}
{detach_head_core(source)}
{drain_fn}
{rollback_fn}
{quiesce_one_fn}
{quiesce_enable_fn}
{sor_claimant_fn}
{quiesce_sor_fn}
{hw_vblank_seq_fn}
{vblank_tramp_fn}
{h2_fn}
{disable_commit_fn}
{commit_fn}
static int run_hw_commit(struct nv_rs_kms_device *dev, struct nv_rs_kms_head_commit *c) {{
    void __iomem *wait_win_ctrl = NULL;
    u32 wait_win_put = 0;
    int rc = kms_hw_commit_head(dev, c, NULL, NULL, NULL, &wait_win_ctrl, &wait_win_put);
    if (rc == 0 && wait_win_ctrl && !nvdisp_pb_wait_idle(wait_win_ctrl, wait_win_put))
        return -ETIMEDOUT;
    return rc;
}}
#define kms_hw_commit_head(d, c) run_hw_commit((d), (c))

int main(void) {{
    struct nv_rs_kms_device dev;
    u8 bar0[0x70000];
    u32 pb = 0;
    u32 win_tag = 1U;
    struct nv_rs_kms_head_commit c;

    memset(&dev, 0, sizeof(dev));
    memset(bar0, 0, sizeof(bar0));
    dev.rm_disp_ready = true;
    dev.connector_probe_ok = true;
    dev.has_physical_connectors = true;
    dev.hw_channels_ready = true;
    dev.num_heads = 4U;
    dev.caps.core_channel_class = 0xc77dU;
    dev.caps.window_channel_class = 0xc67eU;
    dev.caps.max_sors = 4U;
    dev.disp_bar0 = bar0;
    dev.core_pb.cpu_va = &pb;

    /* 1. C21bw: Live C77D DSC head rejects 2,147,484 kHz with -EINVAL BEFORE detaching
     * active head or calling link training; 2,147,483 kHz passes cleanly! */
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    memset(&c, 0, sizeof(c));
    c.head = 0U; c.enable = 1U; c.dpy_id = 0x2000U; c.connector_type = NV_RS_KMS_CONN_DP;
    c.mode.pixel_clock_khz = 2147484U; c.mode.hdisplay = 3840U; c.mode.htotal = 4000U;
    c.mode.vdisplay = 2160U; c.mode.vtotal = 2222U;
    assert(kms_hw_commit_head(&dev, &c) == -EINVAL);
    assert(dev.heads[0].hw_active && dev.heads[0].hw_dsc_enabled && dev.heads[0].hw_dpy_id == 0x2000U);
    assert(detach_kickoff_calls == 0U && link_train_calls == 0U);
    assert(pwr_on_calls == 0U && pwr_off_log_n == 0U);

    c.mode.pixel_clock_khz = 2147483U;
    mock_link_train_dsc = true;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(dev.heads[0].hw_active && dev.heads[0].hw_dsc_enabled && link_train_calls == 1U);

    /* 2. C21bn: Core pushbuffer reservation failure (-EBUSY) MUST NOT power on monitor! */
    memset(&dev.heads[1], 0, sizeof(dev.heads[1]));
    u32 pwr_on_before = pwr_on_calls;
    mock_make_room_ok = false;
    c.head = 1U; c.dpy_id = 0x0800U; c.mode.pixel_clock_khz = 148500U;
    mock_link_train_dsc = false;
    assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
    assert(pwr_on_calls == pwr_on_before);
    mock_make_room_ok = true;

    /* 3. C21b0: Rebind from inactive Head 0 (holding pending cleanup on 0x2000 and 0x4000) to Head 1:
     * failed link training preserves Head 0's cleanup ownership; successful rebind retires ONLY 0x2000! */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    memset(&dev.heads[1], 0, sizeof(dev.heads[1]));
    dev.heads[0].hw_dpy_id = 0x2000U;
    dev.heads[0].hw_disable_cleanup_pending = true;
    dev.heads[0].hw_pending_cleanup_dpy_mask = 0x2000U | 0x4000U;
    dev.dsc_teardown_sink_mask = 0x2000U | 0x4000U;
    mock_link_train_ok = false;
    mock_teardown_ok = false;
    c.head = 1U; c.enable = 1U; c.dpy_id = 0x2000U;
    assert(kms_hw_commit_head(&dev, &c) == -EIO);
    assert(dev.heads[0].hw_dpy_id == 0x2000U && dev.heads[0].hw_disable_cleanup_pending);
    assert(dev.heads[0].hw_pending_cleanup_dpy_mask == (0x2000U | 0x4000U));

    mock_link_train_ok = true;
    mock_teardown_ok = true;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(dev.heads[0].hw_dpy_id == 0U && !dev.heads[0].hw_disable_cleanup_pending);
    assert(dev.heads[0].hw_pending_cleanup_dpy_mask == 0x4000U); /* ONLY handed-off 0x2000 retired! */

    /* 4. Arch Minor: Active Head 0 on B (0x0800) holding stale retry bit for A (0x2000);
     * Head 1 starts DSC on A (0x2000) -> clears Head 0's retry bit A WITHOUT detaching B,
     * and disabling Head 0 NEVER tears down Head 1's live DSC on A! */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    memset(&dev.heads[1], 0, sizeof(dev.heads[1]));
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = 0x0800U;
    dev.heads[0].hw_pending_cleanup_dpy_mask = 0x2000U;
    dev.dsc_teardown_sink_mask = 0x2000U;
    mock_link_train_ok = true;
    mock_link_train_dsc = true;
    c.head = 1U; c.enable = 1U; c.dpy_id = 0x2000U;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(dev.heads[0].hw_active && dev.heads[0].hw_dpy_id == 0x0800U);
    assert(dev.heads[0].hw_pending_cleanup_dpy_mask == 0U);
    assert(dev.heads[1].hw_active && dev.heads[1].hw_dsc_enabled && dev.heads[1].hw_dpy_id == 0x2000U);

    /* Even if a stale bit were present on Head 0, disabling Head 0 skips tearing down Head 1's live A! */
    dev.heads[0].hw_pending_cleanup_dpy_mask = 0x2000U;
    u32 td_before = teardown_calls;
    c.head = 0U; c.enable = 0U;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(teardown_calls == td_before && (dev.dsc_teardown_sink_mask & 0x2000U) != 0U);
    assert(dev.heads[0].hw_pending_cleanup_dpy_mask == 0U);

    /* 5. Minor C3Z5e: Preserve display A's power-off across head reassignment to B! */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    memset(&dev.heads[1], 0, sizeof(dev.heads[1]));
    dev.dsc_teardown_sink_mask = 0x2000U;
    dev.dsc_pending_power_off_mask = 0U;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    pwr_off_log_n = 0U;
    mock_teardown_ok = false;
    c.head = 0U; c.enable = 0U;
    assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
    assert(dev.dsc_pending_power_off_mask == 0x2000U && pwr_off_log_n == 0U);

    /* 5a. Reassign Head 0 to B (0x0800) while A's DSC cleanup STILL fails:
     * B MUST NOT block on A's AUX retries, and A keeps both cleanup + power-off obligation! */
    mock_link_train_ok = true;
    mock_link_train_dsc = false;
    c.head = 0U; c.enable = 1U; c.dpy_id = 0x0800U; c.mode.pixel_clock_khz = 148500U;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(dev.heads[0].hw_active && dev.heads[0].hw_dpy_id == 0x0800U);
    assert((dev.heads[0].hw_pending_cleanup_dpy_mask & 0x2000U) != 0U);
    assert((dev.dsc_pending_power_off_mask & 0x2000U) != 0U && pwr_off_log_n == 0U);

    /* 5b. Disabling B once A's cleanup succeeds powers off BOTH B and A! */
    mock_teardown_ok = true;
    c.head = 0U; c.enable = 0U;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(dev.dsc_pending_power_off_mask == 0U && dev.heads[0].hw_pending_cleanup_dpy_mask == 0U);
    assert(pwr_off_log_n == 2U && pwr_off_dpy_log[0] == 0x0800U && pwr_off_dpy_log[1] == 0x2000U);

    /* 5c. If A's cleanup succeeds immediately when Head 0 is reassigned to B, A powers off immediately! */
    pwr_off_log_n = 0U;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    dev.dsc_teardown_sink_mask = 0x2000U;
    mock_teardown_ok = false;
    c.head = 0U; c.enable = 0U;
    assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
    mock_teardown_ok = true;
    c.head = 0U; c.enable = 1U; c.dpy_id = 0x0800U;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(dev.dsc_pending_power_off_mask == 0U);
    assert(pwr_off_log_n == 1U && pwr_off_dpy_log[0] == 0x2000U);

    /* 5d. Re-enabling A cancels A's pending power-off ONLY after A's enable succeeds! */
    pwr_off_log_n = 0U;
    dev.heads[0].hw_active = false;
    dev.heads[0].hw_dpy_id = 0x2000U;
    dev.heads[0].hw_disable_cleanup_pending = true;
    dev.dsc_pending_power_off_mask = 0x2000U;
    mock_link_train_ok = false;
    c.head = 0U; c.enable = 1U; c.dpy_id = 0x2000U;
    assert(kms_hw_commit_head(&dev, &c) == -EIO);
    assert((dev.dsc_pending_power_off_mask & 0x2000U) != 0U); /* Failed enable preserves obligation */
    mock_link_train_ok = true;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(dev.dsc_pending_power_off_mask == 0U && pwr_off_log_n == 0U);

    /* 6. Minor C4IM9: Failed kms_set_monitor_power_gsp(false) on disable preserves
     * dsc_pending_power_off_mask + hw_pending_cleanup_dpy_mask, returns -EBUSY, clears
     * hw_active/hw_dpy_id so retry skips Core detach, and does NOT block unrelated B enable! */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    dev.dsc_teardown_sink_mask = 0U;
    dev.dsc_pending_power_off_mask = 0U;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    pwr_off_log_n = 0U;
    mock_power_off_rc = -EIO;
    u32 ko_before = detach_kickoff_calls;
    c.head = 0U; c.enable = 0U;
    assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
    assert(detach_kickoff_calls == ko_before + 1U);
    assert(!dev.heads[0].hw_active && dev.heads[0].hw_dpy_id == 0U);
    assert(dev.dsc_pending_power_off_mask == 0x2000U &&
           dev.heads[0].hw_pending_cleanup_dpy_mask == 0x2000U);

    /* Retry disable while power-off still fails: skips Core detach and stays retryable! */
    assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
    assert(detach_kickoff_calls == ko_before + 1U);
    assert(dev.dsc_pending_power_off_mask == 0x2000U &&
           dev.heads[0].hw_pending_cleanup_dpy_mask == 0x2000U);

    /* Unrelated Display B (0x0800, HDMI) enable succeeds even while A's power-off is failing! */
    mock_link_train_ok = true;
    mock_link_train_dsc = false;
    mock_sor_proto = 1U; /* SINGLE_TMDS_A */
    c.head = 0U; c.enable = 1U; c.dpy_id = 0x0800U; c.connector_type = NV_RS_KMS_CONN_HDMI;
    c.mode.pixel_clock_khz = 148500U;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(dev.heads[0].hw_active && dev.heads[0].hw_dpy_id == 0x0800U);
    assert(dev.dsc_pending_power_off_mask == 0x2000U &&
           dev.heads[0].hw_pending_cleanup_dpy_mask == 0x2000U);

    /* Once power-off recovers, disabling B powers off BOTH B and retained A! */
    mock_power_off_rc = 0;
    c.head = 0U; c.enable = 0U;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(dev.dsc_pending_power_off_mask == 0U && dev.heads[0].hw_pending_cleanup_dpy_mask == 0U);
    assert(pwr_off_log_n == 2U && pwr_off_dpy_log[0] == 0x0800U && pwr_off_dpy_log[1] == 0x2000U);

    /* 6b. TU106 C57D/DP++ TMDS regression: deterministic RM monitor-power rejections
     * (-EOPNOTSUPP / -EINVAL) settle cleanly on Try 0 without arming pending masks or -EBUSY! */
    for (int rej_i = 0; rej_i < 2; rej_i++) {{
        memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
        dev.dsc_teardown_sink_mask = 0U;
        dev.dsc_pending_power_off_mask = 0U;
        dev.heads[0].hw_active = true;
        dev.heads[0].hw_dpy_id = 0x1000U;
        dev.heads[0].hw_sor_proto = 1U; /* SINGLE_TMDS_A (passive DP++ -> HDMI) */
        mock_power_off_rc = (rej_i == 0) ? -EOPNOTSUPP : -EINVAL;
        c.head = 0U; c.enable = 0U;
        assert(kms_hw_commit_head(&dev, &c) == 0);
        assert(!dev.heads[0].hw_active && dev.heads[0].hw_dpy_id == 0U);
        assert(dev.dsc_pending_power_off_mask == 0U &&
               dev.heads[0].hw_pending_cleanup_dpy_mask == 0U);
    }}
    mock_power_off_rc = 0;
    mock_sor_proto = NVDISP_SOR_PROTO_DP_A;
    c.connector_type = NV_RS_KMS_CONN_DP;

    /* 7. Major C4IM5: kms_validate_mode_locked rejecting unavailable DSC aborts
     * kms_hw_commit_head BEFORE quiescing/detaching an active head! */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    ko_before = detach_kickoff_calls;
    u32 lt_before = link_train_calls;
    mock_validate_mode_rc = -EINVAL;
    c.head = 0U; c.enable = 1U; c.dpy_id = 0x2000U; c.mode.pixel_clock_khz = 1188000U;
    assert(kms_hw_commit_head(&dev, &c) == -EINVAL);
    assert(detach_kickoff_calls == ko_before && link_train_calls == lt_before);
    assert(dev.heads[0].hw_active && dev.heads[0].hw_dsc_enabled && dev.heads[0].hw_dpy_id == 0x2000U);
    mock_validate_mode_rc = 0;

    /* 8. Arch Minor: Authorized DPMS ON cancels A's pending power-off while keeping DSC cleanup
     * pending; subsequent reassignment of Head 0 to B (OR cleanup-only disable retry on Head 0)
     * tears down A's DSC WITHOUT recreating the canceled OFF! */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    dev.dsc_teardown_sink_mask = 0x2000U;
    dev.dsc_pending_power_off_mask = 0U;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    pwr_off_log_n = 0U;
    mock_teardown_ok = false;
    c.head = 0U; c.enable = 0U;
    assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
    assert(dev.heads[0].hw_disable_cleanup_pending && dev.dsc_pending_power_off_mask == 0x2000U);
    kms_dp_cancel_pending_power_off_locked(&dev, 0x2000U);
    assert(dev.dsc_pending_power_off_mask == 0U && dev.dsc_teardown_sink_mask == 0x2000U);
    mock_teardown_ok = true;
    mock_link_train_ok = true;
    mock_link_train_dsc = false;
    c.head = 0U; c.enable = 1U; c.dpy_id = 0x0800U; c.mode.pixel_clock_khz = 148500U;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(dev.dsc_teardown_sink_mask == 0U && dev.dsc_pending_power_off_mask == 0U && pwr_off_log_n == 0U);

    /* Same for cleanup-only disable retry after DPMS ON canceled power-off, including
     * one failed cleanup-only retry before recovery (Minor C6jaH)! */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    dev.dsc_teardown_sink_mask = 0x2000U;
    dev.dsc_pending_power_off_mask = 0U;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    pwr_off_log_n = 0U;
    mock_teardown_ok = false;
    c.head = 0U; c.enable = 0U;
    assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
    kms_dp_cancel_pending_power_off_locked(&dev, 0x2000U);
    assert(dev.dsc_pending_power_off_mask == 0U);
    /* Failed cleanup-only retry MUST NOT re-arm dsc_pending_power_off_mask! */
    assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
    assert(dev.dsc_pending_power_off_mask == 0U && dev.dsc_teardown_sink_mask == 0x2000U);
    mock_teardown_ok = true;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(dev.dsc_teardown_sink_mask == 0U && dev.dsc_pending_power_off_mask == 0U && pwr_off_log_n == 0U);

    /* 9. Minor C6_ug: Confirmed disconnect BEFORE first disable suppresses arming OFF even
     * when source FEC teardown fails; after A reconnects, enabling B finishes A's FEC cleanup
     * WITHOUT sending a stale OFF to A! Immediate OFF on a disconnected display is also suppressed. */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    dev.dsc_teardown_sink_mask = 0U;
    dev.dsc_teardown_fec_mask = 0x2000U;
    dev.dsc_teardown_fec_ready_mask = 0U;
    dev.dsc_disconnected_mask = 0x2000U;
    dev.dsc_pending_power_off_mask = 0U;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_dpy_id = 0x2000U;
    pwr_off_log_n = 0U;
    mock_teardown_ok = false;
    c.head = 0U; c.enable = 0U;
    assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
    assert(dev.dsc_pending_power_off_mask == 0U && dev.dsc_teardown_fec_mask == 0x2000U);
    /* A reconnects -> dsc_disconnected_mask clears; enabling B finishes FEC cleanup with 0 OFFs! */
    dev.dsc_disconnected_mask = 0U;
    mock_teardown_ok = true;
    mock_link_train_ok = true;
    mock_link_train_dsc = false;
    c.head = 0U; c.enable = 1U; c.dpy_id = 0x0800U; c.mode.pixel_clock_khz = 148500U;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(dev.dsc_teardown_fec_mask == 0U && dev.dsc_pending_power_off_mask == 0U && pwr_off_log_n == 0U);

    /* Immediate OFF path on already-disconnected display also suppresses power-off! */
    dev.dsc_disconnected_mask = 0x0800U;
    c.head = 0U; c.enable = 0U;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(pwr_off_log_n == 0U && dev.dsc_pending_power_off_mask == 0U);
    dev.dsc_disconnected_mask = 0U;
    /* 10. Major PRRT_kwDOV-kH5s7DTSYN: Failed replacement modeset clears hw_active so next
     * enable forces modeset; non-DP (HDMI FRL) preserves hw_scanout_armed so subsequent
     * disable/quiesce still blanks Window + detaches SOR, while DP pre-detaches via
     * isHeadShutDownNeeded before link training; failed first enable keeps hw_scanout_armed == false. */
    memset(&dev.heads[0], 0, sizeof(dev.heads[0]));
    dev.dsc_teardown_sink_mask = 0U;
    dev.dsc_teardown_fec_mask = 0U;
    dev.dsc_teardown_fec_ready_mask = 0U;
    dev.dsc_disconnected_mask = 0U;
    dev.dsc_pending_power_off_mask = 0U;
    mock_power_off_rc = 0;
    mock_teardown_ok = true;
    mock_link_train_ok = false;
    mock_link_train_dsc = false;
    mock_hdmi_frl_ok = false;
    mock_sor_proto = NVDISP_SOR_PROTO_HDMI_FRL;
    c.head = 0U; c.enable = 1U; c.dpy_id = 0x2000U; c.connector_type = NV_RS_KMS_CONN_HDMI;
    c.fb_format = 8U; c.mode.pixel_clock_khz = 148500U;
    assert(kms_hw_commit_head(&dev, &c) == -EIO);
    assert(!dev.heads[0].hw_active && !dev.heads[0].hw_scanout_armed);
    assert(!kms_head_needs_quiesce(&dev.heads[0]));

    mock_hdmi_frl_ok = true;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(dev.heads[0].hw_active && dev.heads[0].hw_scanout_armed);
    /* HDMI FRL RGB8 -> RGB10 replacement fails training: hw_active cleared, hw_scanout_armed kept! */
    mock_hdmi_frl_ok = false;
    c.fb_format = 10U;
    assert(kms_hw_commit_head(&dev, &c) == -EIO);
    assert(!dev.heads[0].hw_active && dev.heads[0].hw_scanout_armed);
    assert(kms_head_needs_quiesce(&dev.heads[0]));
    /* Subsequent disable detaches and clears hw_scanout_armed cleanly. */
    ko_before = detach_kickoff_calls;
    c.enable = 0U;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(detach_kickoff_calls > ko_before);
    assert(!dev.heads[0].hw_active && !dev.heads[0].hw_scanout_armed && !dev.heads[0].hw_sor_claimed);

    /* DP replacement (Run 92 isHeadShutDownNeeded) pre-detaches BEFORE link training fails! */
    mock_hdmi_frl_ok = true;
    mock_sor_proto = NVDISP_SOR_PROTO_DP_A;
    mock_link_train_ok = true;
    c.head = 0U; c.enable = 1U; c.dpy_id = 0x2000U; c.connector_type = NV_RS_KMS_CONN_DP;
    c.fb_format = 8U;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(dev.heads[0].hw_active && dev.heads[0].hw_scanout_armed);
    ko_before = detach_kickoff_calls;
    mock_link_train_ok = false;
    c.fb_format = 10U;
    assert(kms_hw_commit_head(&dev, &c) == -EIO);
    assert(detach_kickoff_calls > ko_before);
    assert(!dev.heads[0].hw_active && !dev.heads[0].hw_scanout_armed && !dev.heads[0].hw_sor_claimed);
    mock_link_train_ok = true;

    /* 11. SOR reuse / late detach safety:
     * (a) Outgoing head 0 with hw_detach_pending on SOR 2 blocks head 1 enabling a different dpy
     *     on SOR 2 with -EBUSY before link training when quiesce fails, and quiesces cleanly once idle.
     * (b) If head 1 takes over SOR 2 with a different protocol (DP_A over head 0's TMDS_A),
     *     head 0's hw_sor_claimed is cleared so a subsequent detach of head 0 never rewrites SOR 2. */
    memset(dev.heads, 0, sizeof(dev.heads));
    mock_idle_ok = true;
    mock_link_train_ok = true;
    mock_sor_proto = 1U; /* SINGLE_TMDS_A */
    c.head = 0U; c.enable = 1U; c.dpy_id = 0x1000U; c.connector_type = NV_RS_KMS_CONN_HDMI;
    c.sor_index = 2U; c.fb_format = 8U; c.mode.pixel_clock_khz = 148500U;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(dev.heads[0].hw_sor == 2U && dev.heads[0].hw_sor_proto == 1U && dev.heads[0].hw_sor_claimed);
    /* Disable head 0 times out -> hw_detach_pending=true, still claiming SOR 2. */
    mock_idle_ok = false;
    c.enable = 0U;
    assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
    assert(dev.heads[0].hw_detach_pending && dev.heads[0].hw_sor_claimed);
    /* Head 1 tries to enable different dpy on SOR 2 with DP_A while head 0 still wedged -> -EBUSY before LT! */
    lt_before = link_train_calls;
    mock_sor_proto = NVDISP_SOR_PROTO_DP_A;
    c.head = 1U; c.enable = 1U; c.dpy_id = 0x2000U; c.connector_type = NV_RS_KMS_CONN_DP; c.sor_index = 2U;
    assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
    assert(link_train_calls == lt_before);
    /* Once idle recovers, head 1 quiesces head 0 and claims SOR 2 with DP_A cleanly. */
    mock_idle_ok = true;
    assert(kms_hw_commit_head(&dev, &c) == 0);
    assert(!dev.heads[0].hw_sor_claimed && !dev.heads[0].hw_detach_pending);
    assert(dev.heads[1].hw_sor == 2U && dev.heads[1].hw_sor_proto == NVDISP_SOR_PROTO_DP_A && dev.heads[1].hw_sor_claimed);
    /* Direct SOR collision & confirmed takeover safety:
     * (1) Fallback SOR collision (unconfirmed RM assignment) rejects with -EBUSY before detaching.
     * (2) Confirmed SOR takeover of a STILL-ACTIVE (!hw_detach_pending) head 0 MUST reject with
     *     -EBUSY BEFORE detaching head 0 or calling link training (so a failed enable of B can
     *     NEVER leave still-requested A detached)!
     * (3) Once head 0's disable is requested (even if it fails with -EBUSY -> hw_detach_pending),
     *     failed DP prepare returns -EIO with 0 detaches, and once prepare + idle succeed, head 1
     *     quiesces head 0 (clearing hw_active, hw_scanout_armed, hw_sor_claimed) so head 0 cannot
     *     fast-flip on SOR 2 and late disable of head 0 emits ZERO SOR_SET_CTRL writes! */
    {{
        struct nv_rs_kms_memory fb_mem;

        memset(&fb_mem, 0, sizeof(fb_mem));
        fb_mem.rm_ctxdma_handle = 0xfeed0001U;
        dev.win_pb[0].cpu_va = &win_tag;
        dev.win_ready[0] = true;
        bar0[0x10000U] = 0x57U; /* Mark head 0 win_ctrl for win_kickoff_calls */
        memset(dev.heads, 0, sizeof(dev.heads));
        mock_idle_ok = true;
        mock_link_train_ok = true;
        mock_sor_confirmed = true;
        mock_assigned_sor = 0xffffffffU;
        mock_sor_proto = 1U; /* SINGLE_TMDS_A */
        c.head = 0U; c.enable = 1U; c.dpy_id = 0x1000U; c.connector_type = NV_RS_KMS_CONN_HDMI;
        c.sor_index = 2U; c.fb_format = 8U; c.mode.pixel_clock_khz = 148500U;
        c.primary_mem = &fb_mem; c.fb_width = 1920U; c.fb_height = 1080U; c.fb_pitch = 7680U;
        u32 ko_before_sync = win_kickoff_calls;
        u32 put_before_sync = dev.win_put[0];
        c.tearing = 0U;
        assert(kms_hw_commit_head(&dev, &c) == 0);
        assert(dev.heads[0].hw_active && dev.heads[0].hw_sor_claimed && dev.heads[0].hw_sor == 2U);
        /* Verify C57E+ tearing bit belongs in SET_PRESENT_CONTROL (0x308) bits 6:4,
         * while UPDATE.RELEASE_ELV (0x200 bit 0) stays 0x1U independent of tearing, AND
         * verify both sync and tearing flips actually submit the Window kickoff covering both packets! */
        assert(win_kickoff_calls == ko_before_sync + 1U);
        assert(last_win_ctrl_val == NVDISP_WIN_PRESENT_CTRL_NON_TEARING && last_win_update_val == 0x1U);
        assert(last_win_ctrl_put > put_before_sync &&
               last_win_update_put > last_win_ctrl_put &&
               last_win_kickoff_put == dev.win_put[0] &&
               last_win_kickoff_put >= last_win_update_put);
        {{
            u32 ko_before_tear = win_kickoff_calls;
            u32 put_before_tear = dev.win_put[0];

            c.tearing = 1U;
            assert(kms_hw_commit_head(&dev, &c) == 0);
            assert(win_kickoff_calls == ko_before_tear + 1U);
            assert(last_win_ctrl_val == NVDISP_WIN_PRESENT_CTRL_IMMEDIATE &&
                   last_win_update_val == 0x1U);
            assert(last_win_ctrl_put > put_before_tear &&
                   last_win_update_put > last_win_ctrl_put &&
                   last_win_kickoff_put == dev.win_put[0] &&
                   last_win_kickoff_put >= last_win_update_put);
        }}
        c.tearing = 0U;

        /* 12. Fallback SOR collision (unconfirmed RM assignment) MUST reject with -EBUSY
         * BEFORE detaching a live claimant (DSC or uncompressed) on that SOR! */
        dev.heads[0].hw_dsc_enabled = true;
        u32 ko_snap = detach_kickoff_calls;
        u32 win_snap = win_kickoff_calls;
        u32 lt_snap = link_train_calls;
        mock_sor_confirmed = false;
        c.head = 1U; c.enable = 1U; c.dpy_id = 0x2000U; c.connector_type = NV_RS_KMS_CONN_DP;
        c.sor_index = 2U; c.primary_mem = NULL; c.fb_width = 0U; c.fb_height = 0U;
        assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
        assert(detach_kickoff_calls == ko_snap && win_kickoff_calls == win_snap &&
               link_train_calls == lt_snap);
        assert(dev.heads[0].hw_active && dev.heads[0].hw_sor_claimed &&
               dev.heads[0].hw_dsc_enabled && !dev.heads[0].hw_detach_pending);

        /* 12a (Round-4 Finding 4, PRRT_kwDOV-kH5s7DiqsR): Confirmed SOR takeover against a
         * STILL-ACTIVE (!hw_detach_pending) head 0 MUST reject with -EBUSY BEFORE detaching
         * head 0, blanking its Window, or attempting DP link training! */
        dev.heads[0].hw_dsc_enabled = false;
        ko_snap = detach_kickoff_calls;
        win_snap = win_kickoff_calls;
        lt_snap = link_train_calls;
        mock_sor_confirmed = true;
        mock_sor_proto = NVDISP_SOR_PROTO_DP_A;
        mock_dp_prepare_ok = true;
        mock_link_train_ok = false;
        assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
        assert(detach_kickoff_calls == ko_snap && win_kickoff_calls == win_snap &&
               link_train_calls == lt_snap);
        assert(dev.heads[0].hw_active && dev.heads[0].hw_scanout_armed &&
               dev.heads[0].hw_sor_claimed && dev.heads[0].hw_sor == 2U);
        mock_link_train_ok = true;

        /* 12b. Once head 0's disable was requested (failed with -EBUSY -> hw_detach_pending),
         * confirmed SOR takeover where DP pre-training capability read fails MUST return -EIO
         * BEFORE quiescing head 0! */
        mock_idle_ok = false;
        c.head = 0U; c.enable = 0U;
        assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
        assert(dev.heads[0].hw_detach_pending && dev.heads[0].hw_sor_claimed);
        mock_idle_ok = true;

        ko_snap = detach_kickoff_calls;
        win_snap = win_kickoff_calls;
        lt_snap = link_train_calls;
        c.head = 1U; c.enable = 1U; c.dpy_id = 0x2000U; c.connector_type = NV_RS_KMS_CONN_DP;
        c.sor_index = 2U; c.primary_mem = NULL; c.fb_width = 0U; c.fb_height = 0U;
        mock_dp_prepare_ok = false;
        assert(kms_hw_commit_head(&dev, &c) == -EIO);
        assert(detach_kickoff_calls == ko_snap && win_kickoff_calls == win_snap &&
               link_train_calls == lt_snap);
        assert(dev.heads[0].hw_detach_pending && dev.heads[0].hw_sor_claimed &&
               dev.heads[0].hw_sor == 2U);
        mock_dp_prepare_ok = true;

        /* Now DP prepare succeeds -> head 1 quiesces pending-detach head 0 and claims SOR 2! */
        assert(kms_hw_commit_head(&dev, &c) == 0);
        assert(!dev.heads[0].hw_active && !dev.heads[0].hw_scanout_armed &&
               !dev.heads[0].hw_sor_claimed && !dev.heads[0].hw_detach_pending);
        assert(dev.heads[1].hw_active && dev.heads[1].hw_sor_claimed && dev.heads[1].hw_sor == 2U);

        /* Head 0's next same-mode flip MUST NOT take the Window-only fast-flip path:
         * with fallback SOR 2 colliding with live head 1 -> rejected with -EBUSY and 0 win flips! */
        u32 win_ko_before = win_kickoff_calls;
        u32 core_upd_before = core_update_pushes;
        mock_sor_confirmed = false;
        c.head = 0U; c.enable = 1U; c.dpy_id = 0x1000U; c.connector_type = NV_RS_KMS_CONN_HDMI;
        c.sor_index = 2U; c.fb_format = 8U; c.mode.pixel_clock_khz = 148500U;
        c.primary_mem = &fb_mem; c.fb_width = 1920U; c.fb_height = 1080U; c.fb_pitch = 7680U;
        assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
        assert(win_kickoff_calls == win_ko_before && core_update_pushes == core_upd_before);
        assert(dev.heads[1].hw_active && dev.heads[1].hw_sor_claimed);

        /* Re-enabling head 0 with a confirmed fresh SOR 3 runs a full Core modeset cleanly. */
        mock_sor_confirmed = true;
        mock_assigned_sor = 3U;
        assert(kms_hw_commit_head(&dev, &c) == 0);
        assert(core_update_pushes > core_upd_before && win_kickoff_calls == win_ko_before + 1U);
        assert(dev.heads[0].hw_active && dev.heads[0].hw_sor == 3U && dev.heads[0].hw_sor_claimed);
        assert(dev.heads[1].hw_active && dev.heads[1].hw_sor == 2U && dev.heads[1].hw_sor_claimed);

        /* And detaching an already-superseded head 0 (after pending-detach handoff) emits ZERO
         * SOR_SET_CTRL writes on SOR 3. */
        mock_idle_ok = false;
        c.head = 0U; c.enable = 0U;
        assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
        mock_idle_ok = true;
        mock_assigned_sor = 0xffffffffU;
        c.head = 1U; c.enable = 1U; c.dpy_id = 0x4000U; c.sor_index = 3U;
        c.primary_mem = NULL; c.fb_width = 0U; c.fb_height = 0U;
        assert(kms_hw_commit_head(&dev, &c) == 0);
        assert(!dev.heads[0].hw_active && !dev.heads[0].hw_sor_claimed);
        u32 sor_writes_before = sor_ctrl_writes;
        c.head = 0U; c.enable = 0U;
        assert(kms_hw_commit_head(&dev, &c) == 0);
        assert(sor_ctrl_writes == sor_writes_before);

        /* 12c (Round-4 Finding 1): Physical RM-opened head lacking HW vblank IRQ registration
         * (vblank_irq_slot < 0) refuses active enable with -EOPNOTSUPP! */
        dev.rm_open = true;
        dev.heads[0].vblank_irq_slot = -1;
        c.head = 0U; c.enable = 1U; c.dpy_id = 0x1000U; c.connector_type = NV_RS_KMS_CONN_HDMI;
        c.sor_index = 0U; c.primary_mem = &fb_mem; c.fb_width = 1920U; c.fb_height = 1080U;
        assert(kms_hw_commit_head(&dev, &c) == -EOPNOTSUPP);
        dev.heads[0].vblank_irq_slot = 0;
        dev.rm_open = false;
    }}

    /* Fix #2 (PRRT_kwDOV-kH5s7DiPl3): Reject unencodable primary surfaces BEFORE submitting
     * Core/Window UPDATE and report primary_submitted == 1 ONLY after an actual ISO0 write! */
    {{
        struct nv_rs_kms_memory mem_no_ctx = {{ .handle_id = 0x20ULL, .is_vidmem = 1U, .vram_offset = 0x10000ULL, .rm_ctxdma_handle = 0U }};
        struct nv_rs_kms_memory mem_ok = {{ .handle_id = 0x21ULL, .is_vidmem = 1U, .vram_offset = 0x20000ULL, .rm_ctxdma_handle = 0xfeed0002U }};
        u32 win_before, core_before;

        /* C57E: single-segment PRIME (primary_dma_addr != 0, primary_mem == NULL) rejected! */
        dev.caps.core_channel_class = 0xc57dU;
        dev.caps.window_channel_class = 0xc57eU;
        dev.heads[0].hw_vblank_seq.counter = 42;
        memset(&c, 0, sizeof(c));
        c.head = 0U; c.enable = 1U; c.dpy_id = 0x1000U; c.connector_type = NV_RS_KMS_CONN_HDMI;
        c.sor_index = 0U; c.fb_format = 8U; c.mode.pixel_clock_khz = 148500U;
        c.mode.hdisplay = 1920U; c.mode.hsync_start = 2008U; c.mode.hsync_end = 2052U; c.mode.htotal = 2200U;
        c.mode.vdisplay = 1080U; c.mode.vsync_start = 1084U; c.mode.vsync_end = 1089U; c.mode.vtotal = 1125U;
        c.primary_mem = NULL; c.primary_dma_addr = 0x80000000ULL;
        c.fb_width = 1920U; c.fb_height = 1080U; c.fb_pitch = 7680U;
        win_before = win_kickoff_calls; core_before = core_update_pushes;
        assert(kms_hw_commit_head(&dev, &c) == -EINVAL);
        assert(c.primary_submitted == 0U && win_kickoff_calls == win_before && core_update_pushes == core_before);

        /* C57E: primary_mem with rm_ctxdma_handle == 0 also rejected before UPDATE! */
        c.primary_mem = &mem_no_ctx; c.primary_dma_addr = 0ULL;
        assert(kms_hw_commit_head(&dev, &c) == -EINVAL);
        assert(c.primary_submitted == 0U && win_kickoff_calls == win_before && core_update_pushes == core_before);

        /* C57E: valid rm_ctxdma_handle submits ISO0 (ctx + offset>>8) before Window UPDATE
         * inside the new kickoff and sets primary_submitted = 1! */
        {{
            u32 win_put_before = dev.win_put[0];
            c.primary_mem = &mem_ok;
            c.fb_offset = 0x1200U;
            assert(kms_hw_commit_head(&dev, &c) == 0);
            assert(c.primary_submitted == 1U && c.hw_vblank_seq == 42ULL &&
                   win_kickoff_calls == win_before + 1U);
            assert(last_win_ctx_dma_val == mem_ok.rm_ctxdma_handle &&
                   last_win_offset_val == (0x1200U >> 8) &&
                   last_win_update_val == 0x1U);
            assert(last_win_ctx_dma_put > win_put_before &&
                   last_win_offset_put > last_win_ctx_dma_put &&
                   last_win_update_put > last_win_offset_put &&
                   last_win_kickoff_put >= last_win_update_put &&
                   last_win_kickoff_put == dev.win_put[0]);
            assert(last_win_surf_hi_put <= win_put_before &&
                   last_win_surf_lo_put <= win_put_before);
        }}

        /* C97E (Blackwell): preserves single-segment PRIME DMA-address path and submits
         * SURF_HI_ISO0 + SURF_LO_ISO0 (address + SYSMEM_COH|VALID descriptor flags) before UPDATE! */
        {{
            u32 win_put_before;
            dev.caps.core_channel_class = 0xc97dU;
            dev.caps.window_channel_class = 0xc97eU;
            dev.heads[0].hw_vblank_seq.counter = 55;
            c.primary_mem = NULL;
            c.primary_dma_addr = 0x380000000ULL;
            c.fb_offset = 0x200U;
            win_before = win_kickoff_calls;
            win_put_before = dev.win_put[0];
            assert(kms_hw_commit_head(&dev, &c) == 0);
            assert(c.primary_submitted == 1U && c.hw_vblank_seq == 55ULL &&
                   win_kickoff_calls == win_before + 1U);
            assert(last_win_surf_hi_val == 0x3U &&
                   last_win_surf_lo_val == (0x80000200U | 0xcU | 0x1U) &&
                   last_win_update_val == 0x1U);
            assert(last_win_surf_hi_put > win_put_before &&
                   last_win_surf_lo_put > last_win_surf_hi_put &&
                   last_win_update_put > last_win_surf_lo_put &&
                   last_win_kickoff_put >= last_win_update_put &&
                   last_win_kickoff_put == dev.win_put[0]);
            assert(last_win_ctx_dma_put <= win_put_before &&
                   last_win_offset_put <= win_put_before);
        }}

        /* C97E: non-vidmem primary_mem with primary_dma_addr == 0 rejected before UPDATE! */
        mem_no_ctx.is_vidmem = 0U;
        c.primary_mem = &mem_no_ctx; c.primary_dma_addr = 0ULL; c.fb_offset = 256U;
        win_before = win_kickoff_calls;
        assert(kms_hw_commit_head(&dev, &c) == -EINVAL);
        assert(c.primary_submitted == 0U && win_kickoff_calls == win_before);

        /* Pre-submission hardware vblank capture (PRRT_kwDOV-kH5s7Dw-0K):
         * Hard-IRQ captures vblank 56 while threaded delivery has not yet advanced
         * heads[0].hw_vblank_seq past 55. Submission returns capture seq 56 (not 55),
         * and delayed delivery of capture seq 56 sets hw_vblank_seq to 56 (NOT 57)! */
        dev.rm_open = true;
        dev.heads[0].vblank_irq_slot = 0;
        dev.heads[0].hw_vblank_seq.counter = 55;
        mock_hw_vblank_capture_seq = 56ULL;
        c.primary_mem = NULL; c.primary_dma_addr = 0x80000000ULL; c.fb_offset = 0U;
        assert(kms_hw_commit_head(&dev, &c) == 0);
        assert(c.primary_submitted == 1U && c.hw_vblank_seq == 56ULL);
        kms_vblank_irq_trampoline((unsigned long)&dev, 0U, 56ULL);
        assert(dev.heads[0].hw_vblank_seq.counter == 56);
        /* Coalesced/duplicate delivery of 56 must stay at 56; next real capture 57 advances to 57. */
        kms_vblank_irq_trampoline((unsigned long)&dev, 0U, 56ULL);
        assert(dev.heads[0].hw_vblank_seq.counter == 56);
        kms_vblank_irq_trampoline((unsigned long)&dev, 0U, 57ULL);
        assert(dev.heads[0].hw_vblank_seq.counter == 57);
        dev.rm_open = false;

        /* PRRT_kwDOV-kH5s7EqlB8: cursor submitted to Core before a tearing Window -ETIMEDOUT
         * reports cursor_submitted == 1 alongside primary_submitted == 1, whereas a pre-Core
         * Window make_room failure leaves cursor_submitted == 0. */
        {{
            struct nv_rs_kms_memory cur_a = {{ .handle_id = 0x701ULL, .is_vidmem = 1U, .vram_offset = 0x20000ULL, .rm_ctxdma_handle = 0xfeed0701U }};
            struct nv_rs_kms_memory cur_b = {{ .handle_id = 0x702ULL, .is_vidmem = 1U, .vram_offset = 0x30000ULL, .rm_ctxdma_handle = 0xfeed0702U }};
            c.tearing = 1U;
            c.cursor_mem = &cur_a;
            c.cursor_w = 64U;
            c.cursor_h = 64U;
            mock_make_room_ok = false;
            assert(kms_hw_commit_head(&dev, &c) == -EBUSY);
            assert(c.cursor_submitted == 0U && c.primary_submitted == 0U);
            mock_make_room_ok = true;
            mock_idle_ok = false;
            c.cursor_mem = &cur_b;
            assert(kms_hw_commit_head(&dev, &c) == -ETIMEDOUT);
            assert(c.cursor_submitted == 1U && c.primary_submitted == 1U);
            mock_idle_ok = true;
            c.tearing = 0U;
            c.cursor_mem = NULL;
        }}
    }}
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "commit_rebind_probe"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            subprocess.run([probe], cwd=tmp, check=True, timeout=15)

    def test_validate_mode_rejects_unavailable_dsc_before_commit(self):
        source = MODESET_SOURCE.read_text()
        defines = "\n".join(
            line for line in source.splitlines()
            if not line.rstrip().endswith("\\")
            and not line.lstrip().startswith("NV0073_DP_ERR_")
            and line.startswith((
                "#define NV_KMS_H_DISP_COMMON ",
                "#define NV0073_CMD_DP",
                "#define NV0073_DP_",
                "#define NV_ERR_BUSY_RETRY",
                "#define NV_ERR_TIMEOUT",
                "#define NV_DPCD_MAX_",
                "#define NV_DPCD_MAIN_",
                "#define NV_DPCD14_",
                "#define NV_DPCD20_",
                "#define KMS_DP_RX_CAPS_",
                "#define NVDISP_SOR_PROTO_",
            ))
        )
        defines += "\n#define NV0073_DP_ERR_FATAL_MASK (NV0073_DP_ERR_CLOCK_RECOVERY | NV0073_DP_ERR_CHANNEL_EQUALIZATION | NV0073_DP_ERR_LINK_STATUS_DISCONN | NV0073_DP_ERR_INVALID_PARAMETER | NV0073_DP_ERR_LINK_TRAINING)\n"
        structs = extract_block(
            source,
            "struct nv_rs_dp_dsc_mode {",
            "\tu32 pps[32];\n};",
        )
        funcs = [
            extract_function(source, "static bool kms_dp2x_uhbr_has_rate("),
            extract_function(source, "static bool kms_query_dp_caps_gsp("),
            extract_function(source, "static bool kms_dp_aux_transfer_gsp("),
            extract_function(source, "static int kms_dp_read_rx_link_caps_gsp("),
            extract_function(source, "static int kms_dp_read_rx_uhbr_mask_gsp("),
            extract_function(source, "static u32 kms_dp14_norm_link_bw("),
            extract_function(source, "static u32 kms_dp14_norm_lanes("),
            extract_function(source, "static u64 kms_dp14_uncomp_cap_mbps("),
            extract_function(source, "static u64 kms_dp14_uncomp_cap_bps_margin("),
            extract_function(source, "static bool kms_dp_sst_rate_fits("),
            extract_function(source, "static bool kms_dp_select_sst_rate("),
            extract_function(source, "static u32 kms_max_single_head_pclk_khz("),
            extract_function(source, "static bool kms_supports_2heads1or("),
            extract_function(source, "static bool kms_mode_needs_2heads1or("),
            extract_function(source, "static bool kms_mode_valid_2heads1or("),
            extract_function(source, "static int kms_validate_mode_locked("),
        ]
        funcs_code = "\n\n".join(funcs)
        harness = f"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define U32_MAX 0xffffffffU
#define pr_warn(...) ((void)0)
#define GFP_KERNEL 0
/* Production KAPI connector values from nv_rs_kms_abi.h (DP=1, eDP=3). */
#define NV_RS_KMS_CONN_DP    1U
#define NV_RS_KMS_CONN_EDP   3U
#define msleep(ms) ((void)(ms))
static inline u64 div_u64(u64 n, u32 d) {{ return n / d; }}
static inline void *kzalloc(size_t sz, int gfp) {{ (void)gfp; return calloc(1, sz); }}
static inline void kfree(void *p) {{ free(p); }}

{defines}
{structs}

static inline void kms_warn_if_slow(const char *o, unsigned long t, u32 a, u32 b) {{ (void)o; (void)t; (void)a; (void)b; }}
struct nv_rs_kms_device;
static inline bool kms_wait_rg_scan_locked_gsp(struct nv_rs_kms_device *d, u32 h) {{ (void)d; (void)h; return true; }}
struct nv_rs_kms_mode_timings {{
    u32 pixel_clock_khz, hdisplay, hsync_start, hsync_end, htotal;
    u32 vdisplay, vsync_start, vsync_end, vtotal, flags;
}};
struct nv_rs_kms_gpu_caps {{ u32 core_channel_class, max_sors, max_heads, max_single_head_pclk_khz; u8 display_present; }};
struct nv_rs_kms_device {{
    u32 h_client;
    bool rm_disp_ready, has_physical_connectors, dp_manual_enabled, dp_uhbr_capable;
    struct nv_rs_kms_gpu_caps caps;
}};

static u32 mock_cap_rate = 4U; /* HBR3 */
static u32 mock_sor_cap_rate[4] = {{ 0U, 0U, 0U, 0U }}; /* non-zero overrides mock_cap_rate per SOR */
static bool mock_sor_caps_fail[4] = {{ false, false, false, false }};
static u32 mock_sor_caps_calls[4] = {{ 0U, 0U, 0U, 0U }};
static bool mock_sor0_fail_after_first = false;
static u32 mock_dp_vers = 0U;
static u32 mock_uhbr_mask = 0U;
static u8  mock_dpcd_01[2] = {{ 0x1eU, 0x84U }};
static u8  mock_dpcd_90 = 0x01U;
static u8  mock_dpcd_2206 = 0x01U;
static u8  mock_dpcd_0006 = 0x01U;
static u8  mock_dpcd_2215 = 0x00U;
static bool mock_uhbr_rates_aux_fail = false;
static bool mock_uhbr_ext_coding_aux_fail = false;
static bool mock_uhbr_base_coding_aux_fail = false;
static bool mock_dsc_plan_ok = true;
static u32 mock_caps_calls = 0U;
static u32 mock_aux_calls = 0U;

static bool nvdisp_fourcc_is_10bpc(u32 f) {{ return f == 10U; }}
static u32 kms_query_or_protocol_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 ct, u64 hz) {{
    (void)d; (void)dpy; (void)ct; (void)hz; return NVDISP_SOR_PROTO_DP_A;
}}
static int nv_rs_modeset_calc_dp_sst_watermark(const u8 *caps, u32 caps_len,
                                               u32 link_bw, u32 lane_count, u64 pclk_hz,
                                               u32 hactive, u32 htotal, u32 bpc,
                                               u32 *tu, u32 *wm, u32 *hb, u32 *vb) {{
    (void)caps; (void)caps_len; (void)lane_count; (void)pclk_hz; (void)bpc;
    if (hactive <= 60U || htotal <= hactive)
        return -EINVAL;
    /* Mirror tight-HBlank RBR failure / HBR pass from dp_dsc.rs for 1920/1928 @ 148.5 MHz. */
    if (link_bw == 0x06U && (htotal - hactive) < 12U)
        return -ERANGE;
    if (tu) *tu = 64U;
    if (wm) *wm = 20U;
    if (hb) *hb = 10U;
    if (vb) *vb = 10U;
    return 0;
}}
static int nv_rs_modeset_plan_dp_dsc(const u8 *c, u32 cl, const u8 *d, u32 dl,
                                     const struct nv_rs_dp_dsc_mode *m,
                                     struct nv_rs_dp_dsc_plan *out) {{
    (void)c; (void)cl; (void)d; (void)dl;
    memset(out, 0, sizeof(*out));
    if (!mock_dsc_plan_ok || (m->sink_fec_cap & 0x1U) == 0U)
        return -EINVAL;
    out->dsc_enabled = 1U;
    out->link_bw = 0x1eU;
    out->lane_count = 4U;
    return 0;
}}
static u32 kms_rm_control(u32 hc, u32 ho, u32 cmd, void *params, u32 size) {{
    u8 *p = (u8 *)params;
    (void)hc;
    if (cmd == NV0073_CMD_DP_GET_CAPS) {{
        u32 sor_in = 0U, rate;
        /* Minor C5Pjv: independently verify production targets DispCommon (0x00080003). */
        assert(ho == 0x00080003U);
        memcpy(&sor_in, p + 0x04, 4);
        if (sor_in < 4U) {{
            mock_sor_caps_calls[sor_in]++;
            if (mock_sor_caps_fail[sor_in])
                return 0x1fU;
            if (sor_in == 0U && mock_sor0_fail_after_first && mock_sor_caps_calls[0] > 1U)
                return 0x1fU;
        }}
        rate = (sor_in < 4U && mock_sor_cap_rate[sor_in] != 0U)
            ? mock_sor_cap_rate[sor_in] : mock_cap_rate;
        mock_caps_calls++;
        memset(p, 0, size);
        memcpy(p + 0x08, &rate, 4);
        memcpy(p + 0x0c, &mock_dp_vers, 4);
        memcpy(p + 0x10, &mock_uhbr_mask, 4);
        return 0U;
    }}
    if (cmd == NV0073_CMD_DP_AUXCH_CTRL) {{
        u32 addr = 0U, sz_m1 = 0U;
        assert(ho == 0x00080003U);
        mock_aux_calls++;
        memcpy(&addr, p + 0x10, 4);
        memcpy(&sz_m1, p + 0x24, 4);
        if (mock_uhbr_ext_coding_aux_fail && addr == NV_DPCD20_MAIN_LINK_CODING_CAP)
            return 0x1fU;
        if (mock_uhbr_base_coding_aux_fail && addr == NV_DPCD_MAIN_LINK_CODING_CAP)
            return 0x1fU;
        if (mock_uhbr_rates_aux_fail && addr == NV_DPCD20_128B_132B_LINK_RATES)
            return 0x1fU;
        u32 len = sz_m1 + 1U;
        u32 reply = 0U;
        memset(p + 0x14, 0, 16);
        if (addr == NV_DPCD_MAX_LINK_RATE) {{
            p[0x14] = mock_dpcd_01[0];
            if (len > 1U) p[0x15] = mock_dpcd_01[1];
        }} else if (addr == NV_DPCD14_FEC_CAPABILITY) {{
            p[0x14] = mock_dpcd_90;
        }} else if (addr == NV_DPCD20_MAIN_LINK_CODING_CAP) {{
            p[0x14] = mock_dpcd_2206;
        }} else if (addr == NV_DPCD_MAIN_LINK_CODING_CAP) {{
            p[0x14] = mock_dpcd_0006;
        }} else if (addr == NV_DPCD20_128B_132B_LINK_RATES) {{
            p[0x14] = mock_dpcd_2215;
        }} else if (addr == NV_DPCD14_DSC_CAPS_BASE) {{
            p[0x14] = 0x01U;
        }}
        memcpy(p + 0x24, &len, 4);
        memcpy(p + 0x28, &reply, 4);
        return 0U;
    }}
    return 0U;
}}

{funcs_code}

int main(void) {{
    struct nv_rs_kms_device dev;
    struct nv_rs_kms_mode_timings m_4k120 = {{
        .pixel_clock_khz = 1188000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
    }};
    struct nv_rs_kms_mode_timings m_margin = {{
        .pixel_clock_khz = 1075000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
    }};
    struct nv_rs_kms_mode_timings m_4k144 = {{
        .pixel_clock_khz = 1269000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
    }};
    struct nv_rs_kms_mode_timings m_2l_uhbr10 = {{
        .pixel_clock_khz = 800000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
    }};
    struct nv_rs_kms_mode_timings m_uhbr135 = {{
        .pixel_clock_khz = 1650000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
    }};
    struct nv_rs_kms_mode_timings m_narrow = {{
        .pixel_clock_khz = 148500U, .hdisplay = 32U, .htotal = 100U, .vdisplay = 480U, .vtotal = 525U
    }};
    struct nv_rs_kms_mode_timings m_tight_hb = {{
        .pixel_clock_khz = 148500U, .hdisplay = 1920U, .htotal = 1928U, .vdisplay = 1080U, .vtotal = 1125U
    }};

    /* 1. C97D UHBR GPU + HBR3-only DSC monitor at 4K@120Hz (28.512 Gbps > 25.92 Gbps):
     * MUST be rejected (-EINVAL) because manual DP DSC is refused on UHBR-capable GPUs! */
    memset(&dev, 0, sizeof(dev));
    dev.h_client = 0xc1d00001U;
    dev.rm_disp_ready = true;
    dev.has_physical_connectors = true;
    dev.caps.core_channel_class = 0xc97dU;
    dev.caps.max_sors = 4U;
    mock_dp_vers = 0x7U;
    mock_uhbr_mask = 0x1U;
    mock_dpcd_01[0] = 0x1eU;
    mock_dpcd_01[1] = 0x84U; /* 4 lanes */
    mock_dpcd_2206 = 0x01U; /* 8b/10b only */
    mock_dpcd_2215 = 0x00U;
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k120, 0U) == -EINVAL);
    assert(mock_caps_calls > 0U && mock_aux_calls > 0U);

    /* 2. Same C97D UHBR GPU + HBR3-only monitor in the 0.6% margin band (25.8 Gbps <= 25.92 Gbps):
     * allowed to fall through to RM-managed uncompressed HBR3 x4! */
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_margin, 0U) == 0);

    /* 3. Same C97D GPU + 4-lane UHBR10 monitor (DPCD 0x2206 bit1 + 0x2215 bit0):
     * 4K@144Hz (30.456 Gbps <= 38.68 Gbps) passes, while 39.6 Gbps (> 38.68 Gbps) fails! */
    mock_dpcd_2206 = 0x03U;
    mock_dpcd_2215 = 0x01U; /* UHBR10 */
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == 0);
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_uhbr135, 0U) == -EINVAL);

    /* 3b. Major C5Pjk: 2-lane UHBR10 monitor carries 19.34 Gbps -> 30.456 Gbps MUST reject,
     * 19.2 Gbps passes on 2L UHBR10, and 30.456 Gbps passes on 2L UHBR20 (38.685 Gbps)! */
    mock_dpcd_01[1] = 0x82U; /* 2 lanes */
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == -EINVAL);
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_2l_uhbr10, 0U) == 0);
    mock_uhbr_mask = 0x7U;
    mock_dpcd_2215 = 0x02U; /* UHBR20 */
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == 0);
    mock_dpcd_01[1] = 0x84U; /* restore 4 lanes */

    /* 3c. Minor C5Pjc + C5tMV + C5tMm + Arch Trivial:
     * - Confirmed 0x00 rates rejects.
     * - Failed 0x02215 read defers to GPU UHBR caps + lane count.
     * - Only 0x02206 fails while base 0x00006 reports 8b/10b only (0x01) -> MUST reject!
     * - 0x02206 succeeds with 0x00 while base 0x00006 fails -> propagates -EIO (unknown) -> accepts!
     * - Both 0x02206 & 0x00006 fail -> control case (unknown) -> accepts! */
    mock_uhbr_mask = 0x1U;
    mock_dpcd_2206 = 0x03U;
    mock_dpcd_0006 = 0x01U;
    mock_dpcd_2215 = 0x00U;
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == -EINVAL);
    mock_uhbr_rates_aux_fail = true;
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == 0);
    mock_dpcd_01[1] = 0x82U; /* 2 lanes -> even GPU UHBR10 x2 (19.34G) cannot carry 30.456G */
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == -EINVAL);
    mock_uhbr_rates_aux_fail = false;
    mock_dpcd_01[1] = 0x84U;

    /* Only extended 0x02206 fails, base 0x00006 reads 0x01 (8b/10b only) -> rejected! */
    mock_uhbr_ext_coding_aux_fail = true;
    mock_uhbr_base_coding_aux_fail = false;
    mock_dpcd_0006 = 0x01U;
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == -EINVAL);

    /* Extended 0x02206 reads 0x00, base 0x00006 fails -> propagates -EIO (unknown) -> accepted! */
    mock_uhbr_ext_coding_aux_fail = false;
    mock_dpcd_2206 = 0x00U;
    mock_uhbr_base_coding_aux_fail = true;
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == 0);

    /* Control: both 0x02206 and 0x00006 fail -> unknown -> accepted! */
    mock_uhbr_ext_coding_aux_fail = true;
    mock_uhbr_base_coding_aux_fail = true;
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k144, 0U) == 0);
    mock_uhbr_ext_coding_aux_fail = false;
    mock_uhbr_base_coding_aux_fail = false;
    mock_dpcd_2206 = 0x03U;

    /* 4. DPCD 0x2215 bit 2 (0x04 = UHBR13.5) maps to NVIDIA uhbr_mask bit 1 (0x2): passes 39.6 Gbps! */
    mock_uhbr_mask = 0x3U; /* UHBR10 | UHBR13.5 */
    mock_dpcd_2215 = 0x04U; /* UHBR13.5 */
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_uhbr135, 0U) == 0);

    /* 5. Ada C77D (non-UHBR) + DSC monitor: 4K@120Hz passes with FEC on both DP & eDP,
     * and MUST reject without FEC on BOTH DP & eDP (Minor C5tMs)! */
    memset(&dev, 0, sizeof(dev));
    dev.h_client = 0xc1d00001U;
    dev.rm_disp_ready = true;
    dev.has_physical_connectors = true;
    dev.caps.core_channel_class = 0xc77dU;
    dev.caps.max_sors = 4U;
    mock_dp_vers = 0U;
    mock_uhbr_mask = 0U;
    mock_dpcd_90 = 0x01U;
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k120, 0U) == 0);
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_EDP, 0U, &m_4k120, 0U) == 0);
    mock_dpcd_90 = 0x00U;
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k120, 0U) == -EINVAL);
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_EDP, 0U, &m_4k120, 0U) == -EINVAL);

    /* 5b. Arch Minor: Fallback sor_index=0 reporting HBR2 (rate=3) MUST NOT reject a 24 Gbps
     * uncompressed HBR3 mode when eligible SOR 1 supports HBR3 (rate=4); rejects only if ALL SORs are HBR2! */
    {{
        struct nv_rs_kms_mode_timings m_24g = {{
            .pixel_clock_khz = 1000000U, .hdisplay = 3840U, .htotal = 4000U, .vdisplay = 2160U, .vtotal = 2222U
        }};
        mock_dpcd_01[0] = 0x1eU;
        mock_dpcd_01[1] = 0x84U;
        mock_dpcd_90 = 0x00U; /* no DSC */
        mock_sor_cap_rate[0] = 3U; /* HBR2 */
        mock_sor_cap_rate[1] = 4U; /* HBR3 */
        mock_sor_cap_rate[2] = 3U;
        mock_sor_cap_rate[3] = 3U;
        assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_24g, 0U) == 0);
        mock_sor_cap_rate[1] = 3U; /* All SORs HBR2 -> 24 Gbps cannot fit any eligible SOR! */
        assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_24g, 0U) == -EINVAL);

        /* Minor C6Kkr: Failed DP_GET_CAPS on alternate SORs MUST NOT override verified HBR2 pref_sor! */
        mock_sor_cap_rate[0] = 3U; /* HBR2 verified */
        mock_sor_caps_fail[1] = true;
        mock_sor_caps_fail[2] = true;
        mock_sor_caps_fail[3] = true;
        assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_24g, 0U) == -EINVAL);
        memset(mock_sor_cap_rate, 0, sizeof(mock_sor_cap_rate));

        /* Minor C6Kkz: DSC planning reuses SOR 0's first successful DP_GET_CAPS reply without
         * re-querying (even if a second query on SOR 0 would fail and alternates fail)! */
        mock_dpcd_90 = 0x01U;
        memset(mock_sor_caps_calls, 0, sizeof(mock_sor_caps_calls));
        mock_sor0_fail_after_first = true;
        assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_4k120, 0U) == 0);
        assert(mock_sor_caps_calls[0] == 1U);
        mock_sor0_fail_after_first = false;
        memset(mock_sor_caps_fail, 0, sizeof(mock_sor_caps_fail));
    }}

    /* 6. Manual SST watermark check (Additional Minor): narrow hdisplay=32 passes RM-managed SST
     * (!dp_manual_enabled) unchanged, rejects when dp_manual_enabled=true; tight HBlank steps up
     * to HBR when available and rejects on RBR-only links! */
    dev.dp_manual_enabled = false;
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_narrow, 0U) == 0);
    dev.dp_manual_enabled = true;
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_narrow, 0U) == -EINVAL);
    mock_dpcd_01[0] = 0x0aU; /* HBR -> RBR fails tight HBlank, HBR passes */
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_tight_hb, 0U) == 0);
    mock_dpcd_01[0] = 0x06U; /* RBR-only -> no candidate passes */
    assert(kms_validate_mode_locked(&dev, 0x2000U, NV_RS_KMS_CONN_DP, 0U, &m_tight_hb, 0U) == -EINVAL);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "validate_mode_probe"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            subprocess.run([probe], cwd=tmp, check=True, timeout=15)

    def test_alloc_device_propagates_open_error_and_retiring_predicate_lockfree(self):
        """CodeRabbit PRRT_kwDOV-kH5s7DBS6I + PRRT_kwDOV-kH5s7DBS6L:
        1) kms_has_retiring_session() must use nv_rs_kms_closing_lock spinlock,
           never mutex_lock(&nv_rs_kms_lock) inside wait_event().
        2) nv_rs_modeset_alloc_device() must propagate kms_open_device() errors
           (e.g. -EBUSY from an unretired retained session) for enumerated GPUs
           instead of publishing STATUS_SUCCESS with num_disps=0, while keeping
           virtual fallback only for rm_device_id >= count."""
        src = MODESET_SOURCE.read_text(encoding="utf-8")
        has_retiring = extract_function(src, "static bool kms_has_retiring_session(u32 gpu_id)")
        self.assertNotIn("mutex_lock", has_retiring)
        self.assertIn("nv_rs_kms_closing_lock", has_retiring)

        ver_is_580 = extract_function(src, "static bool nv_rs_modeset_version_is_580(")
        open_for_rm = extract_function(src, "static int kms_open_for_rm_device(")
        alloc_dev = extract_function(src, "static long nv_rs_modeset_alloc_device(")

        harness = f"""
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
#define __user
#define GFP_KERNEL 0
#define U64_MAX (~0ULL)
#define NV_RS_KMS_MAX_GPUS 32U
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_RS_KMS_MAX_CONNECTORS 16U
#define NV_RS_KMS_MAX_DEVICES_PER_FILE 16U
#define NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET 624U
#define NV_RS_KMS_ALLOC_DEVICE_STATUS_SUCCESS 0U
#define NV_RS_KMS_ALLOC_DEVICE_STATUS_VERSION_MISMATCH 1U
#define NV_RS_KMS_VERSION_LEN 32U
#define NV_RS_KMS_ALLOC_DEVICE_SIZE_580 1512U
#define pr_warn_ratelimited(...) ((void)0)
#define pr_warn_once(...) ((void)0)
#define pr_debug(...) ((void)0)
#define current ((void *)0)
#define task_pid_nr(t) ((void)(t), 1)
static inline void atomic_set(int *v, int x) {{ *v = x; }}
static inline int atomic_read(const int *v) {{ return *v; }}
{ver_is_580}

static void *kcalloc(size_t n, size_t sz, int gfp) {{ (void)gfp; return calloc(n, sz); }}
static void *kzalloc(size_t sz, int gfp) {{ (void)gfp; return calloc(1, sz); }}
static void kfree(void *p) {{ free(p); }}
static int copy_from_user(void *dst, const void *src, size_t n) {{ memcpy(dst, src, n); return 0; }}
static int copy_to_user(void *dst, const void *src, size_t n) {{ memcpy(dst, src, n); return 0; }}
static int nv_rs_modeset_owner_lock, nv_rs_modeset_files_lock;
#define mutex_lock(m) ((void)(m))
#define mutex_unlock(m) ((void)(m))
#define spin_lock_irqsave(l, f) do {{ (void)(l); (f) = 0; }} while (0)
#define spin_unlock_irqrestore(l, f) do {{ (void)(l); (void)(f); }} while (0)

struct nv_rs_kms_ioctl_params {{ u64 address; u32 size; u32 cmd; }};
struct nv_rs_kms_alloc_device_req_head {{ char version_string[NV_RS_KMS_VERSION_LEN]; u32 rm_device_id; u32 mig_device; }};
struct nv_rs_kms_alloc_device_reply_head {{
    u32 status; u32 device_handle; u32 subdevice_mask; u32 num_heads; u32 num_disps; u32 disp_handles[8];
}};
struct nv_rs_kms_connector_info {{ u32 dpy_id; }};
struct nv_rs_kms_gpu_caps {{ u8 display_present; }};
struct nv_rs_kms_device {{
    u32 gpu_id; u32 num_heads; struct nv_rs_kms_gpu_caps caps;
}};
struct nv_rs_kms_device_slot {{
    bool in_use; bool has_ownership; bool conns_valid;
    u32 handle; u32 rm_device_id; u32 gpu_id; u32 mig_device;
    u32 num_disps; u32 num_heads; u32 num_conns;
    u32 dynamic_dpy_interest_mask;
    struct nv_rs_kms_device *kms_dev;
    struct nv_rs_kms_connector_info conns[NV_RS_KMS_MAX_CONNECTORS];
}};
struct nv_rs_modeset_file {{
    int lock;
    int abi_mismatch;
    int abi_established;
    u32 next_handle;
    struct nv_rs_kms_device_slot devices[NV_RS_KMS_MAX_DEVICES_PER_FILE];
}};

static bool virtual_display = true;
static u32 mock_gpu_count = 1U;
static u32 mock_gpu_ids[4] = {{ 0x10U, 0, 0, 0 }};
static int mock_open_rc = 0;
static struct nv_rs_kms_device mock_dev_phys = {{ .gpu_id = 0x10U, .num_heads = 2U, .caps = {{ .display_present = 1 }} }};
static struct nv_rs_kms_device mock_dev_virt = {{ .gpu_id = 0x0U, .num_heads = 1U, .caps = {{ .display_present = 1 }} }};

static u32 kms_enumerate_gpus(u32 *out, u32 max) {{
    u32 n = mock_gpu_count < max ? mock_gpu_count : max;
    memcpy(out, mock_gpu_ids, n * sizeof(u32));
    return n;
}}
static int kms_open_device(u32 gpu_id, struct nv_rs_kms_device **out_dev) {{
    if (gpu_id == 0x10U) {{
        if (mock_open_rc != 0) return mock_open_rc;
        *out_dev = &mock_dev_phys;
        return 0;
    }}
    *out_dev = &mock_dev_virt;
    return 0;
}}
static void kms_close_device(struct nv_rs_kms_device *d) {{ (void)d; }}
static int kms_query_connectors(struct nv_rs_kms_device *d, struct nv_rs_kms_connector_info *c, u32 max, u32 *out_n) {{
    (void)d; (void)c; (void)max; *out_n = 1U; return 0;
}}
static int nv_rs_nvkms_validate_alloc_device(u64 a, u32 sz, u32 rm_id, u32 mig) {{
    (void)a; (void)sz; (void)rm_id; (void)mig; return 0;
}}
static void nv_rs_modeset_release_owner_locked(struct nv_rs_modeset_file *f, u32 h, bool b) {{
    (void)f; (void)h; (void)b;
}}
static void kms_cancel_vblank_waiters(struct nv_rs_kms_device *d, struct nv_rs_modeset_file *f, u32 h, bool a) {{
    (void)d; (void)f; (void)h; (void)a;
}}

{open_for_rm}
{alloc_dev}

int main(void) {{
    struct nv_rs_modeset_file f;
    u8 buf[NV_RS_KMS_ALLOC_DEVICE_SIZE_580];
    struct nv_rs_kms_ioctl_params p = {{ .address = (u64)(uintptr_t)buf, .size = sizeof(buf) }};
    struct nv_rs_kms_alloc_device_req_head req;
    struct nv_rs_kms_alloc_device_reply_head rep;

    /* 1. Enumerated GPU 0 with unretired retained session (-EBUSY): MUST fail -EBUSY,
     * NOT publish slot->in_use or write STATUS_SUCCESS / num_disps=0! */
    memset(&f, 0, sizeof(f));
    f.next_handle = 1U;
    memset(buf, 0xaa, sizeof(buf));
    memset(&req, 0, sizeof(req));
    memcpy(req.version_string, "580.178.04", sizeof("580.178.04"));
    req.rm_device_id = 0U;
    req.mig_device = 0U;
    memcpy(buf, &req, sizeof(req));
    mock_open_rc = -EBUSY;
    assert(nv_rs_modeset_alloc_device(&f, &p) == -EBUSY);
    assert(!f.devices[0].in_use);
    memcpy(&rep, buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET, sizeof(rep));
    assert(rep.status == 0xaaaaaaaaU);

    /* 2. Once retained session retires (mock_open_rc=0), ALLOC_DEVICE succeeds with real GPU! */
    mock_open_rc = 0;
    assert(nv_rs_modeset_alloc_device(&f, &p) == 0);
    assert(f.devices[0].in_use && f.devices[0].kms_dev == &mock_dev_phys);
    memcpy(&rep, buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET, sizeof(rep));
    assert(rep.status == NV_RS_KMS_ALLOC_DEVICE_STATUS_SUCCESS && rep.num_disps == 1U);

    /* 3. Out-of-range rm_device_id >= count keeps virtual_display fallback intact! */
    memset(buf, 0, sizeof(buf));
    memset(&req, 0, sizeof(req));
    memcpy(req.version_string, "580.178.04", sizeof("580.178.04"));
    req.rm_device_id = 1U;
    memcpy(buf, &req, sizeof(req));
    assert(nv_rs_modeset_alloc_device(&f, &p) == 0);
    assert(f.devices[1].in_use && f.devices[1].kms_dev == &mock_dev_virt);
    memcpy(&rep, buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET, sizeof(rep));
    assert(rep.status == NV_RS_KMS_ALLOC_DEVICE_STATUS_SUCCESS && rep.num_disps == 1U);

    virtual_display = false;
    memset(buf, 0, sizeof(buf));
    memset(&req, 0, sizeof(req));
    memcpy(req.version_string, "580.178.04", sizeof("580.178.04"));
    req.rm_device_id = 2U;
    memcpy(buf, &req, sizeof(req));
    assert(nv_rs_modeset_alloc_device(&f, &p) == 0);
    memcpy(&rep, buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET, sizeof(rep));
    assert(f.devices[2].in_use && f.devices[2].kms_dev == NULL && rep.num_disps == 0U);
    assert(f.abi_established == 1 && f.abi_mismatch == 0);

    /* 4. Malformed ALLOC_DEVICE (wrong size >= reply header end, or non-580 version) on an
     * established 580 file returns -ENOTTY + STATUS_VERSION_MISMATCH WITHOUT setting
     * abi_mismatch — even after the last live slot is freed — whereas a fresh file DOES
     * write STATUS_VERSION_MISMATCH and latch abi_mismatch! */
    {{
        struct nv_rs_kms_ioctl_params bad_p = {{ .address = (u64)(uintptr_t)buf, .size = 700U }};
        struct nv_rs_modeset_file fresh;

        /* Live slots present: wrong size returns -ENOTTY + VERSION_MISMATCH, abi_mismatch stays 0. */
        memset(&rep, 0, sizeof(rep));
        rep.status = 0x55555555U;
        memcpy(buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET, &rep, sizeof(rep));
        assert(nv_rs_modeset_alloc_device(&f, &bad_p) == -ENOTTY);
        memcpy(&rep, buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET, sizeof(rep));
        assert(rep.status == NV_RS_KMS_ALLOC_DEVICE_STATUS_VERSION_MISMATCH);
        assert(f.abi_mismatch == 0);

        /* Non-580 version string with valid 580 size is also rejected via real predicate. */
        memset(req.version_string, 0, sizeof(req.version_string));
        memcpy(req.version_string, "620.73.04", sizeof("620.73.04"));
        memcpy(buf, &req, sizeof(req));
        rep.status = 0x66666666U;
        memcpy(buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET, &rep, sizeof(rep));
        assert(nv_rs_modeset_alloc_device(&f, &p) == -ENOTTY);
        memcpy(&rep, buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET, sizeof(rep));
        assert(rep.status == NV_RS_KMS_ALLOC_DEVICE_STATUS_VERSION_MISMATCH);
        assert(f.abi_mismatch == 0);
        memset(req.version_string, 0, sizeof(req.version_string));
        memcpy(req.version_string, "580.178.04", sizeof("580.178.04"));
        memcpy(buf, &req, sizeof(req));

        /* Free all live slots while keeping abi_established == 1: abi_mismatch must stay clear. */
        f.devices[0].in_use = false;
        f.devices[1].in_use = false;
        f.devices[2].in_use = false;
        rep.status = 0x77777777U;
        memcpy(buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET, &rep, sizeof(rep));
        assert(nv_rs_modeset_alloc_device(&f, &bad_p) == -ENOTTY);
        memcpy(&rep, buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET, sizeof(rep));
        assert(rep.status == NV_RS_KMS_ALLOC_DEVICE_STATUS_VERSION_MISMATCH);
        assert(f.abi_mismatch == 0);

        /* Fresh file: reset rep.status to sentinel and verify both status write and latch. */
        memset(&fresh, 0, sizeof(fresh));
        rep.status = 0xdeadbeefU;
        memcpy(buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET, &rep, sizeof(rep));
        assert(nv_rs_modeset_alloc_device(&fresh, &bad_p) == -ENOTTY);
        memcpy(&rep, buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET, sizeof(rep));
        assert(rep.status == NV_RS_KMS_ALLOC_DEVICE_STATUS_VERSION_MISMATCH);
        assert(fresh.abi_mismatch == 1);

        /* Short header (< 624 + sizeof(reply_head) = 676): returns -EINVAL without
         * touching rep.status or latching abi_mismatch on either established or fresh files! */
        {{
            struct nv_rs_kms_ioctl_params short_p = {{ .address = (u64)(uintptr_t)buf, .size = 648U }};
            struct nv_rs_modeset_file fresh2;

            rep.status = 0x88888888U;
            memcpy(buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET, &rep, sizeof(rep));
            assert(nv_rs_modeset_alloc_device(&f, &short_p) == -EINVAL);
            memcpy(&rep, buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET, sizeof(rep));
            assert(rep.status == 0x88888888U && f.abi_mismatch == 0);

            memset(&fresh2, 0, sizeof(fresh2));
            rep.status = 0x99999999U;
            memcpy(buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET, &rep, sizeof(rep));
            assert(nv_rs_modeset_alloc_device(&fresh2, &short_p) == -EINVAL);
            memcpy(&rep, buf + NV_RS_KMS_ALLOC_DEVICE_REPLY_OFFSET, sizeof(rep));
            assert(rep.status == 0x99999999U && fresh2.abi_mismatch == 0);
        }}
    }}
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "alloc_dev_probe"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            subprocess.run([probe], cwd=tmp, check=True, timeout=15)

    def test_turing_c57d_c57e_blank_head_evo_detach_order(self):
        source = MODESET_SOURCE.read_text()
        defines = "\n".join(
            line for line in source.splitlines()
            if line.startswith(("#define NVDISP_", "#define NV_UDISP_"))
        )
        c9_plus_fn = extract_function(source, "static inline bool nvdisp_core_is_c9_plus(")
        cursor_size_fn = extract_function(source, "static u32 nvdisp_cursor_size_code(")
        disabled_fn = extract_function(source, "static u32 nvdisp_cursor_ctrl_disabled(")
        cursor_core_fn = extract_function(source, "static void kms_hw_push_cursor_core(")
        poll_fn = extract_function(source, "static bool nvdisp_poll_armed_eq(")
        pctl_fn = extract_function(source, "static inline u32 nvdisp_win_present_control(")
        win_upd_fn = "\n".join(
            [
                extract_function(source, "static void kms_hw_push_win_update_fliplock("),
                extract_function(source, "static void kms_hw_push_win_update("),
            ]
        )
        blank_fn = extract_function(source, "static bool kms_hw_blank_window_sync(")
        rem_sor_fn = extract_function(source, "static u32 kms_hw_remaining_sor_mask_proto(")
        has_olut_fn = extract_function(source, "static inline bool kms_head_has_olut(")
        detach_hw_fn = extract_function(source, "static void kms_hw_push_detach_hw_head_core(")
        detach_sors_fn = extract_function(source, "static void kms_hw_push_detach_sors_core(")
        core_upd_fn = extract_function(source, "static void kms_hw_push_core_update(")
        wait_detach_fn = extract_function(source, "static bool kms_hw_wait_detach_core_armed(")
        detach_fn = extract_function(
            source, "static bool kms_hw_detach_head_core(struct nv_rs_kms_device *dev, u32 head)\n{"
        )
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
#define WRITE_ONCE(x, v) ((x) = (v))
#define pr_warn_ratelimited(...) ((void)0)
#define NV_RS_KMS_MAX_HEADS 4U
{defines}

struct nv_rs_kms_memory {{ bool is_vidmem; u64 vram_offset; u32 rm_ctxdma_handle; }};
struct nv_rs_modeset_dma_buf {{ void *cpu_va; }};
struct nv_rs_kms_head_state {{
    bool hw_active;
    bool hw_2heads1or;
    bool hw_vrr_lockout4;
    u8 hw_primary;
    u8 hw_secondary;
    bool hw_scanout_armed;
    bool hw_win_owned;
    bool hw_win_blanked;
    bool hw_ilut_armed;
    bool hw_ilut_dirty;
    bool hw_win_latch_pending;
    bool hw_vrr_enabled;
    bool hw_vrr_dirty;
    bool lut_ready;
    bool crc_notifier_ready;
    bool hw_crc_disarm_pending;
    u32 hw_dpy_id;
    u32 hw_sor;
    u32 hw_secondary_sor;
    u32 hw_sor_proto;
    bool hw_sor_claimed;
}};
struct nv_rs_kms_device {{
    bool hw_channels_ready;
    u32 num_heads;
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
struct nv_rs_kms_head_commit {{
    struct nv_rs_kms_memory *cursor_mem;
    u32 cursor_w;
}};

enum op_kind {{ OP_WIN_PUSH = 1, OP_WIN_KICK, OP_WIN_IDLE, OP_WIN_ARMED, OP_CORE_PUSH, OP_CORE_KICK, OP_CORE_IDLE }};
struct op_rec {{ enum op_kind kind; u32 off; u32 val; }};
static struct op_rec ops[512];
static u32 op_n = 0U;
static u8 mock_bar0[0x60000];
static u32 mock_win_armed_val = 0U;
static bool mock_core_idle_ok = true;
static bool mock_win_idle_ok = true;
static bool mock_win_kicked = false;
static u32 mock_win_kicked_put = 0U;
static bool mock_core_kicked = false;
static u32 mock_core_kicked_put = 0U;
static u32 mock_core_upd_put = 0U;
static bool mock_c5_null_track = false;
static bool mock_c5_saw_ctx_zero = false;
static bool mock_c5_saw_upd_zero = false;
static u32 mock_c5_upd_put = 0U;
static bool mock_c9_null_track = false;
static bool mock_c9_saw_hi_zero = false;
static bool mock_c9_saw_lo_zero = false;
static bool mock_c9_saw_upd_zero = false;
static u32 mock_c9_upd_put = 0U;

static void record_op(enum op_kind k, u32 off, u32 val) {{
    assert(op_n < 512U);
    ops[op_n].kind = k;
    ops[op_n].off = off;
    ops[op_n].val = val;
    op_n++;
}}

static inline void usleep_range(unsigned int a, unsigned int b) {{ (void)a; (void)b; }}
static inline u32 readl(const void *p) {{
    uintptr_t off = (uintptr_t)((const u8 *)p - mock_bar0);
    if (off >= NVDISP_WIN_ARMED_BAR0_BASE && off < NVDISP_WIN_ARMED_BAR0_BASE + 0x4000U) {{
        record_op(OP_WIN_ARMED, (u32)off, mock_win_armed_val);
        return mock_win_armed_val;
    }}
    return 0U;
}}
static bool nvdisp_pb_make_room(void *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 n) {{
    (void)c; (void)pb; (void)put; (void)n; return true;
}}
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 m, u32 d) {{
    *put += 8U;
    if (*(u32 *)pb->cpu_va == 1U) {{
        if (mock_c5_null_track) {{
            if (m == NVDISP_WIN_SET_CTX_DMA_ISO0 && d == 0U)
                mock_c5_saw_ctx_zero = true;
            if (m == NVDISP_WIN_UPDATE && d == NVDISP_WIN_UPDATE_RELEASE_ELV_TRUE && mock_c5_saw_ctx_zero) {{
                mock_c5_saw_upd_zero = true;
                mock_c5_upd_put = *put;
            }}
        }}
        if (mock_c9_null_track) {{
            if (m == NVDISP_WIN_SET_SURF_HI_ISO0 && d == 0U)
                mock_c9_saw_hi_zero = true;
            if (m == NVDISP_WIN_SET_SURF_LO_ISO0 && d == 0U)
                mock_c9_saw_lo_zero = true;
            if (m == NVDISP_WIN_UPDATE && d == NVDISP_WIN_UPDATE_RELEASE_ELV_TRUE &&
                mock_c9_saw_hi_zero && mock_c9_saw_lo_zero) {{
                mock_c9_saw_upd_zero = true;
                mock_c9_upd_put = *put;
            }}
        }}
        record_op(OP_WIN_PUSH, m, d);
    }} else {{
        if (m == NVDISP_CORE_UPDATE)
            mock_core_upd_put = *put;
        record_op(OP_CORE_PUSH, m, d);
    }}
}}
static void nvdisp_pb_kickoff(void *c, u32 put) {{
    uintptr_t off = (uintptr_t)((const u8 *)c - mock_bar0);
    if (off >= 0x10000U) {{
        mock_win_kicked = true;
        mock_win_kicked_put = put;
        if (mock_c5_null_track && mock_c5_saw_ctx_zero && mock_c5_saw_upd_zero &&
            mock_c5_upd_put != 0U && put >= mock_c5_upd_put)
            mock_win_armed_val = 0U;
        if (mock_c9_null_track && mock_c9_saw_hi_zero &&
            mock_c9_saw_lo_zero && mock_c9_saw_upd_zero &&
            mock_c9_upd_put != 0U && put >= mock_c9_upd_put)
            mock_win_armed_val = 0U;
        record_op(OP_WIN_KICK, (u32)off, put);
    }} else {{
        mock_core_kicked = true;
        mock_core_kicked_put = put;
        record_op(OP_CORE_KICK, (u32)off, put);
    }}
}}
static bool nvdisp_pb_wait_idle(void *c, u32 put) {{
    uintptr_t off = (uintptr_t)((const u8 *)c - mock_bar0);
    if (off >= 0x10000U) {{
        record_op(OP_WIN_IDLE, (u32)off, put);
        return mock_win_idle_ok && mock_win_kicked && put != 0U && put == mock_win_kicked_put;
    }}
    record_op(OP_CORE_IDLE, (u32)off, put);
    return mock_core_idle_ok && mock_core_kicked && put != 0U &&
           mock_core_upd_put != 0U && mock_core_kicked_put >= mock_core_upd_put &&
           put == mock_core_kicked_put;
}}

static void kms_audio_disable_head(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, bool pre_modeset) {{
    (void)d; (void)hs; (void)pre_modeset;
}}
static void kms_vrr_clear_elv_block_gsp(struct nv_rs_kms_device *d, u32 id) {{ (void)d; (void)id; }}
static void kms_hw_push_vrr_core(struct nv_rs_kms_device *d, u32 hb, bool en, u16 hz) {{ (void)d; (void)hb; (void)en; (void)hz; }}

{c9_plus_fn}
{cursor_size_fn}
{pctl_fn}
{disabled_fn}
{cursor_core_fn}
{poll_fn}
{win_upd_fn}
{blank_fn}
{rem_sor_fn}
{has_olut_fn}
{detach_hw_fn}
{detach_sors_fn}
{core_upd_fn}
{wait_detach_fn}
{detach_fn}

int main(void) {{
    struct nv_rs_kms_device dev;
    u32 core_tag = 0U, win_tag = 1U;
    u32 i;
    int win_iso_idx = -1, win_upd_idx = -1, win_kick_idx = -1, win_idle_idx = -1, win_armed_idx = -1;
    int core_first_idx = -1, core_upd_idx = -1, core_kick_idx = -1, core_idle_idx = -1;
    bool saw_win_iso = false, saw_win_ctrl = false, saw_win_upd = false;
    bool saw_cur_disabled = false, saw_sor_clear = false, saw_dpy_clear = false, saw_owner_none = false;

    /* Case 1: Turing TU106 (C57D/C57E) active head 0 detach starts with a nonzero ARMED
     * context handle, clears it ONLY when Window kickoff submits SET_CTX_DMA_ISO0=0 before
     * NVDISP_WIN_UPDATE, confirms ARMED==0 strictly BEFORE Core detach, submits OP_CORE_KICK
     * after Core UPDATE with matching OP_CORE_IDLE PUT, clears cursor (0xcf) + SOR +
     * DISPLAY_ID0, and NEVER writes OWNER_NONE (0x0f) to WIN_SET_CTRL. */
    memset(&dev, 0, sizeof(dev));
    dev.hw_channels_ready = true;
    dev.num_heads = 4U;
    dev.caps.core_channel_class = 0xc57dU;
    dev.caps.window_channel_class = 0xc57eU;
    dev.caps.max_sors = 4U;
    dev.disp_bar0 = mock_bar0;
    dev.core_pb.cpu_va = &core_tag;
    dev.win_pb[0].cpu_va = &win_tag;
    dev.win_ready[0] = true;
    dev.heads[0].hw_active = true;
    dev.heads[0].crc_notifier_ready = true;
    dev.heads[0].hw_crc_disarm_pending = false;
    dev.heads[0].hw_sor = 2U;
    dev.heads[0].hw_sor_proto = NVDISP_SOR_PROTO_DP_A;
    dev.heads[0].hw_sor_claimed = true;
    op_n = 0U;
    mock_win_kicked = false;
    mock_core_kicked = false;
    mock_win_armed_val = 0xfeed0002U;
    mock_c5_null_track = true;
    mock_c5_saw_ctx_zero = false;
    mock_c5_saw_upd_zero = false;
    mock_c5_upd_put = 0U;
    mock_win_idle_ok = true;
    mock_core_idle_ok = true;
    assert(kms_hw_detach_head_core(&dev, 0U));
    mock_c5_null_track = false;
    assert(mock_c5_saw_ctx_zero && mock_c5_saw_upd_zero && mock_c5_upd_put != 0U &&
           mock_win_kicked_put >= mock_c5_upd_put && mock_win_armed_val == 0U);
    assert(!dev.heads[0].hw_win_blanked);
    for (i = 0; i < op_n; i++) {{
        if (ops[i].kind == OP_WIN_PUSH && ops[i].off == NVDISP_WIN_SET_CTX_DMA_ISO0 && ops[i].val == 0U) {{
            saw_win_iso = true;
            win_iso_idx = (int)i;
        }}
        if (ops[i].kind == OP_WIN_PUSH && ops[i].off == NVDISP_WIN_SET_CONTROL &&
            ops[i].val == NVDISP_WIN_PRESENT_MIN_INTERVAL_1)
            saw_win_ctrl = true;
        if (ops[i].kind == OP_WIN_PUSH && ops[i].off == NVDISP_WIN_UPDATE &&
            ops[i].val == NVDISP_WIN_UPDATE_RELEASE_ELV_TRUE) {{
            saw_win_upd = true;
            win_upd_idx = (int)i;
        }}
        if (ops[i].kind == OP_WIN_KICK)
            win_kick_idx = (int)i;
        if (ops[i].kind == OP_WIN_IDLE)
            win_idle_idx = (int)i;
        if (ops[i].kind == OP_WIN_ARMED) {{
            assert(ops[i].val == 0U);
            if (ops[i].off == NVDISP_WIN_ARMED_BAR0_BASE + NVDISP_WIN_SET_CTX_DMA_ISO0)
                win_armed_idx = (int)i;
            else
                assert(ops[i].off == NVDISP_WIN_ARMED_BAR0_BASE + NVDISP_WIN_SET_CTX_ILUT);
        }}
        if (ops[i].kind == OP_CORE_PUSH) {{
            if (core_first_idx < 0) core_first_idx = (int)i;
            if (ops[i].off == NVDISP_CORE_UPDATE &&
                ops[i].val == NVDISP_CORE_UPDATE_RELEASE_ELV_TRUE)
                core_upd_idx = (int)i;
            if (ops[i].off >= NVDISP_CORE_WIN_SET_CTRL_BASE &&
                ops[i].off < NVDISP_CORE_WIN_SET_CTRL_BASE + NV_RS_KMS_MAX_HEADS * 2U * 0x80U &&
                ((ops[i].off - NVDISP_CORE_WIN_SET_CTRL_BASE) % 0x80U) == 0U &&
                ops[i].val == 0x0fU)
                saw_owner_none = true;
            if (ops[i].off == NVDISP_CORE_HEAD_BASE + NVDISP_HEAD_SET_CTRL_CURSOR && ops[i].val == 0xcfU)
                saw_cur_disabled = true;
            if (ops[i].off == NVDISP_CORE_SOR_SET_CTRL_BASE + 2U * 0x20U && ops[i].val == 0U)
                saw_sor_clear = true;
            if (ops[i].off == NVDISP_CORE_HEAD_BASE + NVDISP_HEAD_SET_DISPLAY_ID0 && ops[i].val == 0U)
                saw_dpy_clear = true;
        }}
        if (ops[i].kind == OP_CORE_KICK) {{
            assert(ops[i].val == dev.core_put);
            core_kick_idx = (int)i;
        }}
        if (ops[i].kind == OP_CORE_IDLE) {{
            assert(ops[i].val == dev.core_put);
            core_idle_idx = (int)i;
        }}
    }}
    assert(saw_win_iso && saw_win_ctrl && saw_win_upd);
    assert(win_iso_idx >= 0 && win_upd_idx > win_iso_idx && win_kick_idx > win_upd_idx &&
           win_idle_idx > win_kick_idx && win_armed_idx > win_idle_idx);
    assert(core_first_idx > win_armed_idx && core_upd_idx >= core_first_idx &&
           core_kick_idx > core_upd_idx && core_idle_idx > core_kick_idx);
    assert(saw_cur_disabled && saw_sor_clear && saw_dpy_clear && !saw_owner_none);
    /* Normal detach with crc_notifier_ready=true and hw_crc_disarm_pending=false MUST NOT
     * emit HEAD_SET_CRC_CONTROL or HEAD_SET_CONTEXT_DMA_CRC (stock BlankHeadEvo). */
    for (i = 0; i < op_n; i++) {{
        if (ops[i].kind == OP_CORE_PUSH) {{
            assert(ops[i].off != NVDISP_CORE_HEAD_BASE + NVDISP_HEAD_SET_CRC_CONTROL);
            assert(ops[i].off != NVDISP_CORE_HEAD_BASE + NVDISP_HEAD_SET_CONTEXT_DMA_CRC);
        }}
    }}
    /* When hw_crc_disarm_pending=true, detach clears CONTEXT_DMA_CRC=0 BEFORE CRC_CONTROL=0
     * (stock EvoStopHeadCRC32CaptureC3) and clears hw_crc_disarm_pending on success. */
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_crc_disarm_pending = true;
    op_n = 0U;
    assert(kms_hw_detach_head_core(&dev, 0U));
    assert(!dev.heads[0].hw_crc_disarm_pending);
    {{
        int crc_dma_idx = -1, crc_ctrl_idx = -1;
        for (i = 0; i < op_n; i++) {{
            if (ops[i].kind == OP_CORE_PUSH &&
                ops[i].off == NVDISP_CORE_HEAD_BASE + NVDISP_HEAD_SET_CONTEXT_DMA_CRC &&
                ops[i].val == 0U)
                crc_dma_idx = (int)i;
            if (ops[i].kind == OP_CORE_PUSH &&
                ops[i].off == NVDISP_CORE_HEAD_BASE + NVDISP_HEAD_SET_CRC_CONTROL &&
                ops[i].val == 0U)
                crc_ctrl_idx = (int)i;
        }}
        assert(crc_dma_idx >= 0 && crc_ctrl_idx > crc_dma_idx);
    }}

    /* Case 2: Shared SOR keeps other active head bit AND surviving head's protocol when detaching head 0. */
    dev.heads[0].hw_active = true;
    dev.heads[0].crc_notifier_ready = true;
    dev.heads[0].hw_crc_disarm_pending = false;
    dev.heads[0].hw_sor = 2U;
    dev.heads[0].hw_sor_proto = NVDISP_SOR_PROTO_SINGLE_TMDS_A;
    dev.heads[0].hw_sor_claimed = true;
    dev.heads[1].hw_active = true;
    dev.heads[1].hw_primary = 1U;
    dev.heads[1].hw_sor = 2U;
    dev.heads[1].hw_sor_proto = NVDISP_SOR_PROTO_DP_A;
    dev.heads[1].hw_sor_claimed = true;
    op_n = 0U;
    assert(kms_hw_detach_head_core(&dev, 0U));
    saw_sor_clear = false;
    for (i = 0; i < op_n; i++) {{
        if (ops[i].kind == OP_CORE_PUSH &&
            ops[i].off == NVDISP_CORE_SOR_SET_CTRL_BASE + 2U * 0x20U &&
            ops[i].val == (((NVDISP_SOR_PROTO_DP_A & 0xfU) << 8) | (1U << 1)))
            saw_sor_clear = true;
    }}
    assert(saw_sor_clear);

    /* Case 3: Window ARMED ISO0 timeout aborts BEFORE any Core push. */
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_win_blanked = false;
    op_n = 0U;
    mock_win_armed_val = 0xdeadbeefU;
    assert(!kms_hw_detach_head_core(&dev, 0U));
    assert(!dev.heads[0].hw_win_blanked);
    for (i = 0; i < op_n; i++)
        assert(ops[i].kind != OP_CORE_PUSH && ops[i].kind != OP_CORE_KICK);

    /* Case 4: Head 0 is sole SOR owner; Window blank succeeds, Core idle times out ->
     * BOTH hw_win_blanked AND hw_sor_claimed stay true so the retry skips redundant Window
     * blank, emits SOR clear before Core UPDATE -> kickoff -> idle wait, and clears the claim. */
    dev.heads[1].hw_active = false;
    dev.heads[1].hw_sor_claimed = false;
    dev.heads[0].hw_active = true;
    dev.heads[0].crc_notifier_ready = true;
    dev.heads[0].hw_crc_disarm_pending = false;
    dev.heads[0].hw_sor = 2U;
    dev.heads[0].hw_sor_proto = NVDISP_SOR_PROTO_DP_A;
    dev.heads[0].hw_sor_claimed = true;
    dev.heads[0].hw_win_blanked = false;
    mock_win_armed_val = 0U;
    mock_core_idle_ok = false;
    op_n = 0U;
    assert(!kms_hw_detach_head_core(&dev, 0U));
    assert(dev.heads[0].hw_win_blanked);
    assert(dev.heads[0].hw_sor_claimed);
    {{
        u32 retry_core_put_before = dev.core_put;
        int retry_sor_clear_idx = -1;
        int retry_core_upd_idx = -1, retry_core_kick_idx = -1, retry_core_idle_idx = -1;
        u32 retry_core_kick_put = 0U, retry_core_idle_put = 0U;

        mock_core_idle_ok = true;
        mock_core_kicked = false;
        mock_core_kicked_put = 0U;
        mock_core_upd_put = 0U;
        op_n = 0U;
        assert(kms_hw_detach_head_core(&dev, 0U));
        assert(!dev.heads[0].hw_win_blanked);
        assert(!dev.heads[0].hw_sor_claimed);
        assert(mock_core_upd_put > retry_core_put_before &&
               mock_core_kicked_put >= mock_core_upd_put &&
               dev.core_put >= mock_core_upd_put);
        for (i = 0; i < op_n; i++) {{
            assert(ops[i].kind != OP_WIN_PUSH && ops[i].kind != OP_WIN_KICK &&
                   ops[i].kind != OP_WIN_IDLE && ops[i].kind != OP_WIN_ARMED);
            if (ops[i].kind == OP_CORE_PUSH &&
                ops[i].off == NVDISP_CORE_SOR_SET_CTRL_BASE + 2U * 0x20U &&
                ops[i].val == 0U)
                retry_sor_clear_idx = (int)i;
            if (ops[i].kind == OP_CORE_PUSH &&
                ops[i].off == NVDISP_CORE_UPDATE &&
                ops[i].val == NVDISP_CORE_UPDATE_RELEASE_ELV_TRUE)
                retry_core_upd_idx = (int)i;
            if (ops[i].kind == OP_CORE_KICK) {{
                retry_core_kick_idx = (int)i;
                retry_core_kick_put = ops[i].val;
            }}
            if (ops[i].kind == OP_CORE_IDLE) {{
                retry_core_idle_idx = (int)i;
                retry_core_idle_put = ops[i].val;
            }}
        }}
        assert(retry_sor_clear_idx >= 0 && retry_core_upd_idx > retry_sor_clear_idx &&
               retry_core_kick_idx > retry_core_upd_idx &&
               retry_core_idle_idx > retry_core_kick_idx);
        assert(retry_core_kick_put == dev.core_put && retry_core_idle_put == retry_core_kick_put);
    }}

    /* Case 5: Blackwell (C97D/C97E) starts with an enabled nonzero descriptor, emits BOTH
     * zero-valued SURF_HI_ISO0 and SURF_LO_ISO0 before Window kickoff covering UPDATE PUT,
     * transitions mock ARMED to 0 only after that submission, and succeeds after that transition. */
    dev.caps.core_channel_class = 0xc97dU;
    dev.caps.window_channel_class = 0xc97eU;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_scanout_armed = true;
    dev.heads[0].hw_win_blanked = false;
    op_n = 0U;
    mock_win_kicked = false;
    mock_core_kicked = false;
    mock_win_armed_val = 0x12340005U; /* Enabled VALID=1 | VIDMEM=0x4 nonzero descriptor */
    mock_c9_null_track = true;
    mock_c9_saw_hi_zero = false;
    mock_c9_saw_lo_zero = false;
    mock_c9_saw_upd_zero = false;
    mock_c9_upd_put = 0U;
    assert(kms_hw_detach_head_core(&dev, 0U));
    mock_c9_null_track = false;
    assert(mock_c9_saw_hi_zero && mock_c9_saw_lo_zero && mock_c9_saw_upd_zero &&
           mock_c9_upd_put != 0U && mock_win_kicked_put >= mock_c9_upd_put &&
           mock_win_armed_val == 0U);
    assert(!dev.heads[0].hw_scanout_armed);
    {{
        int hi_idx = -1, lo_idx = -1, c9_win_upd_idx = -1, c9_win_kick_idx = -1, c9_armed_idx = -1, c9_core_kick_idx = -1;

        for (i = 0; i < op_n; i++) {{
            if (ops[i].kind == OP_WIN_PUSH && ops[i].off == NVDISP_WIN_SET_SURF_HI_ISO0 && ops[i].val == 0U)
                hi_idx = (int)i;
            if (ops[i].kind == OP_WIN_PUSH && ops[i].off == NVDISP_WIN_SET_SURF_LO_ISO0 && ops[i].val == 0U)
                lo_idx = (int)i;
            if (ops[i].kind == OP_WIN_PUSH && ops[i].off == NVDISP_WIN_UPDATE &&
                ops[i].val == NVDISP_WIN_UPDATE_RELEASE_ELV_TRUE)
                c9_win_upd_idx = (int)i;
            if (ops[i].kind == OP_WIN_KICK)
                c9_win_kick_idx = (int)i;
            if (ops[i].kind == OP_WIN_ARMED &&
                ops[i].off == NVDISP_WIN_ARMED_BAR0_BASE + NVDISP_WIN_SET_SURF_LO_ISO0 &&
                ops[i].val == 0U)
                c9_armed_idx = (int)i;
            if (ops[i].kind == OP_CORE_KICK)
                c9_core_kick_idx = (int)i;
        }}
        assert(hi_idx >= 0 && lo_idx >= 0 && c9_win_upd_idx > hi_idx &&
               c9_win_upd_idx > lo_idx && c9_win_kick_idx > c9_win_upd_idx);
        assert(c9_armed_idx > c9_win_kick_idx && c9_core_kick_idx > c9_armed_idx);
    }}

    /* Case 6: Failed replacement modeset (hw_active=false, hw_scanout_armed=true) STILL runs
     * Window blank + ARMED==0 and SOR detach before Core detach, then clears hw_scanout_armed. */
    dev.caps.core_channel_class = 0xc57dU;
    dev.caps.window_channel_class = 0xc57eU;
    dev.heads[0].hw_active = false;
    dev.heads[0].hw_scanout_armed = true;
    dev.heads[0].hw_win_blanked = false;
    dev.heads[0].hw_sor = 2U;
    dev.heads[0].hw_sor_proto = NVDISP_SOR_PROTO_DP_A;
    dev.heads[0].hw_sor_claimed = true;
    dev.heads[1].hw_active = false;
    dev.heads[1].hw_scanout_armed = false;
    dev.heads[1].hw_sor_claimed = false;
    op_n = 0U;
    assert(kms_hw_detach_head_core(&dev, 0U));
    assert(!dev.heads[0].hw_scanout_armed);
    saw_win_iso = false;
    saw_sor_clear = false;
    for (i = 0; i < op_n; i++) {{
        if (ops[i].kind == OP_WIN_ARMED &&
            ops[i].off == NVDISP_WIN_ARMED_BAR0_BASE + NVDISP_WIN_SET_CTX_DMA_ISO0)
            saw_win_iso = true;
        if (ops[i].kind == OP_CORE_PUSH &&
            ops[i].off == NVDISP_CORE_SOR_SET_CTRL_BASE + 2U * 0x20U &&
            ops[i].val == 0U)
            saw_sor_clear = true;
    }}
    assert(saw_win_iso && saw_sor_clear);

    /* Case 7: Failed first enable (hw_active=false, hw_scanout_armed=false) skips Window blank and SOR detach. */
    op_n = 0U;
    assert(kms_hw_detach_head_core(&dev, 0U));
    for (i = 0; i < op_n; i++) {{
        assert(ops[i].kind != OP_WIN_PUSH && ops[i].kind != OP_WIN_KICK && ops[i].kind != OP_WIN_ARMED);
        assert(!(ops[i].kind == OP_CORE_PUSH && ops[i].off == NVDISP_CORE_SOR_SET_CTRL_BASE + 2U * 0x20U));
    }}

    /* Case 8: Late detach after successor head superseded SOR (hw_sor_claimed=false) still blanks
     * head 0's Window and clears head 0's DISPLAY_ID0, but emits ZERO SOR_SET_CTRL[2] writes. */
    dev.heads[0].hw_active = false;
    dev.heads[0].hw_scanout_armed = true;
    dev.heads[0].hw_win_blanked = false;
    dev.heads[0].hw_sor = 2U;
    dev.heads[0].hw_sor_proto = NVDISP_SOR_PROTO_SINGLE_TMDS_A;
    dev.heads[0].hw_sor_claimed = false;
    dev.heads[1].hw_active = true;
    dev.heads[1].hw_scanout_armed = true;
    dev.heads[1].hw_sor = 2U;
    dev.heads[1].hw_sor_proto = NVDISP_SOR_PROTO_DP_A;
    dev.heads[1].hw_sor_claimed = true;
    op_n = 0U;
    assert(kms_hw_detach_head_core(&dev, 0U));
    saw_win_iso = false;
    saw_dpy_clear = false;
    for (i = 0; i < op_n; i++) {{
        if (ops[i].kind == OP_WIN_ARMED)
            saw_win_iso = true;
        if (ops[i].kind == OP_CORE_PUSH &&
            ops[i].off == NVDISP_CORE_HEAD_BASE + NVDISP_HEAD_SET_DISPLAY_ID0 && ops[i].val == 0U)
            saw_dpy_clear = true;
        assert(!(ops[i].kind == OP_CORE_PUSH &&
                 ops[i].off == NVDISP_CORE_SOR_SET_CTRL_BASE + 2U * 0x20U));
    }}
    assert(saw_win_iso && saw_dpy_clear);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "turing_c57x_detach_probe"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            subprocess.run([probe], cwd=tmp, check=True, timeout=15)

    def test_assign_sor_gsp_confirmed_vs_fallback(self):
        source = MODESET_SOURCE.read_text()
        assign_fn = "\n\n".join(
            [
                extract_function(source, "static u32 kms_assign_sor_mode_gsp("),
                extract_function(source, "static inline u32 kms_assign_sor_gsp("),
            ]
        )
        harness = f"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;

#define NV_KMS_H_DISP_COMMON 0x00080003U
#define NV0073_CMD_DFP_ASSIGN_SOR 0x00731152U
#define jiffies 0UL
#define pr_warn(...) ((void)0)
static inline void kms_warn_if_slow(const char *op, unsigned long t0, u32 a, u32 b) {{
    (void)op; (void)t0; (void)a; (void)b;
}}

struct nv_rs_kms_device {{
    u32 h_client;
    bool rm_disp_ready;
    struct {{ u32 max_sors; }} caps;
}};

static u32 mock_rm_st = 0U;
static u32 mock_sor_idx = 0U;
static u32 mock_sor_dpy_mask = 0U;
static u32 mock_sor_type = 0U;

static u32 kms_rm_control(u32 h_client, u32 h_obj, u32 cmd, void *params, u32 len) {{
    u8 *p = (u8 *)params;
    (void)h_client; (void)h_obj;
    assert(cmd == NV0073_CMD_DFP_ASSIGN_SOR && len == 80U);
    if (mock_rm_st != 0U)
        return mock_rm_st;
    if (mock_sor_idx < 4U) {{
        memcpy(p + 0x28 + mock_sor_idx * 8U, &mock_sor_dpy_mask, sizeof(u32));
        memcpy(p + 0x2c + mock_sor_idx * 8U, &mock_sor_type, sizeof(u32));
    }}
    return 0U;
}}

{assign_fn}

int main(void) {{
    struct nv_rs_kms_device dev = {{ .h_client = 0xc1d00001U, .rm_disp_ready = true, .caps = {{ .max_sors = 4U }} }};
    bool confirmed = true;
    u32 sor;

    /* 1. RM failure -> returns fallback with confirmed=false. */
    mock_rm_st = 0x56U;
    sor = kms_assign_sor_gsp(&dev, 0x2000U, 2U, &confirmed);
    assert(sor == 2U && !confirmed);

    /* 2. RM returns 0 but sorAssignList has no match -> fallback with confirmed=false. */
    mock_rm_st = 0U;
    mock_sor_idx = 1U;
    mock_sor_dpy_mask = 0x1000U;
    mock_sor_type = 1U;
    confirmed = true;
    sor = kms_assign_sor_gsp(&dev, 0x2000U, 2U, &confirmed);
    assert(sor == 2U && !confirmed);

    /* 3. RM returns matching primary SOR 3 -> returns 3 with confirmed=true. */
    mock_sor_idx = 3U;
    mock_sor_dpy_mask = 0x2000U;
    mock_sor_type = 1U;
    confirmed = false;
    sor = kms_assign_sor_gsp(&dev, 0x2000U, 2U, &confirmed);
    assert(sor == 3U && confirmed);

    /* 4. Missing h_client -> returns fallback with confirmed=false. */
    dev.h_client = 0U;
    confirmed = true;
    sor = kms_assign_sor_gsp(&dev, 0x2000U, 1U, &confirmed);
    assert(sor == 1U && !confirmed);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "assign_sor_probe"
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            subprocess.run([probe], cwd=tmp, check=True, timeout=15)

    def test_parked_scanout_backing_reclaim_across_modeset_unload(self):
        """Verify nvidia_rs.ko owns parked scanout memory and PRIME pins across modeset unload."""
        iface_source = (
            Path(__file__).resolve().parents[2]
            / "kernel-open/nvidia/modeset_iface_exports.c"
        ).read_text()
        abi_source = (
            Path(__file__).resolve().parents[2]
            / "kernel-open/nvidia-modeset/nv_rs_kms_abi.h"
        ).read_text()

        parked_mem_struct = extract_block(
            abi_source,
            "struct nv_rs_modeset_parked_scanout_mem {",
            "\tstruct device *sysmem_dma_dev;\n};",
        )
        prime_pin_struct = extract_block(
            abi_source,
            "struct nv_rs_kms_prime_pin {",
            "\tbool retained;\n};",
        )
        rm_free_struct = extract_block(
            abi_source,
            "#define NV_RS_RM_OP_FREE",
            "\tu32 status;\n};",
        )
        dma_buf_struct = extract_block(
            abi_source,
            "struct nv_rs_modeset_dma_buf {",
            "\tbool  retained;\n};",
        )
        fns = "\n".join([
            extract_function(iface_source, "void nv_rs_modeset_dma_note_gpu_quiescence(u32 gpu_id, bool quiesced)\n{"),
            extract_function(iface_source, "static bool nv_rs_dma_gpu_quiesced(u32 gpu_id)\n{"),
            extract_function(iface_source, "static bool nv_rs_dma_gpu_take_quiesced(u32 gpu_id)\n{"),
            extract_function(iface_source, "static void nv_rs_modeset_scanout_mem_release(struct nv_rs_modeset_parked_scanout_mem *pm)\n{"),
            extract_function(iface_source, "void nv_rs_modeset_prime_pin_put(struct nv_rs_kms_prime_pin *pin)\n{"),
            extract_function(iface_source, "void nv_rs_modeset_scanout_mem_park(struct nv_rs_modeset_parked_scanout_mem *pm)\n{"),
            extract_function(iface_source, "void nv_rs_modeset_prime_pin_park(struct nv_rs_kms_prime_pin *pin, u32 gpu_id, u32 h_client)\n{"),
            extract_function(iface_source, "static void nv_rs_modeset_splice_parked_scanout_gpu_locked(u32 gpu_id,\n\t\t\t\t\t\t\t   struct list_head *todo_mem,\n\t\t\t\t\t\t\t   struct list_head *todo_prime)\n{"),
            extract_function(iface_source, "static void nv_rs_modeset_free_parked_scanout_lists(u32 gpu_id,\n\t\t\t\t\t\t    struct list_head *todo_mem,\n\t\t\t\t\t\t    struct list_head *todo_prime)\n{"),
            extract_function(iface_source, "static bool nv_rs_modeset_rm_free_client(u32 h_client, u32 *out_status)\n{"),
            extract_function(iface_source, "static u32 nv_rs_modeset_release_client_buffers(u32 gpu_id, u32 h_client,\n\t\t\t\t\t\tbool verbose)\n{"),
            extract_function(iface_source, "u32 nv_rs_modeset_dma_reclaim(u32 gpu_id)\n{"),
            extract_function(iface_source, "void nv_rs_modeset_dma_release_client(u32 gpu_id, u32 h_client)\n{"),
            extract_function(iface_source, "void nv_rs_modeset_dma_drain(void)\n{"),
        ])

        harness = f"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef struct {{ unsigned int refs; }} refcount_t;
static inline bool refcount_dec_and_test(refcount_t *r) {{
    assert(r->refs > 0U);
    return --r->refs == 0U;
}}

#define __iomem
#define __force
#define NV_RS_KMS_MAX_GPUS 32U
#define NV_RS_MODESET_QUIESCED_GPUS NV_RS_KMS_MAX_GPUS
#define DMA_BIDIRECTIONAL 0
#define DMA_TO_DEVICE 1
static inline void pr_info(const char *fmt, ...) {{ (void)fmt; }}
static inline void pr_warn(const char *fmt, ...) {{ (void)fmt; }}
static inline void pr_err(const char *fmt, ...) {{ (void)fmt; }}
#define kfree(p) free(p)
#define kvfree(p) free(p)
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))

struct list_head {{ struct list_head *next, *prev; }};
#define LIST_HEAD_INIT(name) {{ &(name), &(name) }}
#define LIST_HEAD(name) struct list_head name = LIST_HEAD_INIT(name)
static inline void INIT_LIST_HEAD(struct list_head *l) {{ l->next = l; l->prev = l; }}
static inline bool list_empty(const struct list_head *l) {{ return l->next == l; }}
static inline void list_add_tail(struct list_head *n, struct list_head *head) {{
    struct list_head *prev = head->prev;
    prev->next = n; n->prev = prev; n->next = head; head->prev = n;
}}
static inline void list_del(struct list_head *e) {{
    e->prev->next = e->next; e->next->prev = e->prev;
}}
static inline void list_del_init(struct list_head *e) {{ list_del(e); INIT_LIST_HEAD(e); }}
static inline void list_move_tail(struct list_head *e, struct list_head *head) {{
    list_del(e); list_add_tail(e, head);
}}
static inline void list_splice_init(struct list_head *list, struct list_head *head) {{
    if (!list_empty(list)) {{
        struct list_head *first = list->next, *last = list->prev, *at = head->next;
        first->prev = head; head->next = first;
        last->next = at; at->prev = last;
        INIT_LIST_HEAD(list);
    }}
}}
#define list_first_entry(ptr, type, member) container_of((ptr)->next, type, member)
#define list_for_each_entry_safe(pos, n, head, member) \\
    for (pos = container_of((head)->next, __typeof__(*pos), member), \\
         n = container_of(pos->member.next, __typeof__(*pos), member); \\
         &pos->member != (head); \\
         pos = n, n = container_of(n->member.next, __typeof__(*n), member))

struct mutex {{ int locked; }};
#define DEFINE_MUTEX(x) static struct mutex x = {{0}}
static inline void mutex_lock(struct mutex *m) {{ assert(!m->locked); m->locked = 1; }}
static inline void mutex_unlock(struct mutex *m) {{ assert(m->locked); m->locked = 0; }}

struct page {{ int id; }};
struct device {{ int refs; }};
struct dma_buf {{ int refs; }};
struct dma_buf_attachment {{ struct dma_buf *dmabuf; int detached; }};
struct sg_table {{ int unmapped; }};

{dma_buf_struct}
{rm_free_struct}
{prime_pin_struct}
{parked_mem_struct}

struct nv_rs_retained_dma {{
    struct nv_rs_modeset_dma_buf buf;
    u32 gpu_id;
    u32 h_client;
    struct list_head link;
}};

enum nv_rs_dma_gpu_state {{
    NV_RS_DMA_GPU_SLOT_FREE = 0,
    NV_RS_DMA_GPU_QUIESCED,
    NV_RS_DMA_GPU_MAY_WRITE,
}};
struct nv_rs_dma_gpu_verdict {{
    u32 gpu_id;
    enum nv_rs_dma_gpu_state state;
}};

static LIST_HEAD(nv_rs_retained_dma_list);
static LIST_HEAD(nv_rs_retained_scanout_mem_list);
static LIST_HEAD(nv_rs_retained_prime_pin_list);
DEFINE_MUTEX(nv_rs_retained_dma_lock);
static struct nv_rs_dma_gpu_verdict nv_rs_dma_gpu[NV_RS_MODESET_QUIESCED_GPUS];
DEFINE_MUTEX(nv_rs_dma_gpu_lock);

static u32 vram_freed = 0, bar1_unmapped = 0, sysmem_released = 0, pages_put = 0;
static u32 sysmem_dma_unmaps = 0, sysmem_sg_frees = 0;
static u32 last_vram_freed_gpu = 0;
static u64 last_vram_freed_token = 0;
static u32 iounmap_calls = 0, vunmap_calls = 0, prime_unmaps = 0, prime_detaches = 0;
static u32 prime_buf_puts = 0, dev_puts = 0, rm_free_calls = 0;
static u32 mock_rm_free_status = 0x65U;

static void iounmap(void *p) {{ (void)p; iounmap_calls++; }}
static void vunmap(void *p) {{ (void)p; vunmap_calls++; }}
static void dma_unmap_sgtable(struct device *d, struct sg_table *s, int dir, unsigned long attrs) {{
    (void)d; (void)dir; (void)attrs;
    /* DMA unmap MUST happen before pages are put! */
    assert(pages_put == 0U && s->unmapped == 0);
    s->unmapped++;
    sysmem_dma_unmaps++;
}}
static void sg_free_table(struct sg_table *s) {{ (void)s; sysmem_sg_frees++; }}
static void put_page(struct page *p) {{ (void)p; pages_put++; }}
static void nv_rs_modeset_bar1_unmap(u32 gpu_id, u64 cookie) {{ (void)gpu_id; (void)cookie; bar1_unmapped++; }}
static void nv_rs_modeset_vram_free(u32 gpu_id, u64 token) {{
    last_vram_freed_gpu = gpu_id;
    last_vram_freed_token = token;
    vram_freed++;
}}
static void nv_rs_rmapi_os_release_kms_pages(u64 token) {{ (void)token; sysmem_released++; }}
static inline __attribute__((unused)) void nv_rs_modeset_dma_free(struct nv_rs_modeset_dma_buf *b) {{ b->os_handle = NULL; }}
static void dma_buf_unmap_attachment(struct dma_buf_attachment *a, struct sg_table *s, int d) {{
    (void)a; (void)d; s->unmapped++; prime_unmaps++;
}}
static void dma_buf_detach(struct dma_buf *b, struct dma_buf_attachment *a) {{
    (void)b; a->detached++; prime_detaches++;
}}
static void dma_buf_put(struct dma_buf *b) {{ assert(b->refs > 0); b->refs--; prime_buf_puts++; }}
static void put_device(struct device *d) {{ assert(d->refs > 0); d->refs--; dev_puts++; }}
static inline __attribute__((unused)) void nv_rs_modeset_op(void *sp, void *ops_cmd) {{
    struct nv_rs_rm_free_cmd *cmd = ops_cmd;
    (void)sp;
    rm_free_calls++;
    cmd->status = mock_rm_free_status;
}}

static void nv_rs_modeset_splice_parked_scanout_gpu_locked(u32 gpu_id, struct list_head *todo_mem, struct list_head *todo_prime);
static void nv_rs_modeset_free_parked_scanout_lists(u32 gpu_id, struct list_head *todo_mem, struct list_head *todo_prime);
struct nv_rs_modeset_retained_mem {{ u32 gpu_id; u32 h_client; u64 token; bool settled; struct list_head link; }};
struct nv_rs_modeset_parked_vram {{ u32 gpu_id; u32 h_client; u64 token; struct list_head link; }};
struct nv_rs_modeset_parked_sysmem {{ u32 gpu_id; u32 h_client; u64 token; struct list_head link; }};
struct nv_rs_modeset_parked_vrr {{ u32 gpu_id; u32 h_client; struct list_head link; }};
struct nv_rs_modeset_parked_root {{ u32 gpu_id; u32 h_client; struct list_head link; }};
struct nv_rs_settled_dsc_cleanup {{ bool active; u32 gpu_id; u32 sink_mask; u32 fec_mask; u32 fec_ready_mask; u32 power_off_mask; }};
static LIST_HEAD(nv_rs_retained_mem_list);
static LIST_HEAD(nv_rs_retained_vram_list);
static LIST_HEAD(nv_rs_retained_sysmem_list);
static LIST_HEAD(nv_rs_parked_vrr_list);
static LIST_HEAD(nv_rs_parked_root_list);
DEFINE_MUTEX(nv_rs_parked_vrr_lock);
static struct nv_rs_settled_dsc_cleanup nv_rs_settled_dsc_cleanups[NV_RS_KMS_MAX_GPUS];
static inline void nv_rs_retained_release_entry(struct nv_rs_retained_dma *r) {{ free(r); }}
static inline void nv_rs_retained_mem_record_settled(const struct nv_rs_modeset_retained_mem *m) {{ (void)m; }}
static inline void nv_rs_retained_mem_release(struct nv_rs_modeset_retained_mem *m) {{ free(m); }}
static inline void nv_rs_modeset_sysmem_release_rec(struct nv_rs_modeset_parked_sysmem *rs) {{ free(rs); }}
static inline u32 nv_rs_modeset_vrr_settle_gpu(u32 gpu_id, bool gpu_quiesced) {{ (void)gpu_id; (void)gpu_quiesced; return 0U; }}
static inline void nv_rs_modeset_vrr_unblock_client(u32 gpu_id, u32 h_client) {{ (void)gpu_id; (void)h_client; }}
static inline void nv_rs_modeset_root_clear_client(u32 gpu_id, u32 h_client) {{ (void)gpu_id; (void)h_client; }}
static bool nv_rs_modeset_rm_free_client(u32 h_client, u32 *out_status);
static u32 nv_rs_modeset_release_client_buffers(u32 gpu_id, u32 h_client, bool drop);
{fns}

static struct nv_rs_modeset_parked_scanout_mem *make_vidmem(u32 gpu, u32 cli) {{
    struct nv_rs_modeset_parked_scanout_mem *pm = calloc(1, sizeof(*pm));
    pm->gpu_id = gpu; pm->h_client = cli; pm->is_vidmem = 1U;
    pm->vram_token = ((u64)gpu << 32) | (u64)cli; pm->bar1_cookie = 0x222ULL; pm->kmap_addr = (void *)0x333;
    return pm;
}}
static struct nv_rs_modeset_parked_scanout_mem *make_sysmem(u32 gpu, u32 cli, struct device *dma_dev) {{
    static struct page p0, p1;
    struct nv_rs_modeset_parked_scanout_mem *pm = calloc(1, sizeof(*pm));
    struct sg_table *sgt = calloc(1, sizeof(*sgt));
    pm->gpu_id = gpu; pm->h_client = cli; pm->is_vidmem = 0U;
    pm->page_count = 2U;
    pm->pages = calloc(2, sizeof(struct page *));
    pm->pages[0] = &p0; pm->pages[1] = &p1;
    pm->sysmem_pin_token = 0x444ULL; pm->kmap_addr = (void *)0x555;
    pm->sysmem_dma_sgt = sgt;
    pm->sysmem_dma_dev = dma_dev;
    if (dma_dev) dma_dev->refs++;
    return pm;
}}
static struct nv_rs_kms_prime_pin *make_prime(struct dma_buf *b, struct dma_buf_attachment *a,
                                              struct sg_table *s, struct device *d) {{
    struct nv_rs_kms_prime_pin *pin = calloc(1, sizeof(*pin));
    pin->refs.refs = 1U; pin->attach = a; pin->sgt = s; pin->dev = d;
    a->dmabuf = b; b->refs = 1; d->refs = 1;
    return pin;
}}

int main(void) {{
    struct dma_buf b1 = {{0}}, b2 = {{0}}, b3 = {{0}}, b4 = {{0}};
    struct dma_buf_attachment a1 = {{0}}, a2 = {{0}}, a3 = {{0}}, a4 = {{0}};
    struct sg_table s1 = {{0}}, s2 = {{0}}, s3 = {{0}}, s4 = {{0}};
    struct device d1 = {{0}}, d2 = {{0}}, d3 = {{0}}, d4 = {{0}}, d_sys = {{0}};

    /* 1. Park vidmem + sysmem (with DMA sgt + dev ref) + PRIME on GPU 0x10 client 0xc1
     * (with NO channel DMA parked!): Failed RM FREE keeps everything parked; confirmed
     * RM FREE releases all three including sysmem_dma_sgt & sysmem_dma_dev before pages! */
    nv_rs_modeset_scanout_mem_park(make_vidmem(0x10U, 0xc1U));
    nv_rs_modeset_scanout_mem_park(make_sysmem(0x10U, 0xc1U, &d_sys));
    nv_rs_modeset_prime_pin_park(make_prime(&b1, &a1, &s1, &d1), 0x10U, 0xc1U);
    mock_rm_free_status = 0x65U;
    assert(nv_rs_modeset_dma_reclaim(0x10U) == 0U);
    assert(rm_free_calls == 1U && vram_freed == 0U && sysmem_released == 0U &&
           sysmem_dma_unmaps == 0U && d_sys.refs == 1 && prime_unmaps == 0U);
    mock_rm_free_status = 0U;
    assert(nv_rs_modeset_dma_reclaim(0x10U) == 3U);
    assert(rm_free_calls == 2U && vram_freed == 1U && bar1_unmapped == 1U && iounmap_calls == 1U);
    assert(sysmem_dma_unmaps == 1U && sysmem_sg_frees == 1U && d_sys.refs == 0);
    assert(sysmem_released == 1U && pages_put == 2U && vunmap_calls == 1U);
    assert(prime_unmaps == 1U && prime_detaches == 1U && prime_buf_puts == 1U && dev_puts == 2U);

    /* 2. nv_rs_modeset_dma_release_client releases ONLY matching (gpu_id, h_client) parked
     * scanout backing, leaving other clients on the same GPU and the same client on another GPU
     * parked until released separately. */
    {{
        struct dma_buf b2_cli = {{0}}, b2_gpu = {{0}};
        struct dma_buf_attachment a2_cli = {{0}}, a2_gpu = {{0}};
        struct sg_table s2_cli = {{0}}, s2_gpu = {{0}};
        struct device d2_cli = {{0}}, d2_gpu = {{0}};

        nv_rs_modeset_scanout_mem_park(make_vidmem(0x20U, 0xc2U));
        nv_rs_modeset_prime_pin_park(make_prime(&b2, &a2, &s2, &d2), 0x20U, 0xc2U);
        nv_rs_modeset_scanout_mem_park(make_vidmem(0x20U, 0xc9U));
        nv_rs_modeset_prime_pin_park(make_prime(&b2_cli, &a2_cli, &s2_cli, &d2_cli), 0x20U, 0xc9U);
        nv_rs_modeset_scanout_mem_park(make_vidmem(0x21U, 0xc2U));
        nv_rs_modeset_prime_pin_park(make_prime(&b2_gpu, &a2_gpu, &s2_gpu, &d2_gpu), 0x21U, 0xc2U);

        nv_rs_modeset_dma_release_client(0x20U, 0xc2U);
        assert(vram_freed == 2U && prime_unmaps == 2U);
        assert(last_vram_freed_gpu == 0x20U && last_vram_freed_token == ((0x20ULL << 32) | 0xc2ULL));
        assert(s2.unmapped == 1 && a2.detached == 1 && b2.refs == 0 && d2.refs == 0);
        assert(s2_cli.unmapped == 0 && a2_cli.detached == 0 && b2_cli.refs == 1 && d2_cli.refs == 1);
        assert(s2_gpu.unmapped == 0 && a2_gpu.detached == 0 && b2_gpu.refs == 1 && d2_gpu.refs == 1);
        assert(!list_empty(&nv_rs_retained_scanout_mem_list) &&
               !list_empty(&nv_rs_retained_prime_pin_list));

        nv_rs_modeset_dma_release_client(0x20U, 0xc9U);
        assert(vram_freed == 3U && prime_unmaps == 3U);
        assert(last_vram_freed_gpu == 0x20U && last_vram_freed_token == ((0x20ULL << 32) | 0xc9ULL));
        assert(s2_cli.unmapped == 1 && a2_cli.detached == 1 && b2_cli.refs == 0 && d2_cli.refs == 0);
        assert(s2_gpu.unmapped == 0 && a2_gpu.detached == 0 && b2_gpu.refs == 1 && d2_gpu.refs == 1);
        assert(!list_empty(&nv_rs_retained_scanout_mem_list) &&
               !list_empty(&nv_rs_retained_prime_pin_list));

        nv_rs_modeset_dma_release_client(0x21U, 0xc2U);
        assert(vram_freed == 4U && prime_unmaps == 4U);
        assert(last_vram_freed_gpu == 0x21U && last_vram_freed_token == ((0x21ULL << 32) | 0xc2ULL));
        assert(s2_gpu.unmapped == 1 && a2_gpu.detached == 1 && b2_gpu.refs == 0 && d2_gpu.refs == 0);
        assert(list_empty(&nv_rs_retained_scanout_mem_list) &&
               list_empty(&nv_rs_retained_prime_pin_list));
    }}

    /* 3. Confirmed GPU stop immediately releases already-parked scanout backing! */
    nv_rs_modeset_scanout_mem_park(make_vidmem(0x30U, 0xc3U));
    nv_rs_modeset_prime_pin_park(make_prime(&b3, &a3, &s3, &d3), 0x30U, 0xc3U);
    nv_rs_modeset_dma_note_gpu_quiescence(0x30U, false);
    assert(vram_freed == 4U && prime_unmaps == 4U);
    nv_rs_modeset_dma_note_gpu_quiescence(0x30U, true);
    assert(vram_freed == 5U && prime_unmaps == 5U);

    /* 4. Round-4 Finding 5 (PRRT_kwDOV-kH5s7DiqsV): Park-after-sweep MUST release immediately
     * when GPU stop was already confirmed (without waiting for drain or reopen)! */
    {{
        struct dma_buf b5 = {{0}};
        struct dma_buf_attachment a5 = {{0}};
        struct sg_table s5 = {{0}};
        struct device d5 = {{0}};

        nv_rs_modeset_scanout_mem_park(make_vidmem(0x30U, 0xc4U));
        nv_rs_modeset_prime_pin_park(make_prime(&b5, &a5, &s5, &d5), 0x30U, 0xc4U);
        assert(vram_freed == 6U && prime_unmaps == 6U);
        assert(list_empty(&nv_rs_retained_scanout_mem_list) &&
               list_empty(&nv_rs_retained_prime_pin_list));
    }}

    /* 5. Reopen (dma_reclaim) consumes the old confirmed-stop verdict so a new session's park
     * on GPU 0x30 stays parked until that new session is freed or confirmed stopped! */
    assert(nv_rs_modeset_dma_reclaim(0x30U) == 0U);
    nv_rs_modeset_scanout_mem_park(make_vidmem(0x30U, 0xc6U));
    assert(vram_freed == 6U && !list_empty(&nv_rs_retained_scanout_mem_list));
    mock_rm_free_status = 0U;
    assert(nv_rs_modeset_dma_reclaim(0x30U) == 1U && vram_freed == 7U);

    /* 6. Unconfirmed GPU stop keeps entries parked even across nv_rs_modeset_dma_drain()! */
    nv_rs_modeset_prime_pin_park(make_prime(&b4, &a4, &s4, &d4), 0x40U, 0xc5U);
    nv_rs_modeset_dma_note_gpu_quiescence(0x40U, false);
    nv_rs_modeset_dma_drain();
    assert(vram_freed == 7U && prime_unmaps == 6U); /* 0x40 stayed pinned! */
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "parked_scanout_probe"
            subprocess.run(
                ["cc", "-std=gnu11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                input=harness,
                text=True,
                check=True,
            )
            subprocess.run([probe], cwd=tmp, check=True, timeout=15)


if __name__ == "__main__":
    unittest.main()
