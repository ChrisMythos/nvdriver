#!/usr/bin/env python3
"""Compiled-C host regression test for DisplayPort/eDP DPMS (D0/D3) in nvidia_rs_modeset.c.

Extracts the real DP power-control, AUX-retry, sink-cap refresh, monitor-power
dispatch, and SET_DPY_ATTRIBUTE functions from nvidia_rs_modeset.c and runs
them against a mock RM / DPCD harness verifying Stock 580.178.04 parity
(nvRmSetDpmsEvo -> nvDPDeviceSetPowerState -> setPanelPowerParams -> setPowerState):

1. Native DP (DP 1.1+): DPMS OFF syncs Core, writes DPCD 0x00600 = 0x02 (D3),
   and issues NV0073_CTRL_CMD_DP_MAIN_LINK_CTRL (0x00731356, POWERDOWN) —
   never NV0073_CTRL_CMD_SPECIFIC_SET_MONITOR_POWER (0x00730295).
2. DP 1.4 extended DPRX wake timeout (DPCD 0x02211): probe caches wake_timeout_ms,
   DPMS OFF grants DPCD 0x00119 = 0x01 before writing 0x00600 = 0x02, and DPMS ON
   retries 0x00600 = 0x01 across transient AUX defers until ACK or timeout.
3. Native DP DPMS ON from D3:
   - with an active DP head: retrains the DP link in place;
   - with an active DSC head whose replanned DSC differs: tears down DSC and fails -EIO;
   - with no active head: wakes D0 without link training;
   - when already in D0: writes D0 without spurious link retraining.
4. DP 1.0 sink (DPCD rev 0x10, live): DPMS OFF returns -EOPNOTSUPP with zero
   0x00600 writes and zero MAIN_LINK_CTRL calls (attribute unchanged); DPMS ON
   succeeds as a no-op without writing 0x00600.
5. eDP (edp_dpy_mask): queries NV0073_CTRL_CMD_DP_GET_EDP_DATA (0x00731361):
   - OFF with panel on + D0 writes 0x00600 = 0x02 then MAIN_LINK_CTRL(POWERDOWN);
   - OFF with panel already off skips 0x00600 (never turns LCD_POWER back on);
   - OFF with DPCD_POWER_OFF_DISABLE skips 0x00600 and propagates MAIN_LINK_CTRL failure;
   - ON with panel off sends MAIN_LINK_CTRL(POWERUP) before 0x00600 = 0x01, then retrains.
6. Shared-SOR guard: skips MAIN_LINK_CTRL(POWERDOWN) when another active head
   shares the SOR.
7. Hard RM/AUX error on 0x00600 stops on attempt 1 (no 40-retry stall), skips
   MAIN_LINK_CTRL(POWERDOWN), returns -EIO, and rolls back the DPMS attribute.
8. Device-removing and multi-bit displayId guards return -ENODEV / -EINVAL.
9. Non-DP (HDMI/DVI) still routes to SET_MONITOR_POWER (0x00730295) only.
10. Lock discipline: every DPCD AUX call runs with commit_lock and the exact
    per-output dp_aux_lock held, and every return path releases all locks.
"""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tests/vm") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests/vm"))
from cc_helper import cc_cmd, run_probe  # noqa: E402
from test_modeset_dp_dsc import extract_function  # noqa: E402

MODESET_DIR = ROOT / "kernel-open/nvidia-modeset"
MODESET_SOURCE = MODESET_DIR / "nvidia_rs_modeset.c"

HARNESS_HEADER = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "dp_sink_caps.h"

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef int32_t s32;
typedef uint64_t u64;
typedef int64_t s64;

#define __user
#define __iomem
#define READ_ONCE(x) (x)
static inline void mock_pr_ignore(const char *fmt, ...) { (void)fmt; }
#define pr_warn(...) mock_pr_ignore(__VA_ARGS__)
#define pr_info(...) mock_pr_ignore(__VA_ARGS__)
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_KMS_H_DISP_COMMON 0x00080003U
#define NV_KMS_H_NVDISPLAY   0x00080004U
#define NVC370_CMD_GET_CHANNEL_INFO           0xc3700104U
#define NV0073_CMD_SPECIFIC_SET_MONITOR_POWER 0x00730295U
#define NV0073_CMD_DFP_GET_INFO               0x00731140U
#define NV0073_CMD_DP_AUXCH_CTRL              0x00731341U
#define NV0073_CMD_DP_MAIN_LINK_CTRL          0x00731356U
#define NV0073_CMD_DP_GET_EDP_DATA            0x00731361U
#define NV0073_DP_MAIN_LINK_CTRL_POWERDOWN             0x00000000U
#define NV0073_DP_MAIN_LINK_CTRL_POWERUP               0x00000001U
#define NV0073_DP_GET_EDP_DATA_PANEL_POWER_ON          (1U << 0)
#define NV0073_DP_GET_EDP_DATA_DPCD_POWER_OFF_DISABLE  (1U << 1)
#define NV0073_DP_GET_EDP_DATA_DPCD_POWER_STATE_D3     (1U << 2)
#define NV0073_DP_AUXCH_CMD_NATIVE_WRITE      0x08U
#define NV0073_DP_AUXCH_CMD_NATIVE_READ       0x09U
#define NV_ERR_BUSY_RETRY                     0x00000003U
#define NV_ERR_TIMEOUT                        0x00000065U
#define NV_ERR_TIMEOUT_RETRY                  0x00000066U
#define NV_DPCD_REV                           0x00000U
#define NV_DPCD14_TRAINING_AUX_RD_INTERVAL    0x0000eU
#define NV_DPCD14_EXTENDED_REV                0x02200U
#define NV_DPCD14_LTTPR_REV                   0xf0000U
#define NV_DPCD14_DSC_CAPS_BASE               0x00060U
#define NV_DPCD14_FEC_CAPABILITY              0x00090U
#define NVDISP_SOR_NONE                       0xffffffffU
#define NVDISP_SOR_PROTO_DP_A                 8U
#define NVDISP_SOR_PROTO_DP_B                 9U
#define NVDISP_SOR_PROTO_SINGLE_TMDS_A        1U
#define NV_DRM_FMT_XRGB8888                   0x34325258U
#define NV_DRM_FMT_ABGR2101010                0x30334241U
#define NV_DRM_FMT_XBGR2101010                0x30334258U
#define NV_DRM_FMT_ABGR16161616F              0x48344241U
#define NV_DRM_FMT_XBGR16161616F              0x48344258U
#define __ffs(x) ((u32)__builtin_ctz(x))

struct mutex { int held; };
static inline void mutex_lock(struct mutex *m) { assert(m->held == 0); m->held = 1; }
static inline void mutex_unlock(struct mutex *m) { assert(m->held == 1); m->held = 0; }
static inline void lockdep_assert_held(const struct mutex *m) { assert(m->held == 1); }

static struct mutex nv_rs_modeset_owner_lock;
static struct mutex nv_rs_dp_sink_lock;

static u64 mock_now_ns = 1000000000ULL;
static u64 ktime_get_boottime_ns(void) { return mock_now_ns; }
static void usleep_range(unsigned long min_us, unsigned long max_us) {
    (void)max_us;
    mock_now_ns += (u64)min_us * 1000ULL;
}
static void msleep(unsigned int ms) {
    mock_now_ns += (u64)ms * 1000000ULL;
}

struct nv_rs_kms_mode_timings {
    u32 pixel_clock_khz;
    u32 hdisplay;
    u32 htotal;
    u32 vdisplay;
};

struct nv_rs_dp_dsc_plan {
    u32 dsc_enabled;
    u32 link_bw;
    u32 lane_count;
};

struct nv_rs_kms_gpu_caps {
    u32 core_channel_class;
};

struct nv_rs_kms_head_state {
    bool hw_active;
    bool hw_detach_pending;
    bool hw_dsc_enabled;
    u32 hw_dpy_id;
    u32 hw_sor;
    u32 hw_sor_proto;
    u32 hw_fb_format;
    struct nv_rs_kms_mode_timings hw_mode;
    struct nv_rs_dp_dsc_plan hw_dsc_plan;
    struct nv_rs_dp_dsc_plan pending_dsc_plan;
};

struct nv_rs_kms_device {
    u32 h_client;
    u32 num_heads;
    u32 dp_dpy_mask;
    u32 edp_dpy_mask;
    u32 dp_link_down_mask;
    bool removing;
    bool core_ch_ready;
    struct nv_rs_kms_gpu_caps caps;
    struct nv_rs_kms_dp_sink dp_sink[32];
    u32 dp_sink_gen[32];
    struct mutex conn_probe_lock;
    struct mutex commit_lock;
    struct mutex dp_aux_lock[32];
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
};

struct nv_rs_kms_ioctl_params { u64 address; u32 size; };
struct nv_rs_nvkms_attr_valid_values { u32 flags; s64 min_or_mask; s64 max_val; };
struct nv_rs_kms_device_slot {
    u32 gpu_id, rm_device_id, num_disps, num_heads;
    struct nv_rs_kms_device *kms_dev;
};
struct nv_rs_modeset_file {
    struct mutex lock;
    bool is_owner;
    struct nv_rs_kms_device_slot slot;
};

/* Recorded RM / DPCD events. */
enum { MAX_EVENTS = 256 };
struct mock_event {
    u32 cmd;
    u32 dpy_id;
    u32 aux_cmd;
    u32 aux_addr;
    u8  aux_val;
    u32 arg;
};
static struct mock_event evs[MAX_EVENTS];
static u32 ev_n;
static struct nv_rs_kms_device *active_dev;

/* Configurable mock state. */
static u8  mock_dpcd_0e = 0x80U;
static u8  mock_dpcd_rev = 0x14U;
static u8  mock_dpcd_bw = 0x1eU;
static u8  mock_dpcd_lanes = 0x84U;
static u8  mock_dpcd_2211 = 0x00U;
static bool mock_dpcd_2211_ok = true;
static u8  mock_dpcd_600 = NV_DPCD_SET_POWER_VAL_D0_NORMAL;
static bool mock_dpcd_600_read_fail = false;
static u32 mock_dpcd_600_wr_defer_count = 0U;
static u32 mock_dpcd_600_wr_hard_err = 0U;
static u32 mock_dpcd_600_wr_attempts = 0U;
static u32 mock_dpcd_119_writes = 0U;
static u8  mock_dpcd_119_val = 0U;
static u32 mock_main_link_rc = 0U;
static u32 mock_edp_data_rc = 0U;
static u32 mock_edp_data = NV0073_DP_GET_EDP_DATA_PANEL_POWER_ON;
static u32 mock_set_monitor_power_rc = 0U;
static u32 mock_core_idle_calls = 0U;
static u32 mock_train_calls = 0U;
static bool mock_train_ok = true;
static bool mock_train_last_10bpc = false;
static bool mock_train_last_prev_dsc = false;
static struct nv_rs_dp_dsc_plan mock_train_out_plan;
static u32 mock_dsc_teardown_calls = 0U;
static s64 mock_dpms_attr = 0;

static void reset_mock(struct nv_rs_kms_device *dev) {
    memset(evs, 0, sizeof(evs));
    ev_n = 0U;
    active_dev = dev;
    mock_now_ns = 1000000000ULL;
    mock_dpcd_0e = 0x80U;
    mock_dpcd_rev = 0x14U;
    mock_dpcd_bw = 0x1eU;
    mock_dpcd_lanes = 0x84U;
    mock_dpcd_2211 = 0x00U;
    mock_dpcd_2211_ok = true;
    mock_dpcd_600 = NV_DPCD_SET_POWER_VAL_D0_NORMAL;
    mock_dpcd_600_read_fail = false;
    mock_dpcd_600_wr_defer_count = 0U;
    mock_dpcd_600_wr_hard_err = 0U;
    mock_dpcd_600_wr_attempts = 0U;
    mock_dpcd_119_writes = 0U;
    mock_dpcd_119_val = 0U;
    mock_main_link_rc = 0U;
    mock_edp_data_rc = 0U;
    mock_edp_data = NV0073_DP_GET_EDP_DATA_PANEL_POWER_ON;
    mock_set_monitor_power_rc = 0U;
    mock_core_idle_calls = 0U;
    mock_train_calls = 0U;
    mock_train_ok = true;
    mock_train_last_10bpc = false;
    mock_train_last_prev_dsc = false;
    memset(&mock_train_out_plan, 0, sizeof(mock_train_out_plan));
    mock_dsc_teardown_calls = 0U;
    mock_dpms_attr = 0;
}

static void record_ev(u32 cmd, u32 dpy_id, u32 aux_cmd, u32 aux_addr, u8 aux_val, u32 arg) {
    if (ev_n < MAX_EVENTS) {
        evs[ev_n].cmd = cmd;
        evs[ev_n].dpy_id = dpy_id;
        evs[ev_n].aux_cmd = aux_cmd;
        evs[ev_n].aux_addr = aux_addr;
        evs[ev_n].aux_val = aux_val;
        evs[ev_n].arg = arg;
        ev_n++;
    }
}

static void kms_dp_log_connect_state(struct nv_rs_kms_device *d, u32 dpy, u32 c, u32 st) {
    (void)d; (void)dpy; (void)c; (void)st;
}
static void kms_dp_log_caps(u32 dpy, u8 a, bool eb, u8 bb, u8 bl, bool bo,
                            u8 xbw, u8 xl, bool xo, u32 bw, u32 ln, bool live) {
    (void)dpy; (void)a; (void)eb; (void)bb; (void)bl; (void)bo;
    (void)xbw; (void)xl; (void)xo; (void)bw; (void)ln; (void)live;
}
static int kms_dp_read_rx_uhbr_mask_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 *out) {
    (void)d; (void)dpy; *out = 0U; return -ENODEV;
}
static bool kms_dp_teardown_dsc_locked(struct nv_rs_kms_device *d, u32 dpy) {
    (void)d; (void)dpy;
    mock_dsc_teardown_calls++;
    return true;
}
static bool kms_train_dp_link_locked(struct nv_rs_kms_device *dev, u32 dpy_id,
                                     u32 sor, u32 head, u32 sor_proto,
                                     const struct nv_rs_kms_mode_timings *mode,
                                     u64 pclk_hz, bool is_10bpc,
                                     bool prev_dsc_enabled,
                                     struct nv_rs_dp_dsc_plan *out_plan) {
    (void)sor; (void)head; (void)sor_proto; (void)mode; (void)pclk_hz;
    assert(dev == active_dev);
    lockdep_assert_held(&dev->commit_lock);
    assert(dpy_id != 0U && (dpy_id & (dpy_id - 1U)) == 0U);
    lockdep_assert_held(&dev->dp_aux_lock[__ffs(dpy_id)]);
    mock_train_calls++;
    mock_train_last_10bpc = is_10bpc;
    mock_train_last_prev_dsc = prev_dsc_enabled;
    if (out_plan)
        *out_plan = mock_train_out_plan;
    return mock_train_ok;
}

static u32 kms_rm_control(u32 h_client, u32 h_object, u32 cmd, void *params, u32 size) {
    u8 *p = (u8 *)params;

    assert(h_client != 0U);
    if (cmd == NVC370_CMD_GET_CHANNEL_INFO) {
        u32 *w = (u32 *)params;
        assert(h_object == NV_KMS_H_NVDISPLAY && size == 20U);
        mock_core_idle_calls++;
        record_ev(cmd, 0U, 0U, 0U, 0U, w[1]);
        w[4] = 1U; /* STATE_IDLE */
        return 0U;
    }
    if (cmd == NV0073_CMD_SPECIFIC_SET_MONITOR_POWER) {
        u32 dpy = 0U, pwr = 0U;
        assert(h_object == NV_KMS_H_DISP_COMMON && size == 20U);
        memcpy(&dpy, p + 4, 4);
        memcpy(&pwr, p + 8, 4);
        record_ev(cmd, dpy, 0U, 0U, 0U, pwr);
        return mock_set_monitor_power_rc;
    }
    if (cmd == NV0073_CMD_DP_MAIN_LINK_CTRL) {
        u32 *w = (u32 *)params;
        assert(h_object == NV_KMS_H_DISP_COMMON && size == 12U);
        assert(w[0] == 0U);
        record_ev(cmd, w[1], 0U, 0U, 0U, w[2]);
        return mock_main_link_rc;
    }
    if (cmd == NV0073_CMD_DP_GET_EDP_DATA) {
        u32 *w = (u32 *)params;
        assert(h_object == NV_KMS_H_DISP_COMMON && size == 12U);
        assert(w[0] == 0U);
        record_ev(cmd, w[1], 0U, 0U, 0U, mock_edp_data);
        if (mock_edp_data_rc != 0U)
            return mock_edp_data_rc;
        w[2] = mock_edp_data;
        return 0U;
    }
    if (cmd == NV0073_CMD_DFP_GET_INFO) {
        assert(size == 16U);
        return 0U;
    }
    if (cmd == NV0073_CMD_DP_AUXCH_CTRL) {
        u32 dpy = 0U, aux_cmd = 0U, addr = 0U, sz_in = 0U;
        u32 sz_out = 0U, reply = 0U, retry_ms = 0U;
        assert(h_object == NV_KMS_H_DISP_COMMON && size == 48U);
        memcpy(&dpy, p + 0x04, 4);
        memcpy(&aux_cmd, p + 0x0c, 4);
        memcpy(&addr, p + 0x10, 4);
        memcpy(&sz_in, p + 0x24, 4);
        /* Verify exact per-display dp_aux_lock is held on every AUX transfer. */
        assert(active_dev != NULL);
        assert(dpy != 0U && (dpy & (dpy - 1U)) == 0U);
        assert(active_dev->dp_aux_lock[__ffs(dpy)].held == 1);

        u32 len = sz_in + 1U;
        if (aux_cmd == NV0073_DP_AUXCH_CMD_NATIVE_READ) {
            memset(p + 0x14, 0, 16);
            if (addr == NV_DPCD14_TRAINING_AUX_RD_INTERVAL) {
                p[0x14] = mock_dpcd_0e;
            } else if (addr == NV_DPCD_REV || addr == NV_DPCD14_EXTENDED_REV) {
                p[0x14] = mock_dpcd_rev;
                p[0x15] = mock_dpcd_bw;
                p[0x16] = mock_dpcd_lanes;
            } else if (addr == NV_DPCD14_EXTENDED_DPRX_SLEEP_WAKE_TIMEOUT_REQUEST) {
                if (!mock_dpcd_2211_ok)
                    return 0x1fU;
                p[0x14] = mock_dpcd_2211;
            } else if (addr == NV_DPCD_SET_POWER) {
                record_ev(cmd, dpy, aux_cmd, addr, mock_dpcd_600, 0U);
                if (mock_dpcd_600_read_fail)
                    return NV_ERR_TIMEOUT;
                p[0x14] = mock_dpcd_600;
            } else {
                return 0x1fU;
            }
            sz_out = len;
            memcpy(p + 0x24, &sz_out, 4);
            memcpy(p + 0x28, &reply, 4);
            return 0U;
        }
        if (aux_cmd == NV0073_DP_AUXCH_CMD_NATIVE_WRITE) {
            u8 val = p[0x14];
            if (addr == NV_DPCD_EXTENDED_DPRX_WAKE_TIMEOUT) {
                mock_dpcd_119_writes++;
                mock_dpcd_119_val = val;
                record_ev(cmd, dpy, aux_cmd, addr, val, 0U);
                sz_out = len;
                memcpy(p + 0x24, &sz_out, 4);
                memcpy(p + 0x28, &reply, 4);
                return 0U;
            }
            if (addr == NV_DPCD_SET_POWER) {
                mock_dpcd_600_wr_attempts++;
                record_ev(cmd, dpy, aux_cmd, addr, val, mock_dpcd_600_wr_attempts);
                if (mock_dpcd_600_wr_hard_err != 0U)
                    return mock_dpcd_600_wr_hard_err;
                if (mock_dpcd_600_wr_defer_count > 0U) {
                    mock_dpcd_600_wr_defer_count--;
                    reply = 0x2U;
                    retry_ms = 1U;
                    memcpy(p + 0x24, &sz_out, 4);
                    memcpy(p + 0x28, &reply, 4);
                    memcpy(p + 0x2c, &retry_ms, 4);
                    return NV_ERR_TIMEOUT;
                }
                mock_dpcd_600 = val;
                sz_out = len;
                memcpy(p + 0x24, &sz_out, 4);
                memcpy(p + 0x28, &reply, 4);
                return 0U;
            }
            return 0x1fU;
        }
    }
    return 0x1fU;
}

static unsigned long copy_from_user(void *dst, const void *src, unsigned long n) {
    memcpy(dst, src, n);
    return 0UL;
}
static unsigned long copy_to_user(void *dst, const void *src, unsigned long n) {
    memcpy(dst, src, n);
    return 0UL;
}
static void nv_rs_kms_client_dpy_attr(struct nv_rs_modeset_file *f, u32 *h, u32 *attr) {
    (void)f; (void)h; (void)attr;
}
static int nv_rs_nvkms_validate_set_dpy_attribute(u64 a, u32 s, u32 d, u32 h, u32 dpy) {
    (void)a; (void)s; (void)d; (void)h; (void)dpy; return 0;
}
static bool nv_rs_modeset_find_conn_type(struct nv_rs_modeset_file *f, u32 d, u32 h,
                                         u32 dpy, u32 *rm, u32 *ct) {
    (void)f; (void)d; (void)h; (void)dpy;
    if (rm) *rm = 0U;
    if (ct) *ct = 1U;
    return true;
}
static int nv_rs_nvkms_dpy_attr_valid(u32 attr, struct nv_rs_nvkms_attr_valid_values *vv) {
    (void)attr; vv->flags = 2U; vv->min_or_mask = 0; vv->max_val = 3; return 0;
}
static struct nv_rs_kms_device_slot *nv_rs_modeset_find_device_locked(
    struct nv_rs_modeset_file *f, u32 h) {
    (void)h; return &f->slot;
}
static bool nv_rs_modeset_is_owner_locked(struct nv_rs_modeset_file *f,
                                          struct nv_rs_kms_device_slot *s) {
    (void)s; return f->is_owner;
}
static bool nv_rs_modeset_perm_has_dpy_locked(struct nv_rs_modeset_file *f,
                                              struct nv_rs_kms_device_slot *s,
                                              u32 dh, u32 dpy) {
    (void)f; (void)s; (void)dh; (void)dpy; return false;
}
static int nv_rs_nvkms_dpy_attr_get(u32 r, u32 dpy, u32 attr, s64 *val) {
    (void)r; (void)dpy; assert(attr == 29U); *val = mock_dpms_attr; return 0;
}
static int nv_rs_nvkms_dpy_attr_set(u32 r, u32 dpy, u32 attr, s64 val) {
    (void)r; (void)dpy; assert(attr == 29U); mock_dpms_attr = val; return 0;
}
"""

HARNESS_MAIN = r"""
static void assert_all_locks_released(const struct nv_rs_kms_device *dev,
                                      const struct nv_rs_modeset_file *mf) {
    assert(nv_rs_modeset_owner_lock.held == 0);
    assert(nv_rs_dp_sink_lock.held == 0);
    assert(mf->lock.held == 0);
    assert(dev->commit_lock.held == 0);
    assert(dev->conn_probe_lock.held == 0);
    for (u32 i = 0U; i < 32U; i++)
        assert(dev->dp_aux_lock[i].held == 0);
}

static long send_dpms(struct nv_rs_modeset_file *mf, u32 dpy_id, s64 val) {
    struct { u32 dev_h, disp_h, dpy_id, attr; s64 val; u32 out_pad[2]; } req;
    struct nv_rs_kms_ioctl_params ip;

    memset(&req, 0, sizeof(req));
    req.dev_h = 1U;
    req.disp_h = 1U;
    req.dpy_id = dpy_id;
    req.attr = 29U;
    req.val = val;
    ip.address = (u64)(uintptr_t)&req;
    ip.size = 32U;
    return nv_rs_modeset_set_dpy_attribute(mf, &ip);
}

static void seed_sink(struct nv_rs_kms_device *dev, u32 dpy_id) {
    u32 gen = kms_dp_sink_begin_obs(dev, dpy_id);
    mutex_lock(kms_dp_aux_mutex(dev, dpy_id));
    kms_dp_refresh_sink_caps_locked(dev, dpy_id, true, gen);
    mutex_unlock(kms_dp_aux_mutex(dev, dpy_id));
}

int main(void) {
    struct nv_rs_kms_device dev;
    struct nv_rs_modeset_file mf;
    const u32 DP = 0x0800U;   /* bit 11 */
    const u32 EDP = 0x1000U;  /* bit 12 */
    const u32 HDMI = 0x0400U; /* bit 10 */

    memset(&dev, 0, sizeof(dev));
    memset(&mf, 0, sizeof(mf));
    dev.h_client = 0xc1d00001U;
    dev.num_heads = 2U;
    dev.dp_dpy_mask = DP | EDP;
    dev.edp_dpy_mask = EDP;
    dev.core_ch_ready = true;
    dev.caps.core_channel_class = 0xc57dU;
    mf.is_owner = true;
    mf.slot.num_disps = 1U;
    mf.slot.num_heads = 2U;
    mf.slot.kms_dev = &dev;

    /* 1. Native DP 1.4 with extended wake timeout (0x2211 = 3 -> 60 ms):
     *    DPMS OFF grants 0x00119 = 1, writes 0x00600 = 2 (D3), calls MAIN_LINK_CTRL(POWERDOWN),
     *    syncs Core, and never calls SET_MONITOR_POWER (0x00730295). */
    reset_mock(&dev);
    mock_dpcd_rev = 0x14U;
    mock_dpcd_2211 = 3U; /* 60 ms */
    seed_sink(&dev, DP);
    assert(dev.dp_sink[11].state == KMS_DP_SINK_LIVE);
    assert(dev.dp_sink[11].dpcd_rev == 0x14U);
    assert(dev.dp_sink[11].wake_timeout_ms == 60U);
    ev_n = 0U;
    assert(send_dpms(&mf, DP, 3) == 0);
    assert(mock_dpms_attr == 3);
    assert(mock_core_idle_calls == 1U);
    assert(mock_dpcd_119_writes == 1U && mock_dpcd_119_val == 1U);
    assert(mock_dpcd_600 == NV_DPCD_SET_POWER_VAL_D3_PWRDWN);
    {
        bool saw_119 = false, saw_600_d3 = false, saw_ml_off = false, saw_mon_pwr = false;
        u32 idx_119 = 0U, idx_600 = 0U, idx_ml = 0U;
        for (u32 i = 0U; i < ev_n; i++) {
            if (evs[i].cmd == NV0073_CMD_DP_AUXCH_CTRL &&
                evs[i].aux_cmd == NV0073_DP_AUXCH_CMD_NATIVE_WRITE &&
                evs[i].aux_addr == NV_DPCD_EXTENDED_DPRX_WAKE_TIMEOUT) {
                saw_119 = true; idx_119 = i;
            }
            if (evs[i].cmd == NV0073_CMD_DP_AUXCH_CTRL &&
                evs[i].aux_cmd == NV0073_DP_AUXCH_CMD_NATIVE_WRITE &&
                evs[i].aux_addr == NV_DPCD_SET_POWER &&
                evs[i].aux_val == NV_DPCD_SET_POWER_VAL_D3_PWRDWN) {
                saw_600_d3 = true; idx_600 = i;
            }
            if (evs[i].cmd == NV0073_CMD_DP_MAIN_LINK_CTRL &&
                evs[i].arg == NV0073_DP_MAIN_LINK_CTRL_POWERDOWN) {
                saw_ml_off = true; idx_ml = i;
            }
            if (evs[i].cmd == NV0073_CMD_SPECIFIC_SET_MONITOR_POWER)
                saw_mon_pwr = true;
        }
        assert(saw_119 && saw_600_d3 && saw_ml_off && !saw_mon_pwr);
        assert(idx_119 < idx_600 && idx_600 < idx_ml);
    }
    assert_all_locks_released(&dev, &mf);

    /* 2. Native DP DPMS ON from D3 with transient AUX defers and an active DP head:
     *    retries 0x00600 = 1 until ACK, then retrains active head 0. */
    mock_dpcd_600_wr_defer_count = 6U;
    mock_dpcd_600_wr_attempts = 0U;
    mock_train_calls = 0U;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = DP;
    dev.heads[0].hw_sor = 1U;
    dev.heads[0].hw_sor_proto = NVDISP_SOR_PROTO_DP_A;
    dev.heads[0].hw_fb_format = NV_DRM_FMT_ABGR2101010;
    dev.heads[0].hw_mode.hdisplay = 2560U;
    dev.heads[0].hw_mode.htotal = 2720U;
    dev.heads[0].hw_mode.vdisplay = 1440U;
    dev.heads[0].hw_mode.pixel_clock_khz = 592000U;
    assert(send_dpms(&mf, DP, 0) == 0);
    assert(mock_dpms_attr == 0);
    assert(mock_dpcd_600 == NV_DPCD_SET_POWER_VAL_D0_NORMAL);
    assert(mock_dpcd_600_wr_attempts == 7U);
    assert(mock_train_calls == 1U && mock_train_last_10bpc && !mock_train_last_prev_dsc);
    assert((dev.dp_link_down_mask & DP) == 0U);
    assert_all_locks_released(&dev, &mf);

    /* 2b. Failed retrain on DPMS ON keeps dp_link_down_mask armed so the next DPMS ON
     *     retry still retrains even though DPCD 0x00600 now reads D0. */
    assert(send_dpms(&mf, DP, 3) == 0);
    assert((dev.dp_link_down_mask & DP) != 0U);
    mock_train_calls = 0U;
    mock_train_ok = false;
    assert(send_dpms(&mf, DP, 0) == -EIO);
    assert(mock_dpms_attr == 3);
    assert(mock_dpcd_600 == NV_DPCD_SET_POWER_VAL_D0_NORMAL);
    assert(mock_train_calls == 1U);
    assert((dev.dp_link_down_mask & DP) != 0U);
    mock_train_ok = true;
    assert(send_dpms(&mf, DP, 0) == 0);
    assert(mock_dpms_attr == 0);
    assert(mock_train_calls == 2U);
    assert((dev.dp_link_down_mask & DP) == 0U);
    assert_all_locks_released(&dev, &mf);

    /* 3. Redundant DPMS ON when sink is already in D0 does NOT spuriously retrain. */
    mock_train_calls = 0U;
    assert(send_dpms(&mf, DP, 0) == 0);
    assert(mock_train_calls == 0U);
    assert_all_locks_released(&dev, &mf);

    /* 4. DPMS ON from D3 with NO active head wakes D0 and skips link training. */
    dev.heads[0].hw_active = false;
    mock_dpcd_600 = NV_DPCD_SET_POWER_VAL_D3_PWRDWN;
    mock_train_calls = 0U;
    assert(send_dpms(&mf, DP, 0) == 0);
    assert(mock_dpcd_600 == NV_DPCD_SET_POWER_VAL_D0_NORMAL);
    assert(mock_train_calls == 0U);
    assert_all_locks_released(&dev, &mf);

    /* 5. Active DSC head wake: identical replanned DSC succeeds; changed plan tears down DSC + -EIO. */
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dsc_enabled = true;
    dev.heads[0].hw_dsc_plan.dsc_enabled = 1U;
    dev.heads[0].hw_dsc_plan.link_bw = 0x1eU;
    dev.heads[0].hw_dsc_plan.lane_count = 4U;
    mock_train_out_plan = dev.heads[0].hw_dsc_plan;
    mock_dpcd_600 = NV_DPCD_SET_POWER_VAL_D3_PWRDWN;
    mock_train_calls = 0U;
    mock_dsc_teardown_calls = 0U;
    assert(send_dpms(&mf, DP, 0) == 0);
    assert(mock_train_calls == 1U && mock_train_last_prev_dsc && mock_dsc_teardown_calls == 0U);

    mock_dpms_attr = 3;
    mock_dpcd_600 = NV_DPCD_SET_POWER_VAL_D3_PWRDWN;
    mock_train_out_plan.link_bw = 0x14U; /* fallback rate differs from programmed Core PPS */
    assert(send_dpms(&mf, DP, 0) == -EIO);
    assert(mock_dpms_attr == 3); /* rolled back */
    assert(mock_dsc_teardown_calls == 1U);
    dev.heads[0].hw_dsc_enabled = false;
    dev.heads[0].hw_active = false;
    assert_all_locks_released(&dev, &mf);

    /* 6. DP 1.0 sink (DPCD rev 0x10): DPMS OFF refused with -EOPNOTSUPP (no 0x600 or MAIN_LINK);
     *    DPMS ON succeeds cleanly without writing 0x600. */
    reset_mock(&dev);
    mock_dpcd_0e = 0x00U;
    mock_dpcd_rev = 0x10U;
    seed_sink(&dev, DP);
    assert(dev.dp_sink[11].state == KMS_DP_SINK_LIVE && dev.dp_sink[11].dpcd_rev == 0x10U);
    ev_n = 0U;
    mock_dpms_attr = 0;
    assert(send_dpms(&mf, DP, 3) == -EOPNOTSUPP);
    assert(mock_dpms_attr == 0);
    assert(mock_dpcd_600_wr_attempts == 0U);
    for (u32 i = 0U; i < ev_n; i++)
        assert(evs[i].cmd != NV0073_CMD_DP_MAIN_LINK_CTRL);
    ev_n = 0U;
    assert(send_dpms(&mf, DP, 0) == 0);
    assert(mock_dpcd_600_wr_attempts == 0U);
    assert_all_locks_released(&dev, &mf);

    /* 7. eDP:
     *    7a. OFF while panel already off skips 0x00600 write, issues MAIN_LINK_CTRL(POWERDOWN). */
    reset_mock(&dev);
    mock_dpcd_rev = 0x14U;
    seed_sink(&dev, EDP);
    ev_n = 0U;
    mock_edp_data = 0U; /* panel off */
    assert(send_dpms(&mf, EDP, 3) == 0);
    assert(mock_dpcd_600_wr_attempts == 0U);
    assert(ev_n >= 2U);
    assert(evs[ev_n - 1U].cmd == NV0073_CMD_DP_MAIN_LINK_CTRL &&
           evs[ev_n - 1U].arg == NV0073_DP_MAIN_LINK_CTRL_POWERDOWN);

    /*    7b. OFF with panel on + DPCD_POWER_OFF_DISABLE skips 0x00600 and propagates MAIN_LINK failure. */
    ev_n = 0U;
    mock_dpms_attr = 0;
    mock_edp_data = NV0073_DP_GET_EDP_DATA_PANEL_POWER_ON |
                    NV0073_DP_GET_EDP_DATA_DPCD_POWER_OFF_DISABLE;
    mock_main_link_rc = 0x1fU;
    assert(send_dpms(&mf, EDP, 3) == -EIO);
    assert(mock_dpms_attr == 0);
    assert(mock_dpcd_600_wr_attempts == 0U);
    mock_main_link_rc = 0U;

    /*    7c. ON with panel off sends MAIN_LINK_CTRL(POWERUP) BEFORE 0x00600 = D0, then retrains. */
    ev_n = 0U;
    mock_dpms_attr = 3;
    mock_edp_data = NV0073_DP_GET_EDP_DATA_DPCD_POWER_STATE_D3; /* panel off, D3 */
    dev.heads[1].hw_active = true;
    dev.heads[1].hw_dpy_id = EDP;
    dev.heads[1].hw_sor = 0U;
    dev.heads[1].hw_sor_proto = NVDISP_SOR_PROTO_DP_B;
    dev.heads[1].hw_mode.hdisplay = 1920U;
    dev.heads[1].hw_mode.htotal = 2080U;
    dev.heads[1].hw_mode.vdisplay = 1080U;
    dev.heads[1].hw_mode.pixel_clock_khz = 148500U;
    mock_train_calls = 0U;
    assert(send_dpms(&mf, EDP, 0) == 0);
    assert(mock_dpms_attr == 0);
    assert(mock_dpcd_600 == NV_DPCD_SET_POWER_VAL_D0_NORMAL);
    assert(mock_train_calls == 1U);
    {
        u32 idx_up = 999U, idx_d0 = 999U;
        for (u32 i = 0U; i < ev_n; i++) {
            if (evs[i].cmd == NV0073_CMD_DP_MAIN_LINK_CTRL &&
                evs[i].arg == NV0073_DP_MAIN_LINK_CTRL_POWERUP)
                idx_up = i;
            if (evs[i].cmd == NV0073_CMD_DP_AUXCH_CTRL &&
                evs[i].aux_cmd == NV0073_DP_AUXCH_CMD_NATIVE_WRITE &&
                evs[i].aux_addr == NV_DPCD_SET_POWER &&
                evs[i].aux_val == NV_DPCD_SET_POWER_VAL_D0_NORMAL)
                idx_d0 = i;
        }
        assert(idx_up < idx_d0 && idx_d0 < 999U);
    }
    dev.heads[1].hw_active = false;
    assert_all_locks_released(&dev, &mf);

    /* 8. Shared-SOR guard: another active head on the same SOR suppresses MAIN_LINK_CTRL(POWERDOWN). */
    reset_mock(&dev);
    seed_sink(&dev, DP);
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_dpy_id = DP;
    dev.heads[0].hw_sor = 2U;
    dev.heads[1].hw_active = true;
    dev.heads[1].hw_dpy_id = EDP;
    dev.heads[1].hw_sor = 2U;
    ev_n = 0U;
    assert(send_dpms(&mf, DP, 3) == 0);
    assert(mock_dpcd_600 == NV_DPCD_SET_POWER_VAL_D3_PWRDWN);
    for (u32 i = 0U; i < ev_n; i++)
        assert(evs[i].cmd != NV0073_CMD_DP_MAIN_LINK_CTRL);
    dev.heads[0].hw_active = false;
    dev.heads[1].hw_active = false;
    assert_all_locks_released(&dev, &mf);

    /* 9. Hard AUX error on 0x00600 stops on attempt 1, skips MAIN_LINK_CTRL, rolls back attr. */
    reset_mock(&dev);
    seed_sink(&dev, DP);
    ev_n = 0U;
    mock_dpms_attr = 0;
    mock_dpcd_600_wr_hard_err = 0x1fU;
    assert(send_dpms(&mf, DP, 3) == -EIO);
    assert(mock_dpcd_600_wr_attempts == 1U);
    assert(mock_dpms_attr == 0);
    for (u32 i = 0U; i < ev_n; i++)
        assert(evs[i].cmd != NV0073_CMD_DP_MAIN_LINK_CTRL);
    assert_all_locks_released(&dev, &mf);

    /* 10. Non-DP (HDMI) routes strictly to SET_MONITOR_POWER (0x00730295). */
    reset_mock(&dev);
    assert(send_dpms(&mf, HDMI, 3) == 0);
    assert(mock_dpms_attr == 3);
    assert(ev_n == 1U && evs[0].cmd == NV0073_CMD_SPECIFIC_SET_MONITOR_POWER &&
           evs[0].dpy_id == HDMI && evs[0].arg == 0U);
    assert_all_locks_released(&dev, &mf);

    /* 11. Removing device and multi-bit displayId guards. */
    reset_mock(&dev);
    dev.removing = true;
    assert(send_dpms(&mf, DP, 3) == -ENODEV);
    assert(ev_n == 0U);
    dev.removing = false;
    assert(send_dpms(&mf, DP | EDP, 3) == -EINVAL);
    assert(ev_n == 0U);
    assert_all_locks_released(&dev, &mf);

    return 0;
}
"""


class ModesetDpDpmsTests(unittest.TestCase):
    def test_dp_and_edp_dpms_matches_stock_dplib(self):
        source = MODESET_SOURCE.read_text()
        funcs = [
            extract_function(source, sig)
            for sig in (
                "static struct mutex *kms_dp_aux_mutex(",
                "static bool kms_wait_core_idle_gsp(",
                "static int kms_dp_sink_index(",
                "static void kms_dp_sink_make_fake(",
                "static u32 kms_dp_sink_bump_obs_locked(",
                "static u32 kms_dp_sink_begin_obs(",
                "static void kms_dp_sink_store(",
                "static void kms_dp_sink_load(",
                "static u32 kms_dp_aux_xfer_once_gsp(",
                "static bool kms_dp_aux_transfer_gsp(",
                "static bool nvdisp_fourcc_is_10bpc(",
                "static u32 kms_dp_main_link_ctrl_gsp(",
                "static bool kms_dp_get_edp_data_gsp(",
                "static bool kms_dp_read_power_state_d0_locked(",
                "static bool kms_dp_write_power_state_locked(",
                "static bool kms_dp_sor_shared_with_other_dpy_locked(",
                "static int kms_dp_set_power_state_gsp(",
                "static int kms_set_monitor_power_gsp(",
                "static void kms_dp_refresh_sink_caps_locked(",
                "static long nv_rs_modeset_set_dpy_attribute(",
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "dp_dpms.c"
            exe = Path(tmp) / "dp_dpms"
            src.write_text("\n\n".join([HARNESS_HEADER, *funcs, HARNESS_MAIN]))
            subprocess.run(
                [
                    *cc_cmd(),
                    "-std=gnu11",
                    "-Wall",
                    "-Werror",
                    f"-I{MODESET_DIR}",
                    "-o",
                    str(exe),
                    str(src),
                ],
                check=True,
                timeout=60,
            )
            run_probe(exe, "modeset_dp_dpms", cwd=tmp)


if __name__ == "__main__":
    unittest.main()
