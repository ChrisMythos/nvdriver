"""Host regression tests for NVKMS VALIDATE_MODE_INDEX and VALIDATE_MODE replies (#1576).

Exercises the real nv_rs_modeset_validate_mode_index() and nv_rs_modeset_validate_mode()
handlers extracted directly from kernel-open/nvidia-modeset/nvidia_rs_modeset.c together
with kernel-open/nvidia-modeset/nvkms_mode_reply.h under -Wall -Werror.
"""

from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / "kernel-open/nvidia-modeset"

import sys
sys.path.insert(0, str(ROOT / "tests/vm"))
from cc_helper import cc_cmd, run_probe
from test_drm_wayland_syncobj import extract_function

MOCK = r"""
#include <assert.h>
#include <errno.h>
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

#define __user
#define GFP_KERNEL 0
#define READ_ONCE(x) (x)
#define BUILD_BUG_ON(x) _Static_assert(!(x), #x)
#define NV_RS_KMS_EDID_MAX_BYTES 2048U
#define div_u64(a, b) ((a) / (b))
#define scnprintf nvkms_reply_scnprintf

static int allocated;
static void *mock_kzalloc(size_t n)
{
    void *p = calloc(1, n ? n : 1);
    assert(p != NULL);
    allocated++;
    return p;
}
static void mock_kfree(void *p)
{
    if (p) {
        assert(allocated > 0);
        allocated--;
        free(p);
    }
}
#define kzalloc(n, flags) ((void)(flags), mock_kzalloc(n))
#define kfree(p) mock_kfree(p)

static int nv_rs_kms_lock;
#define mutex_lock(l) (++*(l))
#define mutex_unlock(l) (--*(l))

struct nv_rs_kms_ioctl_params {
    uintptr_t address;
    u32 size;
};
struct nv_rs_kms_dp_sink {
    int state;
};
struct nv_rs_kms_device {
    int refs;
    struct {
        u32 core_channel_class;
    } caps;
};

static struct nv_rs_kms_device mock_kms;
#define kms_dev_get(dev) ((dev) ? (++(dev)->refs, (dev)) : NULL)
#define kms_close_device(dev) do { assert((dev)->refs > 0); --(dev)->refs; } while (0)

static uintptr_t fail_copy_to_addr;
static unsigned long mock_copy_from_user(void *dst, const void *src, unsigned long n)
{
    assert(mock_kms.refs == 0);
    memcpy(dst, src, n);
    return 0;
}
static unsigned long mock_copy_to_user(void *dst, const void *src, unsigned long n)
{
    assert(mock_kms.refs == 0);
    if (fail_copy_to_addr && (uintptr_t)dst == fail_copy_to_addr)
        return n;
    memcpy(dst, src, n);
    return 0;
}
#define copy_from_user mock_copy_from_user
#define copy_to_user mock_copy_to_user

#include "nvkms_mode_reply.h"
"""

FIXTURE = r"""
struct nv_rs_kms_device_slot {
    u32 num_disps;
    u32 num_conns;
    struct nv_rs_kms_device *kms_dev;
    struct nv_rs_kms_connector_info conns[2];
};
struct nv_rs_modeset_file {
    int lock;
    struct nv_rs_kms_device_slot dev;
    u32 abi;
};

#define nv_rs_modeset_find_device_locked(f, h) ((h) == 1U ? &(f)->dev : NULL)
#define nv_rs_nvkms_validate_mode_index(...) 0
#define nv_rs_nvkms_validate_mode(...) 0
#define nv_rs_connector_signal(ci) ((ci)->type == NV_RS_KMS_CONN_DP ? 3U : 2U)
#define ca_use_rgb8(dev, dpy, type) false
#define kms_dp_sink_load(dev, dpy, out) ((out)->state = (int)(dpy))

static int nv_rs_nvkms_mode_validate(const struct nv_rs_nvkms_mode_timing *mt,
                                     u32 max_w, u32 max_h, u32 max_pclk)
{
    if (!mt || mt->hdisplay == 0U || mt->vdisplay == 0U ||
        mt->htotal < mt->hdisplay || mt->vtotal < mt->vdisplay ||
        mt->hdisplay > max_w || mt->vdisplay > max_h ||
        mt->pixel_clock_khz == 0U || mt->pixel_clock_khz > max_pclk)
        return -EINVAL;
    return 0;
}

static int nv_rs_nvkms_output_bpc(const u8 *edid, u32 edid_len, bool dp, const u8 color[16])
{
    (void)edid; (void)edid_len; (void)dp;
    if (color[0] == 99U)
        return -EINVAL;
    return color[12] ? (int)color[8] : 0;
}

static int kms_validate_mode_locked(struct nv_rs_kms_device *dev, u32 dpy, u32 type, u32 sor,
                                    const struct nv_rs_kms_mode_timings *mode,
                                    const struct nv_rs_kms_dp_sink *sink, bool is_10bpc)
{
    (void)dev; (void)dpy; (void)type; (void)sor; (void)mode; (void)sink; (void)is_10bpc;
    return 0;
}

static u8 mock_edid[256];
static u32 mock_edid_len;
static int kms_get_edid(struct nv_rs_kms_device *dev, u32 dpy_id,
                        u8 *buf, u32 cap, u32 *out_len)
{
    assert(dev == &mock_kms && dev->refs == 1 && dpy_id == 4U);
    if (mock_edid_len > 0U && mock_edid_len <= cap) {
        memcpy(buf, mock_edid, mock_edid_len);
        *out_len = mock_edid_len;
    } else {
        *out_len = 0U;
    }
    return 0;
}

static struct nv_rs_nvkms_mode_timing mock_modes[2];
static u32 mock_mode_count;
static int nv_rs_nvkms_mode_from_edid(const u8 *edid, u32 len, u32 idx,
                                      struct nv_rs_nvkms_mode_timing *out)
{
    (void)edid; (void)len;
    if (idx >= mock_mode_count)
        return -ENOENT;
    *out = mock_modes[idx];
    return 0;
}
"""

CASES = r"""
static void finalize_edid_checksum(u8 edid[128])
{
    u8 sum = 0U;
    for (u32 i = 0U; i < 127U; i++)
        sum = (u8)(sum + edid[i]);
    edid[127] = (u8)(0U - sum);
}

static void build_rtx4090_edid(u8 edid[128], u8 min_v, u8 max_v, u8 min_h, u8 max_h,
                               u8 edid_minor, u8 drl_flags, bool with_drl)
{
    static const u8 hdr[8] = { 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00 };
    memset(edid, 0, 128);
    memcpy(edid, hdr, 8);
    edid[18] = 1U;
    edid[19] = edid_minor;

    /* Descriptor 0 @ 54: 3440x1440@100Hz (pclk=543.50 MHz, htotal=3576, vtotal=1520). */
    u8 *d0 = edid + 54;
    u16 pclk10 = 54350U;
    u16 hact = 3440U, hblk = 136U, vact = 1440U, vblk = 80U;
    d0[0] = (u8)(pclk10 & 0xffU);
    d0[1] = (u8)(pclk10 >> 8);
    d0[2] = (u8)(hact & 0xffU);
    d0[3] = (u8)(hblk & 0xffU);
    d0[4] = (u8)(((hact >> 4) & 0xf0U) | ((hblk >> 8) & 0x0fU));
    d0[5] = (u8)(vact & 0xffU);
    d0[6] = (u8)(vblk & 0xffU);
    d0[7] = (u8)(((vact >> 4) & 0xf0U) | ((vblk >> 8) & 0x0fU));

    if (with_drl) {
        u8 *d1 = edid + 72;
        d1[0] = 0U; d1[1] = 0U; d1[2] = 0U; d1[3] = 0xfdU;
        d1[4] = drl_flags;
        d1[5] = min_v;
        d1[6] = max_v;
        d1[7] = min_h;
        d1[8] = max_h;
        d1[9] = 60U; /* 600 MHz */
    }
    finalize_edid_checksum(edid);
}

static u64 rd64(const u8 *p) { u64 v; memcpy(&v, p, sizeof(v)); return v; }
static u32 rd32(const u8 *p) { u32 v; memcpy(&v, p, sizeof(v)); return v; }
static u16 rd16(const u8 *p) { u16 v; memcpy(&v, p, sizeof(v)); return v; }
static void wr32(u8 *p, u32 v) { memcpy(p, &v, sizeof(v)); }
static void wr64(u8 *p, u64 v) { memcpy(p, &v, sizeof(v)); }

static void check_usage_layer(const u8 *usage, u32 layer, u8 want_usable,
                              u16 want_scale, u32 want_taps, u64 want_fmts)
{
    const u8 *e = usage + layer * 24U;
    assert(e[0] == want_usable);
    assert(rd16(e + 4U) == want_scale);
    assert(rd16(e + 6U) == want_scale);
    assert(rd32(e + 8U) == want_taps);
    assert(e[12] == 0U);
    assert(rd64(e + 16U) == want_fmts);
}

static void check_sync_range(const u8 *r, u32 want_src, u32 want_cnt, u32 want_low, u32 want_high)
{
    assert(rd32(r + 0U) == want_src);
    assert(rd32(r + 4U) == want_cnt);
    if (want_cnt > 0U) {
        assert(rd32(r + 8U) == want_high);
        assert(rd32(r + 12U) == want_low);
    }
}

int main(void)
{
    struct nv_rs_modeset_file file = {
        .dev = { .num_disps = 1, .num_conns = 2, .kms_dev = &mock_kms },
        .abi = NV_RS_KMS_CLIENT_580,
    };
    file.dev.conns[1].dpy_id = 4U;
    file.dev.conns[1].type = NV_RS_KMS_CONN_DP;
    file.dev.conns[1].sor_index = 0U;

    /* Candidate mode 0: 3440x1440@99.98Hz (from #1576 RTX 4090 stock capture). */
    mock_mode_count = 1U;
    memset(mock_modes, 0, sizeof(mock_modes));
    mock_modes[0].pixel_clock_khz = 543500U;
    mock_modes[0].hdisplay = 3440U;
    mock_modes[0].hsync_start = 3488U;
    mock_modes[0].hsync_end = 3520U;
    mock_modes[0].htotal = 3576U;
    mock_modes[0].vdisplay = 1440U;
    mock_modes[0].vsync_start = 1443U;
    mock_modes[0].vsync_end = 1453U;
    mock_modes[0].vtotal = 1520U;
    mock_modes[0].refresh_mhz = 99980U;
    mock_modes[0].flags = 0x09U; /* +H -V */
    mock_modes[0].preferred = 1U;
    mock_modes[0].source = 1U; /* NvKmsModeSourceEdid */

    /* 1. RTX 4090 (AD102, core class 0xc77d) stock parity across 580/615/620 ABIs. */
    mock_kms.caps.core_channel_class = 0xc77dU;
    build_rtx4090_edid(mock_edid, 48U, 100U, 152U, 152U, 4U, 0U, true);
    mock_edid_len = 128U;

    for (u32 abi = NV_RS_KMS_CLIENT_580; abi <= NV_RS_KMS_CLIENT_620; abi++) {
        u8 buf[736];
        char info_str[2048];
        const u32 req_len = (abi == NV_RS_KMS_CLIENT_580) ? 0xd0U : 0xe0U;
        struct nv_rs_kms_ioctl_params p = { (uintptr_t)buf, req_len + 0x200U };

        file.abi = abi;
        memset(buf, 0, sizeof(buf));
        memset(info_str, 0x5a, sizeof(info_str));
        wr32(buf + 0U, 1U);
        wr32(buf + 4U, 1U);
        wr32(buf + 8U, 4U);
        wr32(buf + req_len - 20U, 0U); /* modeIndex = 0 */
        wr32(buf + req_len - 16U, (u32)sizeof(info_str));
        wr64(buf + req_len - 8U, (u64)(uintptr_t)info_str);

        assert(nv_rs_modeset_validate_mode_index(&file, &p) == 0);
        assert(!allocated && !mock_kms.refs && !file.lock && !nv_rs_kms_lock);

        const u8 *rep = buf + req_len;
        assert(rep[0] == 0U && rep[1] == 1U);
        check_sync_range(rep + 88U + 4U, 2U, 1U, 152000U, 152000U);
        check_sync_range(rep + 88U + 76U, 2U, 1U, 48000U, 100000U);
        for (u32 layer = 0U; layer < 8U; layer++)
            check_usage_layer(rep + 312U, layer, 1U, 1024U, 1U, 0x9ffffefffULL);
        u32 written = rd32(rep + 308U);
        assert(written > 1U && written <= sizeof(info_str));
        assert(info_str[written - 1U] == '\0');
        assert(strlen(info_str) + 1U == written);
        assert(strstr(info_str, "3440 x 1440 @ 100 Hz") != NULL);
        assert(strstr(info_str, "543.50 MHz") != NULL);
        assert(strstr(info_str, "Mode is rejected") == NULL);

        /* VALIDATE_MODE with the exact timings returned above. */
        const u32 mode_at = (abi == NV_RS_KMS_CLIENT_580) ? 0xc0U : 0xd0U;
        const u32 vm_req = mode_at + 0x60U;
        const u32 vm_rep = (abi == NV_RS_KMS_CLIENT_620) ? 0x168U : 0x160U;
        u8 vbuf[664];
        struct nv_rs_kms_ioctl_params vp = { (uintptr_t)vbuf, vm_req + vm_rep };

        memset(vbuf, 0, sizeof(vbuf));
        memset(info_str, 0x5a, sizeof(info_str));
        wr32(vbuf + 0U, 1U);
        wr32(vbuf + 4U, 1U);
        wr32(vbuf + 8U, 4U);
        memcpy(vbuf + mode_at, rep + 8U, 48U);
        wr32(vbuf + vm_req - 16U, (u32)sizeof(info_str));
        wr64(vbuf + vm_req - 8U, (u64)(uintptr_t)info_str);

        assert(nv_rs_modeset_validate_mode(&file, &vp) == 0);
        assert(!allocated && !mock_kms.refs);
        const u8 *vrep = vbuf + vm_req;
        assert(vrep[0] == 1U);
        check_sync_range(vrep + 4U + 4U, 2U, 1U, 152000U, 152000U);
        check_sync_range(vrep + 4U + 76U, 2U, 1U, 48000U, 100000U);
        for (u32 layer = 0U; layer < 8U; layer++)
            check_usage_layer(vrep + 160U, layer, 1U, 1024U, 1U, 0x9ffffefffULL);
        written = rd32(vrep + 152U);
        assert(written > 1U && written <= sizeof(info_str));
        assert(info_str[written - 1U] == '\0');
        assert(strstr(info_str, "3440 x 1440 @ 100 Hz") != NULL);
    }

    /* 2. Hardware class format masks & maxUsageBoundPixelDepth filtering. */
    file.abi = NV_RS_KMS_CLIENT_580;
    {
        u8 buf[720];
        struct nv_rs_kms_ioctl_params p = { (uintptr_t)buf, 720U };

        /* Volta C37D: RGB-only mask across all 8 layers, vTaps=1. */
        mock_kms.caps.core_channel_class = 0xc37dU;
        memset(buf, 0, sizeof(buf));
        wr32(buf + 0U, 1U); wr32(buf + 4U, 1U); wr32(buf + 8U, 4U);
        assert(nv_rs_modeset_validate_mode_index(&file, &p) == 0);
        for (u32 layer = 0U; layer < 8U; layer++)
            check_usage_layer(buf + 0xd0U + 312U, layer, 1U, 1024U, 1U, 0x800000fffULL);

        /* EVO2 Pascal 0x987d: layer 0 main, layer 1 overlay, layers 2..7 unusable, vTaps=0. */
        mock_kms.caps.core_channel_class = 0x987dU;
        memset(buf, 0, sizeof(buf));
        wr32(buf + 0U, 1U); wr32(buf + 4U, 1U); wr32(buf + 8U, 4U);
        assert(nv_rs_modeset_validate_mode_index(&file, &p) == 0);
        check_usage_layer(buf + 0xd0U + 312U, 0U, 1U, 1024U, 0U, 0x800000fffULL);
        check_usage_layer(buf + 0xd0U + 312U, 1U, 1U, 1024U, 0U, 0x800000cf6ULL);
        for (u32 layer = 2U; layer < 8U; layer++)
            check_usage_layer(buf + 0xd0U + 312U, layer, 0U, 0U, 0U, 0ULL);

        /* maxUsageBoundPixelDepth filtering on Ada C77D. */
        mock_kms.caps.core_channel_class = 0xc77dU;
        memset(buf, 0, sizeof(buf));
        wr32(buf + 0U, 1U); wr32(buf + 4U, 1U); wr32(buf + 8U, 4U);
        buf[12U + 168U + 0U] = 32U; /* layer 0: <= 32 bpp (drops 64-bit RGB & 36-bit Y12_N444) */
        buf[12U + 168U + 1U] = 7U;  /* layer 1: < 8 bpp -> 0 formats -> unusable */
        buf[12U + 168U + 2U] = 0U;  /* layer 2: 0 = unconstrained */
        assert(nv_rs_modeset_validate_mode_index(&file, &p) == 0);
        /* 0x9ffffefff minus bits 10,11,35 (64 bpp) and 27,28 (36 bpp) = 0x1e7ffe3ff */
        check_usage_layer(buf + 0xd0U + 312U, 0U, 1U, 1024U, 1U, 0x1e7ffe3ffULL);
        check_usage_layer(buf + 0xd0U + 312U, 1U, 0U, 0U, 0U, 0ULL);
        check_usage_layer(buf + 0xd0U + 312U, 2U, 1U, 1024U, 1U, 0x9ffffefffULL);
    }

    /* 3. EDID 1.4 255-offset flags & DTD fallback without 0xFD. */
    {
        u8 buf[720];
        struct nv_rs_kms_ioctl_params p = { (uintptr_t)buf, 720U };

        /* EDID 1.4 with V_MAX+255 (bit 1), H_MAX+255 (bit 3) and H_MIN+255 (bit 2). */
        build_rtx4090_edid(mock_edid, 48U, 105U, 10U, 50U, 4U, 0x0eU, true);
        memset(buf, 0, sizeof(buf));
        wr32(buf + 0U, 1U); wr32(buf + 4U, 1U); wr32(buf + 8U, 4U);
        assert(nv_rs_modeset_validate_mode_index(&file, &p) == 0);
        check_sync_range(buf + 0xd0U + 88U + 4U, 2U, 1U, 265000U, 305000U);
        check_sync_range(buf + 0xd0U + 88U + 76U, 2U, 1U, 48000U, 360000U);

        /* EDID without 0xFD descriptor: falls back to DTD timings. */
        build_rtx4090_edid(mock_edid, 0U, 0U, 0U, 0U, 4U, 0U, false);
        memset(buf, 0, sizeof(buf));
        wr32(buf + 0U, 1U); wr32(buf + 4U, 1U); wr32(buf + 8U, 4U);
        assert(nv_rs_modeset_validate_mode_index(&file, &p) == 0);
        /* 543500 kHz / 3576 = 151985 Hz; 543500000000 / (3576*1520) = 99990 mHz */
        check_sync_range(buf + 0xd0U + 88U + 4U, 2U, 1U, 151985U, 151985U);
        check_sync_range(buf + 0xd0U + 88U + 76U, 2U, 1U, 99980U, 99990U);
    }

    /* 4. validSyncs priority order: CLIENT_BEFORE_EDID > EDID > CLIENT_AFTER_EDID > CONSERVATIVE. */
    {
        u8 buf[720];
        struct nv_rs_kms_ioctl_params p = { (uintptr_t)buf, 720U };
        build_rtx4090_edid(mock_edid, 48U, 100U, 152U, 152U, 4U, 0U, true);

        /* CLIENT_BEFORE_EDID overrides EDID on HSync; VRefresh still comes from EDID. */
        memset(buf, 0, sizeof(buf));
        wr32(buf + 0U, 1U); wr32(buf + 4U, 1U); wr32(buf + 8U, 4U);
        wr32(buf + 12U + 12U + 4U + 0U, 1U);      /* CLIENT_BEFORE_EDID */
        wr32(buf + 12U + 12U + 4U + 4U, 1U);      /* numRanges = 1 */
        wr32(buf + 12U + 12U + 4U + 8U, 200000U); /* high */
        wr32(buf + 12U + 12U + 4U + 12U, 30000U); /* low */
        assert(nv_rs_modeset_validate_mode_index(&file, &p) == 0);
        check_sync_range(buf + 0xd0U + 88U + 4U, 1U, 1U, 30000U, 200000U);
        check_sync_range(buf + 0xd0U + 88U + 76U, 2U, 1U, 48000U, 100000U);

        /* ignoreEdidSource=1: CLIENT_AFTER_EDID wins on HSync, CONSERVATIVE_DEFAULTS on VRefresh. */
        memset(buf, 0, sizeof(buf));
        wr32(buf + 0U, 1U); wr32(buf + 4U, 1U); wr32(buf + 8U, 4U);
        buf[12U + 12U + 0U] = 1U;                 /* ignoreEdidSource = TRUE */
        wr32(buf + 12U + 12U + 4U + 0U, 3U);      /* CLIENT_AFTER_EDID */
        wr32(buf + 12U + 12U + 4U + 4U, 1U);
        wr32(buf + 12U + 12U + 4U + 8U, 180000U);
        wr32(buf + 12U + 12U + 4U + 12U, 25000U);
        /* Invalid CLIENT_BEFORE_EDID on VRefresh (high < low) -> cleared -> CONSERVATIVE. */
        wr32(buf + 12U + 12U + 76U + 0U, 1U);
        wr32(buf + 12U + 12U + 76U + 4U, 1U);
        wr32(buf + 12U + 12U + 76U + 8U, 40000U); /* high < low */
        wr32(buf + 12U + 12U + 76U + 12U, 60000U);
        /* Bypass client check so mode still validates to inspect validSyncs output. */
        wr32(buf + 12U + 8U, (1U << 2) | (1U << 3));
        assert(nv_rs_modeset_validate_mode_index(&file, &p) == 0);
        check_sync_range(buf + 0xd0U + 88U + 4U, 3U, 1U, 25000U, 180000U);
        check_sync_range(buf + 0xd0U + 88U + 76U, 4U, 1U, 43000U, 72000U);
    }

    /* 5. Invalid mode: valid=0, validSyncs populated, modeUsage ALL ZEROS, infoString notes rejection. */
    {
        u8 buf[720];
        char info_str[512];
        struct nv_rs_kms_ioctl_params p = { (uintptr_t)buf, 720U };

        memset(buf, 0, sizeof(buf));
        memset(info_str, 0x5a, sizeof(info_str));
        wr32(buf + 0U, 1U); wr32(buf + 4U, 1U); wr32(buf + 8U, 4U);
        wr32(buf + 12U + 4U, 1U); /* unsupported stereoMode -> rejected */
        wr32(buf + 0xd0U - 16U, (u32)sizeof(info_str));
        wr64(buf + 0xd0U - 8U, (u64)(uintptr_t)info_str);
        assert(nv_rs_modeset_validate_mode_index(&file, &p) == 0);
        assert(buf[0xd0U + 0U] == 0U && buf[0xd0U + 1U] == 0U);
        check_sync_range(buf + 0xd0U + 88U + 4U, 2U, 1U, 152000U, 152000U);
        for (u32 j = 0U; j < 192U; j++)
            assert(buf[0xd0U + 312U + j] == 0U);
        u32 written = rd32(buf + 0xd0U + 308U);
        assert(written > 1U && info_str[written - 1U] == '\0');
        assert(strstr(info_str, "Mode is rejected:") != NULL);
    }

    /* 6. End-of-list (modeIndex past end): end=1, valid=0, infoStringLenWritten=0, user buffer untouched. */
    {
        u8 buf[720];
        char info_str[64];
        struct nv_rs_kms_ioctl_params p = { (uintptr_t)buf, 720U };

        memset(buf, 0, sizeof(buf));
        memset(info_str, 0x7c, sizeof(info_str));
        wr32(buf + 0U, 1U); wr32(buf + 4U, 1U); wr32(buf + 8U, 4U);
        wr32(buf + 0xd0U - 20U, 99U);
        wr32(buf + 0xd0U - 16U, (u32)sizeof(info_str));
        wr64(buf + 0xd0U - 8U, (u64)(uintptr_t)info_str);
        assert(nv_rs_modeset_validate_mode_index(&file, &p) == 0);
        assert(buf[0xd0U + 0U] == 1U && buf[0xd0U + 1U] == 0U);
        assert(rd32(buf + 0xd0U + 308U) == 0U);
        for (u32 j = 0U; j < sizeof(info_str); j++)
            assert(info_str[j] == 0x7c);
    }

    /* 7. infoString edge cases: size=0 ignores garbage ptr, size>2048 -> -EINVAL,
     *    size>0 && ptr==0 -> -EINVAL, small size=1/32 truncates safely, copy_to_user fault -> -EFAULT. */
    {
        u8 buf[720];
        char tiny[32];
        struct nv_rs_kms_ioctl_params p = { (uintptr_t)buf, 720U };

        /* size == 0 with non-zero garbage pointer succeeds without writing. */
        memset(buf, 0, sizeof(buf));
        wr32(buf + 0U, 1U); wr32(buf + 4U, 1U); wr32(buf + 8U, 4U);
        wr32(buf + 0xd0U - 16U, 0U);
        wr64(buf + 0xd0U - 8U, 0xdeadbeefULL);
        assert(nv_rs_modeset_validate_mode_index(&file, &p) == 0);
        assert(rd32(buf + 0xd0U + 308U) == 0U);

        /* size > 2048 -> -EINVAL, reply bytes untouched. */
        memset(buf + 0xd0U, 0xa5, 0x200U);
        wr32(buf + 0xd0U - 16U, 2049U);
        wr64(buf + 0xd0U - 8U, (u64)(uintptr_t)tiny);
        assert(nv_rs_modeset_validate_mode_index(&file, &p) == -EINVAL);
        for (u32 j = 0U; j < 0x200U; j++)
            assert(buf[0xd0U + j] == 0xa5);

        /* size > 0 with NULL pointer -> -EINVAL, reply bytes untouched. */
        wr32(buf + 0xd0U - 16U, 32U);
        wr64(buf + 0xd0U - 8U, 0ULL);
        assert(nv_rs_modeset_validate_mode_index(&file, &p) == -EINVAL);
        for (u32 j = 0U; j < 0x200U; j++)
            assert(buf[0xd0U + j] == 0xa5);

        /* Truncation with size=1 and size=32. */
        memset(tiny, 0x5a, sizeof(tiny));
        wr32(buf + 0xd0U - 16U, 1U);
        wr64(buf + 0xd0U - 8U, (u64)(uintptr_t)tiny);
        assert(nv_rs_modeset_validate_mode_index(&file, &p) == 0);
        assert(rd32(buf + 0xd0U + 308U) == 1U && tiny[0] == '\0' && tiny[1] == 0x5a);

        memset(tiny, 0x5a, sizeof(tiny));
        wr32(buf + 0xd0U - 16U, 32U);
        wr64(buf + 0xd0U - 8U, (u64)(uintptr_t)tiny);
        assert(nv_rs_modeset_validate_mode_index(&file, &p) == 0);
        assert(rd32(buf + 0xd0U + 308U) == 32U && tiny[31] == '\0' && strlen(tiny) == 31U);

        /* copy_to_user fault on pInfoString returns -EFAULT with zero leaks. */
        fail_copy_to_addr = (uintptr_t)tiny;
        assert(nv_rs_modeset_validate_mode_index(&file, &p) == -EFAULT);
        fail_copy_to_addr = 0U;
        assert(!allocated && !mock_kms.refs);

        /* Unknown display ID in VALIDATE_MODE (580 ABI) returns -EINVAL. */
        u8 vbuf[640];
        struct nv_rs_kms_ioctl_params vp = { (uintptr_t)vbuf, 640U };
        memset(vbuf, 0, sizeof(vbuf));
        wr32(vbuf + 0U, 1U); wr32(vbuf + 4U, 1U); wr32(vbuf + 8U, 8U);
        memset(vbuf + 0x120U, 0xa5, 0x160U);
        assert(nv_rs_modeset_validate_mode(&file, &vp) == -EINVAL);
        for (u32 j = 0U; j < 0x160U; j++)
            assert(vbuf[0x120U + j] == 0xa5);
        assert(!allocated && !mock_kms.refs);

        /* VALIDATE_MODE with infoStringSize=1 writes 0 bytes (nvkms-modepool.c:174),
         * and refresh_mhz=0xffffffff does not wrap. */
        memset(vbuf, 0, sizeof(vbuf));
        memset(tiny, 0x5a, sizeof(tiny));
        wr32(vbuf + 0U, 1U); wr32(vbuf + 4U, 1U); wr32(vbuf + 8U, 4U);
        wr64(vbuf + 0xc0U + 0U, 543500000ULL);
        wr32(vbuf + 0xc0U + 8U, 0xffffffffU);
        {
            const u16 t[] = {3440U, 3488U, 3520U, 3576U, 0U, 1440U, 1443U, 1453U, 1520U};
            memcpy(vbuf + 0xc0U + 12U, t, sizeof(t));
        }
        wr32(vbuf + 0x120U - 16U, 1U);
        wr64(vbuf + 0x120U - 8U, (u64)(uintptr_t)tiny);
        assert(nv_rs_modeset_validate_mode(&file, &vp) == 0);
        assert(vbuf[0x120U] == 1U && rd32(vbuf + 0x120U + 152U) == 0U && tiny[0] == 0x5a);

        /* 615 ABI rejected output color: valid=0, modeUsage zeroed, infoString explains rejection. */
        {
            u8 vbuf615[656];
            char info615[512];
            struct nv_rs_kms_ioctl_params vp615 = { (uintptr_t)vbuf615, sizeof(vbuf615) };

            file.abi = NV_RS_KMS_CLIENT_615;
            memset(vbuf615, 0, sizeof(vbuf615));
            memset(info615, 0x5a, sizeof(info615));
            wr32(vbuf615 + 0U, 1U); wr32(vbuf615 + 4U, 1U); wr32(vbuf615 + 8U, 4U);
            vbuf615[0xbcU + 0U] = 99U; /* triggers mock output_bpc -EINVAL */
            vbuf615[0xbcU + 4U] = 1U;
            wr64(vbuf615 + 0xd0U + 0U, 543500000ULL);
            wr32(vbuf615 + 0xd0U + 8U, 99980U);
            {
                const u16 t[] = {3440U, 3488U, 3520U, 3576U, 0U, 1440U, 1443U, 1453U, 1520U};
                memcpy(vbuf615 + 0xd0U + 12U, t, sizeof(t));
            }
            wr32(vbuf615 + 0x130U - 16U, (u32)sizeof(info615));
            wr64(vbuf615 + 0x130U - 8U, (u64)(uintptr_t)info615);
            assert(nv_rs_modeset_validate_mode(&file, &vp615) == 0);
            assert(vbuf615[0x130U] == 0U);
            for (u32 j = 0U; j < 192U; j++)
                assert(vbuf615[0x130U + 160U + j] == 0U);
            assert(strstr(info615, "Requested output color is unsupported") != NULL);
            file.abi = NV_RS_KMS_CLIENT_580;
        }

        /* EDID 1.4 with corrupt upper nibble in d[4] ignores the 255-offsets. */
        build_rtx4090_edid(mock_edid, 48U, 100U, 152U, 152U, 4U, 0x1eU, true);
        memset(buf, 0, sizeof(buf));
        wr32(buf + 0U, 1U); wr32(buf + 4U, 1U); wr32(buf + 8U, 4U);
        assert(nv_rs_modeset_validate_mode_index(&file, &p) == 0);
        check_sync_range(buf + 0xd0U + 88U + 4U, 2U, 1U, 152000U, 152000U);
        check_sync_range(buf + 0xd0U + 88U + 76U, 2U, 1U, 48000U, 100000U);
        assert(!allocated && !mock_kms.refs);
    }

    return 0;
}
"""


class ValidateModeReplyTests(unittest.TestCase):
    def test_validate_mode_reply_parity(self):
        source = (DRIVER / "nvidia_rs_modeset.c").read_text()
        abi = (DRIVER / "nv_rs_kms_abi.h").read_text()

        def block(text, start):
            at = text.index(start)
            return text[at:text.index("\n};", at) + 3]

        defines = "\n".join(
            line for line in source.splitlines()
            if line.startswith(("#define NV_RS_KMS_CLIENT_", "#define NV_RS_KMS_OUTPUT_COLOR_AT"))
        )
        functions = "\n".join(extract_function(source, start) for start in (
            "static bool nv_rs_kms_client_since_615(",
            "static u32 nv_rs_kms_client_disp(",
            "static int nv_rs_modeset_dpy_index_locked(",
            "static bool nv_rs_frequency_in_ranges(",
            "static bool nv_rs_modeset_check_mode_validation(",
            "static void nv_rs_modeset_encode_nv_mode_timings(",
            "static struct nv_rs_kms_device *nv_rs_modeset_get_dpy(",
            "static bool nv_rs_modeset_output_color_valid(",
            "static long nv_rs_modeset_copy_validate_reply(",
            "static long nv_rs_modeset_validate_mode_index(",
            "static long nv_rs_modeset_validate_mode(",
        ))
        parts = (
            MOCK,
            block(abi, "enum nv_rs_kms_connector_type {"),
            block(abi, "struct nv_rs_kms_connector_info {"),
            block(abi, "struct nv_rs_kms_mode_timings {"),
            block(source, "struct nv_rs_nvkms_mode_timing {"),
            defines,
            FIXTURE,
            functions,
            CASES,
        )
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe"
            subprocess.run(
                [*cc_cmd(), "-std=gnu11", "-Wall", "-Werror", f"-I{DRIVER}", "-x", "c", "-", "-o", str(probe)],
                input="\n".join(parts),
                text=True,
                check=True,
                timeout=60,
            )
            run_probe(probe, "modeset_validate_mode_reply", cwd=tmp)


if __name__ == "__main__":
    unittest.main()
