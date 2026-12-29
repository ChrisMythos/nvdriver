/* SPDX-License-Identifier: MIT */
/*
 * Pure NVKMS VALIDATE_MODE / VALIDATE_MODE_INDEX reply helpers shared by
 * nvidia_rs_modeset and offline host tests.
 *
 * Matches stock 580.178.04 (and 615/620 wire layouts):
 *  - NvKmsValidateModeIndexReply / NvKmsValidateModeReply field offsets
 *    (src/nvidia-modeset/interface/nvkms-api.h)
 *  - nvAssignDefaultUsageBounds / FilterFormatsByPixelDepth /
 *    nvInitScalingUsageBounds (src/nvidia-modeset/src/nvkms-evo.c)
 *  - nvHwFormatFromKmsFormat{90,C3,C5,C6} / EvoOverlayFormatFromKmsFormat91
 *    (src/nvidia-modeset/src/nvkms-evo2.c, nvkms-evo3.c, nvkms-evo4.c)
 *  - nvKmsSurfaceMemoryFormatInfo depth table
 *    (src/nvidia-modeset/lib/nvkms-format.c)
 *  - nvDpySetValidSyncsEvo / ValidateFrequencyRanges / DpySetValidSyncsHelper
 *    (src/nvidia-modeset/src/nvkms-dpy.c)
 *  - NvTiming_CalculateEDIDLimits / 0xFD range limit + EDID 1.4 255-offsets
 *    (src/common/modeset/timing/nvt_edid.c, edid.h)
 *  - InfoStringPrepUserCommon / LogModeValidationBegin / LogModeValidationEnd
 *    (src/nvidia-modeset/src/nvkms.c, nvkms-modepool.c, nvkms-utils.c)
 */
#ifndef NV_RS_NVKMS_MODE_REPLY_H
#define NV_RS_NVKMS_MODE_REPLY_H

#if defined(__KERNEL__)
#include <linux/errno.h>
#include <linux/kernel.h>
#include <linux/math64.h>
#include <linux/string.h>
#include <linux/types.h>
#else
#include <errno.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#endif

#define NVKMS_MODE_VAL_MAX_INFO_STRING_LEN  2048U
#define NVKMS_MODE_VAL_MAX_LAYERS           8U
#define NVKMS_MODE_VAL_MAX_SYNC_RANGES      8U
#define NVKMS_MODE_VAL_VALID_SYNCS_SIZE     148U
#define NVKMS_MODE_VAL_FREQ_RANGES_SIZE     72U
#define NVKMS_MODE_VAL_USAGE_BOUNDS_SIZE    192U
#define NVKMS_MODE_VAL_LAYER_USAGE_STRIDE   24U

#define NVKMS_MODE_VAL_SCALE_FACTOR_1X      1024U
#define NVKMS_MODE_VAL_SCALER_1TAP          0U
#define NVKMS_MODE_VAL_SCALER_2TAPS         1U

#define NVKMS_SYNC_SOURCE_NONE                  0U
#define NVKMS_SYNC_SOURCE_CLIENT_BEFORE_EDID    1U
#define NVKMS_SYNC_SOURCE_EDID                  2U
#define NVKMS_SYNC_SOURCE_CLIENT_AFTER_EDID     3U
#define NVKMS_SYNC_SOURCE_CONSERVATIVE_DEFAULTS 4U

/* Offsets inside NvKmsModeValidationParams (176 B, at req+12 in 580/615/620). */
#define NVKMS_MV_VALID_SYNCS_OFF            12U
#define NVKMS_MV_MAX_PIXEL_DEPTH_OFF        168U

/* Offsets inside NvKmsValidateModeIndexReply (512 B in 580/615/620). */
#define NVKMS_VAL_IDX_REP_VALID_SYNCS       88U
#define NVKMS_VAL_IDX_REP_INFO_LEN          308U
#define NVKMS_VAL_IDX_REP_MODE_USAGE        312U

/* Offsets inside NvKmsValidateModeReply (352 B in 580/615, 360 B in 620). */
#define NVKMS_VAL_MODE_REP_VALID_SYNCS      4U
#define NVKMS_VAL_MODE_REP_INFO_LEN         152U
#define NVKMS_VAL_MODE_REP_MODE_USAGE       160U

/*
 * Hardware surface format masks (bit N = enum NvKmsSurfaceMemoryFormat value N):
 *  - EVO2 main (nvHwFormatFromKmsFormat90) & Volta C37D (nvHwFormatFromKmsFormatC3):
 *      bits 0..11 + bit 35 (RF16_XF16) = 0x800000fff
 *  - EVO2 overlay (EvoOverlayFormatFromKmsFormat91):
 *      bits 1,2,4,5,6,7,10,11,35 = 0x80000cf6
 *  - NVDisplay Turing..Blackwell dGPU (nvHwFormatFromKmsFormatC5 / C6 without
 *    SOC-only 3-plane planar YUV bits 33..34):
 *      bits 0..11 + bits 13..32 + bit 35 = 0x9ffffefff
 */
#define NVKMS_FMTS_EVO2_MAIN        0x0000000800000fffULL
#define NVKMS_FMTS_EVO2_OVERLAY     0x0000000800000cf6ULL
#define NVKMS_FMTS_NVDISP_C3        0x0000000800000fffULL
#define NVKMS_FMTS_NVDISP_C5_PLUS   0x00000009ffffefffULL

#define NVKMS_SURFACE_FORMAT_COUNT  36U

static inline uint32_t nvkms_reply_div_u64(uint64_t n, uint32_t d)
{
#if defined(__KERNEL__)
	return (uint32_t)div_u64(n, d);
#else
	return (uint32_t)(n / (uint64_t)d);
#endif
}

static inline size_t nvkms_reply_scnprintf(char *buf, size_t size, const char *fmt, ...)
{
	va_list args;
	int n;

	if (!buf || size == 0U)
		return 0U;
	va_start(args, fmt);
#if defined(__KERNEL__)
	n = vscnprintf(buf, size, fmt, args);
#else
	n = vsnprintf(buf, size, fmt, args);
	if (n < 0) {
		buf[0] = '\0';
		n = 0;
	} else if ((size_t)n >= size) {
		n = (int)(size - 1U);
	}
#endif
	va_end(args);
	return (size_t)n;
}

/*
 * Stock InfoStringPrepUserCommon (nvkms.c): infoStringSize is at req_len - 16
 * and pInfoString at req_len - 8 in both VALIDATE_MODE_INDEX and VALIDATE_MODE
 * across 580, 615, and 620.
 */
static inline int nvkms_parse_info_string_req(const uint8_t *req, uint32_t req_len,
					      uint32_t *out_size, uint64_t *out_ptr)
{
	uint32_t info_size = 0;
	uint64_t p_info = 0;

	if (!req || req_len < 16U)
		return -EINVAL;
	memcpy(&info_size, req + req_len - 16U, sizeof(info_size));
	memcpy(&p_info, req + req_len - 8U, sizeof(p_info));
	if (info_size == 0U) {
		*out_size = 0U;
		*out_ptr = 0ULL;
		return 0;
	}
	if (info_size > NVKMS_MODE_VAL_MAX_INFO_STRING_LEN ||
	    p_info == 0ULL || p_info > (~(uint64_t)0) - (uint64_t)info_size)
		return -EINVAL;
	*out_size = info_size;
	*out_ptr = p_info;
	return 0;
}

/* Exact depth table from stock 580.178.04 nvkms-format.c (indices 0..35). */
static inline uint64_t nvkms_filter_formats_by_depth(uint64_t formats, uint8_t max_depth)
{
	static const uint8_t format_depth[NVKMS_SURFACE_FORMAT_COUNT] = {
		/*  0 I8                */   8,
		/*  1 A1R5G5B5          */  16,
		/*  2 X1R5G5B5          */  15,
		/*  3 R5G6B5            */  16,
		/*  4 A8R8G8B8          */  32,
		/*  5 X8R8G8B8          */  24,
		/*  6 A2B10G10R10       */  32,
		/*  7 X2B10G10R10       */  30,
		/*  8 A8B8G8R8          */  32,
		/*  9 X8B8G8R8          */  24,
		/* 10 RF16GF16BF16AF16  */  64,
		/* 11 R16G16B16A16      */  64,
		/* 12 RF32GF32BF32AF32  */ 128,
		/* 13 Y8_U8__Y8_V8_N422 */  16,
		/* 14 U8_Y8__V8_Y8_N422 */  16,
		/* 15 Y8___U8V8_N444    */  24,
		/* 16 Y8___V8U8_N444    */  24,
		/* 17 Y8___U8V8_N422    */  16,
		/* 18 Y8___V8U8_N422    */  16,
		/* 19 Y8___U8V8_N420    */  12,
		/* 20 Y8___V8U8_N420    */  12,
		/* 21 Y10___U10V10_N444 */  30,
		/* 22 Y10___V10U10_N444 */  30,
		/* 23 Y10___U10V10_N422 */  20,
		/* 24 Y10___V10U10_N422 */  20,
		/* 25 Y10___U10V10_N420 */  15,
		/* 26 Y10___V10U10_N420 */  15,
		/* 27 Y12___U12V12_N444 */  36,
		/* 28 Y12___V12U12_N444 */  36,
		/* 29 Y12___U12V12_N422 */  24,
		/* 30 Y12___V12U12_N422 */  24,
		/* 31 Y12___U12V12_N420 */  18,
		/* 32 Y12___V12U12_N420 */  18,
		/* 33 Y8___U8___V8_N444 */  24,
		/* 34 Y8___U8___V8_N420 */  12,
		/* 35 RF16GF16BF16XF16  */  64,
	};
	uint64_t filtered = 0ULL;
	uint32_t fmt;

	if (max_depth == 0U)
		return formats;
	for (fmt = 0U; fmt < NVKMS_SURFACE_FORMAT_COUNT; fmt++) {
		uint64_t bit = 1ULL << fmt;

		if ((formats & bit) != 0ULL && format_depth[fmt] <= max_depth)
			filtered |= bit;
	}
	return filtered;
}

/*
 * Populates struct NvKmsUsageBounds (192 B = 8 * 24 B) matching stock
 * nvAssignDefaultUsageBounds() on discrete EVO2 / NVDisplay GPUs.
 * Derives static per-class discrete caps without mapping NVC*73_DISP_CAPABILITIES
 * or invoking RM IMP (stock divergence SD-4863).
 */
static inline void nvkms_fill_mode_usage(uint8_t dst[NVKMS_MODE_VAL_USAGE_BOUNDS_SIZE],
					 uint32_t core_class,
					 const uint8_t max_depth[NVKMS_MODE_VAL_MAX_LAYERS])
{
	bool is_evo2 = (core_class != 0U && core_class < 0xc37dU);
	uint32_t v_taps = is_evo2 ? NVKMS_MODE_VAL_SCALER_1TAP : NVKMS_MODE_VAL_SCALER_2TAPS;
	uint16_t scale_1x = NVKMS_MODE_VAL_SCALE_FACTOR_1X;
	uint32_t layer;

	memset(dst, 0, NVKMS_MODE_VAL_USAGE_BOUNDS_SIZE);
	for (layer = 0U; layer < NVKMS_MODE_VAL_MAX_LAYERS; layer++) {
		uint64_t base_fmts;
		uint64_t fmts;
		uint8_t *ent = dst + layer * NVKMS_MODE_VAL_LAYER_USAGE_STRIDE;

		if (is_evo2) {
			if (layer == 0U)
				base_fmts = NVKMS_FMTS_EVO2_MAIN;
			else if (layer == 1U)
				base_fmts = NVKMS_FMTS_EVO2_OVERLAY;
			else
				base_fmts = 0ULL;
		} else if (core_class >= 0xc57dU) {
			base_fmts = NVKMS_FMTS_NVDISP_C5_PLUS;
		} else {
			base_fmts = NVKMS_FMTS_NVDISP_C3;
		}

		fmts = nvkms_filter_formats_by_depth(base_fmts,
						     max_depth ? max_depth[layer] : 0U);
		if (fmts == 0ULL)
			continue;

		ent[0] = 1U; /* usable = TRUE */
		memcpy(ent + 4U, &scale_1x, sizeof(scale_1x)); /* maxVDownscaleFactor */
		memcpy(ent + 6U, &scale_1x, sizeof(scale_1x)); /* maxHDownscaleFactor */
		memcpy(ent + 8U, &v_taps, sizeof(v_taps));     /* vTaps */
		ent[12] = 0U;                                  /* vUpscalingAllowed = FALSE */
		memcpy(ent + 16U, &fmts, sizeof(fmts));        /* supportedSurfaceMemoryFormats */
	}
}

/*
 * Extracts EDID HSync (Hz) and VRefresh (1/1000 Hz) limits matching stock
 * NvTiming_CalculateEDIDLimits() (nvt_edid.c): scans base DTD timings (plus
 * optional candidate EDID timing) and then overrides with the first 0xFD
 * Display Range Limits descriptor (including EDID 1.4 255-offset flags).
 */
static inline bool nvkms_edid_extract_sync_limits(const uint8_t *edid, uint32_t edid_len,
						  uint32_t fallback_h_hz,
						  uint32_t fallback_v_mhz,
						  uint32_t *out_min_h_hz,
						  uint32_t *out_max_h_hz,
						  uint32_t *out_min_v_mhz,
						  uint32_t *out_max_v_mhz)
{
	static const uint8_t edid_hdr[8] = { 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00 };
	uint32_t min_h = 0xffffffffU, max_h = 0U;
	uint32_t min_v = 0xffffffffU, max_v = 0U;
	uint8_t sum = 0U;
	uint32_t i;

	*out_min_h_hz = 0U;
	*out_max_h_hz = 0U;
	*out_min_v_mhz = 0U;
	*out_max_v_mhz = 0U;

	if (!edid || edid_len < 128U)
		return false;
	if (memcmp(edid, edid_hdr, sizeof(edid_hdr)) != 0 || edid[18] != 1U)
		return false;
	for (i = 0U; i < 128U; i++)
		sum = (uint8_t)(sum + edid[i]);
	if (sum != 0U)
		return false;

	if (fallback_h_hz != 0U) {
		min_h = fallback_h_hz;
		max_h = fallback_h_hz;
	}
	if (fallback_v_mhz != 0U) {
		min_v = fallback_v_mhz;
		max_v = fallback_v_mhz;
	}

	/* Pass 1: base block Detailed Timing Descriptors (offsets 54, 72, 90, 108). */
	for (i = 0U; i < 4U; i++) {
		const uint8_t *d = edid + 54U + i * 18U;
		uint32_t pclk_10khz = (uint32_t)d[0] | ((uint32_t)d[1] << 8);
		uint32_t hactive, hblank, htotal, vactive, vblank, vtotal;
		uint32_t pclk_khz, h_hz, v_mhz;

		if (pclk_10khz == 0U)
			continue;
		hactive = (uint32_t)d[2] | (((uint32_t)d[4] & 0xf0U) << 4);
		hblank = (uint32_t)d[3] | (((uint32_t)d[4] & 0x0fU) << 8);
		vactive = (uint32_t)d[5] | (((uint32_t)d[7] & 0xf0U) << 4);
		vblank = (uint32_t)d[6] | (((uint32_t)d[7] & 0x0fU) << 8);
		htotal = hactive + hblank;
		vtotal = vactive + vblank;
		if (hactive == 0U || vactive == 0U || htotal == 0U || vtotal == 0U)
			continue;
		pclk_khz = pclk_10khz * 10U;
		h_hz = nvkms_reply_div_u64((uint64_t)pclk_khz * 1000ULL + htotal / 2U, htotal);
		v_mhz = nvkms_reply_div_u64((uint64_t)pclk_khz * 1000000ULL +
					    ((uint64_t)htotal * (uint64_t)vtotal) / 2U,
					    htotal * vtotal);
		if (h_hz < min_h)
			min_h = h_hz;
		if (h_hz > max_h)
			max_h = h_hz;
		if (v_mhz < min_v)
			min_v = v_mhz;
		if (v_mhz > max_v)
			max_v = v_mhz;
	}

	/* Pass 2: first 0xFD Display Range Limits descriptor overrides timing bounds. */
	for (i = 0U; i < 4U; i++) {
		const uint8_t *d = edid + 54U + i * 18U;
		uint32_t drl_min_v, drl_max_v, drl_min_h, drl_max_h;

		if (d[0] != 0U || d[1] != 0U || d[2] != 0U || d[3] != 0xfdU)
			continue;
		drl_min_v = d[5];
		drl_max_v = d[6];
		drl_min_h = d[7];
		drl_max_h = d[8];
		/* Stock nvt_edid.c:720-738,2122 & edid.h:115-119 (EDID 1.4 255-offsets). */
		if (edid[19] >= 4U && (d[4] & 0xf0U) == 0U) {
			if ((d[4] & 0x02U) != 0U) {
				drl_max_v += 255U;
				if ((d[4] & 0x01U) != 0U)
					drl_min_v += 255U;
			}
			if ((d[4] & 0x08U) != 0U) {
				drl_max_h += 255U;
				if ((d[4] & 0x04U) != 0U)
					drl_min_h += 255U;
			}
		}
		if (drl_max_v != 0U && drl_min_v <= drl_max_v &&
		    drl_max_h != 0U && drl_min_h <= drl_max_h) {
			if (drl_min_v != 0U)
				min_v = drl_min_v * 1000U;
			max_v = drl_max_v * 1000U;
			if (drl_min_h != 0U)
				min_h = drl_min_h * 1000U;
			max_h = drl_max_h * 1000U;
		}
		break;
	}

	if (min_h <= max_h && max_h != 0U) {
		*out_min_h_hz = min_h;
		*out_max_h_hz = max_h;
	}
	if (min_v <= max_v && max_v != 0U) {
		*out_min_v_mhz = min_v;
		*out_max_v_mhz = max_v;
	}
	return true;
}

/* Stock ValidateFrequencyRanges (nvkms-dpy.c:1017-1037). */
static inline bool nvkms_freq_ranges_valid(const uint8_t ranges[NVKMS_MODE_VAL_FREQ_RANGES_SIZE])
{
	uint32_t num_ranges = 0U, i;

	memcpy(&num_ranges, ranges + 4U, sizeof(num_ranges));
	if (num_ranges >= NVKMS_MODE_VAL_MAX_SYNC_RANGES)
		return false;
	for (i = 0U; i < num_ranges; i++) {
		uint32_t high = 0U, low = 0U;

		memcpy(&high, ranges + 8U + i * 8U, sizeof(high));
		memcpy(&low, ranges + 12U + i * 8U, sizeof(low));
		if (high < low || high == 0U)
			return false;
	}
	return true;
}

/* Stock DpySetValidSyncsHelper (nvkms-dpy.c:1040-1121). */
static inline void nvkms_resolve_freq_ranges(uint8_t ranges[NVKMS_MODE_VAL_FREQ_RANGES_SIZE],
					     bool ignore_edid,
					     uint32_t edid_min, uint32_t edid_max,
					     bool is_horiz)
{
	uint32_t source = 0U;
	uint32_t one = 1U;

	memcpy(&source, ranges, sizeof(source));
	if (source == NVKMS_SYNC_SOURCE_CLIENT_BEFORE_EDID ||
	    source == NVKMS_SYNC_SOURCE_CLIENT_AFTER_EDID) {
		if (!nvkms_freq_ranges_valid(ranges)) {
			memset(ranges, 0, NVKMS_MODE_VAL_FREQ_RANGES_SIZE);
			source = NVKMS_SYNC_SOURCE_NONE;
		}
	}

	if (source == NVKMS_SYNC_SOURCE_CLIENT_BEFORE_EDID)
		return;

	if (!ignore_edid && edid_min != 0U && edid_max != 0U && edid_min <= edid_max) {
		uint32_t edid_src = NVKMS_SYNC_SOURCE_EDID;

		memset(ranges, 0, NVKMS_MODE_VAL_FREQ_RANGES_SIZE);
		memcpy(ranges + 0U, &edid_src, sizeof(edid_src));
		memcpy(ranges + 4U, &one, sizeof(one));
		memcpy(ranges + 8U, &edid_max, sizeof(edid_max));  /* range[0].high */
		memcpy(ranges + 12U, &edid_min, sizeof(edid_min)); /* range[0].low */
		return;
	}

	if (source == NVKMS_SYNC_SOURCE_CLIENT_AFTER_EDID)
		return;

	{
		uint32_t def_src = NVKMS_SYNC_SOURCE_CONSERVATIVE_DEFAULTS;
		uint32_t low = is_horiz ? 28000U : 43000U;
		uint32_t high = is_horiz ? 55000U : 72000U;

		memset(ranges, 0, NVKMS_MODE_VAL_FREQ_RANGES_SIZE);
		memcpy(ranges + 0U, &def_src, sizeof(def_src));
		memcpy(ranges + 4U, &one, sizeof(one));
		memcpy(ranges + 8U, &high, sizeof(high)); /* range[0].high */
		memcpy(ranges + 12U, &low, sizeof(low));  /* range[0].low */
	}
}

/*
 * Stock nvDpySetValidSyncsEvo (nvkms-dpy.c:1147-1161); populates reply.validSyncs
 * from base-block DTDs and 0xFD without enforcing conservative defaults on
 * client-supplied custom modes (stock divergence SD-4863).
 */
static inline void nvkms_fill_valid_syncs(uint8_t dst[NVKMS_MODE_VAL_VALID_SYNCS_SIZE],
					  const uint8_t req_valid_syncs[NVKMS_MODE_VAL_VALID_SYNCS_SIZE],
					  const uint8_t *edid, uint32_t edid_len,
					  uint32_t fallback_h_hz, uint32_t fallback_v_mhz)
{
	uint32_t min_h = 0U, max_h = 0U, min_v = 0U, max_v = 0U;
	bool ignore_edid;

	memcpy(dst, req_valid_syncs, NVKMS_MODE_VAL_VALID_SYNCS_SIZE);
	ignore_edid = dst[0] != 0U;
	(void)nvkms_edid_extract_sync_limits(edid, edid_len, fallback_h_hz, fallback_v_mhz,
					     &min_h, &max_h, &min_v, &max_v);
	nvkms_resolve_freq_ranges(dst + 4U, ignore_edid, min_h, max_h, true);
	nvkms_resolve_freq_ranges(dst + 76U, ignore_edid, min_v, max_v, false);
}

/*
 * Formats stock LogModeValidationBegin + nvEvoLogModeValidationModeTimings +
 * LogModeValidationEnd (nvkms-modepool.c:901-975) into buf[0..buf_size-1]
 * without IMP/viewport lines (stock divergence SD-4863).
 * Returns bytes written including terminating '\0' (0 when buf_size == 0).
 */
static inline uint32_t nvkms_format_mode_info_string(char *buf, uint32_t buf_size,
						     uint32_t pclk_khz,
						     uint32_t refresh_mhz,
						     uint32_t hdisplay,
						     uint32_t hsync_start,
						     uint32_t hsync_end,
						     uint32_t htotal,
						     uint32_t vdisplay,
						     uint32_t vsync_start,
						     uint32_t vsync_end,
						     uint32_t vtotal,
						     uint32_t flags,
						     bool valid,
						     bool write_if_empty,
						     const char *reject_reason)
{
	uint32_t hz = nvkms_reply_div_u64((uint64_t)refresh_mhz + 500ULL, 1000U);
	uint32_t pclk_mhz = pclk_khz / 1000U;
	uint32_t pclk_frac = (pclk_khz % 1000U) / 10U;
	size_t off = 0U;

	if (!buf || buf_size == 0U)
		return 0U;
	buf[0] = '\0';
	off += nvkms_reply_scnprintf(buf + off, buf_size - off,
				     "%u x %u @ %u Hz\n"
				     "  Pixel Clock      : %u.%02u MHz\n"
				     "  HRes, HSyncStart : %4u, %4u\n"
				     "  HSyncEnd, HTotal : %4u, %4u\n"
				     "  VRes, VSyncStart : %4u, %4u\n"
				     "  VSyncEnd, VTotal : %4u, %4u\n"
				     "  Sync Polarity    : %s%s%s%s\n",
				     hdisplay, vdisplay, hz,
				     pclk_mhz, pclk_frac,
				     hdisplay, hsync_start,
				     hsync_end, htotal,
				     vdisplay, vsync_start,
				     vsync_end, vtotal,
				     (flags & 0x01U) ? "+H " : "",
				     (flags & 0x02U) ? "-H " : "",
				     (flags & 0x04U) ? "+V " : "",
				     (flags & 0x08U) ? "-V " : "");
	if ((flags & 0x10U) != 0U && off < buf_size)
		off += nvkms_reply_scnprintf(buf + off, buf_size - off,
					     "  Extra            : Interlace\n");
	if (!valid && off < buf_size)
		off += nvkms_reply_scnprintf(buf + off, buf_size - off,
					     "Mode is rejected: %s.\n",
					     reject_reason ? reject_reason : "Unknown failure");
	/* Stock nvkms-modepool.c:128 (ValidateModeIndex) writes len+1 whenever
	 * infoStringSize > 0, whereas nvkms-modepool.c:174 (ValidateMode) writes
	 * len+1 only when infoString.length > 0. */
	if (off == 0U && !write_if_empty)
		return 0U;
	return (uint32_t)(off + 1U);
}

/*
 * Shared reply population for VALIDATE_MODE_INDEX and VALIDATE_MODE:
 * fills validSyncs, modeUsage (only when valid), and optional infoString +
 * infoStringLenWritten at the caller-provided reply offsets.
 */
static inline void nvkms_fill_validate_reply_common(
	uint8_t *reply, uint32_t valid_syncs_off, uint32_t info_len_off,
	uint32_t mode_usage_off, const uint8_t *mv, const uint8_t *edid,
	uint32_t edid_len, uint32_t core_class, bool valid,
	uint32_t fb_h_hz, uint32_t fb_v_mhz,
	uint32_t pclk_khz, uint32_t refresh_mhz,
	uint32_t hdisplay, uint32_t hsync_start, uint32_t hsync_end, uint32_t htotal,
	uint32_t vdisplay, uint32_t vsync_start, uint32_t vsync_end, uint32_t vtotal,
	uint32_t flags, char *info_buf, uint32_t info_size,
	bool write_if_empty, const char *reject_reason, uint32_t *out_info_written)
{
	uint32_t written = 0U;

	nvkms_fill_valid_syncs(reply + valid_syncs_off,
			       mv + NVKMS_MV_VALID_SYNCS_OFF,
			       edid, edid_len, fb_h_hz, fb_v_mhz);
	if (valid)
		nvkms_fill_mode_usage(reply + mode_usage_off,
				      core_class,
				      mv + NVKMS_MV_MAX_PIXEL_DEPTH_OFF);
	if (info_buf && info_size > 0U) {
		written = nvkms_format_mode_info_string(
			info_buf, info_size,
			pclk_khz, refresh_mhz,
			hdisplay, hsync_start, hsync_end, htotal,
			vdisplay, vsync_start, vsync_end, vtotal,
			flags, valid, write_if_empty, reject_reason);
		memcpy(reply + info_len_off, &written, sizeof(written));
	}
	*out_info_written = written;
}

#endif /* NV_RS_NVKMS_MODE_REPLY_H */
