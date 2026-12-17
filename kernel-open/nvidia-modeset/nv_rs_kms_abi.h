/* SPDX-License-Identifier: MIT */
/*
 * Clean-room internal KAPI & NVKMS ABI shared between standalone
 * nvidia_rs_modeset.ko and nvidia_rs_drm.ko (matching NVIDIA 580.178.04).
 */
#ifndef _NV_RS_KMS_ABI_H_
#define _NV_RS_KMS_ABI_H_

#include <linux/types.h>
#include <linux/ioctl.h>
#ifdef __KERNEL__
#include <linux/errno.h>
#include <linux/list.h>
#include <linux/mutex.h>
#include <linux/refcount.h>
#endif

struct device;
struct dma_buf_attachment;
struct sg_table;
struct device;
struct module;

#define NV_RS_KMS_MAX_GPUS        32
#define NV_RS_KMS_MAX_HEADS        4
#define NV_RS_KMS_MAX_CONNECTORS  16
#define NV_RS_KMS_EDID_MAX_BYTES 2048
#define NV_RS_KMS_LUT_MAX_ENTRIES 1024U
#define NV_RS_KMS_ALLOC_FORCE_SYSMEM (1U << 31)
#define NV_RS_KMS_ELD_MAX_BYTES    96U
#define NV_RS_KMS_ABI_VERSION      3U
#define NV_RS_KMS_OPS_ABI_VERSION  NV_RS_KMS_ABI_VERSION

/* Bitmask returned by nv_rs_kms_ops::get_head_features(). */
#define NV_RS_KMS_HEAD_FEAT_COLOR_MGMT (1U << 0)
#define NV_RS_KMS_HEAD_FEAT_VRR        (1U << 1)

/* Exact 580.178.04 /dev/nvidia-modeset ioctl wrapper (nvkms-ioctl.h). */
struct nv_rs_nvkms_ioctl_params {
	u32 cmd;
	u32 size;
	u64 address __aligned(8);
};

#define NV_RS_NVKMS_IOCTL_MAGIC 'm'
#define NV_RS_NVKMS_IOCTL_CMD   0
#define NV_RS_NVKMS_IOCTL_IOWR \
	_IOWR(NV_RS_NVKMS_IOCTL_MAGIC, NV_RS_NVKMS_IOCTL_CMD, \
	      struct nv_rs_nvkms_ioctl_params)

/* Bitmask for nv_rs_kms_gpu_caps::rm_abi_flags. */
#define NV_RS_KMS_ABI_FLAG_GMC  (1U << 0)

/* Must match Rust #[repr(C)] NvRsKmsGpuCaps in src/nvidia/kernel/modeset_ffi.rs. */
struct nv_rs_kms_gpu_caps {
	u32 gpu_id;
	u32 boot0;
	u32 arch_family;
	u8  display_present;
	u8  is_gsp_rm;
	u8  max_heads;
	u8  max_sors;
	u8  max_windows;
	u8  generic_page_kind;
	u8  page_kind_generation;
	u8  sector_layout;
	u32 disp_class;
	u32 sf_user_class;
	u32 core_channel_class;
	u32 window_channel_class;
	u32 window_imm_channel_class;
	u32 cursor_channel_class;
	u32 rm_abi_flags;
	u32 max_single_head_pclk_khz;
	u64 bar0_phys;
	u64 bar0_size;
	u64 bar1_phys;
	u64 bar1_size;
	void *os_device_ptr;
};

/* Must match nv_gpu_info_t / NvGpuInfo in src/nvidia/src/gpu/display.rs. */
struct nv_rs_modeset_gpu_info {
	u32 gpu_id;
	struct {
		u32 domain;
		u8  bus;
		u8  slot;
		u8  function;
	} pci_info;
	u8  needs_numa_setup;
	void *os_device_ptr;
};

struct nv_rs_modeset_callbacks {
	void (*suspend)(u32 gpu_id);
	void (*resume)(u32 gpu_id);
	void (*remove)(u32 gpu_id);
	void (*probe)(const struct nv_rs_modeset_gpu_info *gpu_info);
};

/* Connector signal/protocol types mapped cleanly to DRM_MODE_CONNECTOR_*. */
enum nv_rs_kms_connector_type {
	NV_RS_KMS_CONN_UNKNOWN = 0,
	NV_RS_KMS_CONN_DP      = 1,
	NV_RS_KMS_CONN_HDMI    = 2,
	NV_RS_KMS_CONN_EDP     = 3,
	NV_RS_KMS_CONN_DVI     = 4,
	NV_RS_KMS_CONN_VGA     = 5,
	NV_RS_KMS_CONN_VIRTUAL = 6,
};

/* Values for nv_rs_kms_connector_info.dp_msa_timing_par_ignored (DPCD 0x00007[6]):
 * 0 = confirmed false (or non-DP / disconnected), 1 = confirmed true,
 * 2 = DP/eDP AUX read failed (unknown; DRM preserves last confirmed value while connected). */
#define NV_RS_KMS_DP_MSA_FALSE   0U
#define NV_RS_KMS_DP_MSA_TRUE    1U
#define NV_RS_KMS_DP_MSA_UNKNOWN 2U

struct nv_rs_kms_connector_info {
	u32 dpy_id;           /* NV0073 display ID bitmask */
	u32 physical_index;   /* RM connector index or U32_MAX if unavailable */
	u32 sor_index;
	u32 possible_heads;   /* Bitmask of heads able to drive this connector */
	u8  type;             /* enum nv_rs_kms_connector_type */
	u8  dp_msa_timing_par_ignored; /* NV_RS_KMS_DP_MSA_* (DPCD 0x00007 bit 6) */
	u8  max_bpc;          /* EDID sink max bpc (6/8/10/12), or 0 if unknown */
	u8  link_status_bad;  /* 1 if active DP link recovery failed (DRM_MODE_LINK_STATUS_BAD) */
	u8  connected;
	u8  is_dp_mst;
	u8  internal;
	u8  display_type;     /* NV0073_CTRL_SPECIFIC_DISPLAY_TYPE_* */
};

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

/* Must match Rust #[repr(C)] NvRsModesetVramAlloc in src/nvidia/kernel/modeset_ffi.rs. */
struct nv_rs_modeset_vram_alloc {
	u64 vram_offset;
	u64 bar1_phys;
	u64 size;
	u64 token;
	u8  pte_kind;
	u8  bar1_mappable;
	u8  pad[6];
};

/* Must match modeset_iface_exports.c nv_rs_modeset_dma_alloc / dma_free. */
struct nv_rs_modeset_dma_buf {
	void *cpu_va;
	u64   dma_addr;
	u64   size;
	void *os_handle;
	/* Set while the buffer holds one of the core module's retention slots.  The slot is taken when
	 * the buffer is created and travels with the descriptor into the parked list, so it goes back
	 * to the pool only once the buffer is really freed: on a clean teardown, or on a later reclaim
	 * after the firmware confirmed the client is gone. */
	bool  retained;
};

#ifdef __KERNEL__
/* Core-owned parking record for an allocator-backed VRAM token whose RM
 * teardown did not confirm before nvidia_rs_modeset.ko unloads.
 * Pre-allocated before acquiring a VRAM token so parking at module exit
 * requires zero allocation and cannot fail even under OOM. */
struct nv_rs_modeset_parked_vram {
	u32 gpu_id;
	u32 h_client;
	u64 token;
	struct list_head link;
};

/* Core-owned parking record for retained sysmem scanout/RM-mirrored backing
 * (pages, pin token, DMA scatter-gather mapping, and PCI device reference)
 * whose RM teardown did not confirm before nvidia_rs_modeset.ko unloads.
 * Pre-allocated per sysmem memory entry so parking at module exit requires
 * zero allocation and cannot fail even under OOM. */
struct nv_rs_modeset_parked_sysmem {
	u32 gpu_id;
	u32 h_client;
	struct page **pages;
	u32 page_count;
	u64 sysmem_pin_token;
	struct sg_table *sysmem_dma_sgt;
	struct device *sysmem_dma_dev;
	struct list_head link;
};

/* Core-owned parking record for an unresolved VRR/DSC/power-off display cleanup
 * parked in nvidia_rs.ko across nvidia_rs_modeset.ko unload/reload when module
 * exit cannot complete monitor-side teardown (or an unconfirmed RM root still
 * gates it). Pre-allocated per device cleanup slot so parking at module exit
 * requires zero allocation and cannot fail even under OOM. */
struct nv_rs_modeset_parked_root {
	u32 gpu_id;
	u32 h_client;
	struct list_head link;
};

struct nv_rs_modeset_parked_vrr {
	u32 gpu_id;
	u32 h_client; /* 0 = quiesced & ready to adopt/retry; nonzero = gated */
	u32 head;
	u32 vrr_head;
	u32 dpy_id;
	u32 sor_proto;
	u8  vrr_pending;
	u8  power_off_pending;
	u8  has_vrr_head;
	u8  vrr_steps;
	u32 dsc_sink_mask;
	u32 dsc_fec_mask;
	u32 dsc_fec_ready_mask;
	u32 dsc_power_off_mask;
	struct nv_rs_kms_mode_timings mode;
	struct list_head link;
};
#endif

/* The free opcode of the kernel RM control node (`NVOS00`): six words, the status of the call left
 * in the last one.  Shared so the core module can re-issue a free for a client whose notifier
 * buffer it holds, without the modeset module being loaded. */
#define NV_RS_RM_OP_FREE 0x00U
struct nv_rs_rm_free_cmd {
	u32 op;
	u32 pad;
	u32 h_root;
	u32 h_parent;
	u32 h_old;
	u32 status;
};

#ifdef __KERNEL__
struct nv_rs_kms_bar1_revoker {
	struct list_head link;
	void (*revoke)(struct nv_rs_kms_bar1_revoker *rev);
};

/* Pinned memory backing (LUT/cursor/FB VRAM token or sysmem pages + RM pin token)
 * transferred from a retained KMS device to nvidia_rs.ko on modeset unload when
 * root RM_FREE remained unconfirmed. Released only on confirmed RM_FREE or
 * confirmed GPU stop. */
struct nv_rs_modeset_retained_mem {
	struct list_head link;
	u32 gpu_id;
	u32 h_client;
	u8 is_vidmem;
	u64 vram_token;
	struct page **pages;
	u32 page_count;
	u64 sysmem_pin_token;
	struct sg_table *sysmem_dma_sgt;
	struct device *sysmem_dma_dev;
	/* Pending display-quiesce / unconfirmed-scanout / DSC-FEC / power-off
	 * masks carried across modeset unload while root RM_FREE remained unconfirmed. */
	u32 unquiesced_dpy_mask;
	u32 unconfirmed_scanout_mask;
	u32 dsc_teardown_sink_mask;
	u32 dsc_teardown_fec_mask;
	u32 dsc_teardown_fec_ready_mask;
	u32 dsc_pending_power_off_mask;
};
#endif

struct nv_rs_kms_memory {
	u64 handle_id;
	u64 size;
	u32 page_count;
	u8  block_linear;
	u8  compressible;
	u8  is_vidmem;
	u8  no_scanout;
	u64 vram_offset;
	u64 vram_token;
	/* Pre-reserved descriptor for nv_rs_modeset_vram_park() so parking after an unconfirmed
	 * RM FREE cannot fail for want of an allocation. */
	void *vram_park_desc;
	u64 bar1_phys;
	u64 bar1_cookie;
#ifdef __KERNEL__
	/* Kernel-only dynamic BAR1 revocation state (#1272); userspace ABI probes
	 * include this header without <linux/list.h> / <linux/mutex.h>. */
	struct mutex bar1_lock;
	bool bar1_revoked;
	bool bar1_zap_done;
	struct mutex bar1_revoke_lock;
	struct list_head bar1_revokers;
#endif
	u32 rm_mem_handle;
	u32 rm_ctxdma_handle;
	u64 sysmem_pin_token;
	struct page **pages;
	void *kmap_addr;
	u32 refcount;
};

/* Refcounted PRIME DMA-BUF mapping handle shared between nvidia_rs_drm and
 * nvidia_rs_modeset so an unquiesced scanout teardown can pin the exact
 * (attach, sgt) DMA mapping past drm_device release without leaving a
 * GEM -> drm_device reference cycle.  Also carries (gpu_id, h_client) so
 * nvidia_rs_modeset unload can park it directly in nvidia_rs.ko without
 * allocating and nvidia_rs.ko can release it after confirmed client free or
 * GPU stop. */
struct nv_rs_kms_prime_pin {
	struct list_head link;
	refcount_t refs;
	struct dma_buf_attachment *attach;
	struct sg_table *sgt;
	struct device *dev;
	u32 gpu_id;
	u32 h_client;
	u32 retained_head_mask;
	bool retained;
};

/* Parked scanout memory backing embedded at offset 0 of nv_rs_kms_mem_entry
 * so nvidia_rs_modeset unload can transfer unquiesced scanout memory to
 * nvidia_rs.ko without allocating and nvidia_rs.ko can release every backing
 * resource after confirmed RM client free or GPU stop. */
struct nv_rs_modeset_parked_scanout_mem {
	struct list_head link;
	u32 gpu_id;
	u32 h_client;
	u8  is_vidmem;
	u32 page_count;
	u64 vram_token;
	u64 bar1_cookie;
	u64 sysmem_pin_token;
	struct page **pages;
	void *kmap_addr;
	struct sg_table *sysmem_dma_sgt;
	struct device *sysmem_dma_dev;
};

/* Normalized DRM colorspace enums passed from nvidia_rs_drm to nvidia_rs_modeset. */
#define NV_RS_KMS_COLORSPACE_DEFAULT     0U
#define NV_RS_KMS_COLORSPACE_BT601       1U
#define NV_RS_KMS_COLORSPACE_BT709       2U
#define NV_RS_KMS_COLORSPACE_BT2020_RGB  3U
#define NV_RS_KMS_COLORSPACE_BT2020_YCC  4U

/* CTA-861.3 Static Metadata Type 1 payload passed from DRM HDR_OUTPUT_METADATA. */
struct nv_rs_kms_hdr_metadata {
	u8  enabled;
	u8  eotf;
	u8  metadata_type;
	u8  pad;
	u16 display_primaries_x[3];
	u16 display_primaries_y[3];
	u16 white_point_x;
	u16 white_point_y;
	u16 max_display_mastering_luminance;
	u16 min_display_mastering_luminance;
	u16 max_cll;
	u16 max_fall;
};

struct nv_rs_kms_head_commit {
	u32 head;
	u32 dpy_id;
	u32 connector_type;   /* enum nv_rs_kms_connector_type */
	u32 sor_index;
	u8  enable;
	u8  tearing;
	u8  vrr_enabled;
	u8  out_applied;          /* Set to 1 by commit_head iff HW Core/Window work submitted */
	u8  out_scanout_applied;  /* Set to 1 by commit_head iff effective head state applied (Window commit when primary flip requested, or active head state on Core-only/no-op commits) */
	u8  primary_submitted;    /* Out: 1 iff KMS submitted a primary ISO0 replacement */
	u8  cursor_submitted;     /* Out: 1 iff KMS submitted a Core cursor update */
	u8  max_bpc;              /* Requested max_bpc (0 = auto, or 6/8/10/12) */
	u16 vrr_min_hz;           /* Connector EDID VRR min refresh (Hz), 0 if unset */
	u8  colorspace;           /* NV_RS_KMS_COLORSPACE_* */
	u8  hdr_changed;
	u8  colorspace_changed;
	u8  vrr_capable;          /* Sink/connector is VRR-capable (for 2Heads1OR lockout) */
	u8  keep_power;           /* Mode-change disable; skip DPMS power-off */
	u8  pad2[3];
	u64 hw_vblank_seq;        /* Out: head's hardware vblank sequence at submission */
	struct nv_rs_kms_hdr_metadata hdr;
	struct nv_rs_kms_mode_timings mode;
	struct nv_rs_kms_memory *primary_mem;
	u64 primary_dma_addr; /* Fallback DMA address for foreign DMA-BUF FBs */
	u32 fb_width;
	u32 fb_height;
	u32 fb_pitch;
	u32 fb_format;        /* DRM_FORMAT_* fourcc */
	u64 fb_modifier;      /* DRM_FORMAT_MOD_* */
	u32 fb_offset;
	struct nv_rs_kms_memory *cursor_mem;
	s32 cursor_x;
	s32 cursor_y;
	u32 cursor_w;
	u32 cursor_h;
	u8  audio_eld[NV_RS_KMS_ELD_MAX_BYTES];
	u8  audio_eld_len;
	u8  audio_max_freq;
	u8  audio_pad[2];
};

/* Layout-identical to Linux UAPI struct drm_color_lut (4 x u16 = 8 bytes). */
struct nv_rs_kms_lut_entry {
	u16 red;
	u16 green;
	u16 blue;
	u16 reserved;
};

struct nv_rs_kms_color_state {
	u32 head;
	u8  degamma_enabled;
	u8  gamma_enabled;
	u8  ctm_enabled;
	u8  pad;
	u32 degamma_len;
	u32 gamma_len;
	const struct nv_rs_kms_lut_entry *degamma_lut;
	const struct nv_rs_kms_lut_entry *gamma_lut;
	s32 ctm_csc[3][4];    /* S15.16 3x4 CSC matrix (column 3 zeroed) */
};

struct nv_rs_kms_device;
struct nv_rs_kms_semsurf;
struct nv_rs_kms_semsurf_waiter;

typedef void (*nv_rs_kms_semsurf_cb_t)(void *ctx);

struct nv_rs_kms_drm_callbacks {
	void (*gpu_probe)(u32 gpu_id);
	void (*gpu_remove)(u32 gpu_id);
	void (*gpu_suspend)(u32 gpu_id);
	void (*gpu_resume)(u32 gpu_id);
	void (*hotplug)(u32 gpu_id, u32 dpy_mask);
	void (*vblank)(u32 gpu_id, u32 head, bool hw_vblank, u64 hw_vblank_seq);
};

struct nv_rs_kms_ops {
	u32 abi_version;
	u32 ops_size;

	u32 (*enumerate_gpus)(u32 *gpu_ids, u32 max_gpus);
	int (*set_drm_callbacks)(const struct nv_rs_kms_drm_callbacks *cb);

	int (*open_device)(u32 gpu_id, struct nv_rs_kms_device **out_dev);
	void (*close_device)(struct nv_rs_kms_device *dev);

	int (*get_gpu_caps)(struct nv_rs_kms_device *dev,
			    struct nv_rs_kms_gpu_caps *out_caps);
	int (*query_connectors)(struct nv_rs_kms_device *dev,
				struct nv_rs_kms_connector_info *out_conns,
				u32 max_conns, u32 *out_count);
	int (*get_edid)(struct nv_rs_kms_device *dev, u32 dpy_id,
			u8 *buf, u32 buf_len, u32 *out_len);

	struct nv_rs_kms_memory *(*alloc_memory)(struct nv_rs_kms_device *dev,
						 u64 size, u8 block_linear,
						 u8 compressible, u32 flags);
	struct nv_rs_kms_memory *(*import_memory)(struct nv_rs_kms_device *dev,
						  u64 handle_id, u64 size);
	struct nv_rs_kms_memory *(*import_memory_fd)(struct nv_rs_kms_device *dev,
						     u32 fd, u64 size, u8 is_vidmem);
	int (*export_memory)(struct nv_rs_kms_device *dev,
			     struct nv_rs_kms_memory *mem, u64 *out_handle_id);
	int (*export_memory_fd)(struct nv_rs_kms_device *dev,
				struct nv_rs_kms_memory *mem, u32 fd);
	/* Wraps an imported PRIME DMA-BUF scatterlist in a temporary RM 0x0071
	 * external-memory handle, exports it to `fd` via 0x00003d05, and drops
	 * the temporary handle (the export FD and any imported RM handles keep
	 * `(release_priv, release_owner)` pinned until the last RM ref drops).
	 * Always consumes `(release_priv, release_owner)` on both success and error. */
	int (*export_dmabuf_sgt_fd)(struct nv_rs_kms_device *dev,
				    const struct sg_table *sgt, u64 size, u32 fd,
				    void (*release_fn)(void *),
				    void *release_priv,
				    struct module *release_owner);
	/* Returns 0 when RM handles and host tracking are released, or -EBUSY
	 * when GSP-RM refused RM_FREE (entry and RM handle remain live for retry). */
	int (*free_memory)(struct nv_rs_kms_device *dev,
			   struct nv_rs_kms_memory *mem);
	void (*put_prime_pin)(struct nv_rs_kms_prime_pin *pin);
	void (*retain_scanout_backing)(struct nv_rs_kms_device *dev,
				       u32 head,
				       struct nv_rs_kms_memory *mem,
				       struct nv_rs_kms_prime_pin *prime_pin,
				       struct sg_table **dma_sgt_io,
				       struct device *dma_dev);

	int (*commit_head)(struct nv_rs_kms_device *dev,
			   struct nv_rs_kms_head_commit *commit);
	int (*move_cursor)(struct nv_rs_kms_device *dev, u32 head, s32 x, s32 y);
	int (*validate_mode)(struct nv_rs_kms_device *dev, u32 dpy_id,
			     u32 connector_type, u32 sor_index,
			     const struct nv_rs_kms_mode_timings *mode,
			     u32 fb_format);
	int (*enable_vblank)(struct nv_rs_kms_device *dev, u32 head);
	void (*disable_vblank)(struct nv_rs_kms_device *dev, u32 head);
	int (*get_crc32)(struct nv_rs_kms_device *dev, u32 head,
			 u32 *comp_crc, u32 *rg_crc, u32 *out_crc);

	struct nv_rs_kms_semsurf *(*semsurf_create)(struct nv_rs_kms_device *dev,
						    u64 size);
	struct nv_rs_kms_semsurf *(*semsurf_import)(struct nv_rs_kms_device *dev,
						    u32 rm_client, u32 rm_object,
						    u64 size);
	void (*semsurf_destroy)(struct nv_rs_kms_device *dev,
				struct nv_rs_kms_semsurf *ss);
	u64 (*semsurf_read)(struct nv_rs_kms_semsurf *ss, u64 index);
	int (*semsurf_signal)(struct nv_rs_kms_semsurf *ss, u64 index, u64 value);
	int (*semsurf_register_waiter)(struct nv_rs_kms_semsurf *ss,
				       u64 index, u64 wait_value,
				       nv_rs_kms_semsurf_cb_t cb, void *ctx,
				       struct nv_rs_kms_semsurf_waiter **out_waiter);
	bool (*semsurf_cancel_waiter)(struct nv_rs_kms_semsurf *ss,
				      struct nv_rs_kms_semsurf_waiter *waiter);

	int (*grant_permissions)(struct nv_rs_kms_device *dev, u64 issuer_id,
				 s32 fd, u32 dpy_id, u32 type);
	int (*revoke_permissions)(struct nv_rs_kms_device *dev, u64 issuer_id,
				  u32 dpy_id, u32 type);
	void (*release_issuer_permissions)(u64 issuer_id);
	int (*prepare_scanout)(struct nv_rs_kms_device *dev,
			       struct nv_rs_kms_memory *mem);
	void (*set_drm_master)(u32 gpu_id, u32 pid, u64 start_time);

	/* ABI v2 extensions (appended to preserve v1 prefix offsets): */
	/* Authoritative read-only probe flag from nvidia_rs_modeset.readonly_probe. */
	u8  readonly_probe;
	u8  abi_pad[7];
	/* Binds a contiguous foreign PRIME DMA-BUF bus address as host-side
	 * sysmem NV01_CONTEXT_DMA (0x0002) for Volta-Ada (< C97E) scanout.
	 * If ContextDma allocation or channel bind fails AND rollback RM_FREE
	 * fails, returns a cleanup-only entry with `no_scanout = 1` so DRM can
	 * transfer the entry and GEM reference to its retained cleanup list
	 * without permitting scanout. */
	struct nv_rs_kms_memory *(*import_dmabuf_dma)(struct nv_rs_kms_device *dev,
						      u64 dma_addr, u64 size,
						      u8 block_linear);
	/* Emergency hardware teardown during device unplug/unload when a head
	 * disable or PRIME RM_FREE still failed: stops display channels and
	 * destroys the GSP RM client while keeping host mem_list intact so
	 * subsequent free_memory() calls release remaining entries cleanly.
	 * Returns 0 only when RM client destruction is confirmed, or -EBUSY
	 * when root RM_FREE failed (caller MUST keep DMA/GEM refs pinned). */
	int (*quiesce_device)(struct nv_rs_kms_device *dev);
	/* Waits until any pending primary/cursor flip kicked off by
	 * commit_head() on `head` has latched in hardware ARMED state
	 * (or returns 0 immediately when no physical display channels are
	 * active). Returns -EBUSY if hardware has not latched or PCI/teardown
	 * state is unconfirmed. */
	int (*wait_head_latched)(struct nv_rs_kms_device *dev, u32 head);
	/* Like free_memory(), but when RM_FREE fails (-EBUSY) hands ownership
	 * of `mem` to the modeset device's deferred retry worker instead of
	 * leaving it caller-owned on mem_list. */
	void (*abandon_memory)(struct nv_rs_kms_device *dev,
			       struct nv_rs_kms_memory *mem);
	/* Bitmask of heads ready for primary scanout (all heads on synthetic
	 * devices; heads with ready Window pushbuffers on physical hardware). */
	u32 (*get_ready_head_mask)(struct nv_rs_kms_device *dev);
	/* Non-sleeping single-sample check matching wait_head_latched(): returns 0
	 * once the pending flip has latched, -EAGAIN while hardware is still pending,
	 * -ENOLCK on lock contention (hardware not sampled), or -EBUSY if
	 * hardware/PCI state is unconfirmed. */
	int (*poll_head_latched)(struct nv_rs_kms_device *dev, u32 head);
	u32 (*get_head_features)(struct nv_rs_kms_device *dev, u32 head);
	int (*set_lut)(struct nv_rs_kms_device *dev,
		       const struct nv_rs_kms_color_state *color);
	int (*poll_win_idle)(struct nv_rs_kms_device *dev, u32 head);
	int (*get_dp_link_bad_mask)(struct nv_rs_kms_device *dev,
				    u32 *out_bad_mask);
	int (*semsurf_wait_and_signal)(struct nv_rs_kms_semsurf *ss,
				       u64 index, u64 wait_value,
				       u64 new_value);
};

int nv_rs_kms_get_ops_v2(struct nv_rs_kms_ops *out_ops, u32 abi_version,
			 size_t ops_size, size_t head_commit_size);

#endif /* _NV_RS_KMS_ABI_H_ */
