# Ampere (GA10x) on the R620 runtime

Status: **not enabled**. Issue QuixiAI/nvdriver#83 (GA104 RTX 3080 Laptop, `10de:249c`).
`boot_gsp_rm` allows the R620 runtime only for families in
`gsp_image::r620_runtime_supported` (Ada only). No Ampere hardware was available;
everything below is static analysis against `nvidia-open-620.73.04`.

Legend: **[seen]** read in source at the cited place; **[inferred]** not read from a
primary source. `OPEN` = `nvidia-open-620.73.04/src/nvidia`, `GEN` = `OPEN/generated`.
`RS` = this repo (`src/nvidia/...`).

## Difference table (GA10x vs AD10x, 620 boot path)

| # | Area | GA10x | AD10x | Same as Ada? |
|---|------|-------|-------|--------------|
| 1 | Secure scrubber (SEC2) | `kgspExecuteScrubberIfNeeded` unset, `kgspIsScrubberImageSupported` = FALSE [seen: `GEN/g_kernel_gsp_nvoc.c` 1385-1409, `g_kernel_gsp_nvoc.h` 2086-2092]; `ksec2GetBinArchiveSecurescrubUcode` unset [seen: `g_kernel_sec2_nvoc.c` 464-479] | `_AD102` scrubber, handoff `NV_PGC6_BSI_VPR_SECURE_SCRATCH_15` [seen: `OPEN/src/kernel/gpu/gsp/arch/ada/kernel_gsp_ad102.c` 36-87] | **No** |
| 2 | Scrubber needed anyway? | Image allocated only if `neededSize > prescrubbed (256 MiB)` [seen: `arch/turing/kernel_gsp_tu102.c` 1335-1356; `g_kernel_gsp_nvoc.h` 2078-2080]; boot skips scrubber when `pScrubberUcode == NULL` [seen: `kernel_gsp_tu102.c` 360-364] | Always (WAR Bug 5016200) | **No** |
| 3 | WPR heap sizing | Capped so WPR fits in the 256 MiB pre-scrubbed top of FB. RS has this path (`AdaWprPolicy.scrubber_supported = false`, `gsp_boot.rs` 331-343, test at ~1399) but `stage_r620_ada_wpr` hard-codes `true` (`gsp_bringup.rs` ~1973) [seen]. Whether the cap formula equals `kgspCalculateGspFwHeapSize` for Ampere was not re-checked [inferred] | uncapped | **No** |
| 4 | Booter Load/Unload, GspRmBoot ucode | Separate archives `…_GA102` [seen: `g_kernel_gsp_nvoc.c` 626, 1566, 1599] | `…_AD102` [seen: 630, 1570, 1603] | **No**: different images |
| 5 | bindata file | `r620_bindata_filename(Ga10x)` = `ucodes_ga10x.bin`, identical to Ad10x [seen: `RS gpu/gsp_image.rs` 112-125] | same | Yes (file), but see 6 |
| 6 | Extracted boot/SEC2 assets | RS loads fixed names `gsp_ad102_{boot,sec2_load,sec2_unload,sec2_scrub}.*` [seen: `kernel/gsp_bringup.rs` 2221-2224, 2262-2274; `docs/FIRMWARE.md` 13]. No `gsp_ga102_*` files exist or are produced anywhere in the repo [seen: grep] | `gsp_ad102_*` | **No**: Ampere assets missing |
| 7 | GSP-RM image / signature | `gsp_ga10x.bin`, `.fwsignature_ga10x` [seen: `gsp_image.rs` 65-125, 637] | `.fwsignature_ad10x` [seen: 638] | Selection already correct; unit-tested |
| 8 | GSP falcon / RISC-V config | `kgspConfigureFalcon_GA102`, `kgspExecuteHsFalcon_GA102` cover both GA102+ and AD102+ [seen: `g_kernel_gsp_nvoc.c` 1445-1458; `arch/ampere/kernel_gsp_ga102.c` 64-95] | same function | Yes |
| 9 | Booter load/unload entry, SrRegions | `_TU102` for GA102-GA107 and AD [seen: `g_kernel_gsp_nvoc.c` 1331-1350, 1419-1447] | same | Yes |
| 10 | FWSEC / VBIOS | Common `kgspBootstrap_TU102` FRTS path (`kgspGetFrtsSize_TU102` = 1 MiB) [seen: `kernel_gsp_tu102.c` 373-376, 1443-1451]. HAL tables show no GA/AD split [seen, scripted scan of `g_kernel_gsp/falcon/sec2/mem_sys/mem_mgr_nvoc.c`]. RS `fwsec_vbios.rs` parses an Ada VBIOS (v3 FWSEC); whether a GA104 laptop VBIOS has the same layout/PROM size/fuse-version semantics is unverified [inferred] | verified on AD107 | Source: yes. VBIOS image: **unknown** |
| 11 | Framebuffer size | `kmemsysReadUsableFbSize_GA102` is used by both [seen: `OPEN/src/kernel/gpu/mem_sys/arch/ampere/kern_mem_sys_ga102.c` 37-48; no GA/AD split in `g_kern_mem_sys_nvoc.c` besides `kmemsysIsPagePLCable`]. RS `read_ada_framebuffer_bounds` reads `0x1183a4`, MMU lock `0x1fa7c8/2c/30` (GA100 HAL) [seen: `gsp_boot.rs` 219-247] | same | Yes (source); registers unverified on GA104 |
| 12 | VGA workspace | RS reads display fuse `0x820c04`, `0x625f04` [seen]. No HAL split found [inferred from scan] | | Yes (inferred) |
| 13 | PCI config / XVE | `kbifInitXveRegMap_GA102` vs `_AD102` [seen: `g_kernel_bif_nvoc.c` 901-921]. Used for config-space emulation/relaxed ordering, not for the GSP boot registers; RS `encode_r620_linux_pf` mirrors the config space generically [inferred] | `_AD102` | **No** (impact unknown) |
| 14 | SEC2 BL / generic BL | `ksec2GetBinArchiveBlUcode` covers TU/GA/AD [seen: `g_kernel_sec2_nvoc.c`] | same | Yes |
| 15 | Hang-debug dump, child engine/class lists | AD-only hang-debug; `gpuGetChildrenPresent`, `gpuGetEngClassDescriptorList` split [seen: `g_gpu_nvoc.c`] | | No; affects RM after boot (client forwarding), not boot |
| 16 | Post-boot RM forwarding in RS | Arch checks hard-code `ArchFamily::Ada` in `copy_r620_gpu_identity`, `r620_ada_os_time_samples` (`gsp_bringup.rs` 673, 699), `stage_r620_boot_assets` (`ada` flag, 2148), `rmapi/gpu.rs` 5319, `gsp_boot.rs`/`gsp_transport.rs` | | **No** |

Conclusion: Ampere is **not** boot-sequence-identical to Ada (rows 1-4, 6). The gate
therefore stays closed; no module parameter was added, because a switch that cannot
yield a working boot would only mislead.

## Done

- Family decision is a single predicate, `gsp_image::r620_runtime_supported`
  (Ada only), used by `boot_gsp_rm`.
- Offline unit tests: runtime family set, `GspFirmwareChipFamily` mapping for
  GA104/GA100/AD107, bindata name and `.fwsignature_*` selection.
- This analysis.

## Not done (needed before adding Ampere to the family set)

1. Extractor + firmware files for GA102 `gsp_ga102_{boot,sec2_load,sec2_unload}.*`
   from the open tree's `…_GA102` archives (row 4/6); parameterise the hard-coded
   `gsp_ad102_*` names in `stage_ada_boot_dma` / `stage_ada_sec2_images`.
2. Skip the scrubber stage entirely when no scrubber image is staged
   (`AdaColdBoot.scrubber == None` currently still reads the Ada handoff register
   `0x1180fc` and fails with `NOT_SUPPORTED`, `gsp_image.rs` `scrub_if_needed`;
   the existing test relies on that, so it needs a separate explicit mode).
   The Ampere meaning of `0x1180fc` is unchecked [inferred absent].
3. Pass `scrubber_supported = false` for Ampere and verify the capped heap against
   `kgspCalculateGspFwHeapSize` (row 3); confirm `neededSize <= 256 MiB`.
4. Make `ada`-gated paths family-generic (row 16), including the `Ada`-only checks in
   `copy_r620_gpu_identity` / OS-time sampling and RM forwarding tables.
5. Decide whether to add `experimental_r620_ampere` (default off) in
   `kernel-open/nvidia/gpu_owner.c` once 1-4 land; `nv_rs_r620_ada_runtime_requested`
   currently checks only `experimental_r620_ada`.

## Needs real hardware (not available here)

- GA104 laptop VBIOS: confirm FWSEC v3 layout, PROM capture size and fuse-version
  handling used by `fwsec_vbios.rs` (row 10).
- Confirm `0x1183a4` usable-FB and MMU-lock registers read sane values on GA104 (row 11).
- First-boot run with a VFIO guest or a spare machine; the personal-laptop override in
  `AGENTS.md` applies only to the owner's RTX 4060 (AD107), not to GA104 in issue #83.
  The reporter (or someone with a GA10x card) must run and capture `dmesg`.
