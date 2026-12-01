# GSP firmware versions

Source of truth: `src/nvidia/src/gpu/gsp_image.rs` (`firmware_filename_for_abi`,
`r620_bindata_filename`, `EXPECTED_FW_VERSION*`). Each ABI loads **one** pinned
version and rejects an image whose ELF `.fwversion` differs (`validate_version`);
there is deliberately no fallback to another version. GSP-RM and the RM client wire
protocol must match, and a mismatch makes GSP-RM stop answering, which costs a
reload (or worse) on real hardware.

| ABI (`gsp_abi`) | GSP image | Ada boot assets |
| --- | --- | --- |
| 580 | `nvidia/580.178.04/gsp_{tu10x,ga10x}.bin` | n/a (Turing/Ampere/Hopper only here) |
| 620 (default) | `nvidia/620.70.06/gsp_{tu10x,ga10x}.bin`, `ucodes_{tu10x,ga10x}.bin` | `nvidia/620.70.06/gsp_ad102_{boot,sec2_load,sec2_unload,sec2_scrub}.*` |

`rm_api` (the userspace RM client ABI, 620 reports `620.73.04`) is independent of the
GSP firmware version: userspace here is 620.73.04 while the GSP image is 620.70.06.
`driver_version=` only changes the reported string. `rm_api` also selects the
`/dev/nvidia-rs-uvm` ioctl table (`uvm::ioctl::route_for`): 620 uses the 620.73.04
layouts (`UVM_FREE` `{base, rmStatus}`, `UVM_UNREGISTER_CHANNEL` `{hClient, hChannel,
rmStatus}`, init flag mask 0x7), checked by `tools/check_uvm_ioctl_layout.py --abi 620`.

## Where the files come from

- `nvdriver-firmware` releases `v620.70.06`, `v620.73.04` (GSP + ucodes),
  `v620.70.06-ada-boot`, `v620.70.06-ada-scrubber`.
- On this laptop: `/lib/firmware/updates/nvidia/620.70.06/` holds everything the 620 Ada
  path loads. The distro package ships `/lib/firmware/nvidia/620.73.04/` (different
  `gsp_ga10x.bin`, sha256 `db14c665...`; 620.70.06 is `26a32926...`); it is **not used**.

## Moving to a new version (e.g. 620.73.04)

Not a rename. It needs: matching Ada boot assets for that version, a changed
`EXPECTED_FW_VERSION_620` and paths, REA/diff of the RPC layout, and a hardware run
(expect a possible GSP wedge; see HANDOFF.md reload notes). Do it only on a
deliberate experiment with the user's approval. Keeping older versions loadable is not
a goal: it multiplies untested GSP combinations.
