# Replay testing against the stock driver

Real ioctl transcripts of the stock NVIDIA 620.73.04 open modules, recorded on the RTX 4060 Laptop
(AD107), compared with what `nvidia_rs` does for the same workloads. Three layers:

| Layer | Needs hardware | Command | Catches |
|---|---|---|---|
| Offline table check | no | `cd src/nvidia && cargo test --test stock_capture_controls` | a control the stock driver serves that our tables lack or size differently |
| Live replay gate | yes (nvidia_rs loaded) | `sh tools/ioctl_capture/replay_live.sh` | any new divergence from the stock transcript: status, missing or extra steps |
| Re-record | yes, swaps drivers | `tools/ioctl_capture/capture_stock.sh swap / run / restore` | refreshes `captures/stock/` and the golden after a driver or firmware bump |

## Files

- `tools/ioctl_capture/nv_ioctl_capture.c`: `LD_PRELOAD` shim; records each `/dev/nvidia*` ioctl
  (top struct before/after, and the RM_CONTROL/RM_ALLOC parameter buffer) as JSONL. It only reads
  memory. Nested pointers inside parameter buffers are not followed.
- `tools/ioctl_capture/capture_stock.sh`: `swap` (nvidia_rs → stock modules), `run NAME -- CMD`
  (record into `captures/NAME.jsonl`), `restore` (stock → nvidia_rs through `dev_reload.sh`).
  `CAPTURE_SUDO=sudo` is needed against nvidia_rs when dev mode makes the nodes root-only.
- `tools/ioctl_capture/replay_diff.py`: `golden` reduces raw captures to a handle-free transcript;
  `diff` aligns a candidate with it step by step and gates on a baseline.
- `captures/stock/*.jsonl`: raw stock recordings (evidence, category `[O]`). Not committed: they embed the GPU UUID. Re-record locally with `capture_stock.sh`.
- `captures/golden/stock-620.73.04.json`, `controls.tsv`: normalised transcript and the control set.
- `captures/golden/known-gaps.tsv`: controls the stock driver served that our 580-derived table does
  not match. The offline test fails on a new entry and on a stale one.
- `captures/baseline/*.json`: divergences of nvidia_rs accepted so far. The live gate fails on a new
  one and reports fixed ones, so the baseline only shrinks (`replay_live.sh --update` after a fix).
- Workloads: `nvidia-smi -L`, `nvidia-smi`, `tools/ioctl_capture/cuda_basic.py` (cuInit, context,
  alloc, H2D, D2H, free, destroy). Add a workload by recording it with `run` and listing it in
  `replay_live.sh` and `replay_diff.py golden`.

## Re-recording (needs the user's explicit yes)

The swap unloads `nvidia_rs` and loads the stock modules built for the running kernel
(`STOCK_SRC`, default `../nvidia-open-620.73.04/kernel-open`, from the NVIDIA tag
`620.73.04`, `make modules SYSSRC=/usr/lib/modules/$(uname -r)/build`). Never reset the GPU or
reboot from the script. After `swap`, run `sudo nvidia-modprobe -c0 -u -m` if the nodes are missing.
`restore` drops caches and compacts memory first: after the stock driver ran, DMA32 order-7
allocations fail with `runtime initialization failed: -12` otherwise.

## State on 2026-12-01 (stock 620.73.04 vs nvidia_rs)

- Stock: `nvidia-smi` and a CUDA round trip (`cuInit` … `cuCtxDestroy`) succeed; the CUDA workload
  is 551 ioctls over 65 distinct controls and 18 allocation classes.
- nvidia_rs: `cuInit` and `cuDeviceGet` now succeed (121 of 551 steps replayed); `cuCtxCreate` fails at `RM_ALLOC` class `0x9067` (FERMI_CONTEXT_SHARE_A) with status `0x3b`. `nvidia-smi` works (34 divergences, mostly telemetry controls such as `0x2080852e` and
  `0xde0001` that stock serves but we answer `NOT_SUPPORTED`);
  the rest of the CUDA transcript (context, channels, UVM) is still missing.
- The five `known-gaps.tsv` entries marked "real gap" (`0x101`, `0x3d0f`, `0x73010c`, `0x20800110`,
  `0x20801802`) are 620-vs-580 differences to check against the open-source 620 RM sources.
- Not covered: nested pointers inside parameter buffers, mmap contents, GPU-side effects.

Offline UVM export check: `python3 tools/check_uvm_620_exports.py` confirms the stock 620.73.04 `nvidia-uvm.ko`'s 79 `nvUvmInterface*` imports are all defined by `nvidia_rs_uvm_bridge.ko` (build it with `make -C <kernel build> M=$PWD/kernel-open/uvm_bridge KBUILD_EXTRA_SYMBOLS=$PWD/kernel-open/Module.symvers modules`). The access-bits trio returns `NV_ERR_NOT_SUPPORTED` (inferred).

Offline pointer-control check: `python3 tools/check_pointer_controls_620.py` recomputes, from the open-source 620 tree (`$NV_RS_OGKM_620`, default `../nvdriver-refs/ogkm-620.73.04`), every exported RM control whose parameters hold an `NvP64` and fails unless `gsp_objects::NVP64_CONTROLS_620` lists exactly those and every FINN-serialized control is on it or on `POINTER_CONTROLS`. The R620 forwarder and the GSP-client layer never send such a control to GSP-RM flat.
