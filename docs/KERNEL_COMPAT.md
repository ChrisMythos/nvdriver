# Kernel-version compat guards

Conditional compile guards and version-independent stock-parity patterns in the `kernel-open` C shims for Linux 5.15 through 7.3+.

## Stock-parity version-independent patterns

Where stock NVIDIA `580.178.04` avoids `#if LINUX_VERSION_CODE` guards altogether, we mirror stock directly:

- **`.llseek` omitted (`NULL`)** across `diagnostic.c`, `gpu_owner.c`, `uvm_node.c`, and `rmapi_node.c` (×2): matches stock `nvidia_fops` (`nv.c:227`) and `uvm_fops` (`uvm.c:1076`). Returns `-ESPIPE` on every kernel version (5.15–7.3+) without referencing the removed `no_llseek` macro (gone in v6.12).
- **`container_of()` for `struct timer_list`** in `nano_timer_adapter.c`: matches stock `common/inc/nv-timer.h:39` and works on every kernel version without `from_timer` / `timer_container_of` (v6.16) guards.
- **`#if defined(MAX_PAGE_ORDER)`** in `rom_fw_adapter.c`: matches stock `common/inc/nv-linux.h:335` (`order > MAX_PAGE_ORDER` on ≥6.8, `order >= MAX_ORDER` on older kernels and distro backports).

## Version guards

| Symbol | Boundary | Site |
|---|---|---|
| `vma->vm_flags` const (`vm_flags_set`/`vm_flags_clear`) | **6.3** (or `RHEL_RELEASE_CODE`) | `rmapi_node.c` ×4, `uvm_node.c` ×1 |
| `PCI_IRQ_LEGACY` → `PCI_IRQ_INTX` | `#ifndef PCI_IRQ_INTX` (6.10 & RHEL 9.8) | `irq_adapter.c` ×2 (via `NV_RS_PCI_IRQ_INTX`) |
| `MODULE_IMPORT_NS` (`DMA_BUF` / `"DMA_BUF"`) | **5.16** / `RHEL_RELEASE_CODE` (ident), **6.13** (string) | `dmabuf_p2p.c` |
| `hrtimer_init` → `hrtimer_setup` | **6.15** | `nano_timer_adapter.c` |
| `pci_resize_resource(..., exclude_bars)` | declaration in `pci.h` (6.19, backported to 6.18 stable), else **6.19** / `UTS_UBUNTU_RELEASE_ABI` | `pci_adapter.c` ×2 (via `NV_RS_PCI_RESIZE_EXCLUDE_BARS` from `kernel-open/Kbuild`) |

- Host-fixture builds (`NV_RS_*_HOST_FIXTURE`) do not pull `<linux/version.h>`. `tests/irq-mock/irq_mock.h` and `tests/rom-fw-mock/rom_fw_mock.h` define `LINUX_VERSION_CODE 0` and `KERNEL_VERSION(a,b,c)` so the guards preprocess cleanly on the host-fixture side.

## ENDBR / IBT (`CONFIG_X86_KERNEL_IBT=y` + `CONFIG_OBJTOOL_WERROR=y`)

- Stock `nv-kernel.o_binary` emits `endbr64` (`f3 0f 1e fa`) at indirect-call/vtable entries and omits it on direct-only internal functions.
- `utils.mk` auto-detects `CONFIG_X86_KERNEL_IBT=y` in `$(KERNEL_OUTPUT)/.config` (overridable via `NV_RS_KERNEL_IBT=1` / `NV_RS_KERNEL_IBT=0`). When enabled on `x86_64`, `RUST_KERNEL_FLAGS` adds `-Z cf-protection=branch -C jump-tables=no` (`-C jump-tables=no` avoids per-function `.rodata.<sym>` switch tables that objtool rejects with `--werror`).
- Because `-Z cf-protection=branch` is an unstable `rustc` flag, `utils.mk` automatically exports `RUSTC_BOOTSTRAP=1` whenever `NV_RS_KERNEL_IBT=1`. This allows both the pinned stable toolchain in `rust-toolchain.toml` (`1.100.0`) and distro-packaged stable `rustc` (Arch, Gentoo, Fedora, etc.) to emit `ENDBR64` prologues without requiring a nightly toolchain.
- `tools/check_kernel_module.py` enforces `endbr64_at_data_relocation_targets` on `x86_64` whenever `CONFIG_X86_KERNEL_IBT=y`, `NV_RS_KERNEL_IBT=1`, or the built object emits `endbr64` entries. Both symbol and section-symbol relocations are resolved against disassembled function-entry addresses so valid function-entry targets pass and mid-function or non-`endbr64` targets fail. ARM64 objects are exempt from the x86 `endbr64` rule.
