# Arch Linux packaging

A published upstream GitHub Release builds and uploads
`nvdriver-<tag>-arch-linux-x86_64.tar.zst` and its SHA-256 checksum. Create
the tag from a commit containing the packaging workflow and script. If another
workflow published the release using its GitHub token, run **Arch Linux release
assets** manually with that tag. Existing assets are preserved on reruns.

The archive contains the four `nvidia_rs*` modules from `make modules`, the
`nvidia` and `nvidia_uvm` sysfs presence markers (opt-in: the package build
passes `NV_RS_BUILD_MARKER_SHIMS=1`; a plain `make modules` does not build
them because their names collide with the stock modules) and
`kernel-release.txt`, which records the exact Arch `linux` package version and
kernel ABI. Arch kernels are rolling releases. A prebuilt module package must
depend on the exact recorded kernel version. Use the source package to rebuild
against newer Arch kernels.

Arch packaging skips module BTF generation because the current pahole build
cannot encode the linked module DWARF. Kbuild and the project module audit
still run.

The workflow builds and inspects the modules without loading them. The archive
contains unsigned modules and no NVIDIA userspace or firmware. If the system
enforces module signatures, the modules need to be signed with a trusted key
before loading.

When replacing the stock kernel driver, the Arch packages install a mkinitcpio
drop-in. It checks each stock NVIDIA module listed in `MODULES` against the
kernel being built and skips missing entries. Existing modules and unrelated
entries are retained. With mkinitcpio `-c` or a preset that disables drop-ins,
remove stale NVIDIA names from the custom configuration. The package leaves
GPU binding and CUDA userspace setup to the administrator.
