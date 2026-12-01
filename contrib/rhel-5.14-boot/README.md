# Boot persistence on RHEL 9 (5.14 ABI)

Stock `nvidia.ko` is loaded by udev from the initrd through the PCI modalias
before `systemd-modules-load` can insert `nvidia_rs`, and once it owns the
GPU the Rust module only does its PCI/DMA preparation ("engine initialization
and CUDA unavailable") and never creates its nodes. Copy these files and rebuild
the initrd so `/etc/modprobe.d/nvdriver.conf` is inside it; the modalias then
resolves to `nvidia_rs` and the stock module never loads.

| file | target |
|---|---|
| `nvdriver.conf` | `/etc/modprobe.d/nvdriver.conf` |
| `90-nvdriver.conf` | `/etc/dracut.conf.d/90-nvdriver.conf` |
| `nodes.sh` | `/etc/nvdriver/nodes.sh` (mode 755) |
| `nvidia-modprobe.mask` | `/etc/nvdriver/nvidia-modprobe.mask` (mode 0644) |
| `nvdriver-nodes.service` | `/etc/systemd/system/nvdriver-nodes.service` |
| `99-nvdriver-nodes.rules` | `/etc/udev/rules.d/99-nvdriver-nodes.rules` |

`nvidia-modprobe.mask` is empty on purpose: `nodes.sh` bind-mounts it over
`/usr/bin/nvidia-modprobe` to mask the tool, so only the file's inode serves as
the mount source and its content is never read.

Also set `modules-load.d/nvdriver.conf` to `nvidia_rs`, `load-kmods = false` in
`/etc/nvidia-container-runtime/config.toml`, then `dracut -f` and reboot.

If your host runs a newer 580.x userspace (e.g. `580.196.07` instead of the
default `580.178.04`), add `driver_version=580.196.07` to the `options nvidia_rs`
line in `nvdriver.conf` so NVML/libcuda version checks match without recompiling.

`nodes.sh` symlinks the Rust misc devices under the names unmodified libcuda and
NVML expect, exposes a readable `/sys/module/{nvidia,nvidia_uvm}/initstate`
through a staged sysfs cover, and starts with a takeover guard: if something
else (the stock module) owns the GPU it unloads it, reloads `nvidia_rs` and
binds the card. The cover hides module state from kmod, so `umount -R
/sys/module` before any manual `rmmod`/`modprobe` of `nvidia`.
