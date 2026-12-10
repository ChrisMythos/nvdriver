#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/target/vm"
FS="$OUT/root"
mkdir -p "$FS/bin" "$FS/dev" "$FS/proc" "$FS/sys" "$FS/tmp"
cp "${BUSYBOX:-/usr/bin/busybox}" "$FS/bin/busybox"
cp "$ROOT/target/vm-module/nv_rs_edu_test.ko" "$FS/test.ko"
cp "$ROOT/target/vm-module/rmapi_user_test" "$FS/rmapi_test"
cp "$ROOT/target/vm-module/uvm_managed_test" "$FS/uvm_test"
KERNEL_RELEASE=$(uname -r)
# Kernel image: NV_RS_VMLINUZ if set, else the copy next to the modules (Arch family,
# world-readable), else /boot/vmlinuz-<release> (Debian/Ubuntu/Fedora, root-only on some).
if [ -n "${NV_RS_VMLINUZ:-}" ]; then cat "$NV_RS_VMLINUZ" > "$OUT/vmlinuz"
elif [ -r "/usr/lib/modules/$(uname -r)/vmlinuz" ]; then cat "/usr/lib/modules/$(uname -r)/vmlinuz" > "$OUT/vmlinuz"
else sudo -n cat "/boot/vmlinuz-$(uname -r)" > "$OUT/vmlinuz"; fi
if [ ! -e "$FS/dev/console" ]; then sudo -n mknod "$FS/dev/console" c 5 1; fi
cat > "$FS/init" <<'INIT'
#!/bin/busybox sh
/bin/busybox --install -s /bin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
echo NV_RS_VM_START
for load in 1 2 3 4 5; do
    # the managed-memory mode of /dev/nvidia-rs-uvm: the eager path with the first load, uvm_managed=1 with the second,
    # lazy uvm_managed=2 (stage S4b) with the third (mark LAZY), uvm_managed=3 (stage S5, graceful CPU fallback
    # without GPU) with the fourth (mark VRAM), and uvm_managed=4 (stage S6 eviction/thrashing) with the fifth (EVICT).
    case "$load" in
    1)
        irq_mode=2 uvm_managed=0 mark=2
        set -- NVreg_EnableMSI=0 NVreg_RegistryDwords=EnableMSI=1
        ;;
    2)
        irq_mode=4 uvm_managed=1 mark=4
        set -- NVreg_EnableMSI=1 'NVreg_RegistryDwordsPerDevice=pci=0000:00:01.0;EnableMSI=0'
        ;;
    3)
        irq_mode=4 uvm_managed=2 mark=LAZY
        set -- NVreg_EnableMSI=1 'NVreg_RegistryDwordsPerDevice=pci=0000:00:01.0;EnableMSI=0'
        ;;
    4)
        irq_mode=4 uvm_managed=3 mark=VRAM
        set -- uvm_r620_vram_cap_mb=256 NVreg_EnableMSI=1 'NVreg_RegistryDwordsPerDevice=pci=0000:00:01.0;EnableMSI=0'
        ;;
    *)
        irq_mode=4 uvm_managed=4 mark=EVICT
        set -- uvm_r620_vram_cap_mb=256 NVreg_EnableMSI=1 'NVreg_RegistryDwordsPerDevice=pci=0000:00:01.0;EnableMSI=0'
        ;;
    esac
    if insmod /test.ko irq_allowed=$irq_mode uvm_managed=$uvm_managed "$@"; then
        echo NV_RS_VM_MODULE_LOADED_$mark
        # RM API control and device nodes from userspace (tests/vm/rmapi_user_test.c), once per IRQ mode.
        if [ "$load" -le 2 ]; then /rmapi_test || echo NV_RS_VM_RMAPI_FAIL exit $?; fi
        # Managed mappings of the UVM node from userspace (tests/vm/uvm_managed_test.c).
        /uvm_test $uvm_managed || echo NV_RS_VM_UVM_FAIL exit $?
        if rmmod nv_rs_edu_test; then echo NV_RS_VM_CLEAN_UNLOAD_$mark; else echo NV_RS_VM_UNLOAD_FAIL_$mark; fi
    else
        echo NV_RS_VM_MODULE_FAIL_$mark
    fi
done
sync
poweroff -f
INIT
chmod +x "$FS/init"
# Check each writer before publishing the archive. A POSIX pipeline only
# returns the last command's status, so gzip can hide a failed archive build.
stage=$(mktemp -d "$OUT/.initramfs.XXXXXXXX")
trap 'rm -f "$stage/files" "$stage/archive" "$stage/archive.gz"; rmdir "$stage"' 0
trap 'exit 1' HUP INT TERM
(
    cd "$FS"
    find . -print0 > "$stage/files"
    cpio --null -o -H newc < "$stage/files" > "$stage/archive"
)
gzip -n -1 < "$stage/archive" > "$stage/archive.gz"
mv "$stage/archive.gz" "$OUT/initramfs.cpio.gz"
