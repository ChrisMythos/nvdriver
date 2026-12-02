#!/bin/sh
# Swaps the laptop GPU to the stock NVIDIA open modules, records userspace ioctls, swaps back.
#
#   sh tools/ioctl_capture/capture_stock.sh swap      # unload nvidia_rs, load stock nvidia + nvidia-uvm
#   sh tools/ioctl_capture/capture_stock.sh run NAME -- CMD...   # record CMD into captures/NAME.jsonl
#   sh tools/ioctl_capture/capture_stock.sh restore   # unload stock, reload nvidia_rs via dev_reload.sh
#
# Needs the stock modules built for the running kernel (STOCK_SRC, default
# ../nvidia-open-620.73.04/kernel-open) and the user's explicit approval for the swap.
# Never reset the GPU or reboot from here. A command that times out is a stop signal.
set -u
cd "$(dirname "$0")/../.." || exit 2
STOCK_SRC=${STOCK_SRC:-$(pwd)/../nvidia-open-620.73.04/kernel-open}
SHIM_DIR=captures/.build
mkdir -p captures "$SHIM_DIR"

bounded() { # bounded SECONDS CMD...: run, report and fail if it does not return in time
    t=$1; shift
    "$@" &
    pid=$!
    i=0
    while kill -0 "$pid" 2>/dev/null && [ "$i" -lt "$t" ]; do sleep 1; i=$((i + 1)); done
    if kill -0 "$pid" 2>/dev/null; then
        echo "'$*' did not return after ${t}s (pid $pid left running); stopping here."
        return 1
    fi
    wait "$pid"
}

case "${1:-}" in
swap)
    # Opt-in: the swap unbinds a GPU from nvidia_rs and loads the stock modules. Name the one device.
    CAPTURE_BDF=${NV_RS_CAPTURE_BDF:-}
    case "$CAPTURE_BDF" in
    *:*:*.*) ;;
    *) echo "refusing: set NV_RS_CAPTURE_BDF=<domain:bus:dev.fn> (the one GPU the swap may unbind)"; exit 2 ;;
    esac
    for d in /sys/bus/pci/drivers/nvidia_rs/*:*:*.*; do
        [ -e "$d" ] || continue
        [ "${d##*/}" = "$CAPTURE_BDF" ] || { echo "refusing: nvidia_rs is also bound to ${d##*/}"; exit 2; }
    done
    [ ! -f tools/dev_health.sh ] || sh tools/dev_health.sh pre || exit 1
    for m in nvidia.ko nvidia-uvm.ko; do
        [ -f "$STOCK_SRC/$m" ] || { echo "missing $STOCK_SRC/$m"; exit 2; }
    done
    sudo systemctl stop nvidia-persistenced 2>/dev/null
    for d in /sys/bus/pci/drivers/nvidia_rs/*:*:*.*; do
        [ -e "$d" ] || continue
        bounded 60 sh -c "echo ${d##*/} | sudo tee /sys/bus/pci/drivers/nvidia_rs/unbind >/dev/null" || exit 1
    done
    for m in nvidia_rs nvidia_uvm nvidia; do
        [ -e "/sys/module/$m" ] || continue
        bounded 90 sudo rmmod "$m" || exit 1
    done
    bounded 120 sudo insmod "$STOCK_SRC/nvidia.ko" || exit 1
    bounded 60 sudo insmod "$STOCK_SRC/nvidia-uvm.ko" || exit 1
    sleep 2
    ls -l /dev/nvidia* && cat /proc/driver/nvidia/version
    ;;
run)
    name=${2:?capture name}; shift 2
    [ "${1:-}" = "--" ] && shift
    gcc -shared -fPIC -O1 -o "$SHIM_DIR/nv_ioctl_capture.so" tools/ioctl_capture/nv_ioctl_capture.c -ldl || exit 2
    out=captures/$name.jsonl
    : > "$out"
    # CAPTURE_SUDO=sudo is needed against nvidia_rs when dev mode makes the nodes root-only.
    ${CAPTURE_SUDO:-} env NV_CAPTURE_OUT="$(pwd)/$out" LD_PRELOAD="$(pwd)/$SHIM_DIR/nv_ioctl_capture.so" timeout -k 5 120 "$@" \
        > "captures/$name.stdout" 2> "captures/$name.stderr"
    st=$? # the workload's status: replay_live.sh must fail when the workload fails
    echo "exit=$st records=$(wc -l < "$out")"
    exit "$st"
    ;;
restore)
    sync; sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory'
    for m in nvidia_uvm nvidia; do
        [ -e "/sys/module/$m" ] || continue
        bounded 120 sudo rmmod "$m" || exit 1
    done
    # nvidia-modprobe made real nodes (major != nvidia_rs's misc 10) that would shadow our symlinks.
    sudo rm -f /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia0 /dev/nvidiactl
    # Reloading nvidia_rs needs tools/dev_reload.sh (development-mode tooling, separate PR).
    if [ -f tools/dev_reload.sh ]; then
        NV_RS_DEV_RELOAD_BDF=${NV_RS_CAPTURE_BDF:-} sh tools/dev_reload.sh
    else
        echo "stock modules unloaded; load nvidia_rs yourself (tools/dev_reload.sh is not in this tree)"
    fi
    sudo udevadm trigger --action=add --subsystem-match=misc
    ;;
*)
    echo "usage: $0 swap | run NAME -- CMD... | restore"; exit 2 ;;
esac
