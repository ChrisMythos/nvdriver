#!/bin/sh
# Safe Stage 8B hardware runner for native-hello on Tesla V100 0000:b3:00.0 via nvidia_rs.
# Enforces AGENTS.md machine-safety gates:
#   1. Checks /proc/sys/kernel/tainted and no D-state nvidia/nv_open_q tasks before starting.
#   2. Runs pre-run stock CUDA baseline (timeout 20s).
#   3. Releases 0000:b3:00.0, loads nvidia_rs.ko (pci_target=0000:b3:00.0 runtime_engines=1),
#      binds 0000:b3:00.0, and executes native-hello in a private mount namespace.
#   4. Unbinds 0000:b3:00.0 before rmmod nvidia_rs and captures dmesg.
#   5. Clean-unload safety gate: refuses to rebind stock nvidia if GR unload timed out
#      (bringup note 4752001a 00000065), preventing stock nv_queue D-state hangs.
#   6. Restores 0000:b3:00.0 to stock nvidia and runs post-run stock CUDA baseline.
#
# It holds the lock of gpu_binding.py and dual_gpu_parity.py from the first check to the restore.
set -eu

if [ -z "${NV_RS_HOST_LOCK_FD:-}" ]; then
    exec python3 tools/with_host_lock.py sh "$0" "$@"
fi
[ -p "/proc/self/fd/$NV_RS_HOST_LOCK_FD" ] || { echo "ABORT: NV_RS_HOST_LOCK_FD is set, but holds no lock"; exit 1; }

BDF="${BDF:-0000:b3:00.0}"
OUT_DIR="${OUT_DIR:-target/stage8b}"
TAG="${1:-latest}"
SEED="${SEED:-317866785}"

mkdir -p "$OUT_DIR"
DMESG_OUT="$OUT_DIR/stage8b-${TAG}.dmesg"
STRACE_OUT="$OUT_DIR/stage8b-${TAG}.strace"

echo "=== HEALTH CHECK ==="
TAINT_BEFORE=$(cat /proc/sys/kernel/tainted)
echo "tainted=$TAINT_BEFORE"
if ps -eLo stat,comm | grep -qE '^D.*(nv_open_q|nvidia)'; then
    echo "ABORT: D-state nvidia/nv_open_q task detected; refusing to touch GPUs."
    exit 1
fi
echo "NO_D_STATE"
# nvidia_rs.ko imports from the helper module, and insmod by path resolves no dependencies.
for ko in kernel-open/nvidia_rs_dma_retention.ko kernel-open/nvidia_rs.ko; do
    [ -f "$ko" ] || { echo "ABORT: $ko is missing, build it first"; exit 1; }
done

# Whether the helper module is not loaded or holds no retained PCI claim. Only while nvidia_rs is not loaded.
helper_free() {
    helper=$(python3 tools/dma_retention.py /sys/module/nvidia_rs_dma_retention) && [ "$helper" = free ]
}
# An unclean unload or a retained PCI claim of an earlier run would keep the GPU from going back to stock nvidia.
sudo python3 tools/gpu_binding.py check "$BDF" --lock-held >/dev/null

echo "=== PRE-RUN STOCK BASELINE ==="
timeout 20 target/hardware-hello/native-hello target/hardware-hello/native_hello.sm70.cubin "$BDF" "$SEED"

echo "=== STAGE 8B ($TAG) ==="
# Without a reliable cutoff an earlier run's note could authorize this restore.
unset log
log=$(sudo dmesg)
DMESG_START_TS=$(printf '%s\n' "$log" | awk 'END {
    if (!match($0, /^\[[ ]*[0-9]+\.[0-9]+\]/)) exit 1
    print substr($0, 2, RLENGTH - 2)
}') || { echo "ABORT: cannot establish kernel log start time"; exit 1; }
unset log
# The GPU counts as dirty from here until a clean unload, so that a run which breaks off leaves the mark.
# This is dirty_sentinel() of gpu_binding.py, whose restore refuses the GPU while the file exists. A reboot clears it.
MARK="/run/nv-rs-dirty-$BDF"
sudo sh -c 'set -C; : > "$1"' sh "$MARK"  # fails when the file exists, so the mark is from this run
sudo python3 tools/gpu_binding.py release "$BDF" --lock-held >/dev/null || { sudo rm "$MARK"; exit 1; }
INSMOD_DONE=0
HELPER_DONE=0
OVERRIDE_DONE=0
teardown_nvidia_rs() {
    rc=0
    if [ "$INSMOD_DONE" -ne 1 ] && { [ -d /sys/module/nvidia_rs ] || [ -e "/sys/bus/pci/drivers/nvidia_rs/$BDF" ]; }; then
        echo "nvidia_rs is loaded, but not by this run; leaving it and $BDF alone"
        return 1
    fi
    if [ "$INSMOD_DONE" -eq 1 ] && [ -e "/sys/bus/pci/drivers/nvidia_rs/$BDF" ]; then
        if ! echo "$BDF" | sudo tee /sys/bus/pci/drivers/nvidia_rs/unbind >/dev/null; then
            rc=1
        fi
    fi
    if [ "$OVERRIDE_DONE" -eq 1 ]; then
        if ! echo "" | sudo tee "/sys/bus/pci/devices/$BDF/driver_override" >/dev/null; then
            rc=1
        else
            OVERRIDE_DONE=0
        fi
    fi
    if [ "$INSMOD_DONE" -eq 1 ] && [ -d /sys/module/nvidia_rs ]; then
        if ! sudo rmmod nvidia_rs; then
            rc=1
        else
            INSMOD_DONE=0  # the exit trap must not take an nvidia_rs that somebody else loads from here on
        fi
    fi
    if [ "$HELPER_DONE" -eq 1 ] && [ ! -d /sys/module/nvidia_rs ] && [ -d /sys/module/nvidia_rs_dma_retention ]; then
        if ! sudo rmmod nvidia_rs_dma_retention; then
            rc=1
        else
            HELPER_DONE=0
        fi
    fi
    if [ -e "/sys/bus/pci/drivers/nvidia_rs/$BDF" ] || [ -d /sys/module/nvidia_rs ] || ! helper_free; then
        rc=1
    fi
    return "$rc"
}
# Ctrl-C and the like end the run through the exit trap, but not while a module or the GPU changes: then what this
# run did would not match its notes above. Such a signal is lost.
hold_signals() {
    trap '' INT TERM HUP
}
take_signals() {
    trap 'exit 130' INT
    trap 'exit 143' TERM
    trap 'exit 129' HUP
}
cleanup_nvidia_rs() {
    hold_signals
    teardown_nvidia_rs || true
}
trap cleanup_nvidia_rs EXIT
hold_signals
if [ ! -d /sys/module/nvidia_rs_dma_retention ]; then
    sudo insmod kernel-open/nvidia_rs_dma_retention.ko
    HELPER_DONE=1
fi
sudo insmod kernel-open/nvidia_rs.ko "pci_target=$BDF" runtime_engines=1
INSMOD_DONE=1
if [ ! -e "/sys/bus/pci/devices/$BDF/driver" ]; then
    echo nvidia_rs | sudo tee "/sys/bus/pci/devices/$BDF/driver_override" >/dev/null
    OVERRIDE_DONE=1
    echo "$BDF" | sudo tee /sys/bus/pci/drivers/nvidia_rs/bind >/dev/null
fi
take_signals

set +e
sudo timeout -k 5 30 python3 tools/rmapi_namespace_launcher.py \
    --gpu-node 0=/dev/nvidia-rs-rmapi-gpu0 \
    --bdf "0=$BDF" \
    --strace-out "$STRACE_OUT" \
    -- target/hardware-hello/native-hello target/hardware-hello/native_hello.sm70.cubin "$BDF" "$SEED"
HELLO_RC=$?
echo "HELLO_RC=$HELLO_RC"
hold_signals
teardown_nvidia_rs
TEARDOWN_RC=$?
set -e
if [ "$TEARDOWN_RC" -ne 0 ]; then
    echo "ERROR: nvidia_rs teardown failed; $BDF may remain bound. Check the device and module state."
    echo "$MARK keeps gpu_binding.py from giving $BDF back to stock nvidia before a reboot."
    exit 2
fi
trap - EXIT
take_signals

log=$(sudo dmesg)
printf '%s\n' "$log" | awk -v ts="$DMESG_START_TS" -v gpu="$BDF" '
    match($0, /^\[[ ]*[0-9]+\.[0-9]+\]/) && substr($0, 2, RLENGTH - 2) + 0 > ts + 0 &&
        (/nvidia_rs/ || index($0, gpu))' > "$DMESG_OUT"
unset log

echo "=== KEY DMESG LINES ($DMESG_OUT) ==="
grep -E '474f000|rt |504d0070|4752001a|504d0071|504d0072|41430040|41430041' "$DMESG_OUT" || true

# Require the driver's own message and reject contradictory unload results.
if ! awk -v gpu="$BDF" '
    BEGIN { prefix = "nvidia_rs " gpu ": bringup note 4752001a " }
    { sub(/^\[[ ]*[0-9]+\.[0-9]+\] /, "") }
    index($0, prefix) == 1 { seen = 1; if ($0 != prefix "00000000") failed = 1 }
    END { exit !(seen && !failed) }' "$DMESG_OUT"; then
    echo "UNSAFE TO REBIND STOCK NVIDIA: clean GR unload (4752001a 00000000) of $BDF NOT observed!"
    echo "Leaving $BDF unbound. Do NOT open /dev/nvidia* on this GPU until root-caused."
    exit 2
fi
sudo rm "$MARK"

echo "=== REBIND STOCK NVIDIA & POST-RUN BASELINE ==="
sudo python3 tools/gpu_binding.py restore "$BDF" --lock-held >/dev/null
timeout 20 target/hardware-hello/native-hello target/hardware-hello/native_hello.sm70.cubin "$BDF" "$SEED"
TAINT_AFTER=$(cat /proc/sys/kernel/tainted)
echo "tainted=$TAINT_AFTER"
if ps -eLo stat,comm | grep -qE '^D.*(nv_open_q|nvidia)'; then
    echo "WARNING: D-state nvidia/nv_open_q task detected after restore!"
    exit 3
fi
echo "NO_D_STATE"
exit "$HELLO_RC"
