#!/bin/sh
# The run of tools/run_stage8b.sh, which starts this under the lock of the host. Do not start it by hand.
set -eu

[ "${1:-}" = --lock-held ] || { echo "ABORT: start tools/run_stage8b.sh, which takes the lock of the host"; exit 1; }
shift

# Runs a command or function that a signal must not end, also one to the whole process group. "exit" makes the subshell
# stay until the command is over: sudo closes the descriptor that holds the lock, the subshell keeps it open, also when
# this script is killed. In a pipeline or $() the shell around this one would still end, so those belong into a function.
to_end() {
    (trap '' INT TERM HUP; "$@"; exit $?)
}
# For each command that changes the GPU or a module.
root() {
    to_end sudo "$@"
}
# put TEXT FILE writes to a file of root.
put() {
    root tee "$2" >/dev/null <<END
$1
END
}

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

# Whether the helper module is not loaded or holds no retained PCI claim. Only while nvidia_rs is not loaded, with to_end.
helper_free() {
    helper=$(python3 tools/dma_retention.py /sys/module/nvidia_rs_dma_retention) && [ "$helper" = free ]
}
# An unclean unload or a retained PCI claim of an earlier run would keep the GPU from going back to stock nvidia.
root python3 tools/gpu_binding.py check "$BDF" --lock-held >/dev/null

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
# Refuses an nvidia_rs that somebody else loaded meanwhile, and takes the mark away right before the bind.
give_back() {
    root python3 tools/gpu_binding.py restore "$BDF" --lock-held --after-teardown >/dev/null
}
# From here on Ctrl-C and the like wait until the GPU is back with stock nvidia or the run has failed.
STOP=
trap 'STOP=130' INT
trap 'STOP=143' TERM
trap 'STOP=129' HUP
root sh -c 'set -C; : > "$1"' sh "$MARK"  # fails when the file exists, so the mark is from this run
root python3 tools/gpu_binding.py release "$BDF" --lock-held >/dev/null || { root rm "$MARK"; exit 1; }
if [ -n "$STOP" ]; then
    give_back
    exit "$STOP"
fi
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
        if ! put "$BDF" /sys/bus/pci/drivers/nvidia_rs/unbind; then
            rc=1
        fi
    fi
    if [ "$OVERRIDE_DONE" -eq 1 ]; then
        if ! put "" "/sys/bus/pci/devices/$BDF/driver_override"; then
            rc=1
        else
            OVERRIDE_DONE=0
        fi
    fi
    if [ "$INSMOD_DONE" -eq 1 ] && [ -d /sys/module/nvidia_rs ]; then
        if ! root rmmod nvidia_rs; then
            rc=1
        else
            INSMOD_DONE=0  # the exit trap must not take an nvidia_rs that somebody else loads from here on
        fi
    fi
    if [ "$HELPER_DONE" -eq 1 ] && [ ! -d /sys/module/nvidia_rs ] && [ -d /sys/module/nvidia_rs_dma_retention ]; then
        if ! root rmmod nvidia_rs_dma_retention; then
            rc=1
        else
            HELPER_DONE=0
        fi
    fi
    if [ -e "/sys/bus/pci/drivers/nvidia_rs/$BDF" ] || [ -d /sys/module/nvidia_rs ] || ! to_end helper_free; then
        rc=1
    fi
    return "$rc"
}
cleanup_nvidia_rs() {
    teardown_nvidia_rs || true
}
trap cleanup_nvidia_rs EXIT
# From this line on kernel_log.py shows whether the kernel log is whole. It comes before the load, because the GPU can be
# opened before the driver logs its probe. Without it only the unload note counts.
LOG_MARKER="nvidia_rs: run_stage8b.sh loads for $BDF, pid $$ after $DMESG_START_TS"
put "$LOG_MARKER" /dev/kmsg || true
if [ ! -d /sys/module/nvidia_rs_dma_retention ]; then
    root insmod kernel-open/nvidia_rs_dma_retention.ko
    HELPER_DONE=1
fi
# open_trace: the log shows each first open before it touches the GPU, and the removal.
root insmod kernel-open/nvidia_rs.ko "pci_target=$BDF" runtime_engines=1 open_trace=1
INSMOD_DONE=1
if [ ! -e "/sys/bus/pci/devices/$BDF/driver" ]; then
    put nvidia_rs "/sys/bus/pci/devices/$BDF/driver_override"
    OVERRIDE_DONE=1
    put "$BDF" /sys/bus/pci/drivers/nvidia_rs/bind
fi

set +e
HELLO_RC=0
# A signal during the load is no reason to start the workload, but the GPU still goes back below.
# Like to_end, but a signal ends the workload.
[ -n "$STOP" ] || (trap : INT TERM HUP; sudo timeout -k 5 30 python3 tools/rmapi_namespace_launcher.py \
    --gpu-node 0=/dev/nvidia-rs-rmapi-gpu0 \
    --bdf "0=$BDF" \
    --strace-out "$STRACE_OUT" \
    -- target/hardware-hello/native-hello target/hardware-hello/native_hello.sm70.cubin "$BDF" "$SEED"; exit $?) || HELLO_RC=$?
echo "HELLO_RC=$HELLO_RC"
teardown_nvidia_rs
TEARDOWN_RC=$?
set -e
if [ "$TEARDOWN_RC" -ne 0 ]; then
    echo "ERROR: nvidia_rs teardown failed; $BDF may remain bound. Check the device and module state."
    echo "$MARK keeps gpu_binding.py from giving $BDF back to stock nvidia before a reboot."
    exit 2
fi
trap - EXIT

log_of_this_run() {
    log=$(sudo python3 tools/kernel_log.py) || return 1
    printf '%s\n' "$log" | awk -v ts="$DMESG_START_TS" -v gpu="$BDF" '
        $0 == "kernel log records are missing here"
        match($0, /^\[[ ]*[0-9]+\.[0-9]+\]/) && substr($0, 2, RLENGTH - 2) + 0 > ts + 0 &&
            (/nvidia_rs/ || index($0, gpu))' > "$DMESG_OUT"
}
to_end log_of_this_run

echo "=== KEY DMESG LINES ($DMESG_OUT) ==="
to_end grep -E '474f000|rt |504d0070|4752001a|504d0071|504d0072|41430040|41430041' "$DMESG_OUT" || true

# Require the driver's own message and reject contradictory unload results. GR starts in the first open, so without one
# there is no such message. That counts only when the log shows it: the marker from before the load is there, then come the
# probe and the end of the removal, up to which the trace was on. No record is missing in between, and there is no open or
# bring-up step. kernel_log.py writes "userspace: " before what a program logged: that is only the marker, once.
if ! to_end awk -v gpu="$BDF" -v marker="$LOG_MARKER" '
    BEGIN { own = "nvidia_rs " gpu ": "; prefix = own "bringup note 4752001a " }
    { sub(/^\[[ ]*[0-9]+\.[0-9]+\] /, "") }
    index($0, prefix) == 1 { seen = 1; if ($0 != prefix "00000000") failed = 1 }
    index($0, own "bringup note ") == 1 || $0 == "nvidia_rs: open-trace: glue-enter" { opened = 1 }
    $0 == "userspace: " marker { whole = 1; markers++ }
    $0 == "kernel log records are missing here" { whole = 0; probed = 0 }
    whole && $0 == own "Rust PCI/DMA preparation complete; runtime engines armed for first open" { probed = 1 }
    probed && $0 == "nvidia_rs: open-trace: remove-exit" { removed = 1 }
    END { exit !(seen && !failed || removed && !opened && markers == 1) }' "$DMESG_OUT"; then
    echo "UNSAFE TO REBIND STOCK NVIDIA: clean GR unload (4752001a 00000000) of $BDF NOT observed, nor that nothing opened it!"
    echo "Leaving $BDF unbound. Do NOT open /dev/nvidia* on this GPU until root-caused."
    exit 2
fi

echo "=== REBIND STOCK NVIDIA & POST-RUN BASELINE ==="
give_back
timeout 20 target/hardware-hello/native-hello target/hardware-hello/native_hello.sm70.cubin "$BDF" "$SEED"
TAINT_AFTER=$(cat /proc/sys/kernel/tainted)
echo "tainted=$TAINT_AFTER"
if ps -eLo stat,comm | grep -qE '^D.*(nv_open_q|nvidia)'; then
    echo "WARNING: D-state nvidia/nv_open_q task detected after restore!"
    exit 3
fi
echo "NO_D_STATE"
exit "${STOP:-$HELLO_RC}"
