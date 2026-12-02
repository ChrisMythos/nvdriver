#!/bin/sh
# Replays the recorded stock workloads against the loaded nvidia_rs and diffs the ioctl
# transcript with the stock golden (captures/golden/stock-620.73.04.json).
#
#   sh tools/ioctl_capture/replay_live.sh            # fail on a divergence not in captures/baseline/
#   sh tools/ioctl_capture/replay_live.sh --update   # accept the current divergences as the baseline
#
# Needs nvidia_rs loaded and healthy (tools/dev_health.sh). It only opens the driver's nodes
# like any CUDA program; it never swaps drivers.
set -u
cd "$(dirname "$0")/../.." || exit 2
[ ! -f tools/dev_health.sh ] || sh tools/dev_health.sh pre >/dev/null 2>&1 || { echo "dev_health pre failed; not replaying"; exit 1; }
[ -d /sys/module/nvidia_rs ] || { echo "nvidia_rs is not loaded"; exit 1; }
UPDATE=
[ "${1:-}" = "--update" ] && UPDATE=--update-baseline
mkdir -p captures/ours captures/baseline
rc=0
for w in nvidia-smi-L:"nvidia-smi -L" nvidia-smi:"nvidia-smi" cuda-basic:"python3 tools/ioctl_capture/cuda_basic.py"; do
    name=${w%%:*}
    cmd=${w#*:}
    # shellcheck disable=SC2086
    CAPTURE_SUDO=sudo sh tools/ioctl_capture/capture_stock.sh run "ours/$name" -- $cmd >/dev/null || rc=1
    python3 tools/ioctl_capture/replay_diff.py diff captures/golden/stock-620.73.04.json "$name" \
        "captures/ours/$name.jsonl" --baseline "captures/baseline/$name.json" $UPDATE || rc=1
done
exit $rc
