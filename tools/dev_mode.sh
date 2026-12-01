#!/bin/sh
# Development mode for nvidia_rs: device nodes root-only, so the module can be reloaded.
#
#   sh tools/dev_mode.sh on       install the rule; takes effect when the nodes are next created
#   sh tools/dev_mode.sh off      remove it and give the nodes back to the seat user
#   sh tools/dev_mode.sh status
set -eu
cd "$(dirname "$0")/.."
RULE=/etc/udev/rules.d/62-nvdriver-dev.rules
NODES="/sys/class/misc/nvidia-rs-rmapi-ctl /sys/class/misc/nvidia-rs-rmapi-gpu[0-9]* /sys/class/misc/nvidia-rs-uvm"

case "${1:-status}" in
on)
    sudo install -m 644 packaging/arch/62-nvdriver-dev.rules "$RULE"
    sudo udevadm control --reload
    echo "development mode on (nodes become root-only at the next module load or boot)"
    ;;
off)
    sudo rm -f "$RULE"
    sudo udevadm control --reload
    for n in $NODES; do [ -e "$n" ] && sudo udevadm trigger --action=add "$n"; done
    sudo udevadm settle
    echo "development mode off"
    ;;
status)
    [ -e "$RULE" ] && echo "development mode: on" || echo "development mode: off"
    ls -l /dev/nvidia-rs-rmapi-ctl /dev/nvidia-rs-rmapi-gpu[0-9]* /dev/nvidia-rs-uvm 2>/dev/null || true
    ;;
*)
    echo "usage: $0 on|off|status" >&2
    exit 2
    ;;
esac
