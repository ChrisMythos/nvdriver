#!/usr/bin/env python3
"""Offline check: every nvUvmInterface* symbol stock 620.73.04 nvidia-uvm.ko needs
is exported by our nvidia_rs_uvm_bridge.ko. Needs no GPU and no module loading.

usage: check_uvm_620_exports.py [stock-nvidia-uvm.ko] [bridge.ko]
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
stock = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "../nvidia-open-620.73.04/kernel-open/nvidia-uvm.ko")
bridge = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "kernel-open/uvm_bridge/nvidia_rs_uvm_bridge.ko")


def syms(path, kind):
    out = set()
    for line in subprocess.check_output(["nm", str(path)], text=True).splitlines():
        p = line.split()
        if not p:
            continue
        name = p[-1]
        if kind == "T":
            # an export is a __ksymtab_ entry, not just a defined function
            if name.startswith("__ksymtab_nvUvmInterface"):
                out.add(name[len("__ksymtab_"):])
        elif name.startswith("nvUvmInterface") and p[-2] == "U":
            out.add(name)
    return out


need = syms(stock, "U")
have = syms(bridge, "T")
missing = sorted(need - have)
print(f"stock needs {len(need)} nvUvmInterface* symbols; bridge exports {len(have)}; missing {len(missing)}")
for m in missing:
    print("  MISSING", m)
sys.exit(1 if missing else 0)
