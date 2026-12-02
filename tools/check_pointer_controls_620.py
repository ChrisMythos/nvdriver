#!/usr/bin/env python3
"""Offline check of the R620 pointer deny-lists (`nv_rs_core::gpu::gsp_objects`) against the
NVIDIA open-gpu-kernel-modules 620 tree. Needs no GPU and no module.

`NVP64_CONTROLS_620` must be exactly the controls the 620 RM exports (the NVOC method tables of
src/nvidia/generated/g_*_nvoc.c: methodId and `sizeof(<params>)`) whose parameter struct holds an
`NvP64`, directly or through a nested struct, union or typedef (the SDK headers under src/common,
src/nvidia/inc and src/nvidia/interface). Every control the 620 FINN serializer handles
(`finnUnserializedInterfaceSize_*`, src/nvidia/interface/rmapi/src/g_finn_rm_api.c) must be on
`NVP64_CONTROLS_620` or `POINTER_CONTROLS`. Stock CPU-RM never sends either kind to GSP-RM as a
flat block, so the R620 forwarder and the GSP-client layer must not either.

usage: check_pointer_controls_620.py [ogkm-620 tree]
The tree defaults to `$NV_RS_OGKM_620`, else ../nvdriver-refs/ogkm-620.73.04 next to the
repository (as tools/check_uvm_ioctl_layout.py --abi 620).
"""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREE = Path(sys.argv[1] if len(sys.argv) > 1 else
            os.environ.get("NV_RS_OGKM_620", ROOT.parent / "nvdriver-refs/ogkm-620.73.04"))
RUST = ROOT / "src/nvidia/src/gpu/gsp_objects.rs"
HEADER_DIRS = ["src/common/sdk/nvidia/inc", "src/common/inc", "src/nvidia/inc", "src/nvidia/interface"]


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def scan_headers():
    """struct / union bodies by every name they go by, and plain typedef / #define aliases."""
    bodies, aliases = {}, {}
    for base in HEADER_DIRS:
        for dirpath, _, files in os.walk(TREE / base):
            for name in files:
                if not name.endswith(".h"):
                    continue
                text = strip_comments(Path(dirpath, name).read_text(errors="replace"))
                for m in re.finditer(r"\b(typedef\s+)?(struct|union)\s+(\w+)?\s*\{", text):
                    depth, i = 0, m.end() - 1
                    while i < len(text):
                        depth += {"{": 1, "}": -1}.get(text[i], 0)
                        if depth == 0:
                            break
                        i += 1
                    body = text[m.end():i]
                    names = [m.group(3)] if m.group(3) else []
                    if m.group(1):
                        tail = re.match(r"\s*([\w\s,*]+?)\s*;", text[i + 1:i + 200])
                        if tail:
                            names += [n.strip().lstrip("*").strip() for n in tail.group(1).split(",")]
                    for n in names:
                        if re.fullmatch(r"\w+", n):
                            bodies.setdefault(n, body)
                for m in re.finditer(r"^\s*#\s*define\s+(\w+)\s+(\w+)\s*$", text, flags=re.M):
                    aliases.setdefault(m.group(1), m.group(2))
                for m in re.finditer(r"\btypedef\s+(?:struct\s+|union\s+)?(\w+)\s+(\w+)\s*;", text):
                    aliases.setdefault(m.group(2), m.group(1))
    return bodies, aliases


def nvp64_exports():
    bodies, aliases = scan_headers()
    memo = {}

    def resolve(name):
        for _ in range(10):
            if name in bodies or name not in aliases:
                break
            name = aliases[name]
        return name

    def holds_p64(name, stack=()):
        name = resolve(name)
        if name in memo:
            return memo[name]
        body = bodies.get(name)
        if body is None or name in stack:
            return False
        found = bool(re.search(r"\bNvP64\b", body)) or any(
            holds_p64(ident, stack + (name,))
            for ident in set(re.findall(r"\b[A-Za-z_]\w*\b", body))
            if ident != name and resolve(ident) in bodies)
        memo[name] = found
        return found

    exported, unresolved = {}, set()
    for path in sorted((TREE / "src/nvidia/generated").glob("g_*_nvoc.c")):
        text = path.read_text(errors="replace")
        for m in re.finditer(r"/\*methodId=\*/\s*(0x[0-9a-fA-F]+)u,\s*/\*paramSize=\*/\s*sizeof\((\w+)\)", text):
            method, params = int(m.group(1), 16), m.group(2)
            if resolve(params) not in bodies:
                unresolved.add(params)
            elif holds_p64(params):
                exported[method] = params
    return exported, unresolved


def finn_serialized():
    text = (TREE / "src/nvidia/interface/rmapi/src/g_finn_rm_api.c").read_text(errors="replace")
    messages = set()
    for m in re.finditer(r"static NvU64 finnUnserializedInterfaceSize_\w+\(NvU64 message\)\s*\{(.*?)\n\}", text, re.S):
        messages.update(re.findall(r"case FINN_MESSAGE_ID\((\w+)\)", m.group(1)))
    # <params>_MESSAGE_ID (0xNNU) and the interface of the header's commands give the command id
    commands = {}
    for dirpath, _, files in os.walk(TREE / "src/common/sdk/nvidia/inc/ctrl"):
        for name in files:
            if not name.endswith(".h"):
                continue
            text = Path(dirpath, name).read_text(errors="replace")
            iface = re.search(r"\(\s*(FINN_\w+_INTERFACE_ID)\s*<<\s*8\s*\)", text)
            ids = {m.group(1): int(m.group(2), 16)
                   for m in re.finditer(r"#define\s+(\w+)_MESSAGE_ID\s+\((0x[0-9a-fA-F]+)U?\)", text)}
            cmds = {m.group(3): int(m.group(2), 16)
                    for m in re.finditer(r"#define\s+(\w+)\s+\((0x[0-9a-fA-F]+)U?\)\s*/\*\s*finn: Evaluated from "
                                         r"\"\(\w+ << 8\) \| (\w+)_MESSAGE_ID\"", text)}
            for params, message in ids.items():
                if params in cmds:
                    commands[params] = cmds[params]
                elif iface:
                    # a message whose command define is gone: interface id from a sibling command
                    sibling = next(iter(cmds.values()), None)
                    if sibling is not None:
                        commands.setdefault(params, (sibling & ~0xff) | message)
    return {params: commands.get(params) for params in messages}


def rust_list(name):
    text = RUST.read_text()
    m = re.search(rf"pub const {name}: \[u32; (\d+)\] = \[(.*?)\];", text, re.S)
    if not m:
        sys.exit(f"{RUST}: no {name}")
    values = [int(v.replace("_", ""), 16) for v in re.findall(r"^\s*(0x[0-9a-fA-F_]+),", m.group(2), re.M)]
    if len(values) != int(m.group(1)):
        sys.exit(f"{name}: {len(values)} entries parsed, the array holds {m.group(1)}")
    return values


def main():
    if not (TREE / "src/nvidia/generated").is_dir():
        sys.exit(f"no open-gpu-kernel-modules 620 tree at {TREE} (set NV_RS_OGKM_620)")
    exported, unresolved = nvp64_exports()
    listed = rust_list("NVP64_CONTROLS_620")
    others = rust_list("POINTER_CONTROLS")
    failed = False
    if unresolved:
        failed = True
        print("parameter types the header scan cannot resolve:", ", ".join(sorted(unresolved)))
    if listed != sorted(set(listed)):
        failed = True
        print("NVP64_CONTROLS_620 is not sorted and unique (object_control binary-searches it)")
    for method in sorted(set(exported) - set(listed)):
        failed = True
        print(f"MISSING from NVP64_CONTROLS_620: {method:#010x} {exported[method]}")
    for method in sorted(set(listed) - set(exported)):
        failed = True
        print(f"NOT an exported NvP64 control: {method:#010x}")
    for params, method in sorted(finn_serialized().items()):
        if method is None:
            failed = True
            print(f"FINN message without a command id: {params}")
        elif method not in exported and method not in others:
            failed = True
            print(f"FINN-serialized {method:#010x} {params} is on neither list")
    print(f"{TREE}: {len(exported)} exported NvP64 controls; NVP64_CONTROLS_620 {len(listed)}, "
          f"POINTER_CONTROLS {len(others)}: {'FAIL' if failed else 'ok'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
