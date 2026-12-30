#!/usr/bin/env python3
"""nvidia_rs_dma_retention.ko, for the tools that load nvidia_rs.ko by path.

nvidia_rs.ko imports symbols from this helper module and insmod resolves no dependencies, so the helper goes in
first. It can stay loaded across reloads of nvidia_rs, and it pins itself while it holds a retained PCI claim: a
GPU whose DMA was not confirmed stopped. A tool uses a helper that is already there, unloads only the one it
loaded itself, never forces it out, and does not give a GPU back to another driver while a claim is held.

As a command, for the shell tools: `dma_retention.py /sys/module/nvidia_rs_dma_retention` exits 0 when the module
in that directory is not loaded or holds no claim, and 1 when it does or when that cannot be read.
"""
from pathlib import Path
import sys

NAME = "nvidia_rs_dma_retention"
SYSFS = Path("/sys")


def beside(core: Path) -> Path:
    """The helper module of the same build as `core` (nvidia_rs.ko)."""
    return core.with_name(f"{NAME}.ko")


def loaded(sysfs: Path = SYSFS) -> bool:
    return (sysfs / "module" / NAME).exists()


def holds_claim(module: Path = SYSFS / "module" / NAME) -> bool:
    """Whether the helper has a reference beyond one for each module that uses it. Only a retained claim takes one."""
    try:
        references = int((module / "refcnt").read_text())
    except FileNotFoundError:
        return module.exists()  # not loaded, or this kernel does not say
    return references > len(list((module / "holders").iterdir()))


def load(core: Path, insmod, owned: list[str], sysfs: Path = SYSFS) -> None:
    """Load the helper, unless it is there, and then `core`.

    insmod(ko) is the tool's own command and raises when it fails. `owned` gets the name of each module that this
    call put in, and only of those: one that another process loads meanwhile makes insmod fail."""
    for ko in (*(() if loaded(sysfs) else (beside(core),)), core):
        insmod(ko)
        owned.append(ko.stem)


def unload(owned: list[str], rmmod) -> bool:
    """Unload the modules in `owned`, the last one first, and take them off the list.

    rmmod(name) is the tool's own command and returns whether the module is gone. A module that stays ends this
    with False: it still uses the ones before it."""
    while owned:
        if not rmmod(owned[-1]):
            return False
        owned.pop()
    return True


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} /sys/module/{NAME}")
    if holds_claim(Path(sys.argv[1])):
        raise SystemExit(f"{NAME} holds a retained PCI claim")
