"""nvidia_rs_dma_retention.ko, for the tools that load nvidia_rs.ko by path.

nvidia_rs.ko imports symbols from this module and insmod resolves no dependencies, so it is loaded first.
It can stay loaded across reloads of nvidia_rs, and it refuses to unload while it holds a retained PCI claim:
a tool uses one that is already there, unloads only the one it loaded itself, and never forces it out.
"""
from pathlib import Path

NAME = "nvidia_rs_dma_retention"


def beside(core: Path) -> Path:
    """The helper module of the same build as `core` (nvidia_rs.ko)."""
    return core.with_name(f"{NAME}.ko")


def loaded(sysfs: Path = Path("/sys")) -> bool:
    return (sysfs / "module" / NAME).exists()
