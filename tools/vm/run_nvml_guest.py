#!/usr/bin/env python3
"""Exercise the installed R620 nvidia-smi against the Rust RM API in QEMU EDU."""

import argparse
import gzip
import json
import os
from pathlib import Path
import pwd
import re
import shutil
import subprocess
import tempfile

from guest_results import lifetime_errors


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "target/vm"
VERSION = "620.73.04"
EDU_BDF = "00000000:00:01.0"
# The name in the modeled GSP_INIT response (kernel/gsp_bringup.rs, test_r620_init_exchange).
# It differs from the PCI-table name of the fixture's device id 0x28a0 (RTX 4060 Laptop GPU),
# so a fallback to the PCI name fails the Ada checks.
MODEL = "NVIDIA GSP_INIT Fixture GPU"
UUID = "GPU-a5a5a5a5-a5a5-a5a5-a5a5-a5a5a5a5a5a5"

INIT = """#!/bin/busybox sh
set -eu
trap 'poweroff -f' EXIT
/bin/busybox --install -s /bin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
export LC_ALL=C LD_LIBRARY_PATH=/usr/lib
insmod /test.ko runtime_engines=1 rm_api=620 @ADA_OPTION@ irq_allowed=2 \
    NVreg_EnableMSI=0 NVreg_RegistryDwords=EnableMSI=1
mkdir -p /dev/char
ln -s /dev/nvidia-rs-rmapi-ctl /dev/nvidiactl
ln -s /dev/nvidia-rs-rmapi-gpu0 /dev/nvidia0
ln -s ../nvidiactl /dev/char/195:255
ln -s ../nvidia0 /dev/char/195:0
mkdir -p /etc
echo 'smoke:x:1000:44::/:/bin/sh' > /etc/passwd
echo 'video:x:44:smoke' > /etc/group
chown 0:44 /dev/nvidia-rs-rmapi-ctl /dev/nvidia-rs-rmapi-gpu0
chmod 0660 /dev/nvidia-rs-rmapi-ctl /dev/nvidia-rs-rmapi-gpu0
test "$(chpst -u smoke:video id -u)" = 1000
test "$(chpst -u smoke:video id -g)" = 44
for check in list identity summary; do
    case "$check" in
        list) set -- -L ;;
        identity) set -- --query-gpu=name,uuid,pci.bus_id --format=csv,noheader ;;
        summary) set -- ;;
    esac
    echo "NVML_BEGIN $check"
    rc=0
    timeout 10 chpst -u smoke:video /usr/bin/nvidia-smi "$@" || rc=$?
    echo "NVML_END $check $rc"
done
rmmod nv_rs_edu_test
echo 'NVML_CLEAN_UNLOAD'
dmesg
"""


def build_initramfs(scratch, ada):
    # Extend the base initramfs with a second archive. Keep the locally
    # installed NVIDIA binaries out of the normal guest image and the repo.
    smi = Path("/usr/bin/nvidia-smi")
    nvml = Path("/usr/lib/libnvidia-ml.so.1")
    loader = Path("/lib64/ld-linux-x86-64.so.2")
    overlay = scratch / "overlay"
    for path in (smi, nvml, loader):
        dest = overlay / path.relative_to("/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    for binary in (smi, nvml):
        result = subprocess.run(["ldd", binary], check=True, capture_output=True, text=True)
        for line in result.stdout.splitlines():
            if "=> not found" in line:
                raise RuntimeError(f"{binary}: {line.strip()}")
            match = re.search(r"^\s*(\S+) => (/\S+) \(", line)
            if match:
                soname, source = match.groups()
                if soname == str(loader):
                    continue
                if "/" in soname or soname in {".", ".."}:
                    raise RuntimeError(f"{binary}: unsupported dependency path {soname}")
                shutil.copy2(source, overlay / "usr/lib" / soname)

    init = overlay / "nvml-init"
    init.write_text(INIT.replace("@ADA_OPTION@", "nvml_ada_fixture=1" if ada else ""))
    init.chmod(0o755)
    files = b"".join(
        bytes(path.relative_to(overlay)) + b"\0" for path in sorted(overlay.rglob("*"))
    )
    image = scratch / "initramfs.cpio.gz"
    shutil.copyfile(OUTPUT / "initramfs.cpio.gz", image)
    with tempfile.TemporaryFile() as archive:
        subprocess.run(
            ["cpio", "--null", "-o", "-H", "newc", "--quiet"],
            cwd=overlay, input=files, stdout=archive, check=True,
        )
        archive.seek(0)
        with image.open("ab") as output, gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as layer:
            shutil.copyfileobj(archive, layer)
    return image


def validate(serial, iommu, ada):
    errors = []
    outputs = {}
    for check in ("list", "identity", "summary"):
        matches = re.findall(
            rf"^NVML_BEGIN {check}\n(.*?)^NVML_END {check} (\d+)$", serial, re.M | re.S,
        )
        if len(matches) != 1 or matches[0][1] != "0":
            errors.append(f"{check}: missing successful nvidia-smi result")
        else:
            outputs[check] = matches[0][0].strip()
    if ada:
        if outputs.get("list") != f"GPU 0: {MODEL} (UUID: {UUID})":
            errors.append("device list did not show the name and UUID from GSP_INIT")
        if outputs.get("identity") != f"{MODEL}, {UUID}, {EDU_BDF}":
            errors.append("expected the GSP_INIT identity and EDU PCI address")
    else:
        uuid_pattern = r"GPU-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}"
        listing = re.fullmatch(rf"GPU 0: (.+) \(UUID: ({uuid_pattern})\)", outputs.get("list", ""))
        if not listing or outputs.get("identity") != f"{listing[1]}, {listing[2]}, {EDU_BDF}":
            errors.append("expected a consistent GPU name, UUID and EDU PCI address")
    summary = outputs.get("summary", "")
    versions = rf"NVIDIA-SMI {re.escape(VERSION)}\s+KMD Version: {re.escape(VERSION)}\s"
    if not re.search(versions, summary) or EDU_BDF not in summary:
        errors.append("expected R620 client and kernel ABI versions and the EDU PCI address")
    if serial.splitlines().count("NVML_CLEAN_UNLOAD") != 1:
        errors.append("missing clean module unload")
    probe = re.findall(r"NV_RS_VM_PASS (\{[^\n]+\})", serial)
    try:
        domain = json.loads(probe[0])["iommu_dma_domain"] if len(probe) == 1 else None
    except (ValueError, KeyError, TypeError):
        domain = None
    if domain is not iommu:
        errors.append("EDU probe did not verify the requested DMA domain")
    if re.search(r"NV_RS_VM_FAIL|Kernel panic|\bOops:|\bBUG:", serial):
        errors.append("guest reported a kernel or adapter failure")
    # The normal guest gate's lifetime checks: a refcount underflow is only a warning and
    # can coexist with NVML_CLEAN_UNLOAD.
    errors.extend(lifetime_errors(serial))
    return errors


def qemu_launcher():
    """The QEMU launch of run_guest.py: direct when /dev/kvm is usable, otherwise through
    sudo -n as the invoking user with the kvm group."""
    if os.access("/dev/kvm", os.R_OK | os.W_OK):
        return ["qemu-system-x86_64"]
    user = (os.environ.get("NV_RS_GUEST_USER") or os.environ.get("SUDO_USER")
            or pwd.getpwuid(os.getuid()).pw_name)
    return ["sudo", "-n", "-u", user, "-g", "kvm", "qemu-system-x86_64"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iommu", action="store_true", help="enable strict Intel IOMMU")
    parser.add_argument("--ada", action="store_true", help="start the modeled R620 Ada GSP session")
    args = parser.parse_args()
    suffix = ("-ada" if args.ada else "") + ("-iommu" if args.iommu else "")
    # One log per run: concurrent runs with the same options must not truncate or
    # validate each other's serial output.
    fd, name = tempfile.mkstemp(prefix=f"nvml{suffix}-", suffix="-serial.log", dir=OUTPUT)
    os.close(fd)
    log = Path(name)
    with tempfile.TemporaryDirectory(prefix="nvml-", dir=OUTPUT) as scratch:
        image = build_initramfs(Path(scratch), args.ada)
        kernel_args = "console=ttyS0 loglevel=3 rdinit=/nvml-init panic=-1 nokaslr"
        command = qemu_launcher() + [
            "-machine", "q35,accel=kvm", "-cpu", "host",
            "-m", "512", "-smp", "2", "-nodefaults", "-display", "none", "-serial", "stdio",
            "-monitor", "none", "-no-reboot", "-nic", "none",
            "-device", "edu,addr=01.0,dma_mask=4294967295",
            "-kernel", str(OUTPUT / "vmlinuz"), "-initrd", str(image),
        ]
        if args.iommu:
            kernel_args += " intel_iommu=on iommu.strict=1"
            command += ["-device", "intel-iommu,intremap=off,caching-mode=on"]
        command += ["-append", kernel_args]
        with log.open("wb") as serial:
            try:
                result = subprocess.run(command, stdout=serial, stderr=subprocess.STDOUT, timeout=90)
            except subprocess.TimeoutExpired:
                raise SystemExit(f"QEMU timed out. See {log}") from None
    errors = validate(log.read_text(errors="replace"), args.iommu, args.ada)
    if result.returncode:
        errors.append(f"QEMU exited with status {result.returncode}")
    if errors:
        raise SystemExit(f"NVML guest failed ({'; '.join(errors)}). See {log}")
    print(f"NVML guest passed. See {log}")


if __name__ == "__main__":
    main()
