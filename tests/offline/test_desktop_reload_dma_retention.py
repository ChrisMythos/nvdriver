"""reload_stage1.sh installs and loads nvidia_rs_dma_retention.ko with the nvidia_rs.ko that imports from it."""
import os
import shutil
import unittest

from test_check_module_pair import consumer, provider
from test_desktop_reload_pair import BRIDGE, PAIR_TOOLS, assemble
from test_desktop_reload_signature import HOOKS, PAIR_PASSES, run_reload
from test_uninstall_unbind_order import sandbox_works

HELPER, BRIDGE_NAME = "nvidia_rs_dma_retention", "nvidia_rs_modeset_bridge"
BDF = "0000:01:00.0"
# As modpost writes it into the real module.
DEPENDS = HOOKS.replace('*"-F depends"*) echo ;;', '*"-F depends"*nvidia_rs.ko) echo nvidia_rs_dma_retention ;;\n'
                        '        *"-F depends"*) echo ;;')
# A kernel for the whole reload: /sys/module has the loaded modules, and the helper cannot go while CLAIM is there.
KERNEL = DEPENDS + PAIR_PASSES + r'''
unset -f install
insmod() {
    local name="${1##*/}"; name="${name%.ko}"
    echo "insmod $name" >> /work/ops
    [ "$name" != "$(cat /work/refused 2>/dev/null)" ] || return 1
    mkdir -p "/sys/module/${name//-/_}"
}
rmmod() {
    echo "rmmod $1" >> /work/ops
    if [ "$1" = nvidia_rs_dma_retention ] && [ -e /work/claim ]; then return 1; fi
    rm -r "/sys/module/$1"
}
lsmod() { ls /sys/module; }
mknod() { touch "$3"; }
mv() { [ "${*: -1}" != "$(cat /work/no-rename 2>/dev/null)" ] || return 1; command mv "$@"; }
'''


@unittest.skipUnless(sandbox_works(), "requires bubblewrap and a usable namespace")
class ReloadHelperTests(unittest.TestCase):
    MOD_DIR = f"/lib/modules/{os.uname().release}/updates/nvidia-rs"

    def reload(self, loaded=("nvidia_rs",), claim=False, refused="", no_rename="", hooks=KERNEL, **options):
        """Runs the reload to its end; self.installed is what the module directory holds then."""
        def binds(work):
            (work / "refused").write_text(refused)
            (work / "no-rename").write_text(no_rename)
            if claim:
                (work / "claim").touch()
            (work / "running").mkdir(exist_ok=True)
            for name in loaded:
                (work / "running" / name / "holders").mkdir(exist_ok=True)
            drivers = work / "drivers/nvidia_rs"
            drivers.mkdir(parents=True)
            for name in (BDF, "bind", "unbind"):
                (drivers / name).touch()
            return ["--bind", str(work / "running"), "/sys/module", "--bind", str(work / "drivers"), "/sys/bus/pci/drivers",
                    "--bind", str(work / "modules"), "/usr/lib/modules"]

        def after(work):
            installed = work / "modules" / os.uname().release / "updates/nvidia-rs"
            self.installed = {path.name: path.read_bytes() for path in installed.iterdir()}

        sysfs = {}
        for name in loaded:
            # nvidia_rs is unbound by then, and holds the helper.
            users = [other for other in loaded if (name, other) == (HELPER, "nvidia_rs")]
            sysfs |= {f"{name}/refcnt": f"{len(users)}\n", **{f"{name}/holders/{user}": "" for user in users}}
        sysfs |= options.pop("sysfs", {})
        options = {"installed": {"nvidia_rs.ko": b"old core", f"{BRIDGE_NAME}.ko": b"old bridge"}, "core": b"new core",
                   "bridge": b"new bridge", "helper": b"new helper", **options}
        result, ops = run_reload("quiet", hooks=hooks, tools=("dma_retention.py", *PAIR_TOOLS), sysfs=sysfs, binds=binds,
                                 after=after, **options)
        return result, ops, [op for op in ops if op.startswith(("insmod", "rmmod"))]

    STAGE1 = [f"insmod {BRIDGE_NAME}", "insmod nvidia-modeset", "insmod nvidia-drm"]
    NEW = {"nvidia_rs.ko": b"new core", f"{BRIDGE_NAME}.ko": b"new bridge", f"{HELPER}.ko": b"new helper"}

    def test_helper_goes_in_before_the_core_and_is_installed_with_it(self):
        for loaded, removed in ((("nvidia_rs",), ["rmmod nvidia_rs"]), ((), []),
                                (("nvidia_rs", HELPER), ["rmmod nvidia_rs", f"rmmod {HELPER}"]), ((HELPER,), [f"rmmod {HELPER}"])):
            with self.subTest(loaded=loaded):
                result, ops, modules = self.reload(loaded)
                self.assertEqual(ops[0], f"sign nvidia_rs.ko {BRIDGE_NAME}.ko {HELPER}.ko")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(modules, [*removed, f"insmod {HELPER}", "insmod nvidia_rs", *self.STAGE1])
                self.assertEqual(self.installed, self.NEW)

    def test_core_from_before_the_helper_needs_none(self):
        result, _, modules = self.reload(hooks=KERNEL.replace(") echo nvidia_rs_dma_retention ;;", ") echo ;;"), helper=None)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(modules, ["rmmod nvidia_rs", "insmod nvidia_rs", *self.STAGE1])
        self.assertNotIn(f"{HELPER}.ko", self.installed)

    def test_claim_or_missing_helper_is_refused_before_any_change(self):
        for options, said in (
                ({"loaded": ("nvidia_rs", HELPER), "sysfs": {f"{HELPER}/refcnt": "2\n"}}, "is retained"),
                ({"loaded": (HELPER,), "sysfs": {f"{HELPER}/refcnt": "1\n"}}, "is retained"),
                ({"loaded": ("nvidia_rs", HELPER), "sysfs": {f"{HELPER}/refcnt": "?\n"}}, "is unknown"),
                ({"helper": None}, f"cannot copy /work/kernel-open/{HELPER}.ko"),
                ({"hooks": KERNEL.replace(") echo nvidia_rs_dma_retention ;;", ") return 1 ;;")}, "cannot read what")):
            with self.subTest(options=str(options)[:80]):
                result, ops, _ = self.reload(**options)
                self.assertEqual((result.returncode, ops), (1, []), result.stderr)
                self.assertIn(said, result.stderr)
                self.assertEqual(self.installed, {"nvidia_rs.ko": b"old core", f"{BRIDGE_NAME}.ko": b"old bridge"})

    def test_claim_of_the_teardown_or_a_refused_helper_stops_before_the_core(self):
        for options, modules_want, said in (
                ({"claim": True}, ["rmmod nvidia_rs", f"rmmod {HELPER}"], "stays loaded. It holds a PCI claim"),
                ({"refused": HELPER}, ["rmmod nvidia_rs", f"rmmod {HELPER}", f"insmod {HELPER}"], "")):
            with self.subTest(options=options):
                result, _, modules = self.reload(("nvidia_rs", HELPER), **options)
                self.assertEqual((result.returncode, modules), (2, modules_want), result.stderr)
                self.assertIn(said, result.stderr)
                self.assertIn("the stack is incomplete", result.stderr)
                self.assertEqual(self.installed, self.NEW)

    def test_failed_publication_leaves_a_core_beside_a_helper_it_goes_with(self):
        result, _, modules = self.reload(no_rename=f"{self.MOD_DIR}/{BRIDGE_NAME}.ko")
        self.assertEqual((result.returncode, modules), (1, []), result.stderr)
        self.assertEqual(self.installed, {"nvidia_rs.ko": b"old core", f"{BRIDGE_NAME}.ko": b"old bridge",
                                          f"{HELPER}.ko": b"new helper"})
        self.assertIn(f"the new {HELPER}.ko is in", result.stderr)
        result, _, modules = self.reload(no_rename=f"{self.MOD_DIR}/{HELPER}.ko")
        self.assertEqual((result.returncode, modules), (1, []), result.stderr)
        self.assertEqual(self.installed, {"nvidia_rs.ko": b"old core", f"{BRIDGE_NAME}.ko": b"old bridge"})

    @unittest.skipUnless(shutil.which("as") and shutil.which("readelf"), "requires GNU as and readelf")
    def test_helper_that_the_new_or_the_installed_core_does_not_fit_is_refused_before_any_change(self):
        def core(crc):
            export = ("nvdriver_pci_op", crc)
            return assemble(consumer("nvdriver_pci_op", crcs=[export]) + provider(("nv_rs_modeset_op", 0x1234ABCD)))

        helper = assemble(provider(("nvdriver_pci_op", 0x1)))
        bridge = assemble(BRIDGE)
        for new, old, said in ((0x2, 0x1, "the nvidia_rs.ko and nvidia_rs_dma_retention.ko this reload installs"),
                               (0x1, 0x2, "the installed nvidia_rs.ko and the nvidia_rs_dma_retention.ko this reload installs"),
                               (0x1, 0x1, None)):
            with self.subTest(new=new, old=old):
                result, ops, _ = self.reload(core=core(new), helper=helper, bridge=bridge, hooks=KERNEL.replace(PAIR_PASSES, ""),
                                             installed={"nvidia_rs.ko": core(old), f"{BRIDGE_NAME}.ko": bridge})
                if said:
                    self.assertEqual((result.returncode, ops), (1, []), result.stderr)
                    self.assertIn(f"{said} do not load together", result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
