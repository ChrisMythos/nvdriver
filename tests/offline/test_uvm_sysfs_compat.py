"""The device node of the built-in UVM (uvm_sysfs_compat).

Stock libcuda checks /sys/module/nvidia_uvm/initstate during cuInit. With uvm_sysfs_compat=1, when nvidia_rs owns the
major-195 nodes (registration or compat_chardev_major), nvidia_rs presents that link.

Under the same condition /dev/nvidia-rs-uvm is minor 0 of a two-minor region "nvidia-uvm", as stock's
uvm_chardev_create makes it: NVML and libcuda compare /dev/nvidia-uvm with that major in /proc/devices and start the
setuid nvidia-modprobe when it does not match. In every other case, and when a step fails, it is a misc device.

The fixture compiles the nv_rs_uvm_node_init() and character device code as written from
kernel-open/nvidia/uvm_node.c, and nv_rs_devnode_class() from rmapi_node.c, against mock
kobject/miscdevice/cdev/sysfs helpers and checks the link decision and the device.
"""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "kernel-open/nvidia/uvm_node.c"
RMAPI_SOURCE = ROOT / "kernel-open/nvidia/rmapi_node.c"

FIXTURE = r"""
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

typedef uint32_t u32;
typedef unsigned short umode_t;
struct kobject { struct kobject *parent; };
struct miscdevice { const char *name; };
struct module { struct { struct kobject kobj; } mkobj; };
static struct module fixture_module;
static struct kobject fixture_parent;
#define THIS_MODULE (&fixture_module)
static struct miscdevice nv_rs_uvm_device = { .name = "nvidia-rs-uvm" };
#define module_param(name, type, perm)
#define MODULE_PARM_DESC(name, desc)

static int fixture_owns;
static int fixture_link_result;
static int fixture_link_calls;
static int fixture_misc_register_result;
static int fixture_misc_calls;

static int nv_rs_rmapi_owns_standard_nodes(void) { return fixture_owns; }
static unsigned int uvm_managed, uvm_managed_sys2m;
static int nv_rs_uvm_set_client_abi(u32 rm_api) { (void)rm_api; return 0; }
static int nv_rs_uvm_set_managed_mode(u32 mode, u32 sys2m) { (void)mode; (void)sys2m; return 0; }
static void nv_rs_uvm_r620_resolve_mode(void) {}
static void *nv_rs_uvm_migrate_wq;
static int fixture_queues;
enum { WQ_UNBOUND = 2, WQ_FREEZABLE = 4 };
/* a suspend has to wait for a worker that still copies */
#define alloc_workqueue(name, flags, max_active) \
    (assert((flags) == (WQ_UNBOUND | WQ_FREEZABLE)), fixture_queues++, (void *)&fixture_queues)
#define destroy_workqueue(queue) (fixture_queues--)
#define NV_RS_UVM_BLOCK_LOCKS 1
static int nv_rs_uvm_block_mutex[NV_RS_UVM_BLOCK_LOCKS];
static void mutex_init(int *lock) { (void)lock; }
#define pr_err(...) ((void)0)
#define pr_warn(...) ((void)0)
static int misc_register(struct miscdevice *dev)
{
    (void)dev;
    fixture_misc_calls++;
    return fixture_misc_register_result;
}

/* The character device calls. Call number fixture_fail fails; `live` has a bit for everything not undone. */
#define ENOMEM 12
#define ERR_PTR(err) ((void *)(intptr_t)(err))
#define PTR_ERR(ptr) ((int)(intptr_t)(ptr))
#define IS_ERR(ptr) ((uintptr_t)(ptr) >= (uintptr_t)-4095)
#define NV_RS_CLASS_CREATE_NO_OWNER
#define KERNEL_VERSION(a, b, c) (((a) << 16) + ((b) << 8) + (c))
#define LINUX_VERSION_CODE KERNEL_VERSION(6, 4, 0)
enum { REGION = 1, CDEV = 2, DEVICE = 4 };
typedef uint32_t dev_t_fixture;
#define dev_t dev_t_fixture
struct file_operations { int unused; };
static const struct file_operations nv_rs_uvm_fops;
struct cdev { const struct file_operations *ops; struct module *owner; };
struct device { int unused; };
struct class { char *(*devnode)(struct device *dev, umode_t *mode); };
static struct class fixture_class, *nv_rs_compat_class;
static struct device fixture_device;
static int fixture_fail, fixture_step, fixture_classes;
static unsigned int live;
static bool fails(void) { return ++fixture_step == fixture_fail; }
static char *nv_rs_compat_devnode(struct device *dev, umode_t *mode) { (void)dev; (void)mode; return NULL; }
static struct class *class_create(const char *name)
{
    assert(!strcmp(name, "nvidia-rs-compat"));
    if (fails())
        return ERR_PTR(-ENOMEM);
    fixture_classes++;
    return &fixture_class;
}
static int alloc_chrdev_region(dev_t *dev, unsigned int first, unsigned int count, const char *name)
{
    assert(first == 0 && count == 2 && !strcmp(name, "nvidia-uvm") && !live);
    if (fails())
        return -16;
    *dev = 237u << 20;
    live |= REGION;
    return 0;
}
static void unregister_chrdev_region(dev_t dev, unsigned int count)
{
    assert(dev == 237u << 20 && count == 2 && live == REGION);
    live = 0;
}
static void cdev_init(struct cdev *cdev, const struct file_operations *ops) { cdev->ops = ops; }
static int cdev_add(struct cdev *cdev, dev_t dev, unsigned int count)
{
    assert(cdev->ops == &nv_rs_uvm_fops && cdev->owner == THIS_MODULE);
    assert(dev == 237u << 20 && count == 1 && live == REGION);
    if (fails())
        return -ENOMEM;
    live |= CDEV;
    return 0;
}
static void cdev_del(struct cdev *cdev)
{
    assert(cdev->ops == &nv_rs_uvm_fops && live == (REGION | CDEV));
    live &= ~CDEV;
}
static struct device *device_create(struct class *class, struct device *parent, dev_t dev, void *data,
                                    const char *fmt, const char *name)
{
    assert(class == &fixture_class && class->devnode == nv_rs_compat_devnode && !parent && !data);
    assert(dev == 237u << 20 && !strcmp(fmt, "%%s") && !strcmp(name, "nvidia-rs-uvm"));
    assert(live == (REGION | CDEV));
    if (fails())
        return ERR_PTR(-ENOMEM);
    live |= DEVICE;
    return &fixture_device;
}
static void device_unregister(struct device *dev)
{
    assert(dev == &fixture_device && live == (REGION | CDEV | DEVICE));
    live &= ~DEVICE;
}
static int sysfs_create_link_nowarn(struct kobject *parent, struct kobject *target, const char *name)
{
    (void)parent; (void)target;
    if (strcmp(name, "nvidia_uvm") != 0)
        return -1;
    fixture_link_calls++;
    return fixture_link_result;
}

%s

%s

%s

int main(int argc, char **argv)
{
    if (argc != 6)
        return 2;
    fixture_owns = atoi(argv[1]);
    uvm_sysfs_compat = atoi(argv[2]);
    fixture_link_result = atoi(argv[3]);
    fixture_misc_register_result = atoi(argv[4]);
    fixture_fail = atoi(argv[5]);
    fixture_module.mkobj.kobj.parent = &fixture_parent;
    int rc = nv_rs_uvm_node_init();
    assert(fixture_queues == (rc == 0) && (nv_rs_uvm_migrate_wq != NULL) == (rc == 0));
    printf("rc=%%d linked=%%d calls=%%d\n", rc, (int)nv_rs_sysfs_nvidia_uvm_linked, fixture_link_calls);
    /* One device or the other, and a failed step leaves nothing behind. */
    assert(live == (nv_rs_uvm_chardev ? REGION | CDEV | DEVICE : 0));
    printf("chardev=%%d misc=%%d\n", nv_rs_uvm_chardev != NULL, fixture_misc_calls);
    if (nv_rs_uvm_chardev) {
        nv_rs_uvm_chardev_destroy();
        assert(!live && !nv_rs_uvm_chardev);
        assert(nv_rs_devnode_class() == &fixture_class && fixture_classes == 1);
    }
    return 0;
}
"""


def between(path, first, last):
    source = path.read_text()
    start = source.index(first)
    return source[start:source.index(last, start)]


def extract_sources():
    return (
        between(RMAPI_SOURCE, "struct class *nv_rs_devnode_class(void)\n{", "static DEFINE_MUTEX("),
        between(SOURCE, "#define NV_RS_UVM_MINORS", "/* Stock 580.178.04 nvidia-uvm option (uvm_mmu.c"),
        between(SOURCE, "static bool uvm_sysfs_compat", "static void nv_rs_uvm_drain_cpu_dma_ht"),
    )


class UvmSysfsCompat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        c_source = cls.dir / "fixture.c"
        c_source.write_text("#include <string.h>\n" + FIXTURE % extract_sources())
        cls.binary = cls.dir / "fixture"
        compiler = shutil.which("cc")
        if not compiler:
            raise unittest.SkipTest("requires cc")
        subprocess.run([compiler, "-std=c11", "-Wall", "-Wextra", "-Werror",
                        str(c_source), "-o", str(cls.binary)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_init(self, owns, enable=True, link_result=0, misc_result=0, fail_step=0):
        proc = subprocess.run([str(self.binary), str(int(owns)), str(int(enable)),
                               str(link_result), str(misc_result), str(fail_step)],
                              check=True, capture_output=True, text=True)
        fields = dict(item.split("=") for item in proc.stdout.split())
        return {key: int(value, 0) for key, value in fields.items()}

    def test_stands_in_for_nvidia_uvm_when_nvdriver_owns_major_195(self):
        state = self.run_init(owns=1)
        self.assertEqual(state, {"rc": 0, "linked": 1, "calls": 1, "chardev": 1, "misc": 0})

    def test_misc_device_without_the_parameter(self):
        state = self.run_init(owns=1, enable=False)
        self.assertEqual(state, {"rc": 0, "linked": 0, "calls": 0, "chardev": 0, "misc": 1})

    def test_misc_device_when_stock_owns_major_195(self):
        state = self.run_init(owns=0)
        self.assertEqual(state, {"rc": 0, "linked": 0, "calls": 0, "chardev": 0, "misc": 1})

    def test_failed_link_leaves_state_unlinked(self):
        state = self.run_init(owns=1, link_result=-17)
        self.assertEqual(state, {"rc": 0, "linked": 0, "calls": 1, "chardev": 1, "misc": 0})

    def test_failed_character_device_falls_back_to_the_misc_device(self):
        for fail_step, step in enumerate(("class", "region", "cdev", "device"), 1):
            with self.subTest(step=step):
                state = self.run_init(owns=1, fail_step=fail_step)
                self.assertEqual(state, {"rc": 0, "linked": 1, "calls": 1, "chardev": 0, "misc": 1})
                state = self.run_init(owns=1, fail_step=fail_step, misc_result=-16)
                self.assertEqual(state, {"rc": -16, "linked": 0, "calls": 0, "chardev": 0, "misc": 1})

    def test_the_node_goes_in_the_form_it_was_registered_in(self):
        body = between(SOURCE, "void nv_rs_uvm_node_exit(void)\n{", "\n}\n")
        self.assertRegex(body, r"if \(nv_rs_uvm_chardev\)\s*nv_rs_uvm_chardev_destroy\(\);\s*"
                               r"else\s*misc_deregister\(&nv_rs_uvm_device\);")

    def test_scripts_know_the_node_in_both_subsystems(self):
        rules = (ROOT / "packaging/arch/62-nvdriver-dev.rules").read_text()
        self.assertRegex(rules, r'(?m)^SUBSYSTEM=="misc\|nvidia-rs-compat", KERNEL=="[^"]*\bnvidia-rs-uvm\b')
        for sub in ("misc", "nvidia-rs-compat"):
            self.assertIn(f"/sys/class/{sub}/nvidia-rs-uvm", (ROOT / "tools/dev_mode.sh").read_text())
            for script in ("ioctl_capture/capture_stock.sh", "install_desktop_boot.sh", "reload_stage1.sh"):
                self.assertRegex((ROOT / "tools" / script).read_text(),
                                 rf"udevadm trigger .*--subsystem-match={sub}\b")

    def test_dev_mode_status_reports_an_older_installed_rule(self):
        rule = self.dir / "installed.rules"
        script = self.dir / "tools/dev_mode.sh"
        script.parent.mkdir()
        script.write_text((ROOT / "tools/dev_mode.sh").read_text().replace(
            "RULE=/etc/udev/rules.d/62-nvdriver-dev.rules", f"RULE={rule}"))
        source = "packaging/arch/62-nvdriver-dev.rules"
        (self.dir / source).parent.mkdir(parents=True)
        current = (ROOT / source).read_text()
        (self.dir / source).write_text(current)
        for installed, on in ((None, False), (current, True), (current.replace("|nvidia-rs-compat", ""), False)):
            if installed is not None:
                rule.write_text(installed)
            out = subprocess.run(["sh", str(script), "status"], check=True, capture_output=True, text=True).stdout
            self.assertEqual(": on" in out, on, out)

    def test_namespace_launcher_takes_the_node_for_ours(self):
        subprocess.run([sys.executable, str(ROOT / "tools/rmapi_namespace_launcher.py"), "--self-check"],
                       check=True, capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main()
