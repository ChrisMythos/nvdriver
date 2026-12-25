"""s2idle_keep_gpu (pci_driver.c): when a suspend leaves the GPU running, and what resume does then."""
from pathlib import Path
import os
import re
import shlex
import subprocess
import tempfile
import unittest


def cc_cmd() -> list[str]:
    return shlex.split(os.environ.get("CC", "cc")) or ["cc"]

ROOT = Path(__file__).resolve().parents[2]
PRELUDE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
typedef uint32_t u32;
typedef int suspend_state_t;
#define EIO 5
#define EBUSY 16
#define CONFIG_SUSPEND 1
#define PM_SUSPEND_ON 0
#define PM_SUSPEND_TO_IDLE 1
#define PM_SUSPEND_MEM 3
#define NV_RS_PM_ACTION_STANDBY 1u
#define READ_ONCE(x) (x)
#define dev_info(d, ...) ((void)(d), (void)snprintf(NULL, 0, __VA_ARGS__))
#define dev_err dev_info
#define dev_warn dev_info
struct device { int unused; };
struct pci_dev { struct device dev; bool state_saved; };
struct nv_rs_gpu_owner { int unused; };
#define to_pci_dev(d) ((struct pci_dev *)(d))
static struct nv_rs_gpu_owner owner;
static int s2idle_keep_gpu;
static bool suspended, active, ac, in_use, lost, stopped, bound;
static int pm_suspend_target_state, saves, save_error, teardowns, resumes;
static void *pci_get_drvdata(struct pci_dev *p) { (void)p; return bound ? &owner : NULL; }
static void *nv_rs_gpu_owner_state(struct nv_rs_gpu_owner *o) { return o; }
static bool nv_rs_gpu_pm_is_suspended(const void *g) { (void)g; return suspended; }
static bool nv_rs_gpu_owner_runtime_active(struct nv_rs_gpu_owner *o) { (void)o; return active; }
static bool nv_rs_gpu_pm_has_resume_failed(const void *g) { (void)g; return false; }
static int power_supply_is_system_supplied(void) { return ac; }
static u32 nv_rs_pdev_gpu_id(struct pci_dev *p) { (void)p; return 0x100; }
static bool nv_rs_uvm_gpu_in_use(u32 id) { assert(id == 0x100); return in_use; }
static int nv_rs_gpu_pm_verify_alive(void *g) { (void)g; return lost ? -EIO : 0; }
static bool nv_rs_ga10x_gsp_alive(u32 id) { assert(id == 0x100); return !stopped; }
/* the programs' clock boosts: taken back while the GPU sleeps, and only on a GPU that still has them */
static bool boosts_paused;
static int boost_calls;
static void nv_rs_ga10x_sleep_perf_boosts(u32 id, bool asleep) {
    assert(id == 0x100 && !lost && !stopped && !suspended); ++boost_calls; boosts_paused = asleep;
}
/* as the PCI core: the flag is set before the part that can fail */
static int pci_save_state(struct pci_dev *p) { ++saves; p->state_saved = true; return save_error; }
static int teardown_error;
static int nv_rs_pm_do_suspend(struct device *d, u32 action) {
    (void)d; assert(action == NV_RS_PM_ACTION_STANDBY); ++teardowns; suspended = !teardown_error; return teardown_error;
}
static int nv_rs_pm_do_resume(struct device *d) { (void)d; if (suspended) ++resumes; suspended = false; return 0; }
"""
MAIN = r"""
static void reset(void) {
    s2idle_keep_gpu = 1; active = ac = in_use = bound = true; suspended = lost = stopped = false;
    pm_suspend_target_state = PM_SUSPEND_TO_IDLE; saves = save_error = teardowns = resumes = 0;
    boosts_paused = false; boost_calls = 0;
}
#define TORN_DOWN(change) do { reset(); change; assert(nv_rs_pmops_suspend(&pdev.dev) == 0); \
    assert(teardowns == 1); assert(nv_rs_pmops_resume(&pdev.dev) == 0); assert(boost_calls == 0); } while (0)
/* the GPU stays on; its PCI state is saved only in the noirq phase, so an aborted sleep writes nothing back */
#define STAYS_ON(change) do { reset(); change; assert(nv_rs_pmops_prepare(&pdev.dev) == 1); \
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && teardowns == 0 && !pdev.state_saved); \
    assert(boosts_paused && boost_calls == 1); \
    assert(nv_rs_pmops_suspend_noirq(&pdev.dev) == 0 && pdev.state_saved); \
    assert(nv_rs_pmops_resume_noirq(&pdev.dev) == 0 && !pdev.state_saved); \
    assert(nv_rs_pmops_resume(&pdev.dev) == 0 && teardowns == 0 && resumes == 0); \
    assert(!boosts_paused && boost_calls == 2); } while (0)
#define NOT_REFUSED(change) do { reset(); s2idle_keep_gpu = 2; pm_suspend_target_state = PM_SUSPEND_MEM; change; \
    assert(nv_rs_pmops_prepare(&pdev.dev) == 1); } while (0)
int main(void) {
    struct pci_dev pdev = { 0 };
    STAYS_ON((void)0);
    STAYS_ON(s2idle_keep_gpu = 2; in_use = false; ac = false);
    /* S3 would end the session */
    reset(); s2idle_keep_gpu = 2; pm_suspend_target_state = PM_SUSPEND_MEM;
    assert(nv_rs_pmops_prepare(&pdev.dev) == -EBUSY && teardowns == 0);
    /* nothing to lose, not asked for, or a hibernation (or the boot that restores one) */
    NOT_REFUSED(active = false);
    NOT_REFUSED(stopped = true);
    NOT_REFUSED(s2idle_keep_gpu = 1);
    NOT_REFUSED(pm_suspend_target_state = PM_SUSPEND_ON);
    /* a GPU that was powered down keeps the state its own suspend saved */
    reset(); s2idle_keep_gpu = 0;
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && teardowns == 1);
    pdev.state_saved = true;
    assert(nv_rs_pmops_suspend_noirq(&pdev.dev) == 0 && saves == 0);
    assert(nv_rs_pmops_resume_noirq(&pdev.dev) == 0 && pdev.state_saved);
    pdev.state_saved = false;
    /* without a saved state the PCI core would power the GPU down: give the sleep up, with nothing to write back */
    reset(); save_error = -EIO;
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0);
    assert(nv_rs_pmops_suspend_noirq(&pdev.dev) == -EIO && !pdev.state_saved && boosts_paused);
    assert(nv_rs_pmops_resume(&pdev.dev) == 0 && teardowns == 0);
    assert(!boosts_paused && boost_calls == 2);
    TORN_DOWN(s2idle_keep_gpu = 0);
    TORN_DOWN(s2idle_keep_gpu = 2; lost = true);
    TORN_DOWN(pm_suspend_target_state = PM_SUSPEND_MEM);
    TORN_DOWN(active = false);
    TORN_DOWN(ac = false);
    TORN_DOWN(in_use = false);
    TORN_DOWN(lost = true);
    TORN_DOWN(stopped = true);
    /* it stayed on, but was lost while the system slept */
    reset();
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && teardowns == 0);
    lost = true;
    assert(nv_rs_pmops_resume(&pdev.dev) == 0 && teardowns == 1 && resumes == 1 && boost_calls == 1);
    /* it cannot be torn down: no success for a GPU whose GSP-RM is gone */
    reset();
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0);
    stopped = true; teardown_error = -EIO;
    assert(nv_rs_pmops_resume(&pdev.dev) == -EIO && resumes == 0);
    teardown_error = 0;
    /* the GPU answers, but its GSP-RM is gone */
    reset();
    assert(nv_rs_pmops_suspend(&pdev.dev) == 0 && teardowns == 0);
    stopped = true;
    assert(nv_rs_pmops_resume(&pdev.dev) == 0 && teardowns == 1 && resumes == 1);
    return 0;
}
"""


class S2idleKeepGpu(unittest.TestCase):
    def test_decision_and_resume(self) -> None:
        source = (ROOT / "kernel-open/nvidia/pci_driver.c").read_text()
        functions = [
            re.search(rf"^static \w+ {name}\([^;{{]*\n{{.*?^}}\n", source, re.S | re.M).group(0)
            for name in (
                "nv_rs_pm_running", "nv_rs_pm_session_alive", "nv_rs_pm_target", "nv_rs_pmops_prepare",
                "nv_rs_pm_stays_on", "nv_rs_pmops_suspend",
                "nv_rs_pmops_suspend_noirq", "nv_rs_pmops_resume_noirq", "nv_rs_pmops_resume")
        ]
        table = re.search(r"dev_pm_ops nv_rs_pm_ops = \{.*?^\};", source, re.S | re.M).group(0)
        for phase in ("prepare", "suspend", "suspend_noirq", "resume_noirq", "resume"):
            self.assertRegex(table, rf"\.{phase}\s*= nv_rs_pmops_{phase},")
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory, "test")
            Path(directory, "test.c").write_text(PRELUDE + "\n".join(functions) + MAIN)
            subprocess.run(
                [*cc_cmd(), "-std=c2x", "-Wall", "-Wextra", "-Werror",
                 f"{directory}/test.c", "-o", program], check=True)
            subprocess.run([program], check=True)


if __name__ == "__main__":
    unittest.main()
