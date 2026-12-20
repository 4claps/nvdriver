// SPDX-License-Identifier: MIT
/* Opt-in ownership path. A bound PCI device is not a CUDA-ready GPU. */
#include <linux/pci.h>
#include <linux/delay.h>
#include <linux/jiffies.h>
#include <linux/list.h>
#include <linux/kthread.h>
#include <linux/pm.h>
#include <linux/pm_runtime.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/wait.h>
#include <linux/workqueue.h>
#include "pci_adapter.h"
#include "pci_driver.h"
#include "platform_driver.h"
#include "sriov_reveal.h"
#include "gpu_owner.h"
#include "rmapi_node.h"
#include "hwmon_adapter.h"
#include "acpi_power_adapter.h"
extern bool nv_rs_pci_admitted(u8 class, u32 subclass, u16 vendor, u16 device,
                               u16 subvendor, u16 subdevice);
extern int nv_rs_gpu_pm_suspend_begin(void *storage, u32 action,
                                      bool runtime_was_active, u32 *out_gpu_id);
extern void nv_rs_gpu_pm_suspend_rollback(void *storage);
extern int nv_rs_gpu_pm_resume_begin(void *storage, u32 *out_flags,
                                     u32 *out_gpu_id);
extern void nv_rs_gpu_pm_resume_finish(void *storage);
extern void nv_rs_gpu_pm_resume_fail(void *storage);
extern bool nv_rs_gpu_pm_is_suspended(const void *storage);
extern bool nv_rs_gpu_pm_is_runtime_suspended(const void *storage);
extern bool nv_rs_gpu_pm_has_resume_failed(const void *storage);
extern int nv_rs_gpu_pm_runtime_suspend(void *storage, bool runtime_was_active);
extern int nv_rs_gpu_pm_runtime_resume_begin(void *storage, u32 *out_flags);
extern void nv_rs_gpu_pm_runtime_resume_finish(void *storage);
extern int nv_rs_gpu_pm_verify_alive(void *storage);
extern int nv_rs_gpu_pm_suspend_cleanup(u32 gpu_id, bool removing);
extern void nv_rs_gpu_pm_mark_suspend_teardown_skipped(u32 gpu_id);
extern u32 nv_rs_gpu_pm_quarantine_state(u32 gpu_id);
extern int nv_rs_gpu_pm_retry_retained_cleanup(u32 gpu_id);
extern void nv_rs_modeset_notify_suspend(u32 gpu_id);
extern void nv_rs_modeset_notify_resume(u32 gpu_id);

#define NV_RS_PM_ACTION_HIBERNATE 0u
#define NV_RS_PM_ACTION_STANDBY   1u
#define NV_RS_PM_RESUME_RESTART_RUNTIME (1u << 1)
#define NV_RS_PM_RESUME_FROM_SYSTEM     (1u << 2)
#define NV_RS_PM_QUARANTINE_NONE             0u
#define NV_RS_PM_QUARANTINE_PERMANENT        2u
#define NV_RS_PM_QUARANTINE_BOOT_IN_PROGRESS 3u
#ifdef NV_RS_PCI_TEST_EDU
static char *pci_target = "";
#else
static char *pci_target = "*";
#endif
module_param(pci_target, charp, 0400);
MODULE_PARM_DESC(pci_target, "Explicit BDF (or comma-separated BDF list, or * [default]) for ownership/bring-up; empty acquires no GPUs");

static bool nv_rs_pci_target_matches(const char *target, const char *bdf)
{
    size_t bdf_len;
    const char *p;

    if (!target || !target[0] || !bdf)
        return false;
    if (target[0] == '*' && target[1] == '\0')
        return true;
    bdf_len = strlen(bdf);
    p = target;
    while (*p) {
        const char *comma = strchr(p, ',');
        size_t tok_len = comma ? (size_t)(comma - p) : strlen(p);
        if (tok_len == bdf_len && strncmp(p, bdf, bdf_len) == 0)
            return true;
        if (!comma)
            break;
        p = comma + 1;
    }
    return false;
}
/* Register reads for the RM API device node: the locked BAR0 read of the PCI lease. The
 * node only reads (rmapi_node.h); the lease reference taken at probe is dropped by it. */
static int nv_rs_rmapi_read32(void *cookie, u64 offset, u32 *value)
{
    return nv_rs_pci_read32(cookie, offset, value);
}
static int nv_rs_rmapi_write32(void *cookie, u64 offset, u32 value)
{
    return nv_rs_pci_write32(cookie, offset, value);
}
static void nv_rs_rmapi_release(void *cookie)
{
    nv_rs_pci_put(cookie);
}
#ifdef CONFIG_PCI_IOV
static struct pci_driver nv_rs_driver;
static struct workqueue_struct *nv_rs_sriov_wq;
static DEFINE_MUTEX(nv_rs_sriov_guard_lock);
static LIST_HEAD(nv_rs_sriov_disabling_list);
static DECLARE_WAIT_QUEUE_HEAD(nv_rs_sriov_drain_wq);

struct nv_rs_sriov_disable_work {
    struct delayed_work dwork;
    struct list_head node;
    struct pci_dev *pdev;
};

static bool nv_rs_sriov_disabling_empty(void)
{
    bool empty;

    mutex_lock(&nv_rs_sriov_guard_lock);
    empty = list_empty(&nv_rs_sriov_disabling_list);
    mutex_unlock(&nv_rs_sriov_guard_lock);
    return empty;
}

static void nv_rs_sriov_drain_and_destroy_wq(void)
{
    if (!nv_rs_sriov_wq)
        return;
    /* Wait for all tracked deferred VF teardowns (including any armed 10 ms
     * delayed_work retry timers) to complete and unlink themselves before
     * calling destroy_workqueue(), since destroy_workqueue() on Linux 6.6
     * does not drain timer-pending delayed work. */
    wait_event(nv_rs_sriov_drain_wq, nv_rs_sriov_disabling_empty());
    destroy_workqueue(nv_rs_sriov_wq);
    nv_rs_sriov_wq = NULL;
}

static bool nv_rs_sriov_teardown_pending(const struct pci_dev *pdev)
{
    struct nv_rs_sriov_disable_work *dw;
    bool pending = false;

    mutex_lock(&nv_rs_sriov_guard_lock);
    list_for_each_entry(dw, &nv_rs_sriov_disabling_list, node) {
        if (dw->pdev == pdev) {
            pending = true;
            break;
        }
    }
    mutex_unlock(&nv_rs_sriov_guard_lock);
    return pending;
}
#endif

/* GM107 (Tesla M10) live core clock and temperature, per die:
 *   gm107_temp  (ro): die temperature in degrees C from 0x20400 (nouveau g84_temp_get, which
 *                     gm107_therm uses; 0x20460 is the Turing-era sensor), then both raw words.
 *   gm107_gpc_n (rw): GPCPLL NDIV. A write slides the PLL to the new N with stock's own NDIV
 *                     slide (the same writes gm107_clocks_up replays from the stock trace for
 *                     its N 0x14 -> 0x25 step, only the target N differs): slowdown on, step
 *                     config, coefficient, en_dynramp, wait 0x1328a0 bit 24, restore.
 * The write is refused unless the PLL is in the state stock's P0 switch leaves (M 8, PL 1,
 * 0x13700c 0x0200f4f4, 0x13701c 0x41001d14, GPC on the PLL), and N is kept to 20..47
 * (N 37 = stock P0 1032 MHz; 47 ~ 1310 MHz, stock's highest listed boost clock is 1306). */
#define NV_RS_GM107_CLK_SLOTS 8
static DEFINE_MUTEX(nv_rs_gm107_clk_lock);
static struct {
    struct pci_dev *pdev;
    struct nv_rs_pci *lease;
} nv_rs_gm107_clk_slots[NV_RS_GM107_CLK_SLOTS];

static struct nv_rs_pci *nv_rs_gm107_clk_lease(struct device *dev)
{
    int i;
    for (i = 0; i < NV_RS_GM107_CLK_SLOTS; i++)
        if (nv_rs_gm107_clk_slots[i].pdev == to_pci_dev(dev))
            return nv_rs_gm107_clk_slots[i].lease;
    return NULL;
}
static u32 nv_rs_gm107_rd(struct nv_rs_pci *p, u64 reg)
{
    u32 v = 0;
    if (nv_rs_pci_read32(p, reg, &v))
        v = U32_MAX;
    return v;
}
static ssize_t gm107_temp_show(struct device *dev, struct device_attribute *attr, char *buf)
{
    struct nv_rs_pci *p;
    u32 t = 0, raw460 = 0;
    (void)attr;
    mutex_lock(&nv_rs_gm107_clk_lock);
    p = nv_rs_gm107_clk_lease(dev);
    if (p) {
        t = nv_rs_gm107_rd(p, 0x20400);
        raw460 = nv_rs_gm107_rd(p, 0x20460);
    }
    mutex_unlock(&nv_rs_gm107_clk_lock);
    if (!p)
        return -ENODEV;
    return sysfs_emit(buf, "%u raw20400=%08x raw20460=%08x\n", t & 0x1ff, t, raw460);
}
static DEVICE_ATTR_RO(gm107_temp);
static ssize_t gm107_gpc_n_show(struct device *dev, struct device_attribute *attr, char *buf)
{
    struct nv_rs_pci *p;
    u32 coeff = 0, cfg = 0, cfg2 = 0, slow = 0, sel = 0, pwm = 0;
    (void)attr;
    mutex_lock(&nv_rs_gm107_clk_lock);
    p = nv_rs_gm107_clk_lease(dev);
    if (p) {
        cfg = nv_rs_gm107_rd(p, 0x137000);
        coeff = nv_rs_gm107_rd(p, 0x137004);
        cfg2 = nv_rs_gm107_rd(p, 0x13700c);
        slow = nv_rs_gm107_rd(p, 0x13701c);
        sel = nv_rs_gm107_rd(p, 0x137100);
        pwm = nv_rs_gm107_rd(p, 0x20344);
    }
    mutex_unlock(&nv_rs_gm107_clk_lock);
    if (!p)
        return -ENODEV;
    return sysfs_emit(buf, "%u cfg=%08x coeff=%08x cfg2=%08x slowdown=%08x sel=%08x pwm=%08x\n",
                      (coeff >> 8) & 0xff, cfg, coeff, cfg2, slow, sel, pwm);
}
static ssize_t gm107_gpc_n_store(struct device *dev, struct device_attribute *attr,
                                 const char *buf, size_t count)
{
    struct nv_rs_pci *p;
    u32 n, coeff, i;
    int error = 0;
    (void)attr;
    if (kstrtou32(buf, 0, &n))
        return -EINVAL;
    if (n < 20 || n > 47)
        return -ERANGE;
    mutex_lock(&nv_rs_gm107_clk_lock);
    p = nv_rs_gm107_clk_lease(dev);
    if (!p) {
        error = -ENODEV;
        goto out;
    }
    coeff = nv_rs_gm107_rd(p, 0x137004);
    if ((coeff & 0x3f00ff) != 0x10008 || nv_rs_gm107_rd(p, 0x13700c) != 0x0200f4f4 ||
        nv_rs_gm107_rd(p, 0x13701c) != 0x41001d14 || !(nv_rs_gm107_rd(p, 0x137100) & 1)) {
        error = -EBUSY;
        goto out;
    }
    if (((coeff >> 8) & 0xff) == n)
        goto out;
    nv_rs_pci_write32(p, 0x137014, 0xe6001e80);
    nv_rs_pci_write32(p, 0x137010, nv_rs_gm107_rd(p, 0x137010));
    nv_rs_pci_write32(p, 0x137014, 0xe6001e00);
    nv_rs_pci_write32(p, 0x13701c, 0x41401d14);
    nv_rs_pci_write32(p, 0x13700c, 0x0200f4f0);
    nv_rs_pci_write32(p, 0x137004, (coeff & ~0xff00u) | (n << 8));
    nv_rs_pci_write32(p, 0x13701c, 0xc1401d14);
    for (i = 0; i < 100000; i++)
        if (nv_rs_gm107_rd(p, 0x1328a0) & 0x1000000)
            break;
    if (i == 100000)
        error = -ETIMEDOUT;
    nv_rs_pci_write32(p, 0x13700c, 0x0200f4f4);
    nv_rs_pci_write32(p, 0x13701c, 0x41401d14);
    nv_rs_pci_write32(p, 0x13701c, 0x41001d14);
    dev_info(dev, "gm107 gpcpll N %u -> %u (%s, %u polls)\n", (coeff >> 8) & 0xff, n,
             error ? "slide timeout" : "ok", i);
out:
    mutex_unlock(&nv_rs_gm107_clk_lock);
    return error ? error : (ssize_t)count;
}
static DEVICE_ATTR_RW(gm107_gpc_n);

/* gm107_busy (ro): engine busy samples, for a utilization figure (stock's nvidia-smi number
 * comes from the PMU's counters, which this driver does not set up). One kthread reads, every
 * gm107_busy_us (default 2000, minimum 500, 0 = paused; writable at runtime), on each die:
 *   gr     PGRAPH_STATUS 0x400700 bit 0
 *   gr_eng PFIFO engine status 0x2640 + 8*id bit 31 (busy; nouveau gk104 engine status), id 0
 *   copy   the same bit for ids 4..6 (GM107 copy engines), counted if any is busy with a
 *          context loaded
 * Reads only. A sample whose GR words are all-ones or 0xbadXXXXX (die gone, PRI error) is
 * skipped; ids 6 and 7 read 0xbad00200 on GM107 (no such engine) and are never busy.
 * Measured 2026-12-06 on a 4-die test host: fma -> gr 100%; cudaMemcpy loop -> id 4 0x90013001, copy ~80%.
 * The output ends with the last raw words: 0x400700, then 0x2640 + 8*id for id 0..7.
 * Counters are cumulative since the die was added: utilization = delta(x) / delta(samples). */
static unsigned int gm107_busy_us = 2000;
module_param(gm107_busy_us, uint, 0644);
MODULE_PARM_DESC(gm107_busy_us, "GM107 busy sampling period in microseconds, 0 = off");
static struct {
    u64 samples, gr, gr_eng, copy;
    u32 last[9];
} nv_rs_gm107_busy[NV_RS_GM107_CLK_SLOTS];
static DEFINE_MUTEX(nv_rs_gm107_busy_task_lock);
static struct task_struct *nv_rs_gm107_busy_task;

static bool nv_rs_gm107_word_bad(u32 v)
{
    return v == U32_MAX || (v & 0xfff00000u) == 0xbad00000u;
}
/* Busy bit 31 with a loaded context (ctx status bits 15:13 non-zero). Before a die's first job
 * engine 6 reads 0x80000000 (busy, no context) and would count as busy forever. */
static bool nv_rs_gm107_eng_busy(u32 v)
{
    return (v & 0x80000000u) && ((v >> 13) & 7);
}
static int nv_rs_gm107_busy_fn(void *arg)
{
    (void)arg;
    while (!kthread_should_stop()) {
        unsigned int us = READ_ONCE(gm107_busy_us);
        int i;
        if (!us) {
            msleep_interruptible(200);
            continue;
        }
        if (us < 500)
            us = 500;
        mutex_lock(&nv_rs_gm107_clk_lock);
        for (i = 0; i < NV_RS_GM107_CLK_SLOTS; i++) {
            struct nv_rs_pci *p = nv_rs_gm107_clk_slots[i].lease;
            u32 g, e[8];
            bool cbusy = false;
            int k;
            if (!nv_rs_gm107_clk_slots[i].pdev || !p)
                continue;
            g = nv_rs_gm107_rd(p, 0x400700);
            for (k = 0; k < 8; k++)
                e[k] = nv_rs_gm107_rd(p, 0x2640 + 8 * k);
            if (nv_rs_gm107_word_bad(g) || nv_rs_gm107_word_bad(e[0]))
                continue;
            for (k = 4; k < 7; k++)
                if (!nv_rs_gm107_word_bad(e[k]) && nv_rs_gm107_eng_busy(e[k]))
                    cbusy = true;
            nv_rs_gm107_busy[i].samples++;
            nv_rs_gm107_busy[i].last[0] = g;
            for (k = 0; k < 8; k++)
                nv_rs_gm107_busy[i].last[1 + k] = e[k];
            if (g & 1)
                nv_rs_gm107_busy[i].gr++;
            if (e[0] & 0x80000000u)
                nv_rs_gm107_busy[i].gr_eng++;
            if (cbusy)
                nv_rs_gm107_busy[i].copy++;
        }
        mutex_unlock(&nv_rs_gm107_clk_lock);
        usleep_range_state(us, us + us / 4, TASK_IDLE); /* idle: not D state, no load */
    }
    return 0;
}
static ssize_t gm107_busy_show(struct device *dev, struct device_attribute *attr, char *buf)
{
    u64 n = 0, g = 0, e = 0, c = 0;
    u32 l[9] = {0};
    int i, k;
    bool found = false;
    (void)attr;
    mutex_lock(&nv_rs_gm107_clk_lock);
    for (i = 0; i < NV_RS_GM107_CLK_SLOTS; i++) {
        if (nv_rs_gm107_clk_slots[i].pdev == to_pci_dev(dev)) {
            n = nv_rs_gm107_busy[i].samples;
            g = nv_rs_gm107_busy[i].gr;
            e = nv_rs_gm107_busy[i].gr_eng;
            c = nv_rs_gm107_busy[i].copy;
            for (k = 0; k < 9; k++)
                l[k] = nv_rs_gm107_busy[i].last[k];
            found = true;
            break;
        }
    }
    mutex_unlock(&nv_rs_gm107_clk_lock);
    if (!found)
        return -ENODEV;
    return sysfs_emit(buf, "samples=%llu gr=%llu gr_eng=%llu copy=%llu period_us=%u raw400700=%08x raw2640=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
                      n, g, e, c, gm107_busy_us, l[0], l[1], l[2], l[3], l[4], l[5], l[6],
                      l[7], l[8]);
}
static DEVICE_ATTR_RO(gm107_busy);

static void nv_rs_gm107_clk_add(struct pci_dev *pdev, struct nv_rs_pci *lease, u32 boot0)
{
    int i;
    if ((boot0 & 0x1ff00000) != 0x11700000 || !nv_rs_pci_get(lease))
        return;
    mutex_lock(&nv_rs_gm107_clk_lock);
    for (i = 0; i < NV_RS_GM107_CLK_SLOTS; i++) {
        if (!nv_rs_gm107_clk_slots[i].pdev) {
            nv_rs_gm107_clk_slots[i].pdev = pdev;
            nv_rs_gm107_clk_slots[i].lease = lease;
            nv_rs_gm107_busy[i].samples = 0;
            nv_rs_gm107_busy[i].gr = 0;
            nv_rs_gm107_busy[i].gr_eng = 0;
            nv_rs_gm107_busy[i].copy = 0;
            break;
        }
    }
    mutex_unlock(&nv_rs_gm107_clk_lock);
    if (i == NV_RS_GM107_CLK_SLOTS) {
        nv_rs_pci_put(lease);
        return;
    }
    if (device_create_file(&pdev->dev, &dev_attr_gm107_temp) ||
        device_create_file(&pdev->dev, &dev_attr_gm107_gpc_n) ||
        device_create_file(&pdev->dev, &dev_attr_gm107_busy))
        dev_warn(&pdev->dev, "gm107 clock/temperature sysfs files not created\n");
    {
        mutex_lock(&nv_rs_gm107_busy_task_lock);
        if (!nv_rs_gm107_busy_task) {
            struct task_struct *t = kthread_run(nv_rs_gm107_busy_fn, NULL, "nvrs_gm107_busy");
            if (IS_ERR(t))
                dev_warn(&pdev->dev, "gm107 busy sampler not started\n");
            else
                nv_rs_gm107_busy_task = t;
        }
        mutex_unlock(&nv_rs_gm107_busy_task_lock);
    }
}
static void nv_rs_gm107_clk_remove(struct pci_dev *pdev)
{
    struct nv_rs_pci *lease = NULL;
    int i;
    bool any = false;
    device_remove_file(&pdev->dev, &dev_attr_gm107_busy);
    device_remove_file(&pdev->dev, &dev_attr_gm107_gpc_n);
    device_remove_file(&pdev->dev, &dev_attr_gm107_temp);
    mutex_lock(&nv_rs_gm107_clk_lock);
    for (i = 0; i < NV_RS_GM107_CLK_SLOTS; i++) {
        if (nv_rs_gm107_clk_slots[i].pdev == pdev) {
            lease = nv_rs_gm107_clk_slots[i].lease;
            nv_rs_gm107_clk_slots[i].pdev = NULL;
            nv_rs_gm107_clk_slots[i].lease = NULL;
        }
        if (nv_rs_gm107_clk_slots[i].pdev)
            any = true;
    }
    mutex_unlock(&nv_rs_gm107_clk_lock);
    if (lease)
        nv_rs_pci_put(lease);
    if (!any) {
        /* kthread_stop outside nv_rs_gm107_clk_lock: the sampler takes that lock. */
        mutex_lock(&nv_rs_gm107_busy_task_lock);
        if (nv_rs_gm107_busy_task) {
            kthread_stop(nv_rs_gm107_busy_task);
            nv_rs_gm107_busy_task = NULL;
        }
        mutex_unlock(&nv_rs_gm107_busy_task_lock);
    }
}
static int nv_rs_probe(struct pci_dev *pdev, const struct pci_device_id *id)
{
    struct nv_rs_gpu_owner *owner;
    struct nv_rs_pci *lease;
    struct nv_rs_probe_info info;
    int error;
    (void)id;
    if (!nv_rs_pci_target_matches(pci_target, pci_name(pdev))) return -ENODEV;
#ifdef CONFIG_PCI_IOV
    if (nv_rs_sriov_teardown_pending(pdev)) {
        dev_info(&pdev->dev,
                 "deferring PF probe while prior deferred SR-IOV teardown is in progress\n");
        return -EBUSY;
    }
#endif
    if (!nv_rs_pci_admitted((pdev->class >> 16) & 0xff,
            (pdev->class >> 8) & 0xff, pdev->vendor, pdev->device,
            pdev->subsystem_vendor, pdev->subsystem_device)) {
        dev_info(&pdev->dev,
                 "nvdriver: pci_admitted rejected class=0x%02x subclass=0x%02x vendor=0x%04x device=0x%04x subsys=0x%04x:0x%04x\n",
                 (pdev->class >> 16) & 0xff, (pdev->class >> 8) & 0xff,
                 pdev->vendor, pdev->device,
                 pdev->subsystem_vendor, pdev->subsystem_device);
        return -ENODEV;
    }
    error = nv_rs_pci_open(pdev, &lease);
    if (error) return error;
    nv_rs_sriov_maybe_unhide_msix(pdev);
#ifdef CONFIG_PCI_IOV
    if (nv_rs_sriov_is_armed() && nv_rs_sriov_is_target_dev(pdev) && !pdev->is_physfn) {
        dev_warn(&pdev->dev,
                 "sriov_reveal: SR-IOV is uninitialized on this device (is_physfn=0); "
                 "verify hardware support and follow the approved SR-IOV bring-up procedure before enabling VFs\n");
    }
#endif
    error = nv_rs_pci_read32(lease, 0, &info.boot0);
    if (error) goto fail_lease;
    error = nv_rs_pci_read32(lease, 4, &info.boot1);
    if (error) goto fail_lease;
    error = nv_rs_pci_read32(lease, 0xa00, &info.boot42);
    if (error) goto fail_lease;
    if (info.boot0 == U32_MAX || info.boot42 == U32_MAX ||
        (info.boot0 >> 20) == 0xbadU || (info.boot42 >> 20) == 0xbadU) {
        error = -ENODEV; goto fail_lease;
    }
    info.vendor = pdev->vendor; info.device = pdev->device;
    info.subvendor = pdev->subsystem_vendor; info.subdevice = pdev->subsystem_device;
    error = nv_rs_gpu_owner_create(lease, &info, &owner);
    if (error) goto fail_lease;
    if (nv_rs_acpi_power_register(pdev) < 0)
        dev_warn(&pdev->dev, "failed to register ACPI power notifier\n");
    error = nv_rs_gpu_owner_register_open(owner);
    if (error) {
        nv_rs_acpi_power_unregister(pdev);
        nv_rs_gpu_owner_remove(owner);
        return error;
    }
    pci_set_drvdata(pdev, owner);
#ifdef CONFIG_PM_SLEEP
    /* Honor nv_rs_pmops_prepare()'s return value in pci_pm_prepare() so a
     * failed system resume can disable direct_complete while cleanly
     * runtime-suspended GPUs still preserve direct_complete. */
    dev_pm_set_driver_flags(&pdev->dev, DPM_FLAG_SMART_PREPARE);
#endif
    /* RM API inventory (NV_ESC_CARD_INFO, probed ids). Failure only hides the GPU there. */
    error = nv_rs_rmapi_node_gpu_add(pdev, info.boot0);
    if (error < 0)
        dev_warn(&pdev->dev, "not listed on the RM API control node (%d)\n", error);
    else {
        if (nv_rs_pci_get(lease)) {
            if (nv_rs_rmapi_node_gpu_reader(pdev, nv_rs_rmapi_read32, nv_rs_rmapi_release, lease))
                nv_rs_pci_put(lease);
            else
                nv_rs_rmapi_node_gpu_writer(pdev, nv_rs_rmapi_write32);
        }
        nv_rs_rmapi_node_gpu_runtime(pdev, owner);
    }
    nv_rs_gm107_clk_add(pdev, lease, info.boot0);
    if (nv_rs_hwmon_register(pdev) < 0)
        dev_warn(&pdev->dev, "failed to register /sys/class/hwmon sensor node\n");
    dev_info(&pdev->dev,
             nv_rs_runtime_engines()
                 ? "Rust PCI/DMA preparation complete; runtime engines armed for first open\n"
                 : "Rust PCI/DMA preparation complete; runtime_engines=0 (engine initialization and CUDA disabled)\n");
    return 0;
fail_lease:
    nv_rs_pci_mark_removed(lease);
    nv_rs_pci_put(lease);
    return error;
}
#ifdef CONFIG_PCI_IOV
static void nv_rs_sriov_disable_work_fn(struct work_struct *work)
{
    struct nv_rs_sriov_disable_work *dw =
        container_of(to_delayed_work(work), struct nv_rs_sriov_disable_work, dwork);
    struct pci_dev *pdev = dw->pdev;
    bool should_disable;

    /* Acquire device_lock without blocking so we never stall the workqueue or
     * ABBA-deadlock with concurrent PF removal (pci_rescan_remove_lock ->
     * device_lock). If device_lock is busy (e.g., nv_rs_remove() is still
     * unwinding inside device_release_driver() after clearing pdev->driver),
     * requeue this work item and keep dw->node on nv_rs_sriov_disabling_list
     * until we acquire device_lock and decide whether disable is needed.
     * Never hold device_lock across pci_disable_sriov()/sriov_del_vfs(). */
    if (!device_trylock(&pdev->dev)) {
        queue_delayed_work(nv_rs_sriov_wq, &dw->dwork, msecs_to_jiffies(10));
        return;
    }

    should_disable = !pdev->driver && pdev->is_physfn && pci_num_vf(pdev) > 0;
    device_unlock(&pdev->dev);

    if (should_disable) {
        if (pci_vfs_assigned(pdev)) {
            dev_warn(&pdev->dev,
                     "leaving %d assigned SR-IOV VF(s) enabled after PF unbind\n",
                     pci_num_vf(pdev));
        } else {
            pci_disable_sriov(pdev);
        }
    }

    mutex_lock(&nv_rs_sriov_guard_lock);
    list_del(&dw->node);
    mutex_unlock(&nv_rs_sriov_guard_lock);
    wake_up_all(&nv_rs_sriov_drain_wq);

    pci_dev_put(pdev);
    kfree(dw);
}
#endif

static u32 nv_rs_pdev_gpu_id(struct pci_dev *pdev)
{
    if (!pdev || !pdev->bus)
        return 0;
    return (((u32)pci_domain_nr(pdev->bus) & 0xffffu) << 16) |
           ((u32)pdev->bus->number << 8) |
           (u32)PCI_SLOT(pdev->devfn);
}

static void nv_rs_remove(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    if (!owner) return;
#ifdef CONFIG_PCI_IOV
    if (pdev->is_physfn && pci_num_vf(pdev) > 0) {
        if (pci_vfs_assigned(pdev)) {
            dev_warn(&pdev->dev,
                     "removing PF with %d assigned VFs enabled; leaving assigned VFs intact\n",
                     pci_num_vf(pdev));
        } else if (nv_rs_sriov_wq) {
            /* Defer pci_disable_sriov() to nv_rs_sriov_wq while recording pdev on
             * nv_rs_sriov_disabling_list BEFORE returning so rebind cannot race
             * teardown and neither .remove() nor the worker holds device_lock
             * across pci_disable_sriov()/sriov_del_vfs(). */
            struct nv_rs_sriov_disable_work *dw = kzalloc(sizeof(*dw), GFP_KERNEL);
            if (dw) {
                INIT_DELAYED_WORK(&dw->dwork, nv_rs_sriov_disable_work_fn);
                INIT_LIST_HEAD(&dw->node);
                dw->pdev = pci_dev_get(pdev);
                mutex_lock(&nv_rs_sriov_guard_lock);
                list_add_tail(&dw->node, &nv_rs_sriov_disabling_list);
                queue_delayed_work(nv_rs_sriov_wq, &dw->dwork, 0);
                mutex_unlock(&nv_rs_sriov_guard_lock);
            } else {
                dev_warn(&pdev->dev,
                         "failed to queue deferred SR-IOV disable for %d unassigned VFs; disable via sriov_numvfs=0 after rebind\n",
                         pci_num_vf(pdev));
            }
        }
    }
#endif
    nv_rs_open_trace("remove-enter");
    nv_rs_gpu_owner_begin_remove(owner);
    nv_rs_acpi_power_unregister(pdev);
    nv_rs_gm107_clk_remove(pdev);
    nv_rs_hwmon_unregister(pdev);
    /* Block new diagnostic /dev/nvidia-rs-<bdf> opens and join any in-flight
     * diagnostic open before tearing down RMAPI/GA10x state so a diagnostic
     * open in BOOTING cannot publish ACTIVE via LeaveActive after ga10x::end. */
    nv_rs_gpu_owner_unregister_open(owner);
    nv_rs_rmapi_node_gpu_remove(pdev);
    pci_set_drvdata(pdev, NULL);
#ifdef CONFIG_PM
    {
        struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
        /* Wait for any in-flight runtime PM callback to return before canceling
         * deferred runtime-PM error recovery so it cannot be re-scheduled. */
        pm_runtime_barrier(&pdev->dev);
        if (lease) {
            nv_rs_pci_pm_runtime_err_stop(lease);
            nv_rs_pci_put(lease);
        }
    }
#endif
    /* Ensure any runtime worker and any remaining diagnostic GA10x or native
     * GSP-RM session are torn down under nv_rs_rmapi_node_lock BEFORE
     * nv_rs_gpu_owner_remove() retires PCI access. */
    {
        int stop_err = nv_rs_gpu_owner_runtime_stop(owner);
        int clean_err = nv_rs_gpu_pm_suspend_cleanup(nv_rs_pdev_gpu_id(pdev), true);
        if (stop_err)
            dev_warn(&pdev->dev,
                     "runtime worker teardown reported error during remove (%d)\n",
                     stop_err);
        if (clean_err)
            dev_warn(&pdev->dev,
                     "final GSP/GA10x teardown reported error during remove (%d)\n",
                     clean_err);
    }
    nv_rs_gpu_owner_remove(owner);
    nv_rs_open_trace("remove-exit");
}

#ifdef CONFIG_PCI_IOV
static int nv_rs_sriov_configure(struct pci_dev *pdev, int num_vfs)
{
    int error;
    int max_vfs;

    if (num_vfs < 0)
        return -EINVAL;
    if (num_vfs == 0) {
        if (pci_vfs_assigned(pdev)) {
            dev_warn(&pdev->dev, "cannot disable SR-IOV while VFs are assigned\n");
            return -EBUSY;
        }
        pci_disable_sriov(pdev);
        return 0;
    }

    if (!pdev->is_physfn) {
        dev_err(&pdev->dev,
                "SR-IOV is uninitialized on this device (is_physfn=0); "
                "verify hardware support and follow the approved SR-IOV bring-up procedure before enabling VFs\n");
        return -ENODEV;
    }

    max_vfs = nv_rs_sriov_effective_limit(pdev);
    if (max_vfs < 0) {
        dev_err(&pdev->dev,
                "failed to verify SR-IOV capability layout/InitialVFs (%d); refusing to enable VFs\n",
                max_vfs);
        return max_vfs;
    }
    if (max_vfs > 0 && num_vfs > max_vfs) {
        dev_err(&pdev->dev,
                "requested %d VFs exceeds effective SR-IOV limit %d (ARI=%d)\n",
                num_vfs, max_vfs,
                (pdev->bus && pci_ari_enabled(pdev->bus)) ? 1 : 0);
        return -ERANGE;
    }

    error = pci_enable_sriov(pdev, num_vfs);
    if (error)
        return error;
    return pci_num_vf(pdev);
}
#endif

#ifdef CONFIG_PM
static bool nv_rs_pm_runtime_can_retry(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner;
    void *gpu;

    if (!pdev)
        return false;
    if (nv_rs_gpu_pm_quarantine_state(nv_rs_pdev_gpu_id(pdev)) ==
        NV_RS_PM_QUARANTINE_PERMANENT)
        return false;
    owner = pci_get_drvdata(pdev);
    if (!owner)
        return false;
    gpu = nv_rs_gpu_owner_state(owner);
    return nv_rs_gpu_pm_is_runtime_suspended(gpu) ||
           nv_rs_gpu_pm_is_suspended(gpu);
}

static void nv_rs_pm_return_to_d3hot(struct pci_dev *pdev, bool disable_device)
{
    int pm_err;

    pci_clear_master(pdev);
    if (nv_rs_pci_save_state_master_disabled(pdev))
        dev_warn(&pdev->dev, "PM rollback could not save PCI state with Bus Master disabled\n");
    if (disable_device && pci_is_enabled(pdev))
        pci_disable_device(pdev);
    pm_err = pci_set_power_state(pdev, PCI_D3hot);
    if (pm_err || READ_ONCE(pdev->current_state) != PCI_D3hot) {
        dev_warn(&pdev->dev,
                 "PM rollback to D3hot did not complete (err=%d, state=%d); device left with bus mastering disabled\n",
                 pm_err, (int)READ_ONCE(pdev->current_state));
    }
}

static void nv_rs_pm_flush_runtime_err_recovery(struct nv_rs_gpu_owner *owner)
{
    struct nv_rs_pci *lease;

    if (!owner)
        return;
    lease = nv_rs_gpu_owner_pci_get(owner);
    if (!lease)
        return;
    nv_rs_pci_pm_runtime_err_flush(lease);
    nv_rs_pci_put(lease);
}

static void nv_rs_pm_schedule_runtime_err_recovery(struct nv_rs_gpu_owner *owner,
                                                   u32 gpu_id)
{
    struct nv_rs_pci *lease;

    if (!owner ||
        nv_rs_gpu_pm_quarantine_state(gpu_id) == NV_RS_PM_QUARANTINE_PERMANENT)
        return;
    lease = nv_rs_gpu_owner_pci_get(owner);
    if (!lease)
        return;
    nv_rs_pci_pm_runtime_err_schedule(lease, nv_rs_pm_runtime_can_retry);
    nv_rs_pci_put(lease);
}

static void nv_rs_pm_mark_runtime_suspended_for_retry(struct device *dev,
                                                      u32 gpu_id)
{
    int err;

    if (nv_rs_gpu_pm_quarantine_state(gpu_id) == NV_RS_PM_QUARANTINE_PERMANENT)
        return;

    /* System resume runs with runtime PM disabled by the PM core
     * (dpm_prepare / __device_suspend incremented disable_depth). Wrap with
     * pm_runtime_disable()/pm_runtime_enable() so this helper is also safe if
     * invoked outside dpm_resume(). Reconciling to RPM_SUSPENDED ensures a
     * device that was RPM_ACTIVE at system suspend invokes
     * nv_rs_pmops_runtime_resume() on the very next pm_runtime_resume_and_get()
     * with no async window, while preserving RPM_SUSPENDED (and clearing any
     * stale runtime_error) if the device was already runtime-suspended. */
    pm_runtime_disable(dev);
    err = pm_runtime_set_suspended(dev);
    pm_runtime_enable(dev);
    if (err) {
        dev_warn(dev,
                 "failed to reconcile runtime PM state to RPM_SUSPENDED after system resume failure (%d)\n",
                 err);
    }
}

static int nv_rs_pm_enter_d3hot(struct pci_dev *pdev)
{
    pci_power_t state;
    int error;

    pci_clear_master(pdev);
    error = nv_rs_pci_save_state_master_disabled(pdev);
    if (pci_is_enabled(pdev))
        pci_disable_device(pdev);
    if (error)
        return error;
    error = pci_set_power_state(pdev, PCI_D3hot);
    if (error)
        return error;

    state = READ_ONCE(pdev->current_state);
    if (state != PCI_D3hot)
        dev_warn(&pdev->dev,
                 "PM suspend did not reach D3hot (state=%d); device left with bus mastering disabled\n",
                 (int)state);

    /* A device left in D0 is already quiesced. Resume still restores PCI
     * configuration and verifies the device before enabling Bus Master. */
    return state == PCI_D3hot || state == PCI_D0 ? 0 : -EIO;
}

static int nv_rs_pm_suspend_alive(struct pci_dev *pdev,
                                  struct nv_rs_gpu_owner *owner, u32 gpu_id)
{
    struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
    int stop_err, clean_err;

    stop_err = nv_rs_gpu_owner_runtime_stop(owner);
    if (!nv_rs_gpu_owner_gp107_runtime_retired(owner)) {
        /* The signed Pascal runtime did not retire: its firmware and DMA stay
         * owned and the device must not enter D3hot. */
        dev_warn(&pdev->dev, "Pascal runtime did not retire during PM suspend\n");
        nv_rs_pci_put(lease);
        return -EIO;
    }
    clean_err = nv_rs_gpu_pm_suspend_cleanup(gpu_id, false);
    if (stop_err)
        dev_warn(&pdev->dev, "runtime worker teardown reported error during PM suspend (%d)\n",
                 stop_err);
    if (clean_err)
        dev_warn(&pdev->dev, "diagnostic session cleanup reported error during PM suspend (%d)\n",
                 clean_err);

    nv_rs_pci_advance_suspend_dma_gen(lease);
    nv_rs_pci_put(lease);
    return nv_rs_pm_enter_d3hot(pdev);
}

static int nv_rs_pm_suspend_lost(struct pci_dev *pdev,
                                 struct nv_rs_gpu_owner *owner, u32 gpu_id)
{
    struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);

    dev_warn(&pdev->dev, "GPU appears lost during PM suspend; skipping engine teardown\n");
    nv_rs_pci_revoke_bus_master_for_suspend(lease);
    nv_rs_pci_put(lease);
    nv_rs_gpu_pm_mark_suspend_teardown_skipped(gpu_id);
    if (nv_rs_gpu_owner_is_gp107(owner)) {
        /* The signed Pascal runtime: the worker gone and its DMA fence verified,
         * or no suspend (quarantined firmware stays pinned). */
        if (!nv_rs_gpu_owner_stop_lost_runtime(owner))
            return -EIO;
    } else if (!nv_rs_gpu_owner_runtime_stop_bounded(owner, 10000)) {
        dev_warn(&pdev->dev, "runtime worker did not retire during lost-GPU PM suspend\n");
    }
    return nv_rs_pm_enter_d3hot(pdev);
}

static int nv_rs_pm_do_resume(struct device *dev);

/* Faithful 580.178.04 S3/S4 & RTD3 power-management lifecycle matching
 * nvidia/nv.c (nv_pmops_*, nvidia_suspend/resume, nvidia_transition_dynamic_power)
 * and nv-kernel.o_binary (rm_power_management @ 0x6ee4bd0,
 * rm_transition_dynamic_power @ 0x6ee4ee0). */
static int nv_rs_pm_do_suspend(struct device *dev, u32 action)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;
    u32 gpu_id = 0;
    int decision, error;
    bool diagnostic_locked, lost;

    if (!owner)
        return 0;
    nv_rs_pm_flush_runtime_err_recovery(owner);
    gpu = nv_rs_gpu_owner_state(owner);
    decision = nv_rs_gpu_pm_suspend_begin(gpu, action,
                                          nv_rs_gpu_owner_runtime_active(owner), &gpu_id);
    if (decision < 0)
        return -EIO;
    if (decision == 0) {
        if (action == NV_RS_PM_ACTION_STANDBY && nv_rs_pci_save_state_master_disabled(pdev)) {
            nv_rs_pm_do_resume(dev);
            return -EIO;
        }
        return 0;
    }

    diagnostic_locked = nv_rs_gpu_owner_trylock_diagnostic_open(owner);
    if (!diagnostic_locked && nv_rs_gpu_pm_verify_alive(gpu) == 0) {
        nv_rs_gpu_pm_suspend_rollback(gpu);
        return -EBUSY;
    }

    nv_rs_modeset_notify_suspend(gpu_id);
    lost = !diagnostic_locked || nv_rs_gpu_pm_verify_alive(gpu) != 0;
    nv_rs_rmapi_revoke_runtime_userd(gpu_id, lost);
    error = lost ? nv_rs_pm_suspend_lost(pdev, owner, gpu_id)
                 : nv_rs_pm_suspend_alive(pdev, owner, gpu_id);

    if (error)
        nv_rs_pm_do_resume(dev);
    if (diagnostic_locked)
        nv_rs_gpu_owner_unlock_diagnostic_open(owner);
    return error ? -EIO : 0;
}

/* Keep Bus Master disabled through resume's BAR0 and quarantine checks.
 * Restore it through the PCI lease after clearing suspend DMA revocation. */
static int nv_rs_pm_power_on_and_verify(struct device *dev,
                                        struct pci_dev *pdev,
                                        struct nv_rs_gpu_owner *owner,
                                        void *gpu,
                                        u32 gpu_id,
                                        u32 quarantine_state,
                                        bool *out_was_revoked)
{
    struct nv_rs_pci *lease;
    bool was_revoked = false;
    int error;

    if (out_was_revoked)
        *out_was_revoked = false;

    if (quarantine_state == NV_RS_PM_QUARANTINE_BOOT_IN_PROGRESS) {
        nv_rs_pm_return_to_d3hot(pdev, false);
        return -EBUSY;
    }

    pci_set_power_state(pdev, PCI_D0);
    pci_restore_state(pdev);
    error = pci_enable_device_mem(pdev);
    if (error) {
        dev_err(dev, "pci_enable_device_mem failed on PM resume (%d)\n", error);
        nv_rs_pm_return_to_d3hot(pdev, false);
        return -EIO;
    }
    pci_clear_master(pdev);
    error = nv_rs_gpu_pm_verify_alive(gpu);
    if (error) {
        dev_err(dev, "GPU BAR0 PMC_BOOT_0 verification failed on PM resume (%d)\n", error);
        nv_rs_pm_return_to_d3hot(pdev, true);
        return -EIO;
    }
    if (nv_rs_gpu_pm_quarantine_state(gpu_id) != NV_RS_PM_QUARANTINE_NONE) {
        dev_err(dev,
                "PM resume quarantine verification failed (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                gpu_id);
        nv_rs_pm_return_to_d3hot(pdev, true);
        return -EIO;
    }
    lease = nv_rs_gpu_owner_pci_get(owner);
    if (!lease) {
        dev_err(dev,
                "PCI lease unavailable on PM resume (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                gpu_id);
        nv_rs_pm_return_to_d3hot(pdev, true);
        return -EIO;
    }
    if (nv_rs_pci_is_suspend_dma_revoked(lease)) {
        if (!nv_rs_gpu_owner_runtime_stop_bounded(owner, 0) ||
            nv_rs_gpu_pm_quarantine_state(gpu_id) != NV_RS_PM_QUARANTINE_NONE) {
            nv_rs_pci_put(lease);
            dev_err(dev,
                    "PM resume cannot clear suspend DMA revocation (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                    gpu_id);
            nv_rs_pm_return_to_d3hot(pdev, true);
            return -EIO;
        }
    }
    was_revoked = nv_rs_pci_clear_suspend_dma_revoked(lease);
    error = nv_rs_pci_bus_master(lease, true);
    if (error) {
        if (was_revoked)
            nv_rs_pci_revoke_bus_master_for_suspend(lease);
        nv_rs_pci_put(lease);
        dev_err(dev,
                "PM resume Bus Master restore via PCI lease failed (gpu_id=0x%08x, err=%d); leaving device in D3hot with bus mastering disabled\n",
                gpu_id, error);
        nv_rs_pm_return_to_d3hot(pdev, true);
        return -EIO;
    }
    nv_rs_pci_put(lease);
    if (out_was_revoked)
        *out_was_revoked = was_revoked;
    return 0;
}

static int nv_rs_pm_do_resume(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;
    u32 flags = 0;
    u32 gpu_id = 0;
    u32 quarantine_state;
    bool was_revoked = false;
    int decision, error;

    if (!owner)
        return 0;
    if (nv_rs_gpu_owner_runtime_lost(owner))
        return -EIO;
    nv_rs_pm_flush_runtime_err_recovery(owner);
    gpu = nv_rs_gpu_owner_state(owner);
    decision = nv_rs_gpu_pm_resume_begin(gpu, &flags, &gpu_id);
    if (decision < 0)
        return -EIO;
    if (decision == 0)
        return 0;

    quarantine_state = nv_rs_gpu_pm_quarantine_state(gpu_id);
    if (quarantine_state == NV_RS_PM_QUARANTINE_PERMANENT) {
        nv_rs_gpu_pm_retry_retained_cleanup(gpu_id);
        nv_rs_pm_return_to_d3hot(pdev, false);
        nv_rs_gpu_pm_resume_fail(gpu);
        dev_err(dev,
                "refusing PM resume for permanently DMA-quarantined GSP session (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                gpu_id);
        return -EIO;
    }
    {
        struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
        bool suspend_revoked = lease && nv_rs_pci_is_suspend_dma_revoked(lease);
        if (lease)
            nv_rs_pci_put(lease);
        if (suspend_revoked) {
            /* Never re-enable Bus Master or clear lost-device state while a
             * pre-suspend runtime worker that missed the suspend stop deadline
             * has not yet retired and been joined. */
            if (!nv_rs_gpu_owner_runtime_stop_bounded(owner, 0)) {
                dev_warn(dev,
                         "pre-suspend runtime worker still active on PM resume (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                         gpu_id);
                nv_rs_pm_return_to_d3hot(pdev, false);
                nv_rs_gpu_pm_resume_fail(gpu);
                nv_rs_pm_mark_runtime_suspended_for_retry(dev, gpu_id);
                return -EIO;
            }
            quarantine_state = nv_rs_gpu_pm_quarantine_state(gpu_id);
            if (quarantine_state == NV_RS_PM_QUARANTINE_PERMANENT) {
                nv_rs_gpu_pm_retry_retained_cleanup(gpu_id);
                nv_rs_pm_return_to_d3hot(pdev, false);
                nv_rs_gpu_pm_resume_fail(gpu);
                dev_err(dev,
                        "refusing PM resume for permanently DMA-quarantined GSP session (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                        gpu_id);
                return -EIO;
            }
        }
    }

    error = nv_rs_pm_power_on_and_verify(dev, pdev, owner, gpu, gpu_id,
                                         quarantine_state, &was_revoked);
    if (error) {
        /* Preserve suspended / pending-resume state (never clear PM flags) and
         * reconcile Linux runtime PM to RPM_SUSPENDED (when retryable) so either
         * a subsequent system resume or the very next runtime PM wakeup retries
         * power-on instead of returning AlreadyRunning / Noop while in D3hot. */
        nv_rs_gpu_pm_resume_fail(gpu);
        nv_rs_pm_mark_runtime_suspended_for_retry(dev, gpu_id);
        return -EIO;
    }

    nv_rs_rmapi_runtime_userd_ready(gpu_id, true);
    if ((flags & NV_RS_PM_RESUME_RESTART_RUNTIME) && nv_rs_runtime_engines()) {
        struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
        if (lease)
            nv_rs_pci_pm_resume_enter(lease);
        error = nv_rs_gpu_owner_runtime_start(owner);
        if (error && was_revoked && lease)
            nv_rs_pci_revoke_bus_master_for_suspend(lease);
        if (lease) {
            nv_rs_pci_pm_resume_leave(lease);
            nv_rs_pci_put(lease);
        }
        if (error) {
            dev_err(dev, "runtime engine bring-up failed on PM resume (%d)\n", error);
            nv_rs_pm_return_to_d3hot(pdev, true);
            nv_rs_gpu_pm_resume_fail(gpu);
            nv_rs_pm_mark_runtime_suspended_for_retry(dev, gpu_id);
            return -EIO;
        }
    }

    if (was_revoked)
        nv_rs_rmapi_engine_events_later();
    nv_rs_gpu_pm_resume_finish(gpu);
    /* Hardware is back in D0 and PmState is active; reconcile Linux runtime PM
     * to RPM_ACTIVE so a subsequent suspend does not direct_complete-skip a
     * running GPU if an earlier failed resume had marked it RPM_SUSPENDED. */
    pm_runtime_disable(dev);
    (void)pm_runtime_set_active(dev);
    pm_runtime_enable(dev);
    /* Notify modeset after GPU and runtime engines are restored (nv.c:4590). */
    nv_rs_modeset_notify_resume(gpu_id);
    return 0;
}

#ifdef CONFIG_PM_SLEEP
static int nv_rs_pmops_prepare(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;

    if (!owner)
        return 1;
    gpu = nv_rs_gpu_owner_state(owner);
    /* With DPM_FLAG_SMART_PREPARE set at probe, returning 0 forces
     * pci_pm_prepare() to disable direct_complete so a GPU whose prior system
     * resume failed (and was marked RPM_SUSPENDED for runtime retry) still
     * executes suspend/resume callbacks on the next suspend-to-idle cycle.
     * Returning 1 lets pci_pm_prepare() fall through to pci_dev_keep_suspended()
     * so cleanly runtime-suspended GPUs preserve direct_complete. */
    if (nv_rs_gpu_pm_has_resume_failed(gpu) || nv_rs_gpu_pm_is_suspended(gpu))
        return 0;
    return 1;
}
#endif

static int nv_rs_pmops_suspend(struct device *dev)
{
    return nv_rs_pm_do_suspend(dev, NV_RS_PM_ACTION_STANDBY);
}

static int nv_rs_pmops_resume(struct device *dev)
{
    return nv_rs_pm_do_resume(dev) ? -EIO : 0;
}

static int nv_rs_pmops_freeze(struct device *dev)
{
    return nv_rs_pm_do_suspend(dev, NV_RS_PM_ACTION_HIBERNATE);
}

static int nv_rs_pmops_thaw(struct device *dev)
{
    (void)dev;
    return 0;
}

static int nv_rs_pmops_poweroff(struct device *dev)
{
    (void)dev;
    return 0;
}

static int nv_rs_pmops_restore(struct device *dev)
{
    return nv_rs_pm_do_resume(dev) ? -EIO : 0;
}

static int nv_rs_pmops_runtime_resume(struct device *dev);

static int nv_rs_pmops_runtime_suspend(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;
    u32 gpu_id;
    int decision, error = 0;

    if (!owner)
        return 0;
    if (!nv_rs_gpu_owner_trylock_diagnostic_open(owner))
        return -EBUSY;

    gpu = nv_rs_gpu_owner_state(owner);
    gpu_id = nv_rs_pdev_gpu_id(pdev);
    decision = nv_rs_gpu_pm_runtime_suspend(gpu, nv_rs_gpu_owner_runtime_active(owner));
    if (decision == 1) {
        if (nv_rs_gpu_pm_verify_alive(gpu)) {
            nv_rs_rmapi_revoke_runtime_userd(gpu_id, true);
            error = nv_rs_pm_suspend_lost(pdev, owner, gpu_id);
        } else {
            error = nv_rs_pm_suspend_alive(pdev, owner, gpu_id);
        }
        if (error)
            error = nv_rs_pmops_runtime_resume(dev) ? -EIO : -EBUSY;
    } else if (decision < 0) {
        error = decision == -EAGAIN ? -EAGAIN : -EIO;
    }
    nv_rs_gpu_owner_unlock_diagnostic_open(owner);
    return error;
}

static int nv_rs_pmops_runtime_resume(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;
    u32 flags = 0;
    u32 gpu_id;
    u32 quarantine_state;
    int decision, error;

    if (!owner)
        return 0;
    if (nv_rs_gpu_owner_runtime_lost(owner))
        return -EIO;
    gpu_id = nv_rs_pdev_gpu_id(pdev);
    quarantine_state = nv_rs_gpu_pm_quarantine_state(gpu_id);
    if (quarantine_state == NV_RS_PM_QUARANTINE_PERMANENT) {
        nv_rs_gpu_pm_retry_retained_cleanup(gpu_id);
        nv_rs_pm_return_to_d3hot(pdev, false);
        dev_err(dev,
                "refusing runtime PM resume for permanently DMA-quarantined GSP session (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                gpu_id);
        return -EIO;
    }
    {
        struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
        bool suspend_revoked = lease && nv_rs_pci_is_suspend_dma_revoked(lease);
        if (lease)
            nv_rs_pci_put(lease);
        if (suspend_revoked) {
            if (!nv_rs_gpu_owner_runtime_stop_bounded(owner, 0)) {
                dev_warn(dev,
                         "pre-suspend runtime worker still active on runtime PM resume (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                         gpu_id);
                nv_rs_pm_return_to_d3hot(pdev, false);
                nv_rs_pm_schedule_runtime_err_recovery(owner, gpu_id);
                return -EIO;
            }
            quarantine_state = nv_rs_gpu_pm_quarantine_state(gpu_id);
            if (quarantine_state == NV_RS_PM_QUARANTINE_PERMANENT) {
                nv_rs_gpu_pm_retry_retained_cleanup(gpu_id);
                nv_rs_pm_return_to_d3hot(pdev, false);
                dev_err(dev,
                        "refusing runtime PM resume for permanently DMA-quarantined GSP session (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                        gpu_id);
                return -EIO;
            }
        }
    }
    gpu = nv_rs_gpu_owner_state(owner);
    decision = nv_rs_gpu_pm_runtime_resume_begin(gpu, &flags);
    if (decision < 0)
        return -EIO;
    if (decision == 1) {
        bool was_revoked = false;
        error = nv_rs_pm_power_on_and_verify(dev, pdev, owner, gpu, gpu_id,
                                             quarantine_state, &was_revoked);
        if (error) {
            /* Keep runtime-suspended state and restart_runtime intent intact when
             * power-on, retained-DMA recovery, BAR0 liveness, or lease verification
             * fails (device is back in D3hot with bus mastering disabled) and schedule
             * post-callback PM runtime error recovery so a later runtime resume invokes
             * this callback again. */
            nv_rs_pm_schedule_runtime_err_recovery(owner, gpu_id);
            return -EIO;
        }
        if (was_revoked || (flags & NV_RS_PM_RESUME_FROM_SYSTEM))
            nv_rs_rmapi_runtime_userd_ready(gpu_id, true);
        if ((flags & NV_RS_PM_RESUME_RESTART_RUNTIME) && nv_rs_runtime_engines()) {
            struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
            if (lease)
                nv_rs_pci_pm_resume_enter(lease);
            error = nv_rs_gpu_owner_runtime_start(owner);
            if (error && was_revoked && lease)
                nv_rs_pci_revoke_bus_master_for_suspend(lease);
            if (lease) {
                nv_rs_pci_pm_resume_leave(lease);
                nv_rs_pci_put(lease);
            }
            if (error) {
                dev_err(dev, "runtime engine bring-up failed on runtime PM resume (%d)\n",
                        error);
                nv_rs_pm_return_to_d3hot(pdev, true);
                nv_rs_pm_schedule_runtime_err_recovery(owner, gpu_id);
                return -EIO;
            }
        }
        if (was_revoked)
            nv_rs_rmapi_engine_events_later();
        nv_rs_gpu_pm_runtime_resume_finish(gpu);
        if (flags & NV_RS_PM_RESUME_FROM_SYSTEM)
            nv_rs_modeset_notify_resume(gpu_id);
    }
    return 0;
}

static const struct dev_pm_ops nv_rs_pm_ops = {
#ifdef CONFIG_PM_SLEEP
    .prepare         = nv_rs_pmops_prepare,
#endif
    .suspend         = nv_rs_pmops_suspend,
    .resume          = nv_rs_pmops_resume,
    .freeze          = nv_rs_pmops_freeze,
    .thaw            = nv_rs_pmops_thaw,
    .poweroff        = nv_rs_pmops_poweroff,
    .restore         = nv_rs_pmops_restore,
    .runtime_suspend = nv_rs_pmops_runtime_suspend,
    .runtime_resume  = nv_rs_pmops_runtime_resume,
};
#endif /* CONFIG_PM */

/* Match stock 580.178.04 nv_pci_shutdown (nvidia/nv-pci.c:786-816): keep Bus
 * Master enabled while the bounded runtime-worker stop cleanly unloads any
 * active GSP session (which requires DMA for the unload RPC), then clear Bus
 * Master Enable once the stop completes or its deadline expires. */
static void nv_rs_shutdown(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    if (owner)
        (void)nv_rs_gpu_owner_runtime_stop_bounded(owner, 10000);
    pci_clear_master(pdev);
    udelay(1);
}

static pci_ers_result_t nv_rs_aer_error_detected(struct pci_dev *pdev,
                                                 pci_channel_state_t state)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    bool worker_stopped = true;
    dev_err(&pdev->dev, "nvidia_rs: PCIe AER error detected (state=%d)\n", state);
    if (nv_rs_gpu_owner_is_gp107(owner) && state != pci_channel_io_normal) {
        bool permanent = state == pci_channel_io_perm_failure;

        /* Join the software worker without touching frozen BARs or config space. */
        nv_rs_gpu_owner_set_aer_recovering(owner, true);
        worker_stopped = nv_rs_gpu_owner_stop_frozen_runtime(owner, permanent);
        return worker_stopped && !permanent ? PCI_ERS_RESULT_NEED_RESET
                                            : PCI_ERS_RESULT_DISCONNECT;
    }
    /* Contain DMA immediately before waiting on the runtime worker, bound the
     * wait so PCIe AER receives the recovery decision promptly, and reassert
     * Bus Master clear afterward in case an in-flight bring-up re-enabled it. */
    pci_clear_master(pdev);
    if (owner) {
        nv_rs_gpu_owner_set_aer_recovering(owner, true);
        if (nv_rs_gpu_owner_trylock_diagnostic_open(owner)) {
            nv_rs_gpu_owner_unlock_diagnostic_open(owner);
        } else {
            struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);

            nv_rs_pci_revoke_bus_master_for_suspend(lease);
            nv_rs_pci_put(lease);
            nv_rs_gpu_pm_mark_suspend_teardown_skipped(nv_rs_pdev_gpu_id(pdev));
        }
        worker_stopped = nv_rs_gpu_owner_runtime_stop_bounded(owner, 10000);
    }
    pci_clear_master(pdev);
    if (!nv_rs_gpu_owner_gp107_runtime_retired(owner) || state == pci_channel_io_perm_failure)
        return PCI_ERS_RESULT_DISCONNECT;
    /* Refuse slot reset if the runtime worker did not retire before the
     * deadline so the PCI core never resets the device while the worker can
     * still issue MMIO or re-enable Bus Master. */
    if (!worker_stopped) {
        dev_err(&pdev->dev,
                "nvidia_rs: runtime worker did not retire during AER; disconnecting device\n");
        return PCI_ERS_RESULT_DISCONNECT;
    }
    return PCI_ERS_RESULT_NEED_RESET;
}

static DECLARE_WAIT_QUEUE_HEAD(nv_rs_aer_boot_wait);

void nv_rs_pci_notify_boot_ended(void)
{
    wake_up_all(&nv_rs_aer_boot_wait);
}

static pci_ers_result_t nv_rs_aer_slot_reset(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    u32 gpu_id = nv_rs_pdev_gpu_id(pdev);
    u32 quarantine_state;

    if (nv_rs_gpu_owner_runtime_lost(owner) ||
        !nv_rs_gpu_owner_gp107_runtime_retired(owner)) {
        /* A link or slot reset does not prove that the quarantined PMU
         * and channel state has been reset. Keep its backing pinned. */
        nv_rs_gpu_owner_stop_frozen_runtime(owner, true);
        pci_clear_master(pdev);
        return PCI_ERS_RESULT_DISCONNECT;
    }
    /* An admitted diagnostic open can still be on its way to reserving a boot slot. */
    if (!owner || !nv_rs_gpu_owner_wait_diagnostic_open(owner, 10000)) {
        pci_clear_master(pdev);
        dev_err(&pdev->dev, "nvidia_rs: diagnostic open did not retire during AER slot_reset; disconnecting device\n");
        return PCI_ERS_RESULT_DISCONNECT;
    }
    quarantine_state = nv_rs_gpu_pm_quarantine_state(gpu_id);
    if (quarantine_state == NV_RS_PM_QUARANTINE_BOOT_IN_PROGRESS) {
        pci_clear_master(pdev);
        if (!wait_event_timeout(nv_rs_aer_boot_wait,
                                (quarantine_state = nv_rs_gpu_pm_quarantine_state(gpu_id)) !=
                                    NV_RS_PM_QUARANTINE_BOOT_IN_PROGRESS,
                                msecs_to_jiffies(10000))) {
            dev_err(&pdev->dev,
                    "nvidia_rs: GA10x boot did not retire during AER slot_reset (gpu_id=0x%08x); disconnecting device\n",
                    gpu_id);
            return PCI_ERS_RESULT_DISCONNECT;
        }
    }

    if (quarantine_state == NV_RS_PM_QUARANTINE_PERMANENT) {
        u16 cmd;

        pci_clear_master(pdev);
        if (pci_read_config_word(pdev, PCI_COMMAND, &cmd) ||
            cmd == U16_MAX || (cmd & PCI_COMMAND_MASTER)) {
            dev_err(&pdev->dev,
                    "nvidia_rs: could not confirm Bus Master disabled on AER slot_reset; disconnecting device\n");
            return PCI_ERS_RESULT_DISCONNECT;
        }
        nv_rs_gpu_pm_retry_retained_cleanup(gpu_id);
        dev_err(&pdev->dev,
                "nvidia_rs: refusing AER slot_reset for permanently DMA-quarantined GSP session (gpu_id=0x%08x); disconnecting device\n",
                gpu_id);
        return PCI_ERS_RESULT_DISCONNECT;
    }

    if (pci_enable_device_mem(pdev)) {
        pci_clear_master(pdev);
        return PCI_ERS_RESULT_DISCONNECT;
    }

    pci_clear_master(pdev);

    quarantine_state = nv_rs_gpu_pm_quarantine_state(gpu_id);
    if (quarantine_state != NV_RS_PM_QUARANTINE_NONE) {
        pci_disable_device(pdev);
        dev_err(&pdev->dev,
                "nvidia_rs: AER slot_reset found DMA quarantine (gpu_id=0x%08x, state=%u); disconnecting device\n",
                gpu_id, quarantine_state);
        return PCI_ERS_RESULT_DISCONNECT;
    }

    {
        void *gpu = nv_rs_gpu_owner_state(owner);
        struct nv_rs_pci *lease;

        if (nv_rs_gpu_pm_verify_alive(gpu) != 0) {
            pci_clear_master(pdev);
            if (pci_is_enabled(pdev))
                pci_disable_device(pdev);
            dev_err(&pdev->dev,
                    "nvidia_rs: GPU BAR0 PMC_BOOT_0 verification failed on AER slot_reset (gpu_id=0x%08x); preserving DMA revocation and disconnecting device\n",
                    gpu_id);
            return PCI_ERS_RESULT_DISCONNECT;
        }

        lease = nv_rs_gpu_owner_pci_get(owner);
        if (!lease) {
            pci_clear_master(pdev);
            if (pci_is_enabled(pdev))
                pci_disable_device(pdev);
            dev_err(&pdev->dev,
                    "nvidia_rs: PCI lease unavailable on AER slot_reset (gpu_id=0x%08x); keeping bus mastering disabled and disconnecting device\n",
                    gpu_id);
            return PCI_ERS_RESULT_DISCONNECT;
        }
        {
            bool was_revoked = false;
            int bm_err;

            if (nv_rs_pci_is_suspend_dma_revoked(lease)) {
                if (!nv_rs_gpu_owner_runtime_stop_bounded(owner, 0) ||
                    nv_rs_gpu_pm_quarantine_state(gpu_id) != NV_RS_PM_QUARANTINE_NONE) {
                    nv_rs_pci_put(lease);
                    pci_clear_master(pdev);
                    if (pci_is_enabled(pdev))
                        pci_disable_device(pdev);
                    dev_err(&pdev->dev,
                            "nvidia_rs: AER slot_reset cannot clear suspend DMA revocation (gpu_id=0x%08x); keeping bus mastering disabled and disconnecting device\n",
                            gpu_id);
                    return PCI_ERS_RESULT_DISCONNECT;
                }
                was_revoked = nv_rs_pci_clear_suspend_dma_revoked(lease);
            }
            bm_err = nv_rs_pci_bus_master(lease, true);
            if (bm_err) {
                if (was_revoked)
                    nv_rs_pci_revoke_bus_master_for_suspend(lease);
                nv_rs_pci_put(lease);
                pci_clear_master(pdev);
                if (pci_is_enabled(pdev))
                    pci_disable_device(pdev);
                dev_err(&pdev->dev,
                        "nvidia_rs: AER slot_reset Bus Master restore via PCI lease failed (gpu_id=0x%08x, err=%d); disconnecting device\n",
                        gpu_id, bm_err);
                return PCI_ERS_RESULT_DISCONNECT;
            }
            nv_rs_pci_put(lease);
            if (was_revoked)
                nv_rs_rmapi_engine_events_later();
        }
    }

    return PCI_ERS_RESULT_RECOVERED;
}

static void nv_rs_aer_resume(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    if (owner) {
        /* Reclaim any runtime worker whose stop timed out during error_detected
         * and retired while the PCIe slot was being reset. */
        (void)nv_rs_gpu_owner_runtime_stop_bounded(owner, 10000);
        nv_rs_gpu_owner_set_aer_recovering(owner, false);
    }
    dev_info(&pdev->dev, "nvidia_rs: PCIe AER resume complete\n");
}

static const struct pci_error_handlers nv_rs_err_handlers = {
    .error_detected = nv_rs_aer_error_detected,
    .slot_reset     = nv_rs_aer_slot_reset,
    .resume         = nv_rs_aer_resume,
};

static const struct pci_device_id nv_rs_ids[] = {
    { .vendor = 0x10de, .device = PCI_ANY_ID, .subvendor = PCI_ANY_ID,
      .subdevice = PCI_ANY_ID, .class = PCI_BASE_CLASS_DISPLAY << 16,
      .class_mask = 0xff0000 },
    {0}
};
static ssize_t prepare_remove_store(struct device *dev,
                                    struct device_attribute *attr,
                                    const char *buf, size_t count)
{
    int status;

    if (!sysfs_streq(buf, "1"))
        return -EINVAL;
    status = nv_rs_gpu_owner_prepare_remove(dev_get_drvdata(dev));
    if (status)
        return status;
    return count;
}
static DEVICE_ATTR_WO(prepare_remove);

static struct attribute *nv_rs_attrs[] = {
    &dev_attr_prepare_remove.attr,
    NULL,
};

static umode_t nv_rs_attrs_visible(struct kobject *kobj, struct attribute *attr, int index)
{
    struct device *dev = kobj_to_dev(kobj);

    return nv_rs_gpu_owner_is_gp107(dev_get_drvdata(dev)) ? attr->mode : 0;
}

static const struct attribute_group nv_rs_attr_group = {
    .attrs = nv_rs_attrs,
    .is_visible = nv_rs_attrs_visible,
};

static const struct attribute_group *nv_rs_dev_groups[] = {
    &nv_rs_attr_group,
    NULL,
};

/* No MODULE_DEVICE_TABLE: do not autoload/compete for devices by product list. */
static struct pci_driver nv_rs_driver = {
    .name = "nvidia_rs", .id_table = nv_rs_ids,
    .probe = nv_rs_probe, .remove = nv_rs_remove,
#ifdef CONFIG_PCI_IOV
    .sriov_configure = nv_rs_sriov_configure,
#endif
    .shutdown = nv_rs_shutdown,
    .err_handler = &nv_rs_err_handlers,
    .dev_groups = nv_rs_dev_groups,
#ifdef CONFIG_PM
    .driver.pm = &nv_rs_pm_ops,
#endif
};
int nv_rs_pci_driver_register(void)
{
    int error;
#ifdef CONFIG_PCI_IOV
    nv_rs_sriov_wq = alloc_ordered_workqueue("nv_rs_sriov", 0);
    if (!nv_rs_sriov_wq)
        return -ENOMEM;
#endif
    error = nv_rs_gpu_owner_queue_init();
    if (error) {
#ifdef CONFIG_PCI_IOV
        nv_rs_sriov_drain_and_destroy_wq();
#endif
        return error;
    }
    nv_rs_acpi_power_init();
    error = pci_register_driver(&nv_rs_driver);
    if (error) {
        nv_rs_acpi_power_exit();
#ifdef CONFIG_PCI_IOV
        nv_rs_sriov_drain_and_destroy_wq();
#endif
        nv_rs_gpu_owner_queue_destroy();
        return error;
    }
    error = nv_rs_platform_driver_register();
    if (error) {
        pci_unregister_driver(&nv_rs_driver);
        nv_rs_acpi_power_exit();
#ifdef CONFIG_PCI_IOV
        nv_rs_sriov_drain_and_destroy_wq();
#endif
        nv_rs_gpu_owner_queue_destroy();
    }
    return error;
}
void nv_rs_pci_driver_unregister(void)
{
    nv_rs_platform_driver_unregister();
    pci_unregister_driver(&nv_rs_driver);
    nv_rs_acpi_power_exit();
#ifdef CONFIG_PCI_IOV
    nv_rs_sriov_drain_and_destroy_wq();
#endif
    /* External GPU leases and active/unrestored GV100 P0/VOLT recovery slots
     * pin THIS_MODULE so rmmod returns -EBUSY until the same die rebinds with
     * verified restoration or completes a verified cold reset (a permanently
     * removed die keeps the pin until host reboot). Base-only removal may still
     * queue cleanup during exit; the owner queue waits for every pending
     * timer/worker owner. */
    nv_rs_gpu_owner_queue_destroy();
}
