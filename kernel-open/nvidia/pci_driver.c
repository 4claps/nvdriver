// SPDX-License-Identifier: MIT
/* Opt-in ownership path. A bound PCI device is not a CUDA-ready GPU. */
#include <linux/pci.h>
#include <linux/delay.h>
#include <linux/kthread.h>
#include <linux/pm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/slab.h>
#include <linux/string.h>
#include "pci_adapter.h"
#include "pci_driver.h"
#include "gpu_owner.h"
#include "rmapi_node.h"
#include "hwmon_adapter.h"
extern bool nv_rs_pci_admitted(u8 class, u32 subclass, u16 vendor, u16 device,
                               u16 subvendor, u16 subdevice);
extern int nv_rs_gpu_pm_suspend_begin(void *storage, u32 action,
                                      bool runtime_was_active, u32 *out_gpu_id);
extern void nv_rs_gpu_pm_suspend_rollback(void *storage);
extern int nv_rs_gpu_pm_resume_begin(void *storage, u32 *out_flags,
                                     u32 *out_gpu_id);
extern void nv_rs_gpu_pm_resume_finish(void *storage);
extern int nv_rs_gpu_pm_runtime_suspend(void *storage, bool runtime_was_active);
extern int nv_rs_gpu_pm_runtime_resume(void *storage, u32 *out_flags);
extern int nv_rs_gpu_pm_verify_alive(void *storage);
extern void nv_rs_modeset_notify_suspend(u32 gpu_id);
extern void nv_rs_modeset_notify_resume(u32 gpu_id);

#define NV_RS_PM_ACTION_HIBERNATE 0u
#define NV_RS_PM_ACTION_STANDBY   1u
#define NV_RS_PM_RESUME_RESTART_RUNTIME (1u << 1)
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
static void nv_rs_rmapi_release(void *cookie)
{
    nv_rs_pci_put(cookie);
}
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
    error = nv_rs_pci_read32(lease, 0, &info.boot0);
    if (error) goto fail_lease;
    error = nv_rs_pci_read32(lease, 4, &info.boot1);
    if (error) goto fail_lease;
    error = nv_rs_pci_read32(lease, 0xa00, &info.boot42);
    if (error) goto fail_lease;
    if ((info.boot0 & info.boot42) == U32_MAX) {
        error = -ENODEV; goto fail_lease;
    }
    info.vendor = pdev->vendor; info.device = pdev->device;
    info.subvendor = pdev->subsystem_vendor; info.subdevice = pdev->subsystem_device;
    error = nv_rs_gpu_owner_create(lease, &info, &owner);
    if (error) goto fail_lease;
    error = nv_rs_gpu_owner_register_open(owner);
    if (error) {
        nv_rs_gpu_owner_remove(owner);
        return error;
    }
    pci_set_drvdata(pdev, owner);
    /* RM API inventory (NV_ESC_CARD_INFO, probed ids). Failure only hides the GPU there. */
    error = nv_rs_rmapi_node_gpu_add(pdev, info.boot0);
    if (error < 0)
        dev_warn(&pdev->dev, "not listed on the RM API control node (%d)\n", error);
    else {
        if (nv_rs_pci_get(lease) &&
            nv_rs_rmapi_node_gpu_reader(pdev, nv_rs_rmapi_read32, nv_rs_rmapi_release, lease))
            nv_rs_pci_put(lease);
        nv_rs_rmapi_node_gpu_runtime(pdev, owner);
    }
    nv_rs_gm107_clk_add(pdev, lease, info.boot0);
    if (nv_rs_hwmon_register(pdev) < 0)
        dev_warn(&pdev->dev, "failed to register /sys/class/hwmon sensor node\n");
    dev_info(&pdev->dev, "Rust PCI/DMA preparation complete; engine initialization and CUDA unavailable\n");
    return 0;
fail_lease:
    nv_rs_pci_mark_removed(lease);
    nv_rs_pci_put(lease);
    return error;
}
static void nv_rs_remove(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    if (!owner) return;
    /* No engines/IRQs are active during current preparation. Future runtime
     * must quiesce them before this final driver-reference handoff. */
    nv_rs_gm107_clk_remove(pdev);
    nv_rs_hwmon_unregister(pdev);
    nv_rs_rmapi_node_gpu_remove(pdev);
    pci_set_drvdata(pdev, NULL);
    nv_rs_gpu_owner_remove(owner);
}

#ifdef CONFIG_PM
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
    int decision;

    if (!owner)
        return 0;
    gpu = nv_rs_gpu_owner_state(owner);
    decision = nv_rs_gpu_pm_suspend_begin(gpu, action,
                                          nv_rs_runtime_engines(), &gpu_id);
    if (decision < 0)
        return -EIO;
    if (decision == 0) {
        if (action == NV_RS_PM_ACTION_STANDBY)
            pci_save_state(pdev);
        return 0;
    }

    /* Notify modeset first (nv.c:4527), then quiesce runtime engines/channels. */
    nv_rs_modeset_notify_suspend(gpu_id);
    if (nv_rs_gpu_pm_verify_alive(gpu) == 0)
        nv_rs_gpu_owner_runtime_stop(owner);
    else
        dev_warn(dev, "GPU appears lost during PM suspend; skipping engine teardown\n");

    pci_save_state(pdev);
    pci_disable_device(pdev);
    pci_set_power_state(pdev, PCI_D3hot);
    return 0;
}

static int nv_rs_pm_do_resume(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;
    u32 flags = 0;
    u32 gpu_id = 0;
    int decision, error;

    if (!owner)
        return 0;
    gpu = nv_rs_gpu_owner_state(owner);
    decision = nv_rs_gpu_pm_resume_begin(gpu, &flags, &gpu_id);
    if (decision < 0)
        return -EIO;
    if (decision == 0)
        return 0;

    pci_set_power_state(pdev, PCI_D0);
    pci_restore_state(pdev);
    error = pci_enable_device_mem(pdev);
    if (error) {
        dev_err(dev, "pci_enable_device_mem failed on PM resume (%d)\n", error);
        return -EIO;
    }
    pci_set_master(pdev);

    error = nv_rs_gpu_pm_verify_alive(gpu);
    if (error) {
        dev_err(dev, "GPU BAR0 PMC_BOOT_0 verification failed on PM resume (%d)\n", error);
        return -EIO;
    }
    if ((flags & NV_RS_PM_RESUME_RESTART_RUNTIME) && nv_rs_runtime_engines()) {
        error = nv_rs_gpu_owner_runtime_start(owner);
        if (error) {
            dev_err(dev, "runtime engine bring-up failed on PM resume (%d)\n", error);
            return -EIO;
        }
    }

    nv_rs_gpu_pm_resume_finish(gpu);
    /* Notify modeset after GPU and runtime engines are restored (nv.c:4590). */
    nv_rs_modeset_notify_resume(gpu_id);
    return 0;
}

static int nv_rs_pmops_suspend(struct device *dev)
{
    int error = nv_rs_pm_do_suspend(dev, NV_RS_PM_ACTION_STANDBY);
    if (error) {
        struct nv_rs_gpu_owner *owner = pci_get_drvdata(to_pci_dev(dev));
        if (owner)
            nv_rs_gpu_pm_suspend_rollback(nv_rs_gpu_owner_state(owner));
        nv_rs_pm_do_resume(dev);
    }
    return error ? -EIO : 0;
}

static int nv_rs_pmops_resume(struct device *dev)
{
    return nv_rs_pm_do_resume(dev) ? -EIO : 0;
}

static int nv_rs_pmops_freeze(struct device *dev)
{
    int error = nv_rs_pm_do_suspend(dev, NV_RS_PM_ACTION_HIBERNATE);
    if (error) {
        struct nv_rs_gpu_owner *owner = pci_get_drvdata(to_pci_dev(dev));
        if (owner)
            nv_rs_gpu_pm_suspend_rollback(nv_rs_gpu_owner_state(owner));
        nv_rs_pm_do_resume(dev);
    }
    return error ? -EIO : 0;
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

static int nv_rs_pmops_runtime_suspend(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    int decision;

    if (!owner)
        return 0;
    decision = nv_rs_gpu_pm_runtime_suspend(nv_rs_gpu_owner_state(owner),
                                            nv_rs_runtime_engines());
    if (decision == -EAGAIN)
        return -EAGAIN;
    if (decision < 0)
        return -EIO;
    if (decision == 1) {
        nv_rs_gpu_owner_runtime_stop(owner);
        pci_save_state(pdev);
        pci_disable_device(pdev);
        pci_set_power_state(pdev, PCI_D3hot);
    }
    return 0;
}

static int nv_rs_pmops_runtime_resume(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;
    u32 flags = 0;
    int decision, error;

    if (!owner)
        return 0;
    gpu = nv_rs_gpu_owner_state(owner);
    decision = nv_rs_gpu_pm_runtime_resume(gpu, &flags);
    if (decision < 0)
        return -EIO;
    if (decision == 1) {
        pci_set_power_state(pdev, PCI_D0);
        pci_restore_state(pdev);
        error = pci_enable_device_mem(pdev);
        if (error)
            return -EIO;
        pci_set_master(pdev);
        if (nv_rs_gpu_pm_verify_alive(gpu))
            return -EIO;
        if ((flags & NV_RS_PM_RESUME_RESTART_RUNTIME) && nv_rs_runtime_engines()) {
            if (nv_rs_gpu_owner_runtime_start(owner))
                return -EIO;
        }
    }
    return 0;
}

static const struct dev_pm_ops nv_rs_pm_ops = {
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

/* Match stock 580.178.04 nv_pci_shutdown (nvidia/nv-pci.c:786-816): quiesce
 * runtime engines and clear Bus Master Enable so kexec/reboot cannot observe
 * stray GPU DMA writes into host memory. */
static void nv_rs_shutdown(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    if (owner)
        nv_rs_gpu_owner_runtime_stop(owner);
    pci_clear_master(pdev);
    udelay(1);
}

static pci_ers_result_t nv_rs_aer_error_detected(struct pci_dev *pdev,
                                                 pci_channel_state_t state)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    dev_err(&pdev->dev, "nvidia_rs: PCIe AER error detected (state=%d)\n", state);
    if (owner)
        nv_rs_gpu_owner_runtime_stop(owner);
    pci_clear_master(pdev);
    if (state == pci_channel_io_perm_failure)
        return PCI_ERS_RESULT_DISCONNECT;
    return PCI_ERS_RESULT_NEED_RESET;
}

static pci_ers_result_t nv_rs_aer_slot_reset(struct pci_dev *pdev)
{
    if (pci_enable_device_mem(pdev))
        return PCI_ERS_RESULT_DISCONNECT;
    pci_set_master(pdev);
    return PCI_ERS_RESULT_RECOVERED;
}

static void nv_rs_aer_resume(struct pci_dev *pdev)
{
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
/* No MODULE_DEVICE_TABLE: do not autoload/compete for devices by product list. */
static struct pci_driver nv_rs_driver = {
    .name = "nvidia_rs", .id_table = nv_rs_ids,
    .probe = nv_rs_probe, .remove = nv_rs_remove,
    .shutdown = nv_rs_shutdown,
    .err_handler = &nv_rs_err_handlers,
#ifdef CONFIG_PM
    .driver.pm = &nv_rs_pm_ops,
#endif
};
int nv_rs_pci_driver_register(void)
{
    int error;
    error = nv_rs_gpu_owner_queue_init();
    if (error) return error;
    error = pci_register_driver(&nv_rs_driver);
    if (error) nv_rs_gpu_owner_queue_destroy();
    return error;
}
void nv_rs_pci_driver_unregister(void)
{
    pci_unregister_driver(&nv_rs_driver);
    /* External GPU leases pin the module. Base-only removal may queue cleanup
     * during exit; the owner queue waits for every pending timer/worker owner. */
    nv_rs_gpu_owner_queue_destroy();
}
